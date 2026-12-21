"""Finding bone and costal cartilage in a CT scan, without any AI model.

Bone is easy on CT: it is much brighter than everything else. Costal cartilage is
only a little brighter than muscle (roughly 80-200 HU vs 30-70 HU), so we smooth
the scan, look for cartilage-range tissue that touches bone at the front of the
chest, and throw away anything big enough to be a leak into muscle or organs.
Expect to touch up cartilage by hand on real scans; every threshold is a setting.
"""
from __future__ import annotations

from dataclasses import dataclass

import re

import numpy as np
from scipy import ndimage as ndi

from . import accelerate


@dataclass
class Settings:
    # --- noise cleanup (applied to a copy of the scan; the original is untouched)
    denoise: bool = False           # median filter: removes speckle, but also erodes thin bone shells
    smooth_mm: float = 1.0          # then a light blur for bone
    # --- bone
    bone_hu: float = 200.0          # clearly bone at or above this
    bone_low_hu: float = 150.0      # also keep 'maybe bone' down to this when it joins clear bone. Catches
                                    #    thin walls (breastbone, front rib ends) that blur below bone_hu.
                                    #    0 turns it off.
    thin_smooth_mm: float = -1.0    # in-slice blur for 'maybe bone'. -1 = automatic: the lightest blur that
                                    #    keeps scan noise under thin_noise_hu, so 1-pixel walls survive
                                    #    on clean scans; the step is skipped on scans too noisy for it
    thin_noise_hu: float = 16.0
    thin_wall_hu: float = 45.0      # the front ends of the ribs can have a wall one pixel thick that is
                                    # barely brighter than cartilage (100-250 HU) around dark marrow, so
                                    # they print as open, hollow hooks. Keep a pixel that is this much
                                    # brighter than the tissue on both sides of it (a thin bright wall)...
    thin_wall_min_hu: float = 90.0  # ...and at least this bright...
    thin_wall_reach_mm: float = 5.0  # ...no farther than this from bone already found (0 = off)
    skeleton_min_ml: float = 15.0   # thin walls and thin cartilage (below) only count next to a piece of bone
                                    # at least this big (rib cage, breastbone). Dye in the bowel passes for
                                    # small loose bits of bone, with thin bright folds of bowel wall around it
    bone_close_mm: float = 1.5      # seals pinholes in the bone surface left by noise
    rib_end_close_mm: float = 2.5   # where a rib meets its cartilage, seal gaps in its thin wall up to about
                                    # twice this and fill the marrow, so the rib end is solid (0 = off)...
    rib_end_reach_mm: float = 25.0  # ...for bone within this distance of cartilage (the hollow part of a rib
                                    # end can run this far back from the cartilage)
    rib_end_hull_ml: float = 6.0    # rib ends up to this size are also filled out to their outline in each
                                    # slice, which seals an end whose front wall is missing altogether
    fill_marrow: bool = True        # fill the soft inside of bones so prints are solid
    max_hole_mm2: float = 2500.0    # fill enclosed holes up to this area per slice (a vertebra is ~1500)
    hole_min_hu: float = 90.0       # ...but only if brighter than this on average, so real
                                    #    openings (spinal canal, gaps between bones) stay open
    fill_front_marrow: bool = True  # in the front half, also fill narrow dark holes: the breastbone and
                                    #    rib ends often hold fatty (dark) marrow inside a thin wall
    front_marrow_max_mm: float = 6.0  # ...only holes narrow enough to be marrow (at most this far from
                                      #    the wall), so wide openings stay open
    fill_sealed_ml: float = 60.0    # at the end, fill hollows sealed inside bone on every side (dark fatty
                                    #    marrow the rules above leave), up to this size (a whole lumbar vertebra's
                                    #    marrow fits; a body cavity doesn't); 0 = off. Only empty hollows walled
                                    #    by bone alone, never air: see fill_sealed_hollows
    min_bone_ml: float = 0.3        # drop bone specks smaller than this
    bridge_bone_mm: float = 12.0    # join bone pieces across gaps up to this long...
    bridge_bone_hu: float = 120.0   # ...if the gap is brighter than muscle (faint bone, not a joint space)
    # --- cartilage
    auto_cart_noise: bool = True    # compensate for high measured grain, without moving the HU sliders
    detail_cartilage: bool = False  # experimental, compare the slices before relying on it
    cart_smooth_mm: float = 3.0     # cartilage is faint: find it on a strongly blurred copy...
    cart_edge_smooth_mm: float = 1.0  # ...then trace its true edges on a lightly blurred one
    cart_edge_band_mm: float = 2.5  # how far the edge tracing may move outward
    cart_lo_hu: float = 85.0        # clear cartilage, after smoothing (muscle is ~30-55 there)
    cart_faint_min_hu: float = 65.0  # thin cartilage blurs fainter: pieces joined to clear cartilage are
                                     #    added down to halfway between this scan's cartilage and the
                                     #    tissue around it, but never below this. 0 turns that off.
    cart_faint_margin_hu: float = 25.0  # ...and never less than this above the tissue around it
    cart_hi_hu: float = 200.0
    cage_inset_mm: float = 30.0     # costal cartilage is part of the chest wall: nothing more than this far
                                    #    inside the ring of the ribs counts (organs sit there). 0 = off
    min_cart_ml: float = 0.05
    cart_max_thick_mm: float = 24.0  # cartilage is never thicker than this: anything thicker (heart,
                                     #    liver, other organs) is cut away before pieces are judged
    max_cart_piece_ml: float = 400.0  # a piece bigger than this is a leak; dropped. (All the front
                                      #    cartilage is one joined piece, often 100-200 ml.)
    cart_touch_mm: float = 4.0      # cartilage must come within this of bone
    bone_edge_mm: float = 1.5       # band around bone left out while finding cartilage
    cart_break_mm: float = 1.0      # opening radius that cuts thin bridges into muscle
    bridge_cart_mm: float = 12.0    # join cartilage pieces across gaps up to this long...
    bridge_cart_hu: float = 65.0    # ...if the gap is brighter than muscle
    join_cart_gaps: bool = False     # False: leave those gaps open and only list them (a gap can be
                                    #    the very thing a slipping-rib patient needs to see)
    cart_thin_max_ml: float = 8.0   # a cartilage only a few mm thick never reaches cart_lo_hu on the strong
                                    # blur. It still counts if it does on the light one (cart_edge_smooth_mm)
                                    # and touches bone: pieces up to this size (0 = off)...
    cart_thin_max_mm: float = 12.0  # ...and no thicker than this
    cart_thin_join_ml: float = 20.0  # faint pieces joined only to such thin cartilage: at most this big
    cart_thin_noise_hu: float = 7.0  # skip thin cartilage on scans whose lightly blurred copy is grainier
                                     # than this (noise there would look like small bits of cartilage)
    # --- spinal discs (printed with the cartilage, in the same material)
    find_discs: bool = True
    disc_lo_hu: float = 55.0        # discs are ~70-110 HU, a little brighter than muscle
    disc_hi_hu: float = 200.0
    disc_max_height_mm: float = 16.0  # tallest gap between two vertebrae we treat as a disc
    disc_min_width_mm: float = 18.0   # a disc is a wide, flat, round pad...
    disc_min_ml: float = 0.5
    disc_cut_mm: float = 2.0          # cut links thinner than ~2x this before judging shape
    find_vertebrae: bool = True       # find where one vertebra meets the next, even where the disc is too thin
                                      #    to show as a gap (upper back, worn or squashed discs): its dark line
                                      #    becomes disc. Also gives back to the bone 'discs' in the middle of a
                                      #    vertebra (dark spongy bone with no end plates around it)
    # --- calcium buildup (its own part, printed in a third color)
    find_calcium: bool = True
    calc_hu: float = 200.0            # calcium is at least this bright (cartilage is ~80-150)...
    calc_peak_hu: float = 300.0       # ...with a core at least this bright (ignores noise specks)
    calc_embed_frac: float = 0.5      # a loose spot counts if this share of its surroundings is cartilage/disc
    calc_max_piece_ml: float = 5.0    # loose bright pieces bigger than this are bone, not calcium
    calc_min_ml: float = 0.005
    disc_min_fill: float = 0.3        # ...that fills most of its bounding box (rules out
                                      #    the long curved strips of muscle between ribs)
    disc_layer_mm: float = 10.0       # thin discs merged into bone (thick slices): look for layers up to
                                      #    this tall inside the spine...
    disc_layer_depth_hu: float = 50.0  # ...that are at least this much darker than the bone right above
                                       #    and below them. 0 turns this off.
    disc_keep_hu: float = 120.0       # when filling holes in bone, flat holes between vertebrae
                                      #    darker than this are left open: they are discs
    # --- what goes in the model
    keep_shoulders: bool = False      # False leaves out the shoulder blades, collar bones and arm bones, so
                                      #    the model is the rib cage, spine and breastbone
    shoulder_far_mm: float = 20.0     # ...told apart by where they sit: more than this from the lungs
                                      #    (ribs hug the lungs)...
    shoulder_side_mm: float = 50.0    # ...and more than this to the side of the middle of the chest
    drop_dye: bool = True             # leave out small loose bright pieces deep in the belly, away from the
                                      #    skeleton and not wrapped in cartilage: contrast dye in the bowel,
                                      #    stones, calcified blood vessels. Calcium in cartilage stays.
    dye_depth_mm: float = 30.0        # ...at least this far under the skin...
    dye_gap_mm: float = 20.0          # ...and this far from the skeleton
    contrast_min_mm: float = 16.0     # IV contrast dye in the blood: parts of the bone mask thicker than this
                                      #    (few bones are) are checked, 0 = off...
    contrast_rim_hu: float = 50.0     # ...and are blood if their middle is this much brighter than their own
                                      #    edge (bone has a bright hard shell; a pool of blood fades at its edge)
    contrast_min_ml: float = 5.0      # ...only acted on when at least this much is found
    # --- metal (screws, plates, rods, wires, clips: its own part, printed in a fourth color)
    find_metal: bool = True
    metal_hu: float = 3000.0          # metal is far brighter than any bone: a piece counts only if a core of
                                      #    a few voxels is at least this bright (most scanners store metal as
                                      #    3071, their top value). Dense bone stays under about 2000, but sharp
                                      #    'lung' and 'bone' series push single voxels at its edge near 3000...
    metal_edge_hu: float = 2000.0     # ...and it reaches out through voxels at least this bright...
    metal_reach_mm: float = 1.5       # ...no farther than this from that core (CT blurs metal edges outward)
    metal_halo_mm: float = 1.5        # metal also brightens the voxels right around it: before bone and
                                      #    cartilage are looked for, the metal and this far around it are
                                      #    filled in from the tissue just outside, so bone isn't fattened
    metal_skin_mm: float = 3.0        # metal lying at the skin or outside the body (skin markers, ECG leads
                                      #    and pads, cables, jewelry) is not an implant: never part of the
                                      #    model, but kept apart ("skin_metal") to show, or print if chosen
    # --- possible skin markers that aren't metal (vitamin E or D capsules, plastic markers): small
    #     lumps sitting on the skin, never part of the model, kept apart ("skin_markers") to show
    find_markers: bool = False


# What each automatic fix added, as marked in segment()'s "fixes" volume (uint8, one
# per voxel). The model "as found" is the model with these taken back out.
FIX_FILLED = 1        # inside of a bone filled, or a pinhole in its surface sealed (bone)
FIX_BRIDGED = 2       # bone joined across a gap (bone)
FIX_JOINED = 3        # cartilage joined across a gap (cartilage)
FIX_SEALED = 4        # rib end made solid where it meets its cartilage (bone)
FIX_WALL = 5          # thin anterior wall traced from intensity ridges
FIX_PAD = 6           # plane fitted to a thin disc line
FIX_MARROW = 7        # apparent disc reclassified as vertebral marrow
FIX_WAS_BONE = 16
FIX_WAS_DISC = 32
FIX_KIND = 7          # the bits above
FIX_WAS_CARTILAGE = 8  # set with FIX_BRIDGED where the bridge was painted over found cartilage
FIX_NAMES = {FIX_FILLED: "filled", FIX_BRIDGED: "bridged", FIX_JOINED: "joined", FIX_SEALED: "sealed",
             FIX_WALL: "wall", FIX_PAD: "pad", FIX_MARROW: "marrow"}


def fixes_ml(fixes: np.ndarray, spacing) -> dict:
    """How much each automatic fix added, in ml: {"filled": .., "bridged": .., ...}."""
    counts = np.bincount((fixes & FIX_KIND).ravel(), minlength=FIX_KIND + 1)
    vox_ml = float(np.prod(spacing)) / 1000.0
    return {name: round(float(counts[code]) * vox_ml, 2) for code, name in FIX_NAMES.items()}


def export_fixes(fixes, z_range, auto=None, edits=None, no_edit=None, found=False):
    """Count the repair voxels in the masks actually sent to the mesher.
    Search candidates can be outside the selected slices, replaced or disabled."""
    counts = np.zeros(FIX_KIND + 1, np.int64)
    overlap = 0
    if fixes is not None and not found:
        lo, hi = z_range
        for start in range(lo, hi, 16):
            sl = slice(start, min(start + 16, hi))
            selected = fixes[sl]
            if auto is not None:
                # A disabled fix restores a different tissue or background.
                kind = selected & FIX_KIND
                expected = np.where(kind == FIX_JOINED, 2, np.where(kind == FIX_PAD, 3, 1))
                selected = selected[(auto[sl] == expected) & (edits[sl] == no_edit)]
            counts += np.bincount((selected & FIX_KIND).ravel(), minlength=len(counts))
            overlap += int(np.count_nonzero(selected == (FIX_BRIDGED | FIX_WAS_CARTILAGE)))
    bridges = [name for k, name in ((FIX_BRIDGED, "bone"), (FIX_JOINED, "cartilage")) if counts[k]]
    note = ""
    if bridges:
        note = ("Artificial " + " and ".join(bridges) + " bridges may hide real separations. "
                "Check the source slices before printing. ")
    if counts[1:].any():
        note += "Includes automatic corrections. "
    note += "Faint tissue can look like a gap. See report.json for the search results and exported fix counts."
    return {"exported_fix_voxels": {name: int(counts[k]) for k, name in FIX_NAMES.items()},
            "exported_bone_bridge_over_cartilage_voxels": overlap, "bridge_materials": bridges,
            "repair_note": note,
            "repair_scope": "Join lists describe the search. Exported counts reflect the selected masks before meshing."}


def fix_pieces(fixes: np.ndarray, spacing) -> dict:
    """Each automatic fix split into its separate pieces (one filled bone inside, one
    bridge, one sealed rib end...), so each kind of fix can be turned down a piece at a
    time, the smallest kept longest. For each kind, by name:
      idx: flat voxel indices, piece by piece, shortest piece first
      starts: where each piece starts in idx (one more entry than there are pieces), so
              keeping the first n pieces adds idx[:starts[n]]
      length_mm: each piece's length along its longest direction, in that order
      ml: each piece's size
      vox, rank: every voxel of the kind in index order, and the place in that order of
              the piece holding it (for finding the piece at a voxel)
    Pieces touch along faces, edges or corners. Works on the marked voxels only, so
    a big scan needs no extra full-size copies."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    shape = fixes.shape
    sp = np.asarray(spacing, float)
    vox_ml = float(np.prod(sp)) / 1000.0
    flat = fixes.reshape(-1)
    nz = np.flatnonzero(flat)
    kinds = flat[nz] & FIX_KIND
    offsets = [(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
               if (dz, dy, dx) > (0, 0, 0)]                 # half of the 26 neighbors: each pair once
    out = {}
    for code, name in FIX_NAMES.items():
        idx = nz[kinds == code]                           # sorted, as flatnonzero gives them
        n = idx.size
        if n == 0:
            out[name] = {"idx": idx, "starts": np.zeros(1, np.int64), "length_mm": np.zeros(0),
                         "ml": np.zeros(0), "vox": idx, "rank": np.zeros(0, np.int64)}
            continue
        zyx = np.stack(np.unravel_index(idx, shape), 1)
        rows, cols = [], []
        for off in offsets:
            nb = zyx + off
            ok = np.all((nb >= 0) & (nb < shape), axis=1)
            j = np.ravel_multi_index(nb[ok].T, shape)
            pos = np.searchsorted(idx, j)
            pos[pos == n] = 0
            hit = idx[pos] == j
            rows.append(np.flatnonzero(ok)[hit])
            cols.append(pos[hit])
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        graph = sparse.coo_matrix((np.ones(rows.size, np.int8), (rows, cols)), shape=(n, n))
        m, comp = connected_components(graph, directed=False)
        order = np.argsort(comp, kind="stable")
        counts = np.bincount(comp, minlength=m)
        bounds = np.concatenate([[0], np.cumsum(counts)])
        mm = zyx[order] * sp
        length = np.empty(m)
        for c in range(m):
            p = mm[bounds[c]:bounds[c + 1]]
            if len(p) < 3:
                length[c] = float(np.ptp(p, axis=0).max()) + float(sp.min())
                continue
            q = p - p.mean(0)
            axis = np.linalg.svd(q, full_matrices=False)[2][0]     # the piece's longest direction
            t = q @ axis
            length[c] = float(t.max() - t.min()) + float(sp.min())
        rank_of = np.empty(m, np.int64)
        by_size = np.lexsort((counts, length))           # shortest first, then smallest
        rank_of[by_size] = np.arange(m)
        piece_order = np.argsort(rank_of[comp], kind="stable")
        sizes = counts[by_size]
        out[name] = {"idx": idx[piece_order], "starts": np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
                     "length_mm": length[by_size], "ml": sizes * vox_ml,
                     "vox": idx, "rank": rank_of[comp]}
    return out


def fix_piece_at(pieces: dict, voxel, shape) -> int:
    """The place (shortest first) of the piece of one kind of fix (an entry of
    fix_pieces) at or right next to a voxel (z, y, x), or -1 if none is there."""
    vox, rank = pieces["vox"], pieces["rank"]
    if vox.size == 0:
        return -1
    c = np.asarray(voxel, int)
    near = [c] + [c + (dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                  if (dz, dy, dx) != (0, 0, 0)]
    for p in near:
        if np.any(p < 0) or np.any(p >= shape):
            continue
        j = int(np.ravel_multi_index(tuple(p), shape))
        k = int(np.searchsorted(vox, j))
        if k < vox.size and vox[k] == j:
            return int(rank[k])
    return -1

FAINT_RING_MM = (5.0, 10.0)   # where to measure the tissue around clear cartilage
GRID_MM = 1.6                 # coarse copy used to judge where bones sit (quicker than full size)
SHOULDER_NEAR_MM = 6.0        # bone this close to the lungs is the inside of a rib: keep
SHOULDER_MID_MM = 15.0        # ...and so is bone this close to the middle (spine, breastbone)
SHOULDER_TOP_MM = 40.0        # collar bones lie around the top of the lungs...
SHOULDER_ABOVE_MM = 60.0      # ...up to this far above it (raised arms are followed from there)
SHOULDER_ARM_MM = 25.0        # bone this far out past the sides of the lungs is an arm
SHOULDER_MIN_ML = 10.0        # smaller finds are left alone
SHOULDER_SPINE_MM = 12.0      # a find reaching this close to the spine is a rib (a shoulder blade stays
                              #    5 cm or more from it): left alone
# IV contrast dye in the blood (contrast_blood)
CONTRAST_POOL_MM = 40.0       # dye counts as there only if a blood part this thick (a heart chamber) is found
CONTRAST_LEVEL_SHARE = 0.7    # ...and other thick parts are blood only if at least this share as bright as it...
CONTRAST_LEVEL_MAX = 1.6      # ...and at most this many times as bright
CONTRAST_SPLIT_MM = 0.5       # parts of the bone are split where it narrows by at least this much
CONTRAST_GAP_HU = 120.0       # blood this much brighter than the inside of the bones is followed by brightness...
CONTRAST_DEEP_MM = 2.5        # ...only this deep inside the bone mask (bones' hard shells are at its edge)...
CONTRAST_SMOOTH = 1.0         # ...where no more mottled than the scan's own noise...
CONTRAST_WALL_MM = 5.0        # ...and from there out this far to the vessel's wall
CONTRAST_LUNG_SHARE = 0.6    # a small loose bright piece this much surrounded by lung is a dye-filled vessel
DYE_CART_SHARE = 0.2          # a loose piece this much wrapped in cartilage is calcium in cartilage: keep
GRAINY_HU = 10.0              # warn when the lightly blurred scan is grainier than this (sharp 'lung' series)
CART_NOISE_SMOOTH_MM = 0.9    # extra in-slice smoothing before averaging on grainy scans
MUCH_CARTILAGE_ML = 300.0     # warn above this much cartilage (most chests have about 50-200 ml)
CHEST_BELOW_MM = 130.0        # the chest, for the starting height: from this far below the lungs...
CHEST_ABOVE_MM = 40.0         # ...to this far above them


METAL_BODY_HU = 2500.0         # ...and the metal's body reaches out from that core through voxels this bright
METAL_MIN_CORE = 4             # a metal piece has at least this many touching voxels of metal_hu or more
                               # (sharp series push 1 or 2 voxels at the edge of dense bone that high)
METAL_DYE_MM = 3.0             # metal-bright pieces touching blood left out for contrast dye are dye too
METAL_STREAK_MM = 30.0         # how far metal streaks on CT reach, for the warning
METAL_NOTE = ("Only metal is found: screws, plates, rods, wires and clips. Plastic implants (such as PEEK "
              "cages and plates) look much like soft tissue on CT, so they are not in the model, even when "
              "their metal screws are. Very small metal (clips, thin wires) can be missed on thick-slice scans "
              "and then shows as bone. Tooth enamel and fillings show as metal if the scan reaches the mouth.")


MARKER_BUMP_MM = 7.0            # lumps on the body's outline narrower than about twice this are looked at
MARKER_ML = (0.02, 4.0)         # a skin marker's volume...
MARKER_MAX_MM = 25.0            # ...and its greatest length
MARKER_FAT_HU = (-250.0, -30.0)  # an oil capsule (vitamin E or D) reads like fat...
MARKER_DENSE_HU = 150.0         # ...a plastic marker, denser than skin (and below metal)
MARKER_SKIN_HU = (-30.0, 100.0)  # skin's brightness: a marker on the skin isn't covered by skin...
MARKER_COVERED = 0.3            # ...at most this share of its outside, where it meets the air, reads as skin
MARKER_REACH_MM = 6.0           # a thin marker the body's outline lost is looked for this close to the skin
MARKER_PEAK = 90                # a lump reads like its brightest part (this percentile): on a small lump most
                                #    voxels are blurred with the air, which only ever darkens them...
MARKER_CORE_ML = 0.04           # ...but this much of it must truly read as oil or plastic: a solid marker,
                                #    not a thin or fuzzy wisp blurred with the air (a nipple, a fold of skin
                                #    against the table pad, hair, the edge of a gown), which on a real
                                #    0.8 mm scan had at most 0.03 ml that did
MARKER_NOTE = ("Possible skin markers are small lumps on the skin that read like an oil capsule (vitamin E or D) "
               "or a plastic marker. They are picked out by their size, shape and brightness only: check each one "
               "on the slices. A lump can be something else on the skin, and a marker can be missed (one flattened "
               "against the skin, or one on a thick-slice scan).")


def possible_markers(hu: np.ndarray, body: np.ndarray, spacing, s: Settings) -> tuple[np.ndarray, dict]:
    """Small lumps on the skin that may be skin markers that aren't metal: an oil
    capsule (vitamin E or D, about fat's brightness) or a plastic marker (denser than
    skin, far below metal). Never part of the model: for show, and print if chosen.
    A lump is a piece of the body's outline that a disc of MARKER_BUMP_MM, rolled
    round the inside of the outline slice by slice, can't reach. One counts if it is
    marker-sized (MARKER_ML, MARKER_MAX_MM), reads like an oil capsule or a plastic
    marker (its brightest part, MARKER_PEAK, with at least MARKER_CORE_ML of it truly
    reading so), and isn't covered by skin (little of its
    outside, where it meets the air, reads as skin). So skin-colored bumps (a nipple, a
    mole, a skin growth), folds of fat, lumps under the skin and bone just under it
    don't count. Returns ((N, 3) z/y/x voxels, {"pieces", "oil", "dense", "ml"})."""
    none = np.zeros((0, 3), np.int32), {"pieces": 0, "oil": 0, "dense": 0, "ml": 0.0}
    box = _bbox(body, 1, hu.shape)
    if box is None:
        return none
    pad = int(np.ceil(MARKER_REACH_MM / min(spacing[1], spacing[2]))) + 1
    box = (box[0],) + tuple(slice(max(0, d.start - pad), d.stop + pad) for d in box[1:])
    b = body[box]
    h = hu[box]
    sy, sx = float(spacing[1]), float(spacing[2])
    bumps = np.zeros(b.shape, bool)
    for z in range(b.shape[0]):
        if not b[z].any():
            continue
        # the outline, with anything above air just outside it (body_mask's clean-up can take
        # off a thin marker lying on the skin)
        outline = b[z] | ((h[z] > -400) & (ndi.distance_transform_edt(~b[z], sampling=(sy, sx)) <= MARKER_REACH_MM))
        # opening by a disc of MARKER_BUMP_MM, from distances: what the disc can't reach is a lump
        inner = ndi.distance_transform_edt(np.pad(b[z], 1), sampling=(sy, sx))[1:-1, 1:-1] > MARKER_BUMP_MM
        if not inner.any():
            continue
        reach = ndi.distance_transform_edt(~inner, sampling=(sy, sx)) <= MARKER_BUMP_MM
        bumps[z] = outline & ~reach
    bumps &= h < s.metal_edge_hu               # metal is found as metal
    lab, n = ndi.label(bumps, np.ones((3, 3, 3), bool))
    if n == 0:
        return none
    vox_ml = float(np.prod(spacing)) / 1000.0
    keep = np.zeros(n + 1, bool)
    oil = dense = 0
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        piece = lab[sl] == i
        ml = piece.sum() * vox_ml
        size = np.array([d.stop - d.start for d in sl]) * np.asarray(spacing)
        if not MARKER_ML[0] <= ml <= MARKER_ML[1] or size.max() > MARKER_MAX_MM:
            continue
        mid = float(np.percentile(h[sl][piece], MARKER_PEAK))
        is_oil = MARKER_FAT_HU[0] <= mid <= MARKER_FAT_HU[1]
        is_dense = MARKER_DENSE_HU <= mid < s.metal_edge_hu
        if not (is_oil or is_dense):
            continue
        vals = h[sl][piece]
        solid = ((vals >= MARKER_FAT_HU[0]) & (vals <= MARKER_FAT_HU[1]) if is_oil
                 else (vals >= MARKER_DENSE_HU) & (vals < s.metal_edge_hu))
        if solid.sum() * vox_ml < MARKER_CORE_ML:
            continue
        grow = tuple(slice(max(0, d.start - 1), d.stop + 1) for d in sl)
        own = lab[grow] == i
        hg = h[grow]
        # its outside, where it meets the air: skin there means something under the skin (a
        # fold of fat, a lump, bone just under it such as a finger), not a marker on it
        outside = own & ndi.binary_dilation(~b[grow], np.ones((3, 3, 3), bool))
        if not outside.any():
            continue
        skin = (hg[outside] >= MARKER_SKIN_HU[0]) & (hg[outside] <= MARKER_SKIN_HU[1])
        if skin.mean() > MARKER_COVERED:
            continue
        keep[i] = True
        oil += int(is_oil)
        dense += int(is_dense)
    found = keep[lab]
    vox = np.argwhere(found).astype(np.int32) + np.array([d.start for d in box], np.int32)
    return vox, {"pieces": oil + dense, "oil": oil, "dense": dense, "ml": round(float(found.sum() * vox_ml), 2)}


def metal_mask(hu: np.ndarray, body: np.ndarray, spacing, s: Settings) -> tuple[np.ndarray, np.ndarray, dict]:
    """Metal in the scan: (inside, on_skin, info). inside is metal at least
    metal_skin_mm under the skin: implants (screws, plates, rods, sternal wires,
    clips). on_skin is metal at the skin or outside the body (ECG leads and pads,
    cables, jewelry), never part of the model. Found from the scan itself (not a
    blurred copy): a core of at least METAL_MIN_CORE voxels of metal_hu or more, the
    voxels of METAL_BODY_HU or more joined to it, and around those the voxels of
    metal_edge_hu or more up to metal_reach_mm away. Dense contrast dye where it is
    injected can be as bright as metal; segment() leaves out what sits in the dye it
    finds, and warns about the rest.
    info: {"scan_max_hu": brightest value, "can_find": whether the scan stores values
    bright enough to tell metal from bone}."""
    empty = np.zeros(hu.shape, bool)
    top = float(hu.max()) if hu.size else 0.0
    info = {"scan_max_hu": round(top, 0), "can_find": top >= s.metal_hu,
            # many voxels at exactly the brightest value: the scan cuts off brighter ones
            "clipped": bool(top < s.metal_hu and int((hu == top).sum()) >= 20)}
    if not info["can_find"]:
        return empty, empty.copy(), info
    body_hu = min(METAL_BODY_HU, s.metal_hu)
    box = _bbox(hu >= body_hu, int(np.ceil(s.metal_reach_mm / min(spacing))) + 2, hu.shape)
    if box is None:
        return empty, empty.copy(), info
    # the metal's body: voxels at least METAL_BODY_HU bright, joined to a core of at least
    # METAL_MIN_CORE touching voxels of metal_hu or more
    h = hu[box]
    cl, cn = ndi.label(h >= s.metal_hu, np.ones((3, 3, 3), bool))
    big = np.bincount(cl.ravel(), minlength=cn + 1) >= METAL_MIN_CORE
    big[0] = False
    bl, bn = ndi.label(h >= body_hu, np.ones((3, 3, 3), bool))
    with_core = np.zeros(bn + 1, bool)
    with_core[np.unique(bl[big[cl]])] = True
    with_core[0] = False
    c = with_core[bl]
    del cl, bl, h
    if not c.any():
        return empty, empty.copy(), info
    near = ndi.binary_dilation(c, structure=_ball(_mm_to_vox(s.metal_reach_mm, spacing)))
    edge = near & (hu[box] >= s.metal_edge_hu)
    lab, n = ndi.label(edge, np.ones((3, 3, 3), bool))
    if n == 0:
        return empty, empty.copy(), info
    has_core = np.zeros(n + 1, bool)
    has_core[np.unique(lab[c])] = True
    keep = has_core.copy()
    keep[0] = False
    # how deep under the skin each piece sits (median), from the body outline: measured
    # in a box wide enough that skin nearer than metal_skin_mm is always inside it
    pad = int(np.ceil(2 * s.metal_skin_mm / min(spacing))) + 1
    wide = tuple(slice(max(0, b.start - pad), min(dim, b.stop + pad)) for b, dim in zip(box, hu.shape))
    depth = ndi.distance_transform_edt(np.pad(body[wide], 1, constant_values=True), sampling=spacing)[1:-1, 1:-1, 1:-1]
    depth = depth[tuple(slice(b.start - w.start, b.stop - w.start) for b, w in zip(box, wide))]
    idx = np.arange(n + 1)
    deep = np.zeros(n + 1)
    if keep.any():
        deep[idx[keep]] = ndi.median(depth, lab, idx[keep])
    inside_ids = keep & (deep >= s.metal_skin_mm)
    skin_ids = keep & ~inside_ids
    inside, on_skin = empty, empty.copy()
    inside[box] = inside_ids[lab]
    on_skin[box] = skin_ids[lab]
    return inside, on_skin, info


def _metal_left_out(metal, dropped, blood, spacing, info, log):
    """Metal-bright pieces that sit mostly (half or more) within METAL_DYE_MM of
    bone left out of the model go with it: in blood left out for contrast dye they
    are dye at its densest, not metal; in a left-out shoulder or arm, they are part
    of it. Returns (metal kept, info)."""
    vox_ml = float(np.prod(spacing)) / 1000.0
    lab, n = ndi.label(metal, np.ones((3, 3, 3), bool))
    idx = np.arange(1, n + 1)
    size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    gone = np.zeros(n + 1, bool)
    groups = [("with_shoulders_ml", dropped)] if blood is None else \
        [("with_dye_ml", blood), ("with_shoulders_ml", dropped & ~blood)]
    for key, region in groups:
        if not region.any():
            continue
        near = _grow(region, METAL_DYE_MM, spacing)
        share = ndi.sum(near, lab, idx) / np.maximum(size, 1)
        hit = np.zeros(n + 1, bool)
        hit[1:] = (share >= 0.5) & ~gone[1:]
        if hit.any():
            ml = float(np.isin(lab, idx[hit[1:]]).sum() * vox_ml)
            info[key] = round(info.get(key, 0.0) + ml, 2)
            gone |= hit
            log("Left out " + (f"{ml:.2f} ml of metal-bright contrast dye (where it is densest, in the blood "
                               "left out)" if key == "with_dye_ml" else
                               f"{ml:.2f} ml of metal in the shoulders or arms left out"))
    if gone.any():
        metal = metal & ~gone[lab]
    return metal, info


def fill_in_metal(hu: np.ndarray, metal: np.ndarray, spacing, halo_mm: float) -> np.ndarray:
    """A copy of the scan with the metal filled in from the nearest voxel at least
    halo_mm away from it: a screw in a vertebra takes the bone's value, a plate lying
    on soft tissue takes the soft tissue's. Within halo_mm of the metal, a voxel keeps
    the lower of its own value and that one: the metal's glow only ever brightens, and
    this way bone is never copied out into the tissue beside it. Bone and cartilage
    are then looked for on this copy, so the glow doesn't turn into a shell of false
    bone around the metal. Each piece is done in its own small box, so this is quick."""
    out = hu.copy()
    grow = _mm_to_vox(halo_mm, spacing)
    lab, n = ndi.label(metal, np.ones((3, 3, 3), bool))
    pad = int(np.ceil(grow.max())) + 3
    for sl in ndi.find_objects(lab):
        box = tuple(slice(max(0, a.start - pad), min(dim, a.stop + pad)) for a, dim in zip(sl, hu.shape))
        m = ndi.binary_dilation(metal[box], structure=_ball(grow)) if halo_mm > 0 else metal[box]
        if m.all():
            continue
        near = ndi.distance_transform_edt(m, sampling=spacing, return_distances=False, return_indices=True)
        sub, raw = out[box], hu[box]
        fill = raw[tuple(i[m] for i in near)]
        own = metal[box][m]
        sub[m] = np.where(own, fill, np.minimum(raw[m], fill))
    return out


def _ball(radius_vox: np.ndarray) -> np.ndarray:
    r = np.maximum(np.ceil(radius_vox).astype(int), 0)
    zz, yy, xx = np.ogrid[-r[0]:r[0] + 1, -r[1]:r[1] + 1, -r[2]:r[2] + 1]
    rv = np.maximum(radius_vox, 1e-6)
    return (zz / rv[0]) ** 2 + (yy / rv[1]) ** 2 + (xx / rv[2]) ** 2 <= 1.0


def _mm_to_vox(mm: float, spacing) -> np.ndarray:
    return np.array([mm / s for s in spacing])


def _grow(mask: np.ndarray, mm: float, spacing) -> np.ndarray:
    """Quick dilation by about `mm`: small steps sideways (alternating + and square
    shapes, which together make a rounded octagon), then up and down. Much faster
    than one big ball on a full-size scan, and close enough for 'is it near'."""
    nxy = int(round(mm / min(spacing[1], spacing[2])))
    nz = int(round(mm / spacing[0]))
    fast = accelerate.grow(mask, nxy, nz)       # an NVIDIA card, when one is in use: same result
    return fast if fast is not None else _grow_steps(mask, nxy, nz)


def _grow_steps(mask: np.ndarray, nxy: int, nz: int) -> np.ndarray:
    """_grow's steps on the CPU: `nxy` steps sideways, then `nz` slices up and down.
    The GPU form (accelerate.grow) has to match this voxel for voxel, and is checked
    against it at the start of every search."""
    out = mask
    plus = np.zeros((1, 3, 3), bool)
    plus[0] = ndi.generate_binary_structure(2, 1)
    square = np.ones((1, 3, 3), bool)
    for i in range(nxy):
        out = ndi.binary_dilation(out, structure=square if i % 2 else plus)
    if nz > 0:
        out = ndi.binary_dilation(out, structure=np.ones((3, 1, 1), bool), iterations=nz)
    return out


def _front_limit(body: np.ndarray) -> int:
    """Row (y) halfway between the front and the back of the body. Costal cartilage,
    the breastbone and the front rib ends are all in front of it; the spine is behind."""
    ys = np.nonzero(body.any(axis=(0, 2)))[0]
    return int((ys.min() + ys.max()) // 2) if len(ys) else body.shape[1] // 2


def _bbox(mask: np.ndarray, pad: int, shape) -> tuple | None:
    """Bounding box of `mask` as slices, grown by `pad` voxels."""
    if not mask.any():
        return None
    out = []
    for ax in range(3):
        idx = np.nonzero(mask.any(axis=tuple(a for a in range(3) if a != ax)))[0]
        out.append(slice(max(int(idx[0]) - pad, 0), min(int(idx[-1]) + pad + 1, shape[ax])))
    return tuple(out)


def _grid(spacing) -> tuple[list, np.ndarray]:
    """Block sizes for a coarse copy about GRID_MM per voxel, and its voxel size."""
    f = [max(1, int(round(GRID_MM / v))) for v in spacing]
    return f, np.array([v * k for v, k in zip(spacing, f)])


def _block_any(mask: np.ndarray, f) -> np.ndarray:
    """Coarse copy of a mask: a block counts if any voxel in it is set."""
    if all(k == 1 for k in f):
        return mask.copy()
    shp = [int(np.ceil(d / k)) * k for d, k in zip(mask.shape, f)]
    pad = np.zeros(shp, bool)
    pad[:mask.shape[0], :mask.shape[1], :mask.shape[2]] = mask
    return pad.reshape(shp[0] // f[0], f[0], shp[1] // f[1], f[1], shp[2] // f[2], f[2]).any(axis=(1, 3, 5))


def _block_full(small: np.ndarray, f, shape) -> np.ndarray:
    """A coarse mask back at full size."""
    return small.repeat(f[0], 0).repeat(f[1], 1).repeat(f[2], 2)[:shape[0], :shape[1], :shape[2]]


def _thick_parts(mask: np.ndarray, spacing, across_mm: float) -> np.ndarray:
    """The parts of `mask` thicker than `across_mm` (an opening with a ball of that
    size, done with two distance maps, which is far faster than a big ball)."""
    r = across_mm / 2.0
    pad = int(np.ceil(r / min(spacing))) + 2
    sl = _bbox(mask, pad, mask.shape)
    out = np.zeros_like(mask)
    if sl is None:
        return out
    sub = mask[sl]
    core = ndi.distance_transform_edt(sub, sampling=spacing) > r
    if not core.any():
        return out
    out[sl] = (ndi.distance_transform_edt(~core, sampling=spacing) <= r) & sub
    return out


def _labels_hit(lab: np.ndarray, n: int, mask: np.ndarray) -> np.ndarray:
    """For labels 1..n, whether any of the label's voxels is in `mask`. (Much faster
    than ndi.maximum on a big scan.)"""
    hit = np.zeros(n + 1, bool)
    hit[np.unique(lab[mask])] = True
    return hit[1:]


def _big_pieces(mask: np.ndarray, spacing, min_ml: float) -> np.ndarray:
    """The pieces of mask (corners touching count as joined) at least min_ml big."""
    lab, n = ndi.label(mask, structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return np.zeros_like(mask)
    big = np.bincount(lab.ravel(), minlength=n + 1) * (np.prod(spacing) / 1000.0) >= min_ml
    big[0] = False
    return big[lab]


def _thinner_than(lab: np.ndarray, which: np.ndarray, spacing, max_mm: float) -> np.ndarray:
    """For labels 1..n (which[i-1] = check it): whether the piece is nowhere thicker
    than max_mm (no point more than max_mm/2 from its edge)."""
    out = np.zeros(len(which), bool)
    objs = ndi.find_objects(lab)
    for i in np.nonzero(which)[0]:
        sl = objs[i]
        if sl is None:
            continue
        piece = np.pad(lab[sl] == i + 1, 1)
        out[i] = 2 * float(ndi.distance_transform_edt(piece, sampling=spacing).max()) <= max_mm
    return out


def _remove_small(mask: np.ndarray, min_ml: float, spacing) -> np.ndarray:
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    vox_ml = np.prod(spacing) / 1000.0
    sizes = ndi.sum_labels(mask, lab, index=np.arange(1, n + 1)) * vox_ml
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= min_ml
    return keep[lab]


def estimate_noise(hu: np.ndarray, body: np.ndarray, spacing, img: np.ndarray | None = None) -> float:
    """Rough CT noise level in HU, measured in soft tissue. About 10-25 is a normal
    scan; 40+ is noisy (low-dose, large patient, thick slices). With `img` (a blurred
    copy of `hu`), measures the noise left in that copy instead."""
    sm = accelerate.gaussian_filter(hu, [1.5 / s for s in spacing])
    soft = body & (sm > 0) & (sm < 100)
    soft = ndi.binary_erosion(soft, iterations=2)
    if soft.sum() < 1000:
        return float("nan")
    resid = ((hu if img is None else img) - sm)[soft]
    mad = np.median(np.abs(resid - np.median(resid)))
    # CT noise is grainy, so this residual misses part of it; 1.6 calibrates it
    # back on test scans with known noise.
    return float(1.6 * 1.4826 * mad)


def thin_blur(hu: np.ndarray, spacing, mm: float) -> np.ndarray:
    """Blur within each slice only. Used for thin bone walls, which mostly run up and
    down; blurring up and down too would smear vertebra end plates into thin discs."""
    return accelerate.gaussian_filter(hu, [0.0, mm / spacing[1], mm / spacing[2]]) if mm > 0 else hu


def pick_thin_blur(hu: np.ndarray, body: np.ndarray, spacing, max_noise: float,
                   choices=(0.0, 0.5, 0.7, 1.0)) -> tuple[float | None, float]:
    """The lightest in-slice blur that brings the noise under max_noise, measured on
    a slab from the middle of the scan. Returns (blur_mm, or None if none is enough;
    the scan's noise)."""
    n = hu.shape[0]
    k = max(8, int(round(40.0 / spacing[0])))
    lo = max(0, n // 2 - k // 2)
    slab, bslab = hu[lo:lo + k].astype(np.float32), body[lo:lo + k]
    raw = estimate_noise(slab, bslab, spacing)
    if not np.isfinite(raw):
        return None, raw
    for b in choices:
        img = thin_blur(slab, spacing, b) if b > 0 else None
        if estimate_noise(slab, bslab, spacing, img) <= max_noise:
            return b, raw
    return None, raw


def body_mask(hu: np.ndarray) -> np.ndarray:
    """The patient's body: biggest blob above air, holes filled slice by slice.
    This drops the scanner table, blankets and air outside the body."""
    m = hu > -400
    m = ndi.binary_opening(m, iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = ndi.sum_labels(m, lab, index=np.arange(1, n + 1))
    m = lab == (1 + int(np.argmax(sizes)))
    for z in range(m.shape[0]):
        m[z] = ndi.binary_fill_holes(m[z])
    return m


def denoise(hu: np.ndarray, spacing, smooth_mm: float, median: bool = True) -> np.ndarray:
    """Median filter (kills single-voxel speckle, keeps edges sharp) then a
    Gaussian blur of `smooth_mm`."""
    out = ndi.median_filter(hu, size=3) if median else hu
    if smooth_mm > 0:
        out = accelerate.gaussian_filter(out, [smooth_mm / sp for sp in spacing])
    return out


def masked_smooth(hu: np.ndarray, keep: np.ndarray, spacing, smooth_mm: float,
                  limits=None, margin_mm=0.0, noise_slab=None) -> np.ndarray:
    """Normalized Gaussian in bounded slabs. Leave hu unchanged outside the
    requested cage and optional full-width noise slab. Each crop reads the
    complete SciPy kernel footprint, including weights outside the cage."""
    nz, ny, nx = hu.shape
    sig = [smooth_mm / sp for sp in spacing]
    hz, _, hx = (int(4 * v + 0.5) for v in sig)
    z0, z1, x0, x1 = limits or (0, nz, 0, nx)
    mz, _, mx = np.ceil(_mm_to_vox(margin_mm, spacing)).astype(int)
    z0, z1 = max(0, z0 - mz), min(nz, z1 + mz)
    x0, x1 = max(0, x0 - mx), min(nx, x1 + mx)
    ranges = [(z0, z1, x0, x1)]
    if noise_slab is not None and (z0, z1, x0, x1) != (0, nz, 0, nx):
        lo, hi = noise_slab
        ranges = [(z0, min(lo, z1), x0, x1), (lo, min(nz, hi), 0, nx),
                  (max(hi, z0), z1, x0, x1)]
    out = hu.copy()
    for start, stop, left, right in ranges:
        x = max(0, left - hx)
        end = min(nx, right + hx)
        depth = max(1, 12_000_000 // (ny * (end - x)))
        for a in range(start, stop, depth):
            b, z = min(stop, a + depth), max(0, a - hz)
            box = np.s_[z:b + hz, :, x:end]
            core = np.s_[a - z:b - z, :, left - x:right - x]
            mask = keep[box]
            num = accelerate.gaussian_filter(np.where(mask, hu[box], 0).astype(np.float32, copy=False), sig)
            den = accelerate.gaussian_filter(mask.astype(np.float32), sig)
            np.divide(num[core], den[core], out=out[a:b, :, left:right],
                      where=den[core] > 0.05, casting="unsafe")
            del num, den
    return out


def _narrow(hole: np.ndarray, spacing, max_mm: float) -> bool:
    """True if no point of `hole` is more than max_mm from its edge."""
    return float(ndi.distance_transform_edt(np.pad(hole, 1), sampling=spacing).max()) <= max_mm


def fill_holes_smart(mask: np.ndarray, hu_s: np.ndarray, spacing,
                     max_area_mm2: float, min_mean_hu: float, front_y: int | None = None,
                     front_max_mm: float = 6.0, front_min_hu: float = -250.0,
                     flat_max_mm: float = 0.0, flat_min_hu: float = 120.0,
                     hu_raw: np.ndarray | None = None) -> np.ndarray:
    """Fill holes in the bone, slice by slice in the given directions (0 = across,
    1 = front view, 2 = side view), but only holes that are small and bright
    (spongy bone, noise), never dark ones (the spinal canal, the chest cavity, a
    real gap).
    If front_y is given, holes wholly in front of that row are also filled when
    they are dark but narrow (no point more than front_max_mm from the wall) and
    not air: that is fatty marrow inside the breastbone or a rib end. Wide dark
    holes stay open there too.
    flat_max_mm > 0: seen from the front or the side, a thin spinal disc is a flat
    'hole' between two vertebrae, as bright as some marrow. Flat holes (at most
    flat_max_mm tall, much wider than tall) are only filled if brighter than
    flat_min_hu, so discs stay open. Across the body a vertebra is a ring of bone,
    so its marrow is still filled from that direction. hu_raw: the unblurred scan,
    for judging how dark a thin disc is (a blur mixes in the bright end plates)."""
    out = mask.copy()
    # Only the part of the scan holding bone needs looking at.
    box = _bbox(mask, 1, mask.shape)
    if box is None:
        return out
    m3, h3 = out[box], hu_s[box]
    r3 = hu_raw[box] if hu_raw is not None else h3
    y_off = box[1].start
    def flat(o, sz, sw) -> bool:
        """Disc-shaped: at most flat_max_mm tall and much wider than tall."""
        tall = (o[0].stop - o[0].start) * sz
        wide = min((o[a].stop - o[a].start) * sw[a - 1] for a in range(1, len(o)))
        return tall <= flat_max_mm and wide >= max(10.0, 2.0 * tall)

    def cavities():
        """Whole cavities sealed in by bone on every side."""
        cav = ndi.binary_fill_holes(m3) & ~m3
        lab, n = ndi.label(cav)
        if not n:
            return
        ids = np.arange(1, n + 1)
        mean = ndi.mean(h3, lab, ids)
        ok = mean >= min_mean_hu
        objs = ndi.find_objects(lab)
        if flat_max_mm > 0 and ok.any():
            dark = ndi.mean(r3, lab, ids) < flat_min_hu
            for j in np.nonzero(ok & dark)[0]:
                if flat(objs[j], spacing[0], spacing[1:]):
                    ok[j] = False                   # a disc sealed in by bone rims
        if front_y is not None:
            for j in np.nonzero(~ok & (mean >= front_min_hu))[0]:
                if objs[j][1].stop + y_off <= front_y:
                    ok[j] = _narrow(lab[objs[j]] == j + 1, spacing, front_max_mm)
        keep = np.zeros(n + 1, bool)
        keep[1:] = ok
        m3[...] = m3 | keep[lab]

    # Across the body first (vertebrae and ribs are rings there), then whole sealed
    # cavities, then from the front and the side.
    for axis in (0, None, 1, 2):
        if axis is None:
            cavities()
            continue
        sp2 = [spacing[a] for a in range(3) if a != axis]
        max_px = max_area_mm2 / np.prod(sp2)
        y_dim = {0: 0, 1: None, 2: 1}[axis]      # which 2D axis is front-to-back
        for i in range(m3.shape[axis]):
            sl = [slice(None)] * 3
            sl[axis] = i
            sl = tuple(sl)
            m2 = m3[sl]
            if not m2.any():
                continue
            holes = ndi.binary_fill_holes(m2) & ~m2
            if not holes.any():
                continue
            lab, n = ndi.label(holes)
            ids = np.arange(1, n + 1)
            area = ndi.sum_labels(holes, lab, ids)
            mean = ndi.mean(h3[sl], lab, ids)
            small = area <= max_px
            ok = small & (mean >= min_mean_hu)
            if flat_max_mm > 0 and axis != 0 and ok.any():
                objs = ndi.find_objects(lab)        # 2D: dim 0 is up-down here
                dark = ndi.mean(r3[sl], lab, ids) < flat_min_hu
                for j in np.nonzero(ok & dark)[0]:
                    if flat(objs[j], sp2[0], sp2[1:]):
                        ok[j] = False               # flat and disc-dark: a disc, leave it
            if front_y is not None and (y_dim is not None or i + y_off < front_y):
                objs = None
                for j in np.nonzero(small & ~ok & (mean >= front_min_hu))[0]:
                    objs = objs or ndi.find_objects(lab)
                    if y_dim is None or objs[j][y_dim].stop + y_off <= front_y:
                        ok[j] = _narrow(lab[objs[j]] == j + 1, sp2, front_max_mm)
            keep = np.zeros(n + 1, bool)
            keep[1:] = ok
            m3[sl] = m2 | keep[lab]
    out[box] = m3
    return out


_RIDGE_DIRS = ((0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, -1),
               (1, 0, 0), (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1))


def fill_sealed_hollows(bone: np.ndarray, other: np.ndarray, hu: np.ndarray, spacing,
                        max_ml: float, air_hu: float = -300.0, flat_max_mm: float = 0.0,
                        flat_min_hu: float = 120.0) -> tuple[np.ndarray, dict]:
    """Hollows sealed inside bone on every side: the voxels that can't reach the
    outside of the scan, even through a corner or an edge, and that nothing else was
    found in. Most are dark fatty marrow inside a rib or a vertebra, too dark for
    fill_holes_smart (which keeps dark holes open, as they can be real openings).
    Sealed in, they can't be seen on the model, but they make it hollow, count as
    extra surfaces and throw off its volume.
    Returns (the hollows to fill, {"filled": n, "filled_ml": .., "left": n, "left_ml": ..}).
    Left open: hollows that touch anything in `other` (cartilage, a disc, calcium,
    metal, or what was left out of the model, such as dye: a rib-end cup is sealed by
    seal_rib_ends, never here), hollows
    holding air (mean below air_hu) and hollows bigger than max_ml (a sealed-off
    body cavity must never be filled). flat_max_mm > 0: like fill_holes_smart, a flat,
    disc-dark hollow (at most flat_max_mm tall, much wider than tall, darker than
    flat_min_hu) can be a disc between two vertebrae walled in by bony rims, so it
    stays open too. A real opening (spinal canal, a gap between bones, a hole through
    a bone) reaches the outside, so it is never sealed in. A joint space sealed all
    round by bone (bone already fused at its edges on the scan) is filled: it can't
    be seen from outside either way, and it shows as a fix on the slices.
    The scan's first and last slices count as a wall, not as a way out: where the scan
    stops part way along a bone (a low rib running on below it, a vertebra cut across),
    the marrow open only there is no opening in the body. Left open, the cut bone
    prints as a hollow tube, a slanting cut through a rib showing as an oval hole."""
    out = np.zeros(bone.shape, bool)
    info = {"filled": 0, "filled_ml": 0.0, "left": 0, "left_ml": 0.0}
    box = _bbox(bone, 1, bone.shape)
    if box is None or max_ml <= 0:
        return out, info
    vox_ml = float(np.prod(spacing)) / 1000.0
    b, o = bone[box], other[box]
    solid = b | o
    every = np.ones((3, 3, 3), bool)
    # with every one of the 26 neighbors counted as a way out, a hollow that only
    # meets the outside at a corner still counts as open. Where the bone reaches the
    # scan's first or last slice, a wall is put beyond it there (see above)
    caps = (1 if box[0].start == 0 else 0, 1 if box[0].stop >= bone.shape[0] else 0)
    walled = np.pad(solid, (caps, (0, 0), (0, 0)), constant_values=True) if any(caps) else solid
    hollow = ndi.binary_fill_holes(walled, structure=every)[caps[0]:walled.shape[0] - caps[1]] & ~solid
    lab, n = ndi.label(hollow, structure=every)
    if not n:
        return out, info
    ids = np.arange(1, n + 1)
    size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    mean = ndi.mean(hu[box], lab, ids)
    # hollows next to anything that isn't bone (across a face, an edge or a corner)
    touches_other = np.zeros(n + 1, bool)
    if o.any():
        touches_other[np.unique(lab[ndi.binary_dilation(o, structure=every) & hollow])] = True
    ok = (~touches_other[1:]) & (mean >= air_hu) & (size * vox_ml <= max_ml)
    if flat_max_mm > 0:
        objs = ndi.find_objects(lab)
        for j in np.nonzero(ok & (mean < flat_min_hu))[0]:
            o = objs[j]
            tall = (o[0].stop - o[0].start) * spacing[0]
            wide = min((o[1].stop - o[1].start) * spacing[1], (o[2].stop - o[2].start) * spacing[2])
            if tall <= flat_max_mm and wide >= max(10.0, 2.0 * tall):
                ok[j] = False                       # disc-shaped and disc-dark: maybe a disc
    keep = np.zeros(n + 1, bool)
    keep[1:] = ok
    out[box] = keep[lab]
    info = {"filled": int(ok.sum()), "filled_ml": round(float(size[ok].sum() * vox_ml), 2),
            "left": int((~ok).sum()), "left_ml": round(float(size[~ok].sum() * vox_ml), 2)}
    return out, info


def ridge_strength(img: np.ndarray, spacing, dists_mm=(1.6, 2.4)) -> np.ndarray:
    """How much brighter each voxel is than the tissue on BOTH sides of it, along the
    direction where that is most true (looking dists_mm away). High on a thin bright
    wall, a pixel or two thick; about zero inside a thick bright part or on its edge,
    where one side is as bright as the voxel itself. The voxel must also be the
    brightest of its two next-door neighbors in that direction, so the blurred rim
    just beside a wall (which looks past the wall into dark marrow) doesn't count."""
    shape = img.shape
    dirs = []
    for d in _RIDGE_DIRS:
        length = float(np.sqrt(sum((d[a] * spacing[a]) ** 2 for a in range(3))))
        ks = sorted({max(1, int(round(mm / length))) for mm in dists_mm})
        dirs.append((d, ks))
    pad = [max(abs(d[a]) * max(ks) for d, ks in dirs) for a in range(3)]
    img = img.astype(np.float32, copy=False)
    p = np.pad(img, [(q, q) for q in pad], mode="edge")

    def at(d, k):
        return p[tuple(slice(pad[a] + k * d[a], pad[a] + k * d[a] + shape[a]) for a in range(3))]
    best = np.full(shape, -np.inf, np.float32)
    for d, ks in dirs:
        peak = img >= np.maximum(at(d, 1), at(d, -1))
        for k in ks:
            side = np.maximum(at(d, k), at(d, -k))
            np.maximum(best, np.where(peak, img - side, -np.inf), out=best)
    return best


def thin_walls(hu_raw: np.ndarray, bone: np.ndarray, body: np.ndarray, spacing,
               s: Settings, blur_mm: float = 0.0, limits: tuple | None = None) -> np.ndarray:
    """Thin, faint bone walls joined onto bone already found, in the front half of the
    body. The front ends of the ribs are wide and hollow, with a wall that can be a
    pixel thick and barely brighter than cartilage (100-250 HU) around dark, fatty
    marrow. A plain cut-off either loses that wall (the rib ends print as open hooks)
    or swallows the cartilage next to it. A thin wall is told apart by being brighter
    than the tissue on BOTH sides of it; cartilage is evenly bright across.
    hu_raw: the unblurred scan. blur_mm: the in-slice blur that keeps noise down (lung
    and air are left out of it, so a wall right against the lung keeps its brightness).
    limits: (z0, z1, x0, x1) from rib_cage_limits; walls are only looked for there."""
    out = np.zeros_like(bone)
    if s.thin_wall_reach_mm <= 0 or s.thin_wall_hu <= 0:
        return out
    fy = _front_limit(body)
    front = bone.copy()
    front[:, fy:] = False
    box = _bbox(front, int(np.ceil(s.thin_wall_reach_mm / min(spacing))) + 3, bone.shape)
    if box is None:
        return out
    b3 = bone[box]
    t3 = hu_raw[box].astype(np.float32)
    if blur_mm > 0:
        air = t3 < -300
        sig = [0.0, blur_mm / spacing[1], blur_mm / spacing[2]]
        num = accelerate.gaussian_filter(np.where(air, 0, t3), sig)
        den = accelerate.gaussian_filter((~air).astype(np.float32), sig)
        ok = ~air & (den > 0.05)
        t3[ok] = num[ok] / den[ok]
        del num, den, ok, air
    wall = (t3 >= s.thin_wall_min_hu) & body[box] & ~b3
    wall &= (np.arange(box[1].start, box[1].stop) < fy)[None, :, None]
    if limits is not None:
        z0, z1, x0, x1 = limits
        zz, xx = np.arange(box[0].start, box[0].stop), np.arange(box[2].start, box[2].stop)
        wall &= ((zz >= z0) & (zz < z1))[:, None, None] & ((xx >= x0) & (xx < x1))[None, None, :]
    wall &= _grow(b3, s.thin_wall_reach_mm, spacing)
    if not wall.any():
        return out
    wall &= ridge_strength(t3, spacing) >= s.thin_wall_hu
    del t3
    # The blurred rim right around a small bone like a rib is a thin bright ring too.
    # A wall that is really missing reaches further out from the bone found so far,
    # so drop the bits that stay within one voxel of it.
    far = ndi.distance_transform_edt(~b3) > 1.5
    lab, n = ndi.label(wall, structure=np.ones((3, 3, 3), bool))
    reach = np.zeros(n + 1, bool)
    reach[np.unique(lab[wall & far])] = True
    reach[0] = False
    wall = reach[lab]
    # only walls joined onto bone (corner to corner counts: thin walls run at any slant),
    # and onto the skeleton, not a small loose bit such as dye in the bowel
    s26 = np.ones((3, 3, 3), bool)
    glab, gn = ndi.label(bone, structure=s26)          # bone pieces in the whole scan
    big = np.bincount(glab.ravel(), minlength=gn + 1) * (np.prod(spacing) / 1000.0) >= max(s.skeleton_min_ml, 0)
    big[0] = False
    g3 = glab[box].copy()
    del glab
    lab, n = ndi.label(wall | b3, structure=s26)
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[big[g3]])] = True
    keep[0] = False
    wall &= keep[lab]
    del lab, far
    # A wall may join a loose bit of a rib end onto its rib, but never joins two big
    # bones (two ribs, a rib and the breastbone).
    # Posterior connections through the spine must not make two distinct
    # anterior ribs look like one. Count substantial front pieces separately,
    # retaining the global test for membership in the skeleton.
    anterior, an = ndi.label(front[box], structure=s26)
    substantial = np.bincount(anterior.ravel(), minlength=an + 1) * np.prod(spacing) / 1000 >= s.min_bone_ml
    substantial[0] = False
    wl, wn = ndi.label(wall, structure=s26)
    for j, o in enumerate(ndi.find_objects(wl), start=1):
        o2 = tuple(slice(max(a.start - 2, 0), min(a.stop + 2, m)) for a, m in zip(o, b3.shape))
        w = wl[o2] == j
        near = ndi.binary_dilation(w, structure=s26)
        touched = np.unique(g3[o2][near])
        tips = np.unique(anterior[o2][near & big[g3[o2]]])
        if big[touched].sum() > 1 or substantial[tips].sum() > 1:
            wall[o2] &= ~w
    out[box] = wall
    return out


def _slice_hulls(mask: np.ndarray, spacing, max_mm: float, each: bool = False) -> np.ndarray:
    """Fill each axial slice of mask out to its convex outline where that outline is at
    most max_mm across; each=True does every separate patch in a slice on its own."""
    from skimage.morphology import convex_hull_image
    out = mask.copy()
    for k in range(out.shape[0]):
        if out[k].sum() < 3:
            continue
        bl, bn = ndi.label(out[k], structure=np.ones((3, 3), bool)) if each else (out[k].astype(np.int32), 1)
        for j, o2 in enumerate(ndi.find_objects(bl), start=1):
            if o2 is None:
                continue
            blob = bl[o2] == j
            if blob.sum() >= 3 and max((o2[0].stop - o2[0].start - 1) * spacing[1],
                                       (o2[1].stop - o2[1].start - 1) * spacing[2]) <= max_mm:
                out[k][o2] |= convex_hull_image(blob)
    return out


def _tunnels(mask: np.ndarray) -> int:
    """How many holes run right through a 3D mask (rings, handles), corners counting as joined."""
    from skimage.measure import euler_number
    c = ndi.label(mask, structure=np.ones((3, 3, 3), bool))[1]
    v = ndi.label(ndi.binary_fill_holes(mask) & ~mask)[1]
    return int(c + v - euler_number(mask, connectivity=3))


def _fill_2d(mask: np.ndarray) -> np.ndarray:
    """Fill holes slice by slice, in all three directions."""
    out = mask.copy()
    for axis in range(3):
        for i in range(out.shape[axis]):
            sl = [slice(None)] * 3
            sl[axis] = i
            sl = tuple(sl)
            if out[sl].any():
                out[sl] = ndi.binary_fill_holes(out[sl])
    return out


def seal_rib_ends(bone: np.ndarray, cart: np.ndarray, hu_raw: np.ndarray, body: np.ndarray,
                  spacing, s: Settings) -> np.ndarray:
    """Make the front end of each rib solid where it meets its cartilage. Its thin wall
    can still have gaps there, and the dark marrow inside then shows as holes, or as an
    open cup facing the cartilage. Each rib end near cartilage is closed and filled on
    its own, so two neighboring ribs (or a rib and the breastbone) are never joined."""
    if s.rib_end_close_mm <= 0 or s.rib_end_reach_mm <= 0 or not cart.any():
        return bone
    fy = _front_limit(body)
    zone = _grow(cart, s.rib_end_reach_mm, spacing)
    zone[:, fy:] = False
    box = _bbox(zone & bone, 2, bone.shape)
    if box is None:
        return bone
    b3, z3, c3 = bone[box], zone[box], cart[box]
    ok3 = z3 & ~c3 & ~b3 & (hu_raw[box] > -300)       # never into cartilage, lung or air
    ball = _ball(_mm_to_vox(s.rib_end_close_mm, spacing))
    pad = np.array(ball.shape) // 2 + 1
    min_vox = 0.01 * 1000.0 / np.prod(spacing)        # skip specks under 0.01 ml
    hull_vox = s.rib_end_hull_ml * 1000.0 / np.prod(spacing)
    lab, n = ndi.label(b3 & z3, structure=np.ones((3, 3, 3), bool))
    add = np.zeros_like(b3)
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        sl2 = tuple(slice(max(a.start - q, 0), min(a.stop + q, m)) for a, q, m in zip(sl, pad, b3.shape))
        piece = lab[sl2] == i
        if piece.sum() < min_vox:
            continue
        p = np.pad(piece, [(q, q) for q in pad])
        closed = ndi.binary_closing(p, structure=ball)[pad[0]:-pad[0], pad[1]:-pad[1], pad[2]:-pad[2]] | piece
        # A rib end is a rounded oval in each slice across the body; fill it out to that
        # outline where its wall is missing over too wide a stretch to close: first over
        # all of the rib end in the slice (its wall can be in two pieces there), else each
        # piece on its own, else only close the gaps.
        tries = ("all", "each", None) if piece.sum() <= hull_vox else (None,)
        before = b3[sl2] | add[sl2]
        for how in tries:
            c = closed if how is None else _slice_hulls(closed, spacing, 35.0, each=how == "each")
            new = _fill_2d(c) & ok3[sl2] & ~add[sl2]
            # never make a ring of bone (around cartilage, say) or join two separate bones
            if new.any() and _tunnels(before | new) <= _tunnels(before) and \
                    ndi.label(before | new, structure=np.ones((3, 3, 3), bool))[1] >= \
                    ndi.label(before, structure=np.ones((3, 3, 3), bool))[1]:
                add[sl2] |= new
                break
    out = bone.copy()
    out[box] |= add
    return out


def bone_mask(hu_s: np.ndarray, body: np.ndarray, spacing, s: Settings,
              hu_thin: np.ndarray | None = None, hu_raw: np.ndarray | None = None,
              thin_mm: float = 0.0, limits: tuple | None = None,
              fixes: np.ndarray | None = None) -> np.ndarray:
    """hu_s: the scan blurred by smooth_mm. hu_thin: a lighter blur (thin_mm, in each
    slice), used for 'maybe bone' (bone_low_hu) and thin walls so walls one pixel thick
    don't fade away; None skips those steps. fixes, if given (uint8, the scan's shape),
    marks ridge walls with FIX_WALL and added fills with FIX_FILLED."""
    m = (hu_s >= s.bone_hu) & body
    if s.bone_low_hu > 0 and hu_thin is not None:
        # 'maybe bone' voxels count when they join onto clear bone (hysteresis)
        weak = ((hu_thin >= s.bone_low_hu) & body) | m
        lab, n = ndi.label(weak)
        keep = np.zeros(n + 1, bool)
        keep[np.unique(lab[m])] = True
        keep[0] = False
        m = keep[lab]
        del lab, weak
        # ...and so do fainter walls a pixel thick next to it (front rib ends)
        walls = thin_walls(hu_raw if hu_raw is not None else hu_thin, m, body, spacing, s,
                           thin_mm if hu_raw is not None else 0.0, limits)
        if fixes is not None:
            fixes[walls] = FIX_WALL
        m |= walls
        del walls
    m = _remove_small(m, s.min_bone_ml, spacing)
    found = m.copy() if fixes is not None else None
    if s.bone_close_mm > 0:
        box = _bbox(m, 4, m.shape)
        if box is not None:
            sub = np.pad(m[box], 3)
            m[box] = ndi.binary_closing(sub, structure=_ball(_mm_to_vox(s.bone_close_mm, spacing)))[3:-3, 3:-3, 3:-3]
    if s.fill_marrow:
        m = fill_holes_smart(m, hu_s, spacing, s.max_hole_mm2, s.hole_min_hu,
                             front_y=_front_limit(body) if s.fill_front_marrow else None,
                             front_max_mm=s.front_marrow_max_mm,
                             flat_max_mm=s.disc_max_height_mm if s.find_discs else 0.0,
                             flat_min_hu=s.disc_keep_hu, hu_raw=hu_raw)
    m &= body
    if fixes is not None:
        fixes[~m] = 0
        fixes[m & ~found] = FIX_FILLED
    return m


def cartilage_mask(hu_s: np.ndarray, body: np.ndarray, bone: np.ndarray, spacing,
                   s: Settings, seeds_vox: list | None = None, log=None,
                   tissue: np.ndarray | None = None, limits: tuple | None = None,
                   hu_light: np.ndarray | None = None,
                   exclude: np.ndarray | None = None,
                   inside: np.ndarray | None = None,
                   scaffold: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Cartilage-range tissue that touches bone in the front half of the body,
    plus any piece containing a hand-placed seed point (z, y, x voxel).
    tissue: voxels that may be cartilage at all (not fat or air). The blurred copy
    gives fat next to cartilage a cartilage-like value, so this keeps it out.
    limits: (z0, z1, x0, x1) from rib_cage_limits; cartilage is only looked for there.
    hu_light: a lightly blurred copy, for cartilage too thin to show on hu_s.
    exclude: bone left out of the model (shoulder blades, say). It is still no
    cartilage, nor is the blurred edge around it, but cartilage touching only it doesn't count.
    scaffold: embedded calcium islands count only during connectivity and thickness checks.
    inside: places deep inside the rib cage (deep_in_cage), where organs sit: no cartilage
    there. Organs are cut away there only after their thickness is judged, so the thin
    slices of organ left at its edge don't pass for cartilage.
    Returns (mask, level): level is the cut-off used for faint cartilage."""
    log = log or (lambda *a: None)
    out = np.zeros_like(bone)
    # Front half only: costal cartilage runs from the rib tips to the breastbone.
    front = (slice(None), slice(0, _front_limit(body)), slice(None))
    hu_f, body_f, bone_f = hu_s[front], body[front], bone[front]
    if tissue is not None:
        body_f = body_f & tissue[front]
    if limits is not None:
        z0, z1, x0, x1 = limits
        cage = np.zeros(body_f.shape, bool)
        cage[z0:z1, :, x0:x1] = True
        body_f = body_f & cage
    # Blurred bone edges also fall in the cartilage range and would wrap every rib in
    # a fake shell that links all the cartilage into one blob. Leave out a thin band
    # around bone, then add back the part of that band touching real cartilage.
    inside_f = None if inside is None else inside[front]
    # An isolated, embedded bright spot can carry continuity but is never
    # evidence of contact with a rib. Only the final calcium pass assigns it.
    support = None
    if scaffold is not None:
        support = scaffold[front] & body_f
        bone_f = bone_f & ~support
    hard = bone_f if exclude is None else bone_f | exclude[front]
    edge = ndi.binary_dilation(hard, structure=_ball(_mm_to_vox(s.bone_edge_mm, spacing))) & ~hard
    allowed = (hu_f < s.cart_hi_hu) & body_f & ~hard
    del hard
    near_bone = _grow(bone_f, s.cart_touch_mm, spacing)
    vox_ml = np.prod(spacing) / 1000.0

    def pieces(lo, img=None):
        cand = allowed & ~edge & (hu_f >= lo) if img is None else allowed & ~edge & (img >= lo) & (img < s.cart_hi_hu)
        if support is not None:
            cand |= support & ~edge
        if s.cart_break_mm > 0:
            ball = _ball(_mm_to_vox(s.cart_break_mm, spacing))
            opened = ndi.binary_opening(cand, structure=ball)
            if img is not None and s.detail_cartilage:
                # Keep one layer at tapered tips only where the lightly
                # smoothed image still clears the cartilage threshold.
                opened |= cand & ndi.binary_dilation(opened)
            cand = opened
        if s.cart_max_thick_mm > 0:
            # Organs can be cartilage-bright too (more so with contrast dye), but
            # cartilage is never thick: cut away whatever is thicker first.
            cand &= ~_thick_parts(cand, spacing, s.cart_max_thick_mm)
        if inside_f is not None:
            cand &= ~inside_f
        lab, n = ndi.label(cand)
        ids = np.arange(1, n + 1)
        sizes = ndi.sum_labels(cand, lab, ids) * vox_ml if n else np.zeros(0)
        touches = _labels_hit(lab, n, near_bone)
        return lab, n, sizes, touches

    faint_pass = False
    # 1) clear cartilage, at or above cart_lo_hu, touching bone
    level = s.cart_lo_hu
    lab, n, sizes, touches = pieces(level)
    ok = touches & (sizes >= s.min_cart_ml)
    keep = np.zeros(n + 1, bool)
    keep[1:] = ok & (sizes <= s.max_cart_piece_ml)
    big = ok & (sizes > s.max_cart_piece_ml)
    clear = keep[lab]
    # 1b) thin cartilage. One only a few mm thick (often the 1st, or one in the middle
    #     of the chest) blurs into the muscle around it on the strong blur all along
    #     its length, so it never reaches cart_lo_hu and nothing clear joins it. On the
    #     lightly blurred copy it is as bright as any other cartilage.
    thin = np.zeros_like(clear)
    if hu_light is not None and s.cart_thin_max_ml > 0:
        tl, tn, tsz, ttouch = pieces(s.cart_lo_hu, hu_light[front])
        tk = np.zeros(tn + 1, bool)
        tk[1:] = ttouch & (tsz >= s.min_cart_ml) & (tsz <= s.cart_thin_max_ml)
        tk[1:] &= ~_labels_hit(tl, tn, clear)
        if tk.any():
            tk[1:] &= _thinner_than(tl, tk[1:], spacing, s.cart_thin_max_mm)
        if tk.any() and s.skeleton_min_ml > 0:
            big_f = _big_pieces(bone, spacing, s.skeleton_min_ml)[front]
            tk[1:] &= _labels_hit(tl, tn, _grow(big_f, s.cart_touch_mm, spacing))
        thin = tk[tl]
    # 2) faint parts. Thin cartilage blurs toward the muscle around it, so it can sit
    #    below cart_lo_hu. Set a second cut-off from this scan itself, halfway between
    #    its clear cartilage and the tissue around it (never below cart_faint_min_hu),
    #    and add the fainter pieces that join clear cartilage.
    if (clear.any() or thin.any()) and s.cart_faint_min_hu > 0:
        # The tissue around it: a ring 5-10 mm out. Closer in, the blur has spread the
        # cartilage's own brightness into it and would set the cut-off too high.
        r0, r1 = FAINT_RING_MM
        ref = clear if clear.any() else thin
        box = _bbox(ref, int(np.ceil((r1 + 1) / min(spacing))), ref.shape)
        c3, h3 = ref[box], hu_f[box]
        ring = _grow(c3, r1, spacing) & ~_grow(c3, r0, spacing) & allowed[box] & (h3 > -30)
        if ring.sum() > 100:
            med = float(np.median(h3[ring]))
            mid = (float(np.median(h3[c3])) + med) / 2
            # ...and well clear of the tissue around it
            level = min(s.cart_lo_hu, max(s.cart_faint_min_hu, mid, med + s.cart_faint_margin_hu))
        if level < s.cart_lo_hu - 0.5:
            faint_pass = True
            lab, n, sizes, touches = pieces(level)
            joined = _labels_hit(lab, n, clear)
            keep = np.zeros(n + 1, bool)
            # Reject growth into a large region only for that component. A leak
            # at one rib must not discard independent faint tips elsewhere.
            big = joined & (sizes > s.max_cart_piece_ml)
            keep[1:] = joined & ~big
            thin_limit = min(s.cart_thin_join_ml, s.max_cart_piece_ml)
            keep[1:] |= _labels_hit(lab, n, thin) & ~joined & (sizes <= thin_limit)
            log(f"Checked for faint cartilage down to {level:.0f} HU (clear cartilage starts at {s.cart_lo_hu:.0f})")
    if big.any():
        log(f"Left out {int(big.sum())} very large cartilage-like piece(s) "
            f"({', '.join(f'{v:.0f}' for v in sizes[big])} ml): probably an organ, not cartilage")
    for zyx in seeds_vox or []:
        z, y, x = (int(round(v)) for v in zyx)
        if 0 <= z < lab.shape[0] and 0 <= y < lab.shape[1] and 0 <= x < lab.shape[2] and lab[z, y, x]:
            label = lab[z, y, x]
            if not faint_pass or sizes[label - 1] <= s.max_cart_piece_ml:
                keep[label] = True
            else:
                log("Seed in an oversized faint region ignored to prevent leakage.")
    cart = keep[lab] | thin
    if faint_pass and big.any():
        cart |= clear  # keep the original clear tissue where growth was rejected
    if thin.any():
        log(f"Found {ndi.label(thin)[1]} thin cartilage piece(s) that only show on the lightly blurred copy")
    # Re-attach cartilage to the bone across the left-out edge band.
    grow = ndi.binary_dilation(cart, structure=_ball(_mm_to_vox(s.bone_edge_mm + 0.5, spacing)))
    out[front] = cart | (grow & edge & allowed & (hu_f >= level) & (True if inside_f is None else ~inside_f))
    if scaffold is not None:
        out &= ~scaffold
    return out, level


def _local_faint_edges(light, selected, tissue, band, spacing, level, s):
    """Experimental recovery of a single faint layer beside clear cartilage.
    Use nearby soft tissue outside the edge band as background. A lower local
    cutoff may extend a tip, but must not connect two separate pieces."""
    if not 0 < s.cart_faint_min_hu < level:
        return selected
    clear = selected & (light >= s.cart_lo_hu)
    possible = (ndi.binary_dilation(clear) & ~selected & tissue & band &
                (light >= s.cart_faint_min_hu) & (light < min(level, s.cart_lo_hu)))
    if not possible.any():
        return selected
    # A physical neighborhood keeps the comparison local even on thick slices.
    size = tuple(2 * int(np.ceil(8 / step)) + 1 for step in spacing)
    background = tissue & ~band & (light > -30) & (light < s.cart_hi_hu)
    weight = ndi.uniform_filter(background.astype(np.float32), size, mode="constant")[possible]
    total = ndi.uniform_filter(np.where(background, light, 0.0), size, mode="constant")[possible]
    possible[possible] = ((weight >= 0.1) &
                          (light[possible] >= total / np.maximum(weight, 0.1) + s.cart_faint_margin_hu))
    if not possible.any():
        return selected
    # Reject the entire growth where even a chain of new voxels would join
    # previously separate components. Never remove the original selection.
    old, count = ndi.label(selected)
    grown, n = ndi.label(selected | possible)
    # Each original component lies entirely inside a single grown label.
    parent = np.zeros(count + 1, dtype=np.int32)
    parent[old[selected]] = grown[selected]
    single = np.bincount(parent[1:], minlength=n + 1) == 1
    return selected | (possible & single[grown])


def _cartilage_valleys(light, selected, spacing, level, clear_hu):
    """Faint valleys flanked by two clear ridges on the same axis.
    Never cut an isolated tapered end for being faint on just one side."""
    ridge = selected & (light >= clear_hu)
    low = selected & (light < level)
    valleys = np.zeros_like(low)
    for axis, step in enumerate(spacing):
        for r in range(1, int(3.0 / step) + 1):
            mid, left, right = [slice(None)] * 3, [slice(None)] * 3, [slice(None)] * 3
            mid[axis], left[axis], right[axis] = slice(r, -r), slice(None, -2*r), slice(2*r, None)
            valleys[tuple(mid)] |= low[tuple(mid)] & ridge[tuple(left)] & ridge[tuple(right)]
    return valleys


def dark_disc_layers(hu: np.ndarray, bone: np.ndarray, body: np.ndarray, spacing,
                     s: Settings, known: np.ndarray | None = None) -> np.ndarray:
    """Thin discs that the bone step swallowed or left as bare gaps. On scans with
    thick slices (3 mm or more) a thin disc can be a single slice, blurred with the
    bone above and below until it passes for bone. It still shows as a flat layer
    clearly darker than the bone just above and just below it, which spongy bone
    (taller than a disc) does not. Returns those layers where they form a wide,
    flat pad near the middle of the body. A small pad (the dark middle of a small
    upper-chest disc can be narrow) only counts if it lines up with the bigger discs
    found (`known` holds discs found another way), so the joints beside the spine
    and noise in the bone don't pass for discs."""
    out = np.zeros_like(bone)
    if s.disc_layer_depth_hu <= 0 or not bone.any():
        return out
    back = bone.copy()
    back[:, :_front_limit(body)] = False          # the spine is in the back half
    box = _bbox(back, 2, bone.shape)
    if box is None:
        return out
    b3 = back[box]
    h3 = accelerate.gaussian_filter(hu[box].astype(np.float32), [0, 1.5 / spacing[1], 1.5 / spacing[2]])
    n_z = max(3, int(round(s.disc_layer_mm / spacing[0])) + 1)
    # A gray closing up and down raises dark layers thinner than n_z slices to the
    # level of the bone on both sides; the rise is how much darker the layer is.
    level = ndi.grey_closing(h3, size=(n_z, 1, 1))
    valley = level - h3
    pad = n_z + 1
    between = ndi.binary_closing(np.pad(b3, ((pad, pad), (0, 0), (0, 0))),
                                 structure=np.ones((n_z, 1, 1), bool))[pad:-pad]   # bone above and below
    # darker than halfway between that bone and soft tissue: slices that are more
    # bone than disc (the blurred edges of the bone) stay bone
    cand = (between & (valley >= s.disc_layer_depth_hu) & (h3 <= (level + s.disc_lo_hu) / 2)
            & (h3 >= s.disc_lo_hu) & (h3 < s.disc_hi_hu))
    # next to the first and last slice there is no bone beyond to compare with
    edge = n_z // 2 + 1
    if box[0].start < edge:
        cand[:edge - box[0].start] = False
    if box[0].stop > bone.shape[0] - edge:
        cand[cand.shape[0] - (box[0].stop - (bone.shape[0] - edge)):] = False
    # cut thin links sideways (to gaps between the spine's back parts), then give back the edges
    cut = _mm_to_vox(s.disc_cut_mm, spacing)
    cut[0] = 0
    core = ndi.binary_erosion(cand, structure=_ball(cut))
    grow = _mm_to_vox(s.disc_cut_mm + 0.5, spacing)
    grow[0] = 0
    cand = ndi.binary_dilation(core, structure=_ball(grow)) & cand
    lab, n = ndi.label(cand)
    if n == 0:
        return out
    vox_ml = np.prod(spacing) / 1000.0
    min_w = max(10.0, 0.65 * s.disc_min_width_mm)   # the dark middle of a small disc can be narrow
    xs = np.arange(bone.shape[2])
    off = np.array([box[a].start for a in range(3)])
    big, small = [], []                  # (label, center in mm)
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        piece = lab[sl] == i
        ext = [(sl[a].stop - sl[a].start) * spacing[a] for a in range(3)]
        if (ext[0] > s.disc_max_height_mm or min(ext[1], ext[2]) < min_w
                or piece.sum() * vox_ml < s.disc_min_ml or piece.sum() / piece.size < s.disc_min_fill):
            continue
        c = np.array([(sl[a].start + sl[a].stop) / 2 for a in range(3)]) + off
        # the spine runs near the middle of the body from side to side (allowing for scoliosis)
        row = body[int(c[0])].any(axis=0)
        mid = xs[row].mean() if row.any() else bone.shape[2] / 2
        if abs(c[2] - mid) * spacing[2] > 60.0:
            continue
        (big if min(ext[1], ext[2]) >= s.disc_min_width_mm else small).append((i, c * np.array(spacing)))
    keep = np.zeros(n + 1, bool)
    line = [c for _i, c in big]          # the spine's path: centers of the clear discs
    if known is not None and known.any():
        klab, kn = ndi.label(known)
        for sl in ndi.find_objects(klab):
            if sl is not None:
                line.append(np.array([(a.start + a.stop) / 2 for a in sl]) * np.array(spacing))
    for i, _c in big:
        keep[i] = True
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    taken = list(line)
    for i, c in sorted(small, key=lambda t: -sizes[t[0]]):
        near = [p for p in line if abs(p[0] - c[0]) <= 80.0]
        if not near:
            continue
        p = min(near, key=lambda q: abs(q[0] - c[0]))
        # in line with the other discs, and a vertebra's height away from each of them
        if (abs(p[1] - c[1]) <= 15.0 and abs(p[2] - c[2]) <= 15.0
                and all(abs(q[0] - c[0]) >= 12.0 for q in taken)):
            keep[i] = True
            taken.append(c)
    found = keep[lab]
    # A disc is one solid pad. Bone left inside its outline (where noise had merged part
    # of the disc into bone) would print as posts through the disc, so in each slice of
    # a layer, bone within the outline of the layer and any disc found there goes too.
    from skimage.morphology import convex_hull_image
    k3 = known[box] if known is not None else np.zeros_like(found)
    objs = ndi.find_objects(lab)
    for i in np.nonzero(keep)[0]:
        sl = objs[i - 1]
        for z in range(sl[0].start, sl[0].stop):
            part = (lab[z, sl[1], sl[2]] == i) | k3[z, sl[1], sl[2]]
            if part.sum() >= 3:
                found[z, sl[1], sl[2]] |= convex_hull_image(part) & b3[z, sl[1], sl[2]]
    out[box] = found
    return out


def disc_mask(hu_c: np.ndarray, body: np.ndarray, bone: np.ndarray, spacing,
              s: Settings) -> np.ndarray:
    """Spinal discs: disc-bright tissue sandwiched between bone above and below,
    shaped like a wide flat pad. Works on curved spines (scoliosis) too, because it
    only looks straight up and down from each spot, not for a straight column."""
    n = int(np.ceil(s.disc_max_height_mm / spacing[0])) + 1
    pad = n + 1
    line = np.ones((n, 1, 1), bool)
    closed = ndi.binary_closing(np.pad(bone, ((pad, pad), (0, 0), (0, 0))), structure=line)[pad:-pad]
    cand = closed & ~bone & body & (hu_c >= s.disc_lo_hu) & (hu_c < s.disc_hi_hu)
    # Clean up sideways only: a disc can be just a few slices thick once the bone
    # around it is found, and an up-down clean-up would erase it.
    side = _mm_to_vox(1.0, spacing)
    side[0] = 0
    cand = ndi.binary_opening(cand, structure=_ball(side))
    # Cut thin links (to muscle by a rib head, say) so each disc is judged on its own
    # shape, then give back the edges the cut took off.
    flat = _mm_to_vox(s.disc_cut_mm, spacing)
    flat[0] = 0                                   # sideways only: discs are thin top-to-bottom
    core = ndi.binary_erosion(cand, structure=_ball(flat))
    lab, k = ndi.label(core)
    out = np.zeros_like(cand)
    vox_ml = np.prod(spacing) / 1000.0
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        piece = lab[sl] == i
        ext = [(sl[a].stop - sl[a].start) * spacing[a] for a in range(3)]   # z, y, x mm
        vol_ml = piece.sum() * vox_ml
        fill = piece.sum() / piece.size
        if (vol_ml >= s.disc_min_ml and ext[1] >= s.disc_min_width_mm and ext[2] >= s.disc_min_width_mm
                and ext[0] <= s.disc_max_height_mm + 2 * spacing[0] and fill >= s.disc_min_fill):
            out[sl] |= piece
    if out.any():
        lab_c, _ = ndi.label(cand)
        grow = _mm_to_vox(s.disc_cut_mm + 0.5, spacing)
        grow[0] = 0
        ids = np.unique(lab_c[out])
        out = cand & np.isin(lab_c, ids[ids > 0]) & ndi.binary_dilation(out, structure=_ball(grow))
    return out


def calcium_mask(hu_b: np.ndarray, body: np.ndarray, soft: np.ndarray, spacing,
                 s: Settings, bone: np.ndarray | None = None) -> np.ndarray:
    """Calcium buildup in cartilage or discs, found with a plain rule: a bright spot
    that is not part of a rib or vertebra and is mostly surrounded by cartilage or
    disc tissue. 'Bright' means at least calc_hu, with a core of at least
    calc_peak_hu. Lower both to find fainter calcium (and risk marking plain
    cartilage); raise them to mark only dense calcium.
    Not found automatically: calcium fused onto a rib tip or a vertebra edge, which
    looks the same as bone on CT. The app's paint tool is for those.
    bone: if given, bright bits that lie inside a big piece of found bone are left
    alone: on a thin-walled breastbone or rib end, the wall breaks into bright bits
    that can sit right next to cartilage."""
    out = np.zeros_like(soft)
    if not soft.any():
        return out
    bright = (hu_b >= s.calc_hu) & body
    soft_n = ndi.binary_dilation(soft, iterations=2) & ~bright
    lab, n = ndi.label(bright)
    if n == 0:
        return out
    ids = np.arange(1, n + 1)
    vox_ml = np.prod(spacing) / 1000.0
    sizes = ndi.sum_labels(bright, lab, ids) * vox_ml
    objs = ndi.find_objects(lab)
    blab = big = None
    if bone is not None and bone.any():
        blab, bn = ndi.label(bone)
        big = np.bincount(blab.ravel()) * vox_ml > s.calc_max_piece_ml
        big[0] = False
    for i in np.nonzero((sizes >= s.calc_min_ml) & (sizes <= s.calc_max_piece_ml))[0] + 1:
        sl = objs[i - 1]
        if hu_b[sl][lab[sl] == i].max() < s.calc_peak_hu:
            continue
        if blab is not None and big[blab[sl][lab[sl] == i]].mean() > 0.5:
            continue                    # part of a rib, the breastbone or a vertebra
        sl2 = tuple(slice(max(a.start - 2, 0), a.stop + 2) for a in sl)
        piece = lab[sl2] == i
        shell = ndi.binary_dilation(piece) & ~bright[sl2]
        if shell.any() and (shell & soft_n[sl2]).sum() / shell.sum() >= s.calc_embed_frac:
            out[sl2] |= piece
    return out


def find_lungs(hu: np.ndarray, body: np.ndarray, spacing) -> tuple:
    """The lungs: pockets of air inside the body of at least 20 ml (most pockets of
    bowel gas are smaller), and the run of slices (lo, hi) where they are big (10 cm2
    or more per slice). The airways above the lungs (and air in the head) are thinner,
    so they stay out of the run; if there are several runs, the one holding the most
    lung counts. Returns (mask, (lo, hi)), or (None, None) if no lungs are seen."""
    air = (hu < -400) & body
    lab, n = ndi.label(air)
    if n == 0:
        return None, None
    sizes = np.bincount(lab.ravel(), minlength=n + 1) * (np.prod(spacing) / 1000.0)
    big = sizes >= 20.0
    big[0] = False
    if not big.any():
        return None, None
    lung = big[lab]
    area = lung.sum(axis=(1, 2)) * spacing[1] * spacing[2] / 100.0     # cm2 per slice
    on = np.concatenate([[False], area >= 10.0, [False]])
    starts = np.nonzero(on[1:] & ~on[:-1])[0]
    ends = np.nonzero(~on[1:] & on[:-1])[0]          # exclusive
    if not len(starts):
        return None, None
    k = int(np.argmax([area[a:b].sum() for a, b in zip(starts, ends)]))
    return lung, (int(starts[k]), int(ends[k]))


def rib_cage_limits(hu: np.ndarray, body: np.ndarray, spacing, below_mm: float = CHEST_BELOW_MM,
                    above_mm: float = 10.0, side_mm: float = 15.0, lungs: tuple | None = None) -> tuple | None:
    """Where costal cartilage can be, judged from the lungs: from just above their top
    to `below_mm` under their lowest slice (the costal margin hangs below the lungs at
    the front), and no wider than the lungs. On a whole-body scan this keeps the
    inside of arm and leg bones, the neck and the head from passing for cartilage.
    lungs: find_lungs() result, if already known.
    Returns (z0, z1, x0, x1) slice/column ranges, or None if no lungs are seen."""
    lung, run = lungs if lungs is not None else find_lungs(hu, body, spacing)
    if lung is None:
        return None
    lo, hi = run
    xs = np.nonzero(lung[lo:hi].any(axis=(0, 1)))[0]
    nz, nx = hu.shape[0], hu.shape[2]
    return (max(0, lo - int(round(below_mm / spacing[0]))), min(nz, hi + int(round(above_mm / spacing[0]))),
            max(0, int(xs[0]) - int(round(side_mm / spacing[2]))), min(nx, int(xs[-1]) + 1 + int(round(side_mm / spacing[2]))))


def chest_range(lungs: tuple | None, n_slices: int, spacing) -> tuple[int, int]:
    """Slices holding the chest (rib cage and the spine beside it), from the lungs:
    the starting height of the model, so a whole-body scan starts as just the chest.
    The whole scan if no lungs are seen."""
    if lungs is None or lungs[0] is None:
        return 0, n_slices
    lo, hi = lungs[1]
    return (max(0, lo - int(round(CHEST_BELOW_MM / spacing[0]))),
            min(n_slices, hi + int(round(CHEST_ABOVE_MM / spacing[0]))))


def shoulder_bones(bone: np.ndarray, lungs: tuple | None, spacing, s: Settings) -> np.ndarray:
    """The shoulder blades, collar bones and arm bones, to leave out so the model is the
    rib cage, spine and breastbone.

    No shape model: they are told apart by where they sit. Ribs hug the lungs, while a
    shoulder blade lies outside the ribs, behind and to the side; a collar bone runs out
    to the side from the top of the breastbone, around the top of the lungs; and the
    arm bones lie past the sides of the chest (or above it, arms raised). So bone far
    from the lungs (shoulder_far_mm), off to one side (shoulder_side_mm) and in the
    upper chest marks them, behind the middle of the lungs or near their top (not in
    front lower down: there the heart pushes the left lung back from the ribs). Bone
    right next to the lungs (the inside of each rib) or in the middle (spine,
    breastbone) marks what to keep. Each side then claims the bone joined to it; where
    the two meet, the bone is split at its narrowest point between them (a watershed
    on bone thickness), the way bone narrows at a joint. As a safeguard, a find that
    reaches the spine is left alone: that is a rib (lungs that don't fill the rib
    cage, say with fluid around them, can leave a rib far from the lungs).

    Works on a coarse copy (about GRID_MM) to stay quick. Returns the voxels of `bone`
    to leave out: none if no lungs are seen or only part of them is in the scan."""
    out = np.zeros_like(bone)
    if lungs is None or lungs[0] is None or not bone.any():
        return out
    lung, (lo, hi) = lungs
    if (hi - lo) * spacing[0] < 150.0:            # not a whole chest: can't judge
        return out
    from skimage.segmentation import watershed
    f, sps = _grid(spacing)
    b = _block_any(bone, f)
    inrun = np.zeros_like(lung)
    inrun[lo:hi] = lung[lo:hi]
    lg = _block_any(inrun, f)
    del inrun
    ys = np.nonzero(lg.any(axis=(0, 2)))[0]
    xs = np.nonzero(lg.any(axis=(0, 1)))[0]
    y_mid = (ys[0] + ys[-1] + 1) / 2.0
    x_mid = (xs[0] + xs[-1] + 1) / 2.0
    half = (xs[-1] + 1 - xs[0]) / 2.0 * sps[2]     # half the lungs' width, mm
    dist = ndi.distance_transform_edt(~lg, sampling=sps)
    del lg
    zi = np.arange(b.shape[0])[:, None, None]
    behind = (np.arange(b.shape[1]) + 0.5 >= y_mid)[None, :, None]
    side = np.abs((np.arange(b.shape[2]) + 0.5 - x_mid) * sps[2])[None, None, :]
    z_from = (lo + 0.45 * (hi - lo)) / f[0]
    z_to = (hi + SHOULDER_ABOVE_MM / spacing[0]) / f[0]
    out_side = b & (dist > s.shoulder_far_mm) & (side > s.shoulder_side_mm) & (zi <= z_to)
    seed = out_side & (zi >= z_from) & (behind | (side > half + SHOULDER_ARM_MM))
    if hi < bone.shape[0]:            # the top of the lungs is in the scan: collar bones are around it
        seed |= out_side & (zi >= (hi - SHOULDER_TOP_MM / spacing[0]) / f[0])
    del out_side
    if not seed.any():
        return out
    markers = np.zeros(b.shape, np.int32)
    markers[b & ((dist <= SHOULDER_NEAR_MM) | (side <= SHOULDER_MID_MM))] = 1
    markers[seed] = 2
    del dist, seed
    thick = ndi.distance_transform_edt(b, sampling=sps)
    ws = watershed(-thick, markers, mask=b)
    del thick
    drop = ws == 2
    lab, n = ndi.label(drop, structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return out
    ml = np.bincount(lab.ravel(), minlength=n + 1) * (np.prod(sps) / 1000.0)
    ok = ml >= SHOULDER_MIN_ML
    ok[0] = False
    # the spine: bone in the middle, behind the middle of the lungs, at rib height
    spine = (markers == 1) & (side <= SHOULDER_MID_MM) & behind
    spine[:max(0, int((lo - 50.0 / spacing[0]) / f[0]))] = False
    spine[int(np.ceil((hi + 20.0 / spacing[0]) / f[0])):] = False
    del markers
    if spine.any() and ok.any():
        near_spine = ndi.distance_transform_edt(~spine, sampling=sps) <= SHOULDER_SPINE_MM
        ok[1:] &= ~_labels_hit(lab, n, near_spine)
    return _block_full(ok[lab], f, bone.shape) & bone


def loose_dye(bone: np.ndarray, cart: np.ndarray, body: np.ndarray, spacing, s: Settings) -> np.ndarray:
    """Small loose bright pieces deep in the body, away from the skeleton and not
    wrapped in cartilage: contrast dye in the bowel, mostly (also stones and calcified
    blood vessels or lymph nodes). Calcium in costal cartilage is kept: cartilage that
    reaches the ribs or breastbone wraps it. (Bowel wall around dye can be as bright as
    cartilage, but it reaches no rib, so it doesn't count.) A piece counts as loose when
    it is smaller than skeleton_min_ml. Returns the voxels of `bone` to leave out."""
    out = np.zeros_like(bone)
    lab, n = ndi.label(bone, structure=np.ones((3, 3, 3), bool))
    if n < 2:
        return out
    ml = np.bincount(lab.ravel(), minlength=n + 1) * (np.prod(spacing) / 1000.0)
    big = ml >= s.skeleton_min_ml
    big[0] = False
    small = np.nonzero(~big[1:])[0] + 1
    if not big.any() or not len(small):
        return out
    skeleton = big[lab]
    f, sps = _grid(spacing)
    to_skel = ndi.distance_transform_edt(~_block_any(skeleton, f), sampling=sps)
    bd = _block_any(body, f)
    depth = np.zeros(bd.shape, np.float32)      # how far under the skin, within each slice
    for z in range(bd.shape[0]):
        if bd[z].any():
            depth[z] = ndi.distance_transform_edt(bd[z], sampling=sps[1:])
    # cartilage that reaches the skeleton (real costal cartilage)
    anchored = np.zeros_like(cart)
    box = _bbox(cart, int(np.ceil(s.cart_touch_mm / min(spacing))) + 2, cart.shape)
    if box is not None:
        cl, cn = ndi.label(cart[box])
        hit = _labels_hit(cl, cn, _grow(skeleton[box], s.cart_touch_mm, spacing))
        anchored[box] = np.concatenate([[False], hit])[cl]
    del skeleton
    ball = _ball(_mm_to_vox(3.0, spacing))
    pad = np.array(ball.shape) // 2 + 1
    objs = ndi.find_objects(lab)
    for i in small:
        sl = objs[i - 1]
        if sl is None:
            continue
        piece = lab[sl] == i
        zz, yy, xx = np.nonzero(piece)
        at = ((zz + sl[0].start) // f[0], (yy + sl[1].start) // f[1], (xx + sl[2].start) // f[2])
        if np.median(depth[at]) < s.dye_depth_mm or np.median(to_skel[at]) < s.dye_gap_mm:
            continue
        sl2 = tuple(slice(max(a.start - p, 0), a.stop + p) for a, p in zip(sl, pad))
        p2 = lab[sl2] == i
        shell = ndi.binary_dilation(p2, structure=ball) & ~p2
        if shell.any() and (anchored[sl2] & shell).sum() / shell.sum() >= DYE_CART_SHARE:
            continue
        out[sl] |= piece
    return out


def _basin_neighbors(ws: np.ndarray, n: int) -> list[set]:
    """For basins 1..n of a label image, the set of basins each one touches
    (faces, edges or corners)."""
    pairs = set()
    for sh in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1),
               (0, 1, -1), (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)]:
        a = ws[tuple(slice(max(0, -k), ws.shape[i] - max(0, k)) for i, k in enumerate(sh))]
        b = ws[tuple(slice(max(0, k), ws.shape[i] - max(0, -k)) for i, k in enumerate(sh))]
        hit = (a != b) & (a > 0) & (b > 0)
        if hit.any():
            pairs.update(zip(a[hit].tolist(), b[hit].tolist()))
    out = [set() for _ in range(n + 1)]
    for a, b in pairs:
        out[a].add(b)
        out[b].add(a)
    return out


def contrast_blood(bone: np.ndarray, hu: np.ndarray, lungs: tuple | None, spacing, s: Settings,
                   noise: float = 30.0, log=None) -> np.ndarray:
    """Blood filled with IV contrast dye: the heart's chambers, the aorta, the lung
    arteries and big veins. Dye makes blood as bright as bone (often 250-600 HU, and
    far brighter where the dye goes in), so without this the heart prints as a big
    lump of bone.

    Told apart from bone by thickness and by its edge. Only a few bones are thicker
    than about 14 mm (vertebral bodies, the top of the breastbone), and every bone
    has a hard shell (cortex) brighter than its spongy inside. A pool of dye-filled
    blood is the other way round: brightest in the middle, fading at its edge where
    it meets the vessel or heart wall. So the bone is shared out into parts at its
    narrowest places (a watershed on thickness), and each thick part whose middle is
    clearly brighter than its own rim (contrast_rim_hu) is blood.

    Safeguards, since nothing real may go: nothing is taken unless a blood part as
    thick as a heart chamber (CONTRAST_POOL_MM) sits between the lungs, which no bone
    is; other thick parts then count only if about as bright as it (a sharpened scan
    or a MIP series can make bone look brighter inside than at its rim too). Thinner
    parts joined only to blood (the branches of the lung arteries) go with it; any part
    joined to real bone stays, so ribs and the back of the vertebrae are never taken.

    A vessel lying against a vertebra (the descending aorta) can come out as one part
    with it. Where the blood is clearly brighter than the inside of the bones, it is
    followed from what was found through smooth (unmottled) voxels at least
    CONTRAST_DEEP_MM inside the bone mask, and then out to its wall. Small loose pieces
    sitting in the lungs (dye-filled vessels cut across) go too. Without dye-filled blood
    found, the scan is left exactly as it was.

    Works on a coarse copy (about GRID_MM) to stay quick, measuring brightness at full
    size. Returns the voxels of `bone` to leave out."""
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed
    log = log or (lambda *a: None)
    out = np.zeros_like(bone)
    if not bone.any() or s.contrast_min_mm <= 0:
        return out
    if lungs is None or lungs[0] is None:          # the heart is found between the lungs
        return out
    f, sps = _grid(spacing)
    b = _block_any(bone, f)
    d = ndi.distance_transform_edt(b, sampling=sps).astype(np.float32)
    r_min = s.contrast_min_mm / 2.0
    if d.max() < r_min:
        return out
    markers, n = ndi.label(h_maxima(d, CONTRAST_SPLIT_MM) & (d >= 2.0), structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return out
    ws = watershed(-d, markers, mask=b)
    del markers
    ids = np.arange(1, n + 1)
    peak = np.asarray(ndi.maximum(d, ws, ids))
    thick = np.concatenate([[False], peak >= r_min])
    lo, hi = lungs[1]
    xs = np.nonzero(lungs[0][lo:hi].any(axis=(0, 1)))[0]

    def in_chest(core, sl):
        """Whether a part's middle is between the lungs, at their height (where the heart is)."""
        zz, _, xx = np.nonzero(core)
        z = (zz.mean() + sl[0].start) * f[0]
        x = (xx.mean() + sl[2].start) * f[2]
        return lo <= z < hi and xs[0] < x < xs[-1]

    blood = np.zeros(n + 1, bool)
    mid = np.zeros(n + 1)
    pools = []                          # blood parts as big as heart chambers
    objs = ndi.find_objects(ws)
    for i in np.nonzero(thick)[0]:
        r = float(peak[i - 1])
        pad = int(np.ceil((0.5 * r + 3.0) / min(sps))) + 1
        sl = tuple(slice(max(0, a.start - pad), min(a.stop + pad, ws.shape[j])) for j, a in enumerate(objs[i - 1]))
        mine = ws[sl] == i
        core = mine & (d[sl] >= 0.5 * r)
        near = ndi.binary_dilation(core, structure=_ball((0.5 * r + 2.0) / sps)) & mine
        # measured at full size: the middle of the part, and its rim (bone within 1.5 mm of its edge)
        fs = tuple(slice(a.start * k, min(a.stop * k, bone.shape[j])) for j, (a, k) in enumerate(zip(sl, f)))
        shp = tuple(a.stop - a.start for a in fs)
        bf = bone[fs]
        df = ndi.distance_transform_edt(bf, sampling=spacing)
        hf = hu[fs]
        cf = core.repeat(f[0], 0).repeat(f[1], 1).repeat(f[2], 2)[:shp[0], :shp[1], :shp[2]]
        nf = near.repeat(f[0], 0).repeat(f[1], 1).repeat(f[2], 2)[:shp[0], :shp[1], :shp[2]]
        inside = hf[cf & (df >= 0.5 * r)]
        rim = hf[nf & (df >= 0.7) & (df < 2.0)]       # just inside the edge: the hard shell, if any
        if inside.size < 20 or rim.size < 20:
            continue
        blood[i] = float(np.median(inside)) > float(np.median(rim)) + s.contrast_rim_hu
        mid[i] = float(np.median(inside))
        if blood[i] and r >= CONTRAST_POOL_MM / 2 and in_chest(core, sl):
            pools.append(i)
    # Without dye nothing in the bone is as thick as a heart chamber, so a blood part that
    # big, between the lungs, is needed before anything is taken. Other parts then only count
    # as blood if they are about as bright as it (or brighter, where the dye goes in).
    if not pools:
        return out
    level = float(np.median([mid[i] for i in pools]))
    # Far brighter than the blood pools: undiluted dye where it goes in (a small part of the
    # big vein), or bone on an odd series; kept, as anything in doubt is
    blood &= (mid >= CONTRAST_LEVEL_SHARE * level) & (mid <= CONTRAST_LEVEL_MAX * level)
    # the inside of the bones: thick parts that are not blood and dimmer than it
    blood_mids = [mid[i] for i in np.nonzero(blood)[0]]
    bone_mids = [mid[i] for i in np.nonzero(thick & ~blood)[0] if 0 < mid[i] < level]
    # thinner parts go with whatever thick part they join: bone wins
    nb = _basin_neighbors(ws, n)
    state = np.zeros(n + 1, np.int8)            # 1 bone, 2 blood
    state[np.nonzero(thick & ~blood)[0]] = 1
    state[np.nonzero(blood)[0]] = 2
    for want in (1, 2):
        todo = [i for i in ids if state[i] == want]
        while todo:
            i = todo.pop()
            for j in nb[i]:
                if state[j] == 0:
                    state[j] = want
                    todo.append(j)
    gone = _block_full(state[ws] == 2, f, bone.shape) & bone
    del ws, d
    blood_ml = float(gone.sum() * np.prod(spacing) / 1000.0)
    if blood_ml < s.contrast_min_ml:
        return out
    out |= gone
    # A vessel lying against a vertebra (the descending aorta) can come out as one part with it.
    # Where dye-filled blood is clearly brighter than the inside of the bones (arterial phase),
    # follow the blood on from what was found, down to halfway between the two.
    if bone_mids and float(np.median(blood_mids)) - float(np.median(bone_mids)) >= CONTRAST_GAP_HU:
        top = float(np.median(blood_mids))
        cut = (top + float(np.median(bone_mids))) / 2.0
        box = _bbox(bone, 2, bone.shape)
        hs = accelerate.gaussian_filter(hu[box], [1.0 / v for v in spacing])
        # never along the edge of the bone: that is where a bone's bright hard shell is
        edge_mm = ndi.distance_transform_edt(bone[box], sampling=spacing).astype(np.float32)
        band = (edge_mm >= CONTRAST_DEEP_MM) & (hs >= cut) & (hs <= top + (top - cut))
        cand = band.copy()
        # ...and only where it is as smooth as blood: the spongy inside of a bone is mottled
        h = hu[box].astype(np.float32)
        k = [max(1, int(round(2.0 / v))) * 2 + 1 for v in spacing]
        k[0] = 1
        mu = ndi.uniform_filter(h, k)
        sd = np.sqrt(np.maximum(ndi.uniform_filter(h * h, k) - mu * mu, 0))
        del h, mu
        cand &= sd <= CONTRAST_SMOOTH * noise
        del sd
        lab, k = ndi.label(cand, structure=np.ones((3, 3, 3), bool))
        if k:
            hit = _labels_hit(lab, k, ndi.binary_dilation(out[box]))
            more = np.concatenate([[False], hit])[lab] & ~out[box]
            # out to the vessel's wall, where it is less even (a few mm at most)
            more = ndi.binary_dilation(more, iterations=int(round(CONTRAST_WALL_MM / min(spacing))),
                                       mask=band) & ~out[box]
            # the outer few mm of those vessels, where they fade into the tissue around them
            # (not a bright bone shell they lie against)
            more |= (_grow(more, CONTRAST_DEEP_MM + 0.5, spacing) & bone[box] & (edge_mm < CONTRAST_DEEP_MM)
                     & (hs <= top + (top - cut)) & ~out[box])
            out[box] |= more
            del more
        del hs, cand, lab, edge_mm, band
    # loose bits in the lungs: dye-filled vessels cut across
    rest = bone & ~out
    lab, k = ndi.label(rest, structure=np.ones((3, 3, 3), bool))
    if k > 1:
        ml = np.bincount(lab.ravel(), minlength=k + 1) * (np.prod(spacing) / 1000.0)
        ball = _ball(_mm_to_vox(2.0, spacing))
        pad = np.array(ball.shape) // 2 + 1
        objs = ndi.find_objects(lab)
        for i in np.nonzero(ml[1:] < s.skeleton_min_ml)[0] + 1:
            sl = objs[i - 1]
            sl2 = tuple(slice(max(a.start - p, 0), a.stop + p) for a, p in zip(sl, pad))
            p2 = lab[sl2] == i
            shell = ndi.binary_dilation(p2, structure=ball) & ~p2 & ~bone[sl2]
            if shell.sum() and (lungs[0][sl2] & shell).sum() / shell.sum() >= CONTRAST_LUNG_SHARE:
                out[sl2] |= p2
    log(f"Left out {out.sum() * np.prod(spacing) / 1000.0:.0f} ml of blood made bright by contrast dye "
        "(heart, aorta and lung vessels)")
    return out


def deep_in_cage(bone: np.ndarray, limits: tuple | None, spacing, inset_mm: float) -> np.ndarray:
    """Places well inside the rib cage, where cartilage never is: costal cartilage
    lies in the wall of the chest, finishing the ring the ribs make, while the heart,
    liver, stomach and spleen sit inside that ring. Organs there can be as bright as
    cartilage (more so with contrast dye), so they are kept from passing for it.

    In each slice the ring is the outline (convex hull) of the bone around it, taken
    over a slab about 20 mm tall so a slice that only clips a few sloping ribs still
    gets the whole ring. A place counts when it is more than inset_mm inside that
    outline. Only within the cartilage search limits (rib_cage_limits). Works on a
    coarse copy (about GRID_MM). Returns a full-size mask."""
    from skimage.morphology import convex_hull_image
    out = np.zeros_like(bone)
    if limits is None or inset_mm <= 0 or not bone.any():
        return out
    z0, z1 = limits[0], limits[1]
    f, sps = _grid(spacing)
    b = _block_any(bone, f)
    half = max(1, int(round(10.0 / sps[0])))
    deep = np.zeros(b.shape, bool)
    for k in range(z0 // f[0], min(b.shape[0], -(-z1 // f[0]))):
        sl = b[max(0, k - half):k + half + 1].any(0)
        if sl.sum() < 10:
            continue
        hull = convex_hull_image(sl)
        deep[k] = ndi.distance_transform_edt(hull, sampling=sps[1:]) > inset_mm
    return _block_full(deep, f, bone.shape)


def _touching_pieces(mask: np.ndarray, near: np.ndarray, gone: np.ndarray, mm: float, spacing) -> np.ndarray:
    """mask without the pieces that came within mm of `gone` but not of `near`
    (cartilage that only touched pieces just left out)."""
    box = _bbox(mask, int(np.ceil(mm / min(spacing))) + 2, mask.shape)
    if box is None or not gone[box].any():
        return mask
    lab, n = ndi.label(mask[box])
    if n == 0:
        return mask
    hit_gone = _labels_hit(lab, n, _grow(gone[box], mm, spacing))
    hit_near = _labels_hit(lab, n, _grow(near[box], mm, spacing))
    drop = np.concatenate([[False], hit_gone & ~hit_near])
    out = mask.copy()
    out[box] &= ~drop[lab]
    return out


def lung_base_z(hu: np.ndarray, body: np.ndarray) -> int | None:
    """Lowest slice that still has a good amount of lung. Used to guess where the
    lower ribs are."""
    lung = (hu < -500) & body
    area = lung.sum(axis=(1, 2))
    if area.max() == 0:
        return None
    rows = np.nonzero(area > 0.05 * area.max())[0]
    return int(rows.min())


def lower_ribs_range(hu: np.ndarray, body: np.ndarray, spacing,
                     below_mm: float = 90.0, above_mm: float = 70.0) -> tuple[int, int]:
    """Rough slice range holding ribs 8-12 and their cartilage: from about 9 cm
    below the lung base to 7 cm above it. A guess, so the app lets you drag it."""
    zb = lung_base_z(hu, body)
    if zb is None:
        return 0, hu.shape[0]
    lo = max(0, int(zb - below_mm / spacing[0]))
    hi = min(hu.shape[0], int(zb + above_mm / spacing[0]) + 1)
    return lo, hi


def segment(hu: np.ndarray, spacing, s: Settings | None = None,
            z_range: tuple[int, int] | None = None, seeds_vox: list | None = None,
            log=None, progress=None, description: str = "", peek=None) -> dict:
    """Run the full CT pipeline. Returns masks for 'bone' and 'cartilage', and a
    list of the gap repairs made under 'repairs'.

    progress(done, text), if given, is called as each step starts: done is the
    rough share of the work finished (0 to 1), text names the step. It may raise
    an exception to stop the run.

    peek(**masks), if given, is handed what has been found so far (bone=,
    cartilage=, discs=, calcium=) each time a step finishes, so the app can show it
    on the slices while the rest is still being worked out. It is for show only and
    changes nothing here. The masks are not copies: read them, never change them,
    and hold them only weakly (weakref), or a big scan keeps old masks in memory.
    Call show() again after any step that makes a new mask, so the view keeps up.

    Each correction, including ridge walls, fitted discs and marrow changes,
    is marked in 'fixes' (FIX_* codes, 0 elsewhere), where it is still
    that tissue at the end. Marking changes nothing in the masks: taking the marked
    voxels back out gives the model as found, before the fixes, from the same search."""
    from . import repair
    s = s or Settings()
    log = log or (lambda *a: None)
    step = progress or (lambda *a: None)
    show = peek or (lambda **k: None)
    step(0.0, "Smoothing out scan noise")
    body = body_mask(hu)
    vox_ml = np.prod(spacing) / 1000.0
    metal = np.zeros(hu.shape, bool)
    metal_info = {"can_find": False, "scan_max_hu": None, "skin_ml": 0.0, "skin_pieces": 0, "with_dye_ml": 0.0,
                  "with_shoulders_ml": 0.0}
    skin_vox = np.zeros((0, 3), np.int32)
    src = hu
    if s.find_metal:
        step(0.01, "Looking for metal")
        metal, skin, info = metal_mask(hu, body, spacing, s)
        metal_info.update(info)
        if not info["can_find"]:
            log(f"The brightest value in this scan is {info['scan_max_hu']:.0f} HU, too low to tell metal "
                "from bone: no metal looked for")
        if skin.any():
            metal_info["skin_ml"] = round(float(skin.sum() * vox_ml), 2)
            metal_info["skin_pieces"] = int(ndi.label(skin, np.ones((3, 3, 3), bool))[1])
            # kept as voxel positions (small), never in the model: the app can show it, and print
            # it only when chosen
            skin_vox = np.argwhere(skin).astype(np.int32)
            log(f"Metal at the skin or outside the body ({metal_info['skin_pieces']} piece(s), "
                f"{metal_info['skin_ml']:.2f} ml): skin markers, ECG leads or pads, cables or jewelry. "
                "Not part of the model")
        if metal.any() or skin.any():
            # bone and cartilage are looked for with the metal (and its glow) filled in
            src = fill_in_metal(hu, metal | skin, spacing, s.metal_halo_mm)
        del skin
    markers, markers_info = np.zeros((0, 3), np.int32), {"pieces": 0, "oil": 0, "dense": 0, "ml": 0.0}
    if s.find_markers:
        step(0.02, "Looking for skin markers")
        markers, markers_info = possible_markers(hu, body, spacing, s)
        if markers_info["pieces"]:
            log(f"Possible skin markers that aren't metal: {markers_info['pieces']} "
                f"({markers_info['oil']} like an oil capsule, {markers_info['dense']} like a plastic marker). "
                "Not part of the model")
    med = ndi.median_filter(src, size=3) if s.denoise else src
    del src
    hu_b = denoise(med, spacing, s.smooth_mm, median=False)
    hu_t, blur = None, None
    if s.bone_low_hu > 0:
        # Thin bone walls (breastbone, front rib ends) can be a single pixel thick and
        # fade below bone_hu once blurred. On a clean scan, judge 'maybe bone' on a
        # lighter blur; on a noisy one that would pick up noise, so skip it.
        blur = s.thin_smooth_mm
        if blur < 0:
            blur, noise = pick_thin_blur(med, body, spacing, s.thin_noise_hu)
            if blur is None:
                log(f"Scan noise about {noise:.0f} HU: too noisy to look for very thin bone walls")
        if blur is not None:
            step(0.11, "Finding bone")
            hu_t = thin_blur(med, spacing, blur)
    step(0.13, "Finding bone")
    # where the rib cage is, from the lungs: thin rib-end walls and cartilage are only looked for there
    lungs = find_lungs(med, body, spacing)
    limits = rib_cage_limits(med, body, spacing, lungs=lungs)
    fixes = np.zeros(hu.shape, np.uint8)
    bone = bone_mask(hu_b, body, spacing, s, hu_thin=hu_t, hu_raw=med, thin_mm=blur or 0.0, limits=limits,
                     fixes=fixes)
    del hu_t
    show(bone=bone)
    left_out = {"shoulders_ml": 0.0, "dye_ml": 0.0, "contrast_ml": 0.0}
    dropped = np.zeros_like(bone)        # bone left out of the model (still kept out of the cartilage)
    contrast_found = None                # blood made bright by contrast dye, if any
    if s.contrast_min_mm > 0:
        step(0.3, "Checking for contrast dye in the heart and blood vessels")
        blood = contrast_blood(bone, med, lungs, spacing, s, noise=estimate_noise(med, body, spacing), log=log)
        if blood.any():
            bone &= ~blood
            dropped |= blood
            contrast_found = blood
            left_out["contrast_ml"] = round(float(blood.sum() * vox_ml), 1)
        del blood
        show(bone=bone)
    if not s.keep_shoulders:
        step(0.33, "Leaving out the shoulder blades and collar bones")
        sh = shoulder_bones(bone, lungs, spacing, s)
        if sh.any():
            bone &= ~sh
            dropped |= sh
            left_out["shoulders_ml"] = round(float(sh.sum() * vox_ml), 1)
            log(f"Left out the shoulder blades, collar bones and arm bones ({left_out['shoulders_ml']:.0f} ml)")
        del sh
    show(bone=bone)
    if metal.any() and dropped.any():
        metal, metal_info = _metal_left_out(metal, dropped, contrast_found, spacing, metal_info, log)
    dye_scan = contrast_found is not None
    contrast_found = None
    # Average cartilage only with lean soft tissue: bright bone, or dark fat and lung
    # next to it, would otherwise pull its brightness up or down.
    step(0.37, "Finding cartilage")
    not_bone = ~_grow(bone | dropped, 2.0, spacing) & body & (med > -30)
    tissue = hu_b > -20          # cartilage is never fat or air, even at its edges
    # ...nor deep inside the rib cage (heart, liver, stomach)
    inside = deep_in_cage(bone, limits, spacing, s.cage_inset_mm) if s.cage_inset_mm > 0 else None
    if limits is not None:
        z0, z1, x0, x1 = limits
        if z0 > 0 or z1 < hu.shape[0]:
            log(f"Looking for cartilage around the lungs only: {z0 * spacing[0]:.0f}-{z1 * spacing[0]:.0f} mm "
                f"from the bottom of the scan")
    # lightly blurred copy: for thin cartilage, tracing cartilage edges and checking gaps
    light = None
    n = hu.shape[0]
    k = max(8, int(round(40.0 / spacing[0])))
    lo = max(0, n // 2 - k // 2)
    # Tracing reads the outside ring and bridge tests sample towards nearby bone.
    margin = s.cart_edge_band_mm + max(3.0, s.bridge_cart_mm) + max(spacing)
    hu_e = masked_smooth(med, not_bone, spacing, s.cart_edge_smooth_mm or 1.0,
                         limits, margin, (lo, lo + k))
    grain = estimate_noise(med[lo:lo + k], body[lo:lo + k], spacing, hu_e[lo:lo + k])
    # Keep the original measurement for warnings and the thin-tip safety check.
    # Compensate before averaging the selected samples. Blurring just the
    # final edges can spread residual bright noise into neighboring tissue.
    compensate = bool(s.auto_cart_noise and np.isfinite(grain) and grain > GRAINY_HU)
    if compensate:
        log(f"Cartilage noise compensation active ({grain:.1f} HU after a light blur).")
        del hu_e
        cart_src = thin_blur(med, spacing, CART_NOISE_SMOOTH_MM)
        hu_e = masked_smooth(cart_src, not_bone, spacing, s.cart_edge_smooth_mm or 1.0,
                             limits, margin, (lo, lo + k))
    else:
        cart_src = med
    if s.cart_thin_max_ml > 0:
        if np.isfinite(grain) and grain <= s.cart_thin_noise_hu:
            light = hu_e
        else:
            log(f"Scan too grainy to look for very thin cartilage (noise {grain:.0f} HU after a light blur)")
    # Discs can occur anywhere between bone above and below, including outside
    # lung limits. Keep those slices and columns in the stronger blur too.
    strong_limits = limits
    if limits and s.find_discs:
        bounds = _bbox(bone, 0, bone.shape)
        if bounds:
            z, _, x = bounds
            strong_limits = (min(z.start, limits[0]), max(z.stop, limits[1]),
                             min(x.start, limits[2]), max(x.stop, limits[3]))
    hu_c = masked_smooth(cart_src, not_bone, spacing, s.cart_smooth_mm, strong_limits)
    del cart_src
    if not (compensate and s.find_discs):
        del not_bone
    scaffold = None
    if s.detail_cartilage and s.find_calcium:
        evidence = (hu_e >= s.cart_lo_hu) & (hu_e < s.cart_hi_hu) & tissue & body & ~bone & ~dropped
        evidence[:, _front_limit(body):] = False
        scaffold = calcium_mask(hu_b, body, evidence, spacing, s, bone | dropped)
        scaffold &= ~dropped
        del evidence
    cart, cart_level = cartilage_mask(hu_c, body, bone, spacing, s, seeds_vox, log=log, tissue=tissue,
                                      limits=limits, hu_light=light, exclude=dropped, inside=inside,
                                      scaffold=scaffold)
    del scaffold
    show(bone=bone, cartilage=cart)
    step(0.62, "Tracing the edges of the cartilage")
    local_added = 0
    box = _bbox(cart, int(np.ceil(s.cart_edge_band_mm / min(spacing))) + 3, cart.shape)
    if s.cart_edge_smooth_mm and box is not None:
        # A strong blur finds cartilage reliably in noise but smears its edges. Re-trace
        # them on a lightly blurred copy, close to what was found, at half height:
        # halfway between the cartilage and the tissue around it.
        c3, e3, t3 = cart[box], hu_e[box], tissue[box] & ~bone[box] & ~dropped[box]
        if inside is not None:
            t3 &= ~inside[box]
        band = ndi.binary_dilation(c3, structure=_ball(_mm_to_vox(s.cart_edge_band_mm, spacing)))
        core = ndi.binary_erosion(c3, structure=_ball(_mm_to_vox(1.0, spacing)))
        ring = _grow(c3, 3.0, spacing) & ~_grow(c3, 1.0, spacing) & t3 & body[box]
        edge_level = cart_level
        if core.sum() > 50 and ring.sum() > 50:
            edge_level = max(s.cart_faint_min_hu or cart_level,
                             (float(np.median(e3[core])) + float(np.median(e3[ring]))) / 2)
        edge = band & (e3 >= edge_level) & (e3 < s.cart_hi_hu) & t3
        opened = ndi.binary_opening(edge, structure=_ball(_mm_to_vox(1.0, spacing)))
        if s.detail_cartilage:
            opened |= edge & c3 & (e3 >= s.cart_lo_hu) & ndi.binary_dilation(opened)
        edge = opened
        core &= e3 >= edge_level - 10        # the strong blur also fattens the core a little
        c3 = core | edge
        if s.detail_cartilage:
            valleys = _cartilage_valleys(e3, c3, spacing, edge_level, s.cart_lo_hu)
            c3 &= ~valleys
            core &= c3
            del valleys
        lab, n = ndi.label(c3)
        if n:
            keep = np.zeros(n + 1, bool)
            keep[np.unique(lab[core | (c3 & ~band)])] = True
            keep[0] = False
            c3 = keep[lab]
        del lab, core, edge, opened, ring
        if s.detail_cartilage and light is not None:
            before_local = np.count_nonzero(c3)
            c3 = _local_faint_edges(e3, c3, t3 & body[box], band, spacing, edge_level, s)
            local_added = np.count_nonzero(c3) - before_local
        cart = np.zeros_like(cart)
        cart[box] = c3
        del band, c3, e3, t3
    show(bone=bone, cartilage=cart)
    repairs = {"bone": [], "cartilage": []}
    step(0.7, "Repairing gaps in bone and cartilage")
    if s.bridge_bone_mm > 0:
        before = bone
        bone, repairs["bone"] = repair.bridge_gaps(bone, hu_b, spacing, s.bridge_bone_mm, s.bridge_bone_hu)
        new = bone & ~before
        fixes[new] = FIX_BRIDGED
        fixes[new & cart] |= FIX_WAS_CARTILAGE   # a bridge can run through found cartilage
        del before, new
        show(bone=bone, cartilage=cart)
    gaps_open = []      # gaps that could have been joined but were left open, as asked
    if s.bridge_cart_mm > 0:
        joined, found = repair.bridge_gaps(cart, hu_e, spacing, s.bridge_cart_mm, s.bridge_cart_hu,
                                           other=bone, held_open=gaps_open)
        if gaps_open:
            log(f"Left {len(gaps_open)} cartilage gap(s) open because part of the gap was dark.")
        if s.join_cart_gaps:
            before = cart
            cart, repairs["cartilage"] = joined & ~bone, found
            fixes[cart & ~before] = FIX_JOINED
            del before
            show(bone=bone, cartilage=cart)
        else:
            gaps_open.extend(found)
            log(f"Left {len(found)} short gap(s) in the cartilage open, as asked")
        del joined
    before = bone
    bone = seal_rib_ends(bone, cart, med, body, spacing, s)
    fixes[bone & ~before] = FIX_SEALED          # never into cartilage (see seal_rib_ends)
    del before
    cart &= ~bone
    del hu_e, light, tissue, inside
    show(bone=bone, cartilage=cart)
    if s.drop_dye:
        dye = loose_dye(bone, cart, body, spacing, s)
        if dye.any():
            bone &= ~dye
            dropped |= dye
            cart = _touching_pieces(cart, bone, dye, s.cart_touch_mm, spacing)
            show(bone=bone, cartilage=cart)
            left_out["dye_ml"] = round(float(dye.sum() * vox_ml), 1)
            log(f"Left out {ndi.label(dye, structure=np.ones((3, 3, 3), bool))[1]} loose bright piece(s) deep in "
                f"the body, away from the skeleton ({left_out['dye_ml']:.1f} ml): probably contrast dye in the bowel")
        del dye
    show(bone=bone, cartilage=cart)
    log(f"Repaired {len(repairs['bone'])} gaps in bone and {len(repairs['cartilage'])} in cartilage")
    if s.find_discs:
        step(0.8, "Finding spinal discs")
        if compensate:
            # The cartilage adjustment must not change the disc search image.
            del hu_c
            hu_c = masked_smooth(med, not_bone, spacing, s.cart_smooth_mm, strong_limits)
            del not_bone
    discs = disc_mask(hu_c, body, bone, spacing, s) if s.find_discs else np.zeros_like(bone)
    del hu_c
    if s.find_discs and s.disc_layer_depth_hu > 0:
        layers = dark_disc_layers(med, bone, body, spacing, s, known=discs)
        if layers.any():
            bone &= ~layers
            discs |= layers
    discs &= ~bone
    show(bone=bone, cartilage=cart, discs=discs)
    joints, spine_notes = [], []
    if s.find_discs and s.find_vertebrae:
        step(0.86, "Finding the vertebrae and the thin discs between them")
        from . import spine
        thin, marrow, joints, spine_notes = spine.find_joints(med, bone, discs, spacing, log=log)
        if marrow.any():
            fixes[marrow] = FIX_MARROW | FIX_WAS_DISC
            discs &= ~marrow
            bone |= marrow
        if thin.any():
            # Restore only original tissue when a fitted pad is turned off.
            # A previous fill under the pad was itself a fix, not observed bone.
            changed = thin & ~discs
            old = fixes[changed]
            restore = old & (FIX_WAS_CARTILAGE | FIX_WAS_DISC)
            restore[(old == 0) & bone[changed]] = FIX_WAS_BONE
            fixes[changed] = FIX_PAD | restore
            bone &= ~thin
            discs |= thin
            del changed
        del thin, marrow
        show(bone=bone, cartilage=cart, discs=discs)
    if discs.any():
        log(f"Found {ndi.label(discs, np.ones((3, 3, 3), bool))[1]} spinal discs")
    if s.find_calcium:
        step(0.93, "Looking for calcium buildup")
    calc = calcium_mask(hu_b, body, cart | discs, spacing, s, bone | dropped) if s.find_calcium else np.zeros_like(bone)
    if calc.any():
        bone &= ~calc
        cart &= ~calc
        discs &= ~calc
        show(bone=bone, cartilage=cart, discs=discs, calcium=calc)
        log(f"Found {ndi.label(calc)[1]} calcium spot(s), {calc.sum() * np.prod(spacing) / 1000:.2f} ml")
    if metal.any():
        # metal is its own part: never bone, cartilage, disc or calcium (where it was
        # filled in from the bone around it, the bone mask covers it)
        bone &= ~metal
        cart &= ~metal
        discs &= ~metal
        calc &= ~metal
        show(bone=bone, cartilage=cart, discs=discs, calcium=calc, metal=metal)
    if z_range is not None:
        lo, hi = z_range
        for m in (bone, cart, discs, calc, metal):
            m[:lo] = False
            m[hi:] = False
        bone = _remove_small(bone, s.min_bone_ml, spacing)
        joints = [j for j in joints if lo <= j["voxel"][0] < hi]
        spine_notes = [n for n in spine_notes
                       if lo * spacing[0] <= n["from_mm"] and n["to_mm"] < hi * spacing[0]]
    for n in spine_notes:
        log("Worth a look: " + n["text"])
    hollows = {"filled": 0, "filled_ml": 0.0, "left": 0, "left_ml": 0.0}
    if s.fill_marrow and s.fill_sealed_ml > 0:
        # last of all, so the hollows sealed in by every step before (and by the height kept) are found
        step(0.96, "Filling hollows sealed inside the bone")
        sealed, hollows = fill_sealed_hollows(bone, cart | discs | calc | metal | dropped, med, spacing,
                                              s.fill_sealed_ml,
                                              flat_max_mm=s.disc_max_height_mm if s.find_discs else 0.0,
                                              flat_min_hu=s.disc_keep_hu)
        if sealed.any():
            bone |= sealed
            fixes[sealed] = FIX_FILLED
            log(f"Filled {hollows['filled']} hollow(s) sealed inside the bone ({hollows['filled_ml']:.1f} ml)")
        if hollows["left"]:
            log(f"Left {hollows['left']} sealed hollow(s) open ({hollows['left_ml']:.1f} ml): they touch cartilage, "
                "a disc, calcium, metal or something left out, hold air, are shaped like a disc, or are too big "
                "to be marrow")
        del sealed
        show(bone=bone, cartilage=cart, discs=discs, calcium=calc, metal=metal)
    step(0.98, "Checking for loose pieces")
    loose = repair.loose_pieces(cart, bone, spacing)
    warnings = scan_warnings(grain, float(cart.sum() * vox_ml), description)
    if compensate:
        warnings.append("Automatic noise compensation was applied to cartilage. It can change thin tips "
                        "and gaps. Check the slices or turn it off in Advanced settings and compare.")
    if s.detail_cartilage:
        warnings.append("Experimental cartilage tracing was used. Check thin tips, calcium and separations on the slices.")
    metal_info["pieces"] = int(ndi.label(metal, np.ones((3, 3, 3), bool))[1]) if metal.any() else 0
    metal_info["ml"] = round(float(metal.sum() * vox_ml), 2)
    if metal_info["pieces"]:
        log(f"Found {metal_info['pieces']} metal piece(s), {metal_info['ml']:.2f} ml")
        warnings += metal_warnings(dye_scan)
    elif metal_info.get("clipped"):
        warnings.append(f"This scan stores nothing brighter than {metal_info['scan_max_hu']:.0f} HU, so metal "
                        "(screws, plates, wires) can't be told apart from bone here: any metal shows as bone.")
    for w in warnings:
        log("Warning: " + w)
    # Keep a mark only where the fix's tissue is still there: later steps (dye, discs,
    # calcium, the height kept) may have taken the voxel, and then the fix is no part
    # of the model.
    kind = fixes & FIX_KIND
    fixes[((kind == FIX_JOINED) & ~cart) | ((kind == FIX_PAD) & ~discs)
          | ((kind != FIX_JOINED) & (kind != FIX_PAD) & ~bone)] = 0
    del kind
    return {"bone": bone, "cartilage": cart, "discs": discs, "calcium": calc, "metal": metal, "metal_info": metal_info,
            # metal at the skin or outside the body (skin markers, ECG leads): (N, 3) z/y/x voxels
            "skin_metal": skin_vox,
            # possible skin markers that aren't metal (oil capsules, plastic markers): (N, 3) z/y/x voxels
            "skin_markers": markers, "markers_info": markers_info,
            "body": body, "fixes": fixes, "sealed_hollows": hollows,
            "repairs": repairs, "cartilage_gaps_open": gaps_open,
            # where one vertebra meets the next (see spine.find_joints), and places on the spine worth a look
            "spine_joints": joints, "spine_notes": spine_notes, "loose_cartilage": loose, "left_out": left_out, "warnings": warnings,
            "grain_hu": round(float(grain), 1) if np.isfinite(grain) else None,
            "cartilage_search": {"noise_compensated": compensate,
                                 "noise_smoothing_mm": CART_NOISE_SMOOTH_MM if compensate else 0.0,
                                 "faint_cutoff_hu": round(float(cart_level), 1),
                                 "grainy": bool(np.isfinite(grain) and grain > GRAINY_HU),
                                 "local_edge_voxels_added": int(local_added)},
            "chest_range": chest_range(lungs, hu.shape[0], spacing)}


SOFT_SERIES_HINT = ("If the scan came with other series, open the soft-tissue one instead (often named CHEST, "
                    "STANDARD, SOFT TISSUE, MEDIASTINUM or BODY, not LUNG or BONE).")


def metal_warnings(dye_scan: bool) -> list[str]:
    """What to say whenever metal is found: what the metal does to the scan around
    it, what can't be found, and on scans with contrast dye, that dye can pass for metal."""
    out = [f"Metal was found (gray in the model). Metal makes streaks on CT, so bone, cartilage and discs "
           f"within about {METAL_STREAK_MM / 10:.0f} cm of it can come out with false holes or extra bits. "
           "Check that area on the slices. " + METAL_NOTE]
    if dye_scan:
        out.append("This scan has contrast dye in the blood. Where the dye goes in (arm and neck veins), it can be "
                   "as bright as metal, so a gray metal part there may be dye. Check it on the slices, and delete "
                   "it with Delete piece if it is.")
    return out


def scan_warnings(grain_hu: float, cart_ml: float, description: str = "") -> list[str]:
    """Plain-words warnings about scans the rules don't suit: a sharp 'lung' (or bone)
    series is grainy, and its grain passes for cartilage."""
    out = []
    from .scan_io import safe_series_name, VOLUME_EXTS
    # A volume filename is neither a DICOM reconstruction type nor safe free text.
    description = "" if description.lower().endswith(VOLUME_EXTS) else safe_series_name(description)
    name = description.upper()
    if "MIP" in name.split() or "MIP" in re.split(r"[^A-Z]+", name):
        out.append(f"This series is named \"{description.strip()}\". A MIP (maximum intensity projection) series "
                   "piles many slices into one, so bones come out too thick and blood vessels can look like "
                   "bone. " + SOFT_SERIES_HINT)
    elif any(w in name for w in ("LUNG", "BONE", "SHARP")):
        out.append(f"This series is named \"{description.strip()}\". Lung and bone series are sharpened "
                   "and grainy, so cartilage can come out wrong. " + SOFT_SERIES_HINT)
    elif np.isfinite(grain_hu) and grain_hu > GRAINY_HU:
        out.append(f"This scan is grainy (about {grain_hu:.0f} HU even after a light blur), like a sharpened "
                   "'lung' series, so cartilage can come out wrong. " + SOFT_SERIES_HINT)
    if cart_ml > MUCH_CARTILAGE_ML:
        out.append(f"Much more cartilage than usual was found ({cart_ml:.0f} ml; most chests have about 50-200). "
                   "Look for yellow blobs that aren't cartilage (often in the upper belly) and remove them with "
                   "Delete piece or Erase.")
    return out
