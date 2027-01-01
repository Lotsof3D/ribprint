"""Splitting the model into separate bones, so a click deletes one bone only.

At the threshold CT uses, the whole skeleton is usually one connected lump: each
rib touches its vertebra, the vertebrae touch each other, and a bit of calcified
throat cartilage can touch the neck. Deleting "the connected piece" under a click
then takes nearly everything. Here the spine is found first (the bone that runs
straight up and down through every slice, near the middle at the back), and the
bone around it is shared out between the spine and each rib along the narrowest
place where they meet (a watershed on the distance to the bone surface). The rest
of the bone falls apart into ribs, the breastbone and any other loose bones.

When the joints between the vertebrae are known (spine.find_joints), the spine
is split again into its vertebrae, each with its own arch and processes.

Cartilage, discs, calcium, metal and the spinal canal are split into their connected pieces.
"""
from __future__ import annotations

import numpy as np

from .stopping import check, ndi

SPINE_CORE_MM = 11.0       # bone this close to the spine's center line is always spine
SPINE_SIDE_MM = 45.0       # the spine's reach to each side (tips of the side processes)
SPINE_FRONT_MM = 22.0      # ...in front of its center line (front of the vertebral body)
SPINE_BACK_MM = 75.0       # ...behind it (tip of the back process)
SLAB_MM = 30.0             # the center line is found in slabs this tall, so a curved spine is followed
SPINE_OFF_MIDDLE_MM = 40.0  # the spine is never farther than this from the middle of the bone from side
                            # to side (below the pelvis the densest bone is a thigh bone: not the spine)
FRONT_SIDE_MM = 30.0       # within the chest, the breastbone's reach to each side of the middle line
FRONT_CORE_MM = 10.0       # bone in front of the spine this close to the middle line is breastbone
FRONT_SPLIT_ML = 100.0     # ...but only when the breastbone and the ribs come out as one piece this big
CRUMB_ML = 1.5             # a piece smaller than this touching one bigger bone joins it


class Pieces:
    """Piece number for every voxel with tissue, kept for the box holding tissue.
    names[i] / label[i] / ml[i] describe piece i (0 = nothing)."""

    def __init__(self, ids, box, label, ml, names):
        self.ids, self.box = ids, box
        self.label, self.ml, self.names = label, ml, names

    def at(self, z, y, x) -> int:
        (z0, z1), (y0, y1), (x0, x1) = self.box
        if not (z0 <= z < z1 and y0 <= y < y1 and x0 <= x < x1):
            return 0
        return int(self.ids[z - z0, y - y0, x - x0])

    def voxels(self, pid: int, shape) -> np.ndarray:
        """Flat indices (into the whole volume) of piece pid."""
        (z0, _), (y0, _), (x0, _) = self.box
        zz, yy, xx = np.nonzero(self.ids == pid)
        return np.ravel_multi_index((zz + z0, yy + y0, xx + x0), shape)

    def lookup(self, pts_zyx: np.ndarray, lab: np.ndarray, allowed, reach: int = 3) -> np.ndarray:
        """Piece number at each point (whole-volume voxel coordinates, may be
        fractional, e.g. surface points), choosing the nearest voxel whose label is
        one of `allowed` within `reach` voxels. 0 where none is found."""
        pts = np.rint(np.asarray(pts_zyx, float)).astype(np.int64)
        out = np.zeros(len(pts), np.int64)
        (z0, z1), (y0, y1), (x0, x1) = self.box
        lo = np.array([z0, y0, x0]); hi = np.array([z1, y1, x1]) - 1
        allowed = np.isin(np.arange(256), list(allowed))
        r = np.arange(-reach, reach + 1)
        off = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
        off = off[np.argsort((off ** 2).sum(1), kind="stable")]
        off = off[(off ** 2).sum(1) <= reach * reach + 1]
        todo = np.arange(len(pts))
        for o in off:
            check()
            if not len(todo):
                break
            q = np.clip(pts[todo] + o, lo, hi)
            pid = self.ids[q[:, 0] - z0, q[:, 1] - y0, q[:, 2] - x0].astype(np.int64)
            ok = (pid > 0) & allowed[lab[q[:, 0], q[:, 1], q[:, 2]]]
            out[todo[ok]] = pid[ok]
            todo = todo[~ok]
        return out


def spine_line(bone: np.ndarray, spacing) -> np.ndarray | None:
    """Center of the spine (y, x) in every slice, or None if there is no clear
    spine. The spine is the bone that is there in slice after slice at the same
    spot; ribs slope, so they pile up far less when slices are stacked."""
    nz = bone.shape[0]
    sz, sy, sx = spacing
    slab = max(2, int(round(SLAB_MM / sz)))
    sig = (6.0 / sy, 6.0 / sx)
    centers = []
    prev = None
    for z0 in range(0, nz, slab):
        stack = bone[z0:z0 + slab].sum(0).astype(np.float32)
        if stack.max() < 0.6 * min(slab, nz - z0):
            centers.append(None)
            continue
        dens = ndi.gaussian_filter(stack, sig)
        xs = np.flatnonzero(stack.sum(0))
        mid_x = 0.5 * (xs[0] + xs[-1])
        dens[:, np.abs(np.arange(dens.shape[1]) - mid_x) * sx > SPINE_OFF_MIDDLE_MM] = 0
        if prev is not None:     # follow on from the slab before (allows for scoliosis)
            yy, xx = np.ogrid[:dens.shape[0], :dens.shape[1]]
            near = ((yy - prev[0]) * sy) ** 2 + ((xx - prev[1]) * sx) ** 2 <= 30.0 ** 2
            dens = np.where(near, dens, 0)
        if dens.max() <= 0:
            centers.append(None)
            continue
        c = np.unravel_index(int(np.argmax(dens)), dens.shape)
        centers.append(c)
        prev = c
    known = [i for i, c in enumerate(centers) if c is not None]
    if not known:
        return None
    mids = np.array([min(z0 + slab / 2, nz - 1) for z0 in range(0, nz, slab)])
    cy = np.interp(np.arange(nz), mids[known], [centers[i][0] for i in known])
    cx = np.interp(np.arange(nz), mids[known], [centers[i][1] for i in known])
    return np.stack([cy, cx], 1)


def _boxed(mask):
    box = []
    for ax in range(3):
        nzs = np.flatnonzero(mask.any(axis=tuple(a for a in range(3) if a != ax)))
        if not len(nzs):
            return None
        box.append((int(nzs[0]), int(nzs[-1]) + 1))
    return box


def split_bone(bone: np.ndarray, spacing, progress=None, chest=None) -> tuple[np.ndarray, int, int]:
    """Bone voxels numbered by bone: 1..n. Returns (ids int32, n, spine id or 0).
    chest: (first, last+1) slice of the rib cage; there the breastbone is also cut
    from the rib ends (on thick slices they can blur into one)."""
    sz, sy, sx = spacing
    ids = np.zeros(bone.shape, np.int32)
    if not bone.any():
        return ids, 0, 0
    line = spine_line(bone, spacing)
    if line is None:
        lab, n = ndi.label(bone, np.ones((3, 3, 3), bool))
        return lab.astype(np.int32), int(n), 0
    nz, ny, nx = bone.shape
    near = np.zeros(bone.shape, bool)
    core = np.zeros(bone.shape, bool)
    front_core = np.zeros(bone.shape, bool)
    front = np.zeros(bone.shape, bool)
    c0, c1 = (0, 0) if chest is None else (max(0, int(chest[0])), min(nz, int(chest[1])))
    for z in range(nz):          # slice by slice, to keep memory down on big scans
        check()
        yy = ((np.arange(ny) - line[z, 0]) * sy).astype(np.float32)[:, None]   # + toward the back
        xx = ((np.arange(nx) - line[z, 1]) * sx).astype(np.float32)[None, :]
        near[z] = (np.abs(xx) <= SPINE_SIDE_MM) & (yy >= -SPINE_FRONT_MM) & (yy <= SPINE_BACK_MM)
        core[z] = bone[z] & ((yy ** 2 + xx ** 2 <= SPINE_CORE_MM ** 2) |
                             ((np.abs(xx) <= 6.0) & (yy > 0) & (yy <= SPINE_BACK_MM)))
        if c0 <= z < c1:         # the breastbone, in the middle at the front
            front[z] = (np.abs(xx) <= FRONT_SIDE_MM) & (yy < -SPINE_FRONT_MM)
            front_core[z] = bone[z] & (np.abs(xx) <= FRONT_CORE_MM) & (yy < -SPINE_FRONT_MM - 15.0)
    if progress:
        progress("Telling the ribs from the spine")
    # the breastbone is only cut from the ribs where they come out as one big piece
    # (thick slices); on clear scans the cartilage already keeps them apart
    if front_core.any():
        lab0, n0 = ndi.label(bone & ~near, np.ones((3, 3, 3), bool))
        vox_ml = float(np.prod(spacing)) / 1000.0
        big = np.flatnonzero(np.bincount(lab0.ravel(), minlength=n0 + 1)[1:] * vox_ml > FRONT_SPLIT_ML) + 1
        in_big = np.isin(lab0, big)
        del lab0
        front_core &= in_big
        near |= front & in_big
        del in_big
    del front
    # outside the spine's reach, bones are simply their connected pieces
    out_lab, n_out = ndi.label(bone & ~near, np.ones((3, 3, 3), bool))
    markers = out_lab.astype(np.int32)
    spine_id = n_out + 1
    markers[core] = spine_id
    n_marks = spine_id
    if front_core.any():
        fl, fn = ndi.label(front_core, np.ones((3, 3, 3), bool))
        markers[front_core] = fl[front_core] + spine_id
        n_marks += int(fn)
    # share out the bone near the spine along the narrowest places, working in
    # the box around the spine only (with a margin, so ribs come in from outside)
    m = int(np.ceil(8.0 / min(sy, sx)))
    region = near & bone
    box = _boxed(region)
    if box is not None:
        (z0, z1), (y0, y1), (x0, x1) = box
        y0, x0 = max(0, y0 - m), max(0, x0 - m)
        y1, x1 = min(ny, y1 + m), min(nx, x1 + m)
        sub = bone[z0:z1, y0:y1, x0:x1]
        from skimage.segmentation import watershed
        dist = ndi.distance_transform_edt(sub, sampling=spacing).astype(np.float32)
        ws = watershed(-dist, markers[z0:z1, y0:y1, x0:x1], mask=sub)
        check()
        keep = region[z0:z1, y0:y1, x0:x1]
        ids[z0:z1, y0:y1, x0:x1][keep] = ws[keep]
    ids[bone & ~near] = out_lab[bone & ~near]
    ids[core] = spine_id
    # bone near the spine that no marker reached becomes pieces of its own
    rest = bone & (ids == 0)
    n = n_marks
    if rest.any():
        rl, rn = ndi.label(rest, np.ones((3, 3, 3), bool))
        ids[rest] = rl[rest] + n
        n += int(rn)
    _merge_crumbs(ids, n, float(np.prod(spacing)) / 1000.0)
    return ids, n, spine_id


VERTEBRA_SEED_MM = 30.0    # bone this close to the spine's center line is numbered by the joints above
                           # and below it (the vertebral body); the rest of the spine follows on


def split_vertebrae(spine: np.ndarray, joints: list, spacing, origin=(0, 0, 0)) -> tuple[np.ndarray, int]:
    """The spine split into vertebrae, 1..k (0 outside), using the joints found
    between vertebral bodies (segment's "spine_joints": each has a tilted plane,
    z = a + b*y + c*x in mm from the scan's first voxel). The middle of each
    vertebral body is numbered by the joints above and below it; the rest of each
    vertebra (the arch, the side and back processes) goes with the body it is
    joined to along the narrowest places, as with the ribs. origin: (z, y, x) voxel
    of spine[0, 0, 0] in the whole scan."""
    out = np.zeros(spine.shape, np.int32)
    planes = [j.get("plane") for j in joints or [] if j.get("plane")]
    if not spine.any() or not planes:
        if spine.any():
            out[spine] = 1
        return out, int(spine.any())
    line = spine_line(spine, spacing)
    if line is None:
        out[spine] = 1
        return out, 1
    sz, sy, sx = spacing
    planes = sorted(planes, key=lambda p: p[0])
    nz, ny, nx = spine.shape
    seeds = np.zeros(spine.shape, np.int32)
    ys = (np.arange(ny) + origin[1]) * sy
    xs = (np.arange(nx) + origin[2]) * sx
    for z in range(nz):
        check()
        near = spine[z] & ((((np.arange(ny) - line[z, 0]) * sy)[:, None] ** 2
                            + ((np.arange(nx) - line[z, 1]) * sx)[None, :] ** 2) <= VERTEBRA_SEED_MM ** 2)
        if not near.any():
            continue
        zmm = (z + origin[0]) * sz
        level = np.ones((ny, nx), np.int32)
        for a, b, c in planes:
            level += (zmm > a + b * ys[:, None] + c * xs[None, :])
        seeds[z][near] = level[near]
    box = _boxed(spine)
    (z0, z1), (y0, y1), (x0, x1) = box
    sub = spine[z0:z1, y0:y1, x0:x1]
    from skimage.segmentation import watershed
    dist = ndi.distance_transform_edt(sub, sampling=spacing).astype(np.float32)
    ws = watershed(-dist, seeds[z0:z1, y0:y1, x0:x1], mask=sub)
    check()
    out[z0:z1, y0:y1, x0:x1] = ws
    # bone of the spine no seed reached (cut off by a disc, say) stays one piece of its own each
    rest = spine & (out == 0)
    k = len(planes) + 1
    if rest.any():
        rl, rn = ndi.label(rest, np.ones((3, 3, 3), bool))
        out[rest] = rl[rest] + k
        k += int(rn)
    used = np.unique(out[out > 0])
    remap = np.zeros(k + 1, np.int32)
    remap[used] = np.arange(1, len(used) + 1)
    return remap[out], int(len(used))


def _merge_crumbs(ids: np.ndarray, n: int, vox_ml: float):
    """A small piece that touches just one bigger piece (a bit of rib edge cut off
    where it passes the spine or breastbone) is made part of it."""
    if n < 2:
        return
    ml = np.bincount(ids.ravel(), minlength=n + 1) * vox_ml
    boxes = ndi.find_objects(ids, n)
    for i in np.argsort(ml[1:]) + 1:
        if ml[i] <= 0 or ml[i] >= CRUMB_ML or boxes[i - 1] is None:
            continue
        sl = tuple(slice(max(0, b.start - 1), b.stop + 1) for b in boxes[i - 1])
        sub = ids[sl]
        me = sub == i
        ring = ndi.binary_dilation(me, np.ones((3, 3, 3), bool)) & ~me
        touch = np.unique(sub[ring])
        touch = touch[(touch != 0) & (touch != i)]
        if len(touch) == 1:
            sub[me] = touch[0]
            ml[touch[0]] += ml[i]
            ml[i] = 0


def split_all(lab: np.ndarray, spacing, progress=None, chest=None, hand=None, joints=None) -> Pieces | None:
    """Pieces for a label volume (1 bone, 2 cartilage, 3 disc, 4 calcium, 5 metal, 7 spinal canal).
    chest: (first, last+1) slice of the rib cage, if known.
    joints: where one vertebra meets the next (segment's "spine_joints"), if known:
    the spine is then split into its vertebrae, so a click takes one vertebra.
    hand: where tissue was painted in by hand (True), if any. Painted tissue is
    kept in pieces of its own, apart from what the scan found, even where they
    touch: a stroke that bridges a gap must not join two found pieces into one,
    or deleting the painted bit (or either found piece) would silently take the
    found tissue on the other side of it too."""
    box = _boxed(lab > 0)
    if box is None:
        return None
    (z0, z1), (y0, y1), (x0, x1) = box
    sub = lab[z0:z1, y0:y1, x0:x1]
    if hand is not None:
        hand = hand[z0:z1, y0:y1, x0:x1] & (sub > 0)
        if not hand.any():
            hand = None
    found = sub if hand is None else np.where(hand, 0, sub).astype(sub.dtype)
    if chest is not None:
        chest = (chest[0] - z0, chest[1] - z0)
    bone_ids, n, spine_id = split_bone(found == 1, spacing, progress, chest)
    ids = bone_ids
    label = [0] + [1] * n
    names = ["nothing"] + ["bone"] * n
    if spine_id:
        names[spine_id] = "spine"
        if joints:
            if progress:
                progress("Telling the vertebrae apart")
            sp_mask = ids == spine_id
            vb, k = split_vertebrae(sp_mask, joints, spacing, (z0, y0, x0))
            if k > 1:
                ids[sp_mask] = vb[sp_mask] + n
                label += [1] * k
                names += ["vertebra"] * k
                n += k
            del sp_mask, vb
    soft = ((2, "cartilage"), (3, "disc"), (4, "calcium"), (5, "metal"), (7, "spinal canal"))
    groups = [(found, soft)]
    if hand is not None:            # painted bone is cut into its connected pieces too
        groups.append((np.where(hand, sub, 0), ((1, "bone"),) + soft))
    for vol, kinds in groups:
        for L, name in kinds:
            m = vol == L
            if not m.any():
                continue
            cl, cn = ndi.label(m, np.ones((3, 3, 3), bool))
            ids[m] = cl[m] + n
            label += [L] * int(cn)
            names += [name] * int(cn)
            n += int(cn)
    vox_ml = float(np.prod(spacing)) / 1000.0
    ml = np.bincount(ids.ravel(), minlength=n + 1).astype(float) * vox_ml
    # renumber, dropping empty numbers (rib parts fully taken by the spine)
    used = np.flatnonzero(ml > 0)
    used = used[used > 0]
    remap = np.zeros(n + 1, np.int64)
    remap[used] = np.arange(1, len(used) + 1)
    dtype = np.uint16 if len(used) < 65535 else np.int32
    ids = remap[ids].astype(dtype)
    label = np.array([0] + [label[i] for i in used], np.uint8)
    names = ["nothing"] + [names[i] for i in used]
    ml = np.concatenate([[0.0], ml[used]])
    return Pieces(ids, box, label, ml, names)
