"""Turning masks into clean, watertight, print-ready meshes."""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from skimage import measure

from .stopping import check, ndi


def _padded_float(mask):
    """Cast directly into the padded output to avoid a second float volume."""
    out = np.zeros(tuple(n + 2 for n in mask.shape), np.float32)
    out[1:-1, 1:-1, 1:-1] = mask
    return out


def mask_to_mesh(mask: np.ndarray, spacing, smooth_iters: int = 15,
                 min_piece_ml: float = 0.1, origin_mm=(0.0, 0.0, 0.0)) -> trimesh.Trimesh | None:
    """Marching cubes on a 0/1 mask (padded so every surface closes), then
    Taubin smoothing, which keeps the size. Output in millimeters, x/y/z = L/P/S.
    Used for parts that stand alone (calcium spots); touching parts go through
    joined_meshes so they meet flush."""
    if not mask.any():
        return None
    verts, faces, _n, _v = measure.marching_cubes(_padded_float(mask), level=0.5, spacing=tuple(spacing))
    del _n, _v
    check()
    verts -= np.array(spacing)            # undo the padding offset
    verts = verts[:, ::-1] + np.array(origin_mm)   # (z,y,x) -> (x,y,z)
    mesh = trimesh.Trimesh(verts, faces[:, ::-1], process=True)
    check()
    # Drop crumbs (separate tiny pieces print as loose bits).
    parts = mesh.split(only_watertight=False, repair=False)    # keep each shell's winding (see face_outward)
    check()
    with np.errstate(invalid="ignore", divide="ignore"):     # flat slivers have no volume
        parts = [p for p in parts if abs(p.volume) / 1000.0 >= min_piece_ml] or parts
    mesh = trimesh.util.concatenate(parts)
    if smooth_iters:
        # trimesh's nu is the size of the growing step (positive). A negative nu
        # makes every pass shrink, which rounds off and thins every free end.
        trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=0.53, iterations=smooth_iters)
    check()
    face_outward(mesh)
    return mesh


def face_outward(mesh: trimesh.Trimesh) -> None:
    """Turn a whole surface outward if it is inside out, never one shell at a time.
    Marching cubes already winds every shell the same way, so the inside wall of a
    sealed hollow faces into the hollow. trimesh's fix_normals winds each shell on its
    own and turns such walls outward, which adds the hollow's volume instead of taking
    it away (and makes a slicer read the hollow as solid)."""
    trimesh.repair.fix_inversion(mesh, multibody=False)


# ---------- touching parts (bone, cartilage, discs and the spinal canal) ----------

def _surface_in_voxels(mask: np.ndarray, min_piece_vox: float = 0.0):
    """Marching cubes on a 0/1 mask, cut down to the mask's box to save memory.
    Vertices in voxel units of the whole volume (z, y, x); each one sits exactly
    halfway along the voxel edge it crosses. Pieces smaller than min_piece_vox
    voxels are dropped (they would print as loose crumbs). Returns the vertices, the faces
    and the volumes (in voxels) of the solid pieces that were dropped, so it can be said."""
    if not mask.any():
        return None
    box = []
    for ax in range(3):
        nz = np.flatnonzero(mask.any(axis=tuple(a for a in range(3) if a != ax)))
        box.append((int(nz[0]), int(nz[-1]) + 1))
    sub = mask[box[0][0]:box[0][1], box[1][0]:box[1][1], box[2][0]:box[2][1]]
    verts, faces, _n, _v = measure.marching_cubes(_padded_float(sub), level=0.5)
    del _n, _v
    check()
    verts += np.array([b[0] for b in box], float) - 1.0
    mesh = trimesh.Trimesh(verts, faces, process=False)
    parts = mesh.split(only_watertight=False, repair=False)    # keep each shell's winding (see face_outward)
    check()
    with np.errstate(invalid="ignore", divide="ignore"):     # flat slivers have no volume
        volumes = [p.volume for p in parts]
        big = [abs(v) >= min_piece_vox for v in volumes]
        if not any(big):
            big = [True] * len(parts)
        solid = np.sign(np.nansum(volumes))       # the wall of a hollow is wound the other way
        dropped = [abs(float(v)) for v, b in zip(volumes, big) if not b and v * solid > 0]
    keep = [p for p, b in zip(parts, big) if b]
    mesh = trimesh.util.concatenate(keep) if len(keep) > 1 else keep[0]
    return np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64), dropped


def _edge_keys(v, shape) -> np.ndarray:
    """A number for the voxel edge each vertex from _surface_in_voxels sits on: the same one in
    every part with a vertex there."""
    size = [2 * s + 6 for s in shape]
    k = np.rint((v + 1.0) * 2).astype(np.int64)        # halfway points become whole numbers
    return (k[:, 0] * size[1] + k[:, 1]) * size[2] + k[:, 2]


def _fit_in(space, keys, places, bands=(), n_iter: int = 0, still=(), min_piece_vox: float = 0.0):
    """The surface of a space filled in between parts that are finished (see joined_meshes), so
    that none of them has to move. keys (sorted) and places: the voxel edges those parts have a
    vertex on, and where it ended up. The space's vertex on the same edge goes to the same place,
    so the two are flush. Its other vertices lie across openings in the parts: only they are
    smoothed, to run from one side of the opening to the other. Next to a mask in still they stay on
    the voxels (calcium and metal are made on their own).
    bands: the passbands to smooth with, the first for all of it, the next in turn for a piece that
    lost or gained more than MAX_PIECE_CHANGE of its volume (a thin strip left by an edit, say). One
    that none of them suits isn't smoothed. Without any, nothing is.
    min_piece_vox: see _surface_in_voxels. At 0 every wall stays, however small: an inner one goes
    round something else, like a calcium spot.
    Returns the vertices, the faces, the volumes of the pieces left out and the vertices' keys."""
    v, f, dropped = _surface_in_voxels(space, min_piece_vox)
    mine = _edge_keys(v, space.shape)
    hold = np.zeros(len(v), bool)
    if len(keys):
        at = np.minimum(np.searchsorted(keys, mine), len(keys) - 1)
        hold = keys[at] == mine
    top = np.array(space.shape) - 1
    for mask in still:
        for side in (np.floor, np.ceil):          # the two voxels of the edge: one is of the space, so the other of the mask
            hold[~hold] = mask[tuple(np.clip(side(v[~hold]), 0, top).astype(np.int64).T)]
    if len(keys):
        met = keys[at] == mine
        v[met] = places[at[met]]
    if hold.all() or not len(bands):
        return v, f, dropped, mine
    n = len(v)
    e = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    e = np.unique(e[:, 0] * np.int64(n) + e[:, 1])
    check()
    a, b = e // n, e % n
    count, sep = connected_components(sparse.coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)

    def sizes(at):
        return np.bincount(sep[f[:, 0]], minlength=count, weights=np.einsum(
            "ij,ij->i", at[f[:, 0]], np.cross(at[f[:, 1]], at[f[:, 2]]))) / 6.0
    start = v - v.mean(0)
    before = sizes(start)
    i, j = np.concatenate([a, b]), np.concatenate([b, a])
    near = sparse.csr_matrix((1.0 / np.bincount(i, minlength=n)[i], (i, j)), shape=(n, n))
    now, bad = start.copy(), np.ones(count, bool)
    for band in bands:
        on = np.flatnonzero(bad[sep])
        now[on] = _low_pass(start[on], near[on][:, on], hold[on], sinc_weights(n_iter, band))
        bad = np.abs(sizes(now) - before) > MAX_PIECE_CHANGE * np.abs(before)
        if not bad.any():
            break
    moves = ~hold & ~bad[sep]
    v[moves] += (now - start)[moves]
    return v, f, dropped, mine


def sinc_weights(n_iter: int, passband: float) -> np.ndarray:
    """Weights of the windowed-sinc smoothing filter (Taubin, Zhang and Golub 1996,
    the one VTK and 3D Slicer use): a Chebyshev series in the mesh Laplacian that
    removes bumps smaller than the pass band while leaving the overall shape, and
    so the size, alone. passband is in (0, 2]; smaller smooths more."""
    n = int(n_iter)
    window = 0.54 + 0.46 * np.cos(np.arange(n + 1) * np.pi / (n + 1))     # Hamming
    theta = np.arccos(1.0 - 0.5 * passband)
    i = np.arange(1, n + 1)
    at_pb = np.cos(np.arange(n + 1) * theta)

    def weights(shift):
        c = np.empty(n + 1)
        c[0] = window[0] * (theta + shift) / np.pi
        c[1:] = window[1:] * 2.0 * np.sin(i * (theta + shift)) / (i * np.pi)
        return c
    shift = 0.0
    for _ in range(100):          # Newton steps: let the pass band itself through at full strength
        f = float(weights(shift) @ at_pb)
        if abs(f - 1.0) < 1e-6:
            break
        df = (float(weights(shift + 1e-6) @ at_pb) - f) / 1e-6
        if df == 0:
            break
        shift -= (f - 1.0) / df
    c = weights(shift)
    return c / c.sum()            # the whole model never drifts or changes scale


def _low_pass(start, near, still, weights):
    """The vertices smoothed with these weights (see sinc_weights). near: takes the average of each
    one's neighbors. Those in still stay where they are."""
    def umbrella(y):
        check()
        d = near @ y - y
        d[still] = 0.0
        return d
    t_prev, t_cur = start, start + 0.5 * umbrella(start)        # Chebyshev terms T0, T1
    out = weights[0] * t_prev + weights[1] * t_cur
    for w in weights[2:]:
        t_prev, t_cur = t_cur, 2.0 * t_cur - t_prev + umbrella(t_cur)
        out += w * t_cur
    return out


def _signed_volume(pos, faces) -> float:
    a, b, c = pos[faces[:, 0]], pos[faces[:, 1]], pos[faces[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0


MAX_PIECE_CHANGE = 0.15
LIGHTER_PASSBANDS = (0.03, 0.1, 0.3)     # tried in turn on a loose piece the full smoothing would shrink


def smooth_together(pieces, shape, n_iter: int = 30, passband: float = 0.01,
                    keep_volume: bool = True):
    """Smooth several touching surfaces as one.

    pieces: [(vertices in voxel units, faces)] from _surface_in_voxels. Where two
    parts touch, both surfaces have a vertex on the same voxel edge; those are made
    one shared vertex, so the faces where the parts meet stay glued together.
    The outside of the model, including the ring where a join reaches it, is
    smoothed as one surface (so a rib runs straight into its cartilage instead of
    each end rounding off on its own), and the hidden meeting faces are smoothed
    among themselves. Afterwards the outside is pushed out along its normals by
    the small amount the smoothing took, so the parts keep their size. That is done for
    a part as a whole, so a small loose piece (a detached cartilage tip, say) could still
    shrink to a sliver: one that lost or gained more than MAX_PIECE_CHANGE of its volume
    is smoothed more lightly instead, and keeps its shape from before the smoothing only
    if even the lightest smoothing changes it too much.
    Returns the moved vertex arrays (voxel units), one per piece, and some stats."""
    keys = [_edge_keys(v, shape) for v, _f in pieces]
    uniq, inv = np.unique(np.concatenate(keys), return_inverse=True)
    check()
    n = len(uniq)
    gids = np.split(inv.ravel(), np.cumsum([len(k) for k in keys])[:-1])
    pos = np.zeros((n, 3))
    count = np.zeros(n, np.int32)
    for (v, _f), g in zip(pieces, gids):
        pos[g] = v
        count[np.unique(g)] += 1
    shared = count >= 2
    # every part's faces pointing outwards (marching cubes winds each part one way)
    faces = []
    for (_v, f), g in zip(pieces, gids):
        F = g[f]
        faces.append(F if _signed_volume(pos, F) >= 0 else F[:, ::-1])
    vols0 = [_signed_volume(pos, F) for F in faces]      # each part's volume before smoothing
    vol0 = sum(vols0)
    e = np.sort(np.concatenate([F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2) for F in faces]), axis=1)
    check()
    e = np.unique(e[:, 0] * np.int64(n) + e[:, 1])
    check()
    a, b = e // n, e % n
    outer = ~shared
    rim = np.zeros(n, bool)                  # shared vertices that touch the outside
    rim[a[shared[a] & outer[b]]] = True
    rim[b[shared[b] & outer[a]]] = True
    sheet = outer | rim                      # the visible surface, rims included
    stats = {"vertices": int(n), "shared": int(shared.sum()), "rim": int(rim.sum())}
    if n_iter < 2:
        return [pos[g] for g in gids], stats

    i = np.concatenate([a, b])
    j = np.concatenate([b, a])
    ok = np.where(sheet[i], sheet[j], shared[j])   # outside uses outside neighbors; meeting faces their own
    i, j = i[ok], j[ok]
    deg = np.bincount(i, minlength=n).astype(float)
    lap = sparse.csr_matrix((1.0 / deg[i], (i, j)), shape=(n, n))
    alone = deg == 0
    center = pos.mean(0)
    x0 = pos - center

    def smoothed(band, start, near, still):
        """The vertices `start`, all of them or those of whole separate pieces, smoothed
        with this passband."""
        return _low_pass(start, near, still, sinc_weights(n_iter, band))
    pos = smoothed(passband, x0, lap, alone) + center

    if keep_volume:
        # each part gets back its own volume: its outside moves out along its
        # normals; a rim vertex, on two parts, takes the average of both moves
        visible = [F[~shared[F].all(axis=1)] for F in faces]
        for _ in range(2):
            move, hits = np.zeros((n, 3)), np.zeros(n)
            for F, V0, vis in zip(faces, vols0, visible):
                if len(vis) == 0 or V0 <= 0:
                    continue
                fn = np.cross(pos[vis[:, 1]] - pos[vis[:, 0]], pos[vis[:, 2]] - pos[vis[:, 0]])
                area = 0.5 * float(np.linalg.norm(fn, axis=1).sum())
                if area <= 0:
                    continue
                vn = np.zeros((n, 3))
                for k in range(3):
                    check()
                    np.add.at(vn, vis[:, k], fn)
                ln = np.linalg.norm(vn, axis=1)
                on = sheet & (ln > 0)
                step = float(np.clip((V0 - _signed_volume(pos, F)) / area, -0.5, 0.5))   # at most half a voxel
                move[on] += step * vn[on] / ln[on, None]
                hits[on] += 1
            got = hits > 0
            pos[got] += move[got] / hits[got, None]
    # each separate solid piece, whatever parts it is made of, must keep its size
    n_sep, sep = connected_components(sparse.coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)),
                                      directed=False)

    def sizes(at):
        return sum(np.bincount(sep[F[:, 0]], minlength=n_sep, weights=np.einsum(
            "ij,ij->i", at[F[:, 0]], np.cross(at[F[:, 1]], at[F[:, 2]]))) for F in faces)
    before = sizes(x0)

    def spoiled():
        return (before > 0) & (np.abs(sizes(pos - center) - before) > MAX_PIECE_CHANGE * before)
    bad = spoiled()
    stats["smoothed_lightly"] = int(bad.sum())
    for band in LIGHTER_PASSBANDS:
        if bad.any() and band > passband:
            on = np.flatnonzero(bad[sep])
            pos[on] = smoothed(band, x0[on], lap[on][:, on], alone[on]) + center
            bad = spoiled()
    pos[bad[sep]] = x0[bad[sep]] + center
    stats["left_unsmoothed"] = int(bad.sum())
    stats["smoothed_lightly"] -= stats["left_unsmoothed"]
    vol1 = sum(_signed_volume(pos, F) for F in faces)
    stats["volume_kept"] = round(vol1 / vol0, 4) if vol0 > 0 else None
    return [pos[g] for g in gids], stats


def joined_meshes(masks: dict, spacing, smooth_iters: int = 15, min_piece_ml: dict | None = None,
                  origin_mm=(0.0, 0.0, 0.0), passband: float | None = None, fill: tuple | None = None, still=()) -> dict:
    """Surfaces for touching parts, e.g. {"bone": ..., "cartilage": ...}: they share
    the faces where they meet and are smoothed together, so a rib and its cartilage
    (or a vertebra and its disc) meet flush, with no rounded ends, groove, gap or
    overlap, and a two-color print fits together. Output in millimeters,
    x/y/z = L/P/S; a part with nothing in it comes back as None.

    fill: (name, mask), a space to fill in: the spinal canal. It is fitted into the finished
    parts, flush too, and doesn't move one point of them (smoothed along with them, it would narrow
    the nerve openings that end on it). Under a new name it is a part of its own; under the name of
    one of the masks it closes the space in that part. still: see _fit_in."""
    spacing = tuple(float(s) for s in spacing)
    vox_ml = float(np.prod(spacing)) / 1000.0
    min_piece_ml = {} if min_piece_ml is None else min_piece_ml
    out = {name: None for name in masks}
    names, pieces, dropped = [], [], []
    for name, mask in masks.items():
        check()
        if mask is None or not mask.any():
            continue
        piece = _surface_in_voxels(mask, min_piece_ml.get(name, 0.1) / vox_ml)
        if piece is not None:
            names.append(name)
            pieces.append(piece[:2])
            dropped.append(piece[2])
    space = fill[1] if fill and fill[1] is not None and fill[1].any() else None
    if not pieces and space is None:
        return out
    # trimesh meshes hold themselves in loops (through their caches), so the big ones made on
    # the way are only freed by the garbage collector: free them now, before smoothing needs room
    gc.collect()
    if passband is None:          # coarser voxels (quick preview, thick slices) need a wider band
        passband = 0.005 if float(np.mean(spacing)) < 1.2 else 0.01
    shape = next(iter(m for m in masks.values() if m is not None)).shape
    if smooth_iters and pieces:
        moved, _stats = smooth_together(pieces, shape, 2 * int(smooth_iters), passband)
    else:
        moved = [vertices for vertices, _ in pieces]
    surfaces = {name: (v, f, small) for name, v, (_v0, f), small in zip(names, moved, pieces, dropped)}
    if space is not None:
        name = fill[0]
        keys = np.concatenate([np.zeros(0, np.int64), *(_edge_keys(v, shape) for v, _f in pieces)])
        keys, first = np.unique(keys, return_index=True)
        places = np.concatenate([np.zeros((0, 3)), *moved])[first]
        v, f, small, mine = _fit_in(space, keys, places, still=still, n_iter=2 * int(smooth_iters),
                                    bands=(passband, *(b for b in LIGHTER_PASSBANDS if b > passband)) if smooth_iters else ())
        if name in surfaces:      # that part's own surface, with the space's where it closes an opening
            new = ~np.isin(mine, keys)
            keys, places = np.concatenate([keys, mine[new]]), np.concatenate([places, v[new]])
            order = np.argsort(keys)
            v, f, small, _ = _fit_in(masks[name] | space, keys[order], places[order],
                                     min_piece_vox=min_piece_ml.get(name, 0.1) / vox_ml)
        surfaces[name] = v, f, small
        del keys, places, first, mine
        check()
        gc.collect()              # as above: the space's own big meshes
    del pieces, moved
    for name, (v, f, small) in surfaces.items():
        mm = v * np.array(spacing)
        mm = mm[:, ::-1] + np.array(origin_mm, float)       # (z,y,x) -> (x,y,z)
        check()
        mesh = trimesh.Trimesh(mm, f[:, ::-1], process=False)
        face_outward(mesh)
        if small:        # goes along with the mesh (also through copies), for left_out_note
            mesh.metadata["left_out_ml"] = [round(s * vox_ml, 4) for s in small]
        out[name] = mesh
    return out


def left_out_pieces(mesh, key: str = "left_out_ml") -> dict | None:
    """The loose pieces too small to keep that were dropped from this mesh, at life size."""
    small = mesh.metadata.get(key)
    return {"count": len(small), "ml": round(sum(small), 3), "largest_ml": round(max(small), 3)} if small else None


def left_out_note(parts: dict) -> str:
    """Plain words on small loose pieces that aren't in the model, or "". parts: {name: mesh}."""
    names = {"bone": "bone", "spine": "spine", "cartilage": "cartilage", "discs": "disc"}
    left = {what: left_out_pieces(parts[k]) for k, what in names.items() if parts.get(k) is not None}
    # these go along with every part (see tissue_meshes)
    left["spinal canal"] = next((left_out_pieces(m, "canal_left_out_ml") for m in parts.values() if m is not None), None)
    said = [f"{info['count']} of {what} (the largest {info['largest_ml']:.2f} ml)" for what, info in left.items() if info]
    if not said:
        return ""
    return ("Very small loose pieces were left out of the separate parts: " + ", ".join(said) + ". Most are specks, "
            "but a small broken-off or detached tip could be one of them. Check the slices.")


def spine_part(bone, spacing, progress=None):
    """The spine (vertebrae with their arches and processes), told apart from the
    ribs where they meet (see pieces.split_bone). None if no spine is found."""
    from . import pieces
    if progress:
        progress("Telling the spine from the ribs")
    ids, _n, spine_id = pieces.split_bone(bone, spacing)
    if not spine_id:
        return None
    spine = ids == spine_id
    # nothing to tell apart when (nearly) all the bone is one column: keep it as bone
    if not spine.any() or spine.sum() > 0.95 * bone.sum():
        return None
    return spine


CANAL_CRUMB_ML = 0.1      # a loose bit of the spinal canal smaller than this isn't printed


def canal_to_print(masks, spacing) -> tuple:
    """The spinal canal as it is printed: settled once, for the 3D preview, the separate part, the one-color
    print and the report alike. A bit that is smaller than CANAL_CRUMB_ML together with everything it touches is
    left out, and a sealed gap that small, in it or beside it, is filled in.
    Returns the mask and the volumes (ml) of the bits left out."""
    canal = masks.get("canal")
    if canal is None or not canal.any():
        return canal, []
    vox_ml, shape = float(np.prod(spacing)) / 1000.0, canal.shape
    least = CANAL_CRUMB_ML / vox_ml
    others = [masks[k] for k in ("bone", "cartilage", "discs", "calcium", "metal") if masks.get(k) is not None]

    def around(box, by):
        """The box, that many voxels wider where the scan goes on, and the tissue and canal in it."""
        box = tuple(slice(max(0, s.start - by), min(n, s.stop + by)) for s, n in zip(box, shape))
        return box, np.logical_or.reduce([canal[box], *(m[box] for m in others)])
    box, full = around(ndi.find_objects(canal.astype(np.uint8))[0], 1)
    own = canal[box].copy()
    ids, _n = ndi.label(own)
    left_out = []
    for i, at in enumerate(ndi.find_objects(ids), 1):
        bit = ids[at] == i
        size = np.count_nonzero(bit)
        if size >= least:
            continue
        # it and all it touches, near it: does that go on, or is it a crumb?
        near, whole = around([slice(b.start + s.start, b.start + s.stop) for b, s in zip(box, at)], 2)
        whole = ndi.label(whole)[0]
        whole = whole == whole[tuple(int(k[0]) + b.start + s.start - w.start for k, b, s, w in zip(bit.nonzero(), box, at, near))]
        goes_on = any((w.start > 0 and whole.take(0, ax).any()) or (w.stop < shape[ax] and whole.take(-1, ax).any())
                      for ax, w in enumerate(near))
        if not goes_on and np.count_nonzero(whole) < least:
            own[at][bit] = False
            left_out.append(round(size * vox_ml, 4))
    gaps, n = ndi.label(np.pad(~full, 1, constant_values=True))
    small = np.bincount(gaps.ravel(), minlength=n + 1) < least
    small[[0, gaps[0, 0, 0]]] = False                 # what is filled, and all that opens to the outside
    gaps = gaps[1:-1, 1:-1, 1:-1]
    beside = np.zeros(n + 1, bool)
    beside[np.unique(gaps[ndi.binary_dilation(own)])] = True
    own |= (small & beside)[gaps]
    if (own == canal[box]).all():
        return canal, []
    canal = np.zeros_like(canal)
    canal[box] = own
    return canal, left_out


def tissue_meshes(masks, spacing, smooth=15, progress=None):
    """Keep the same tissue boundaries for preview and both export paths. The spine
    is its own part ("spine"), apart from the ribs and the rest of the bone ("bone"),
    so it can be shown, hidden or printed on its own. The two share the faces where
    they meet, so together they print exactly as the bone did as one part. The spinal discs
    are a part too ("discs"), and so is the spinal canal, filled in ("spinal_canal"): no open way
    up is left for a slicer to grow supports in, and every other part is the same as without it.
    masks["canal"] is replaced by the canal as it is printed (see canal_to_print), so what is made or
    said of it afterward is the same."""
    small = []
    if smooth:
        masks["canal"], small = canal_to_print(masks, spacing)
    bone = masks["bone"]
    spine = spine_part(bone, spacing, progress)
    if spine is not None:
        bone = bone & ~spine
    crumbs = {"bone": 0.1, "spine": 0.1, "cartilage": 0.03, "discs": 0.03}
    parts = joined_meshes({"bone": bone, "spine": spine, "cartilage": masks["cartilage"], "discs": masks.get("discs")},
                          spacing, smooth, min_piece_ml={name: ml if smooth else 0 for name, ml in crumbs.items()},
                          fill=("spinal_canal", masks.get("canal")),
                          still=[masks[k] for k in ("calcium", "metal") if masks.get(k) is not None])
    del bone, spine
    for name in ("spine", "discs", "spinal_canal"):
        if parts.get(name) is None:
            parts.pop(name, None)
    if progress:
        progress("Making the calcium surface")
    parts["calcium"] = mask_to_mesh(masks["calcium"], spacing, min(smooth, 5), min_piece_ml=0.0)
    if masks.get("metal") is not None and masks["metal"].any():
        # metal stands alone like calcium (a screw in bone is printed as its own part); only
        # light smoothing, so screws and wires keep their shape
        if progress:
            progress("Making the metal surface")
        parts["metal"] = mask_to_mesh(masks["metal"], spacing, min(smooth, 5), min_piece_ml=0.0)
    for part in parts.values() if small else ():      # for left_out_note: on each, as there may be no canal left
        if part is not None:
            part.metadata["canal_left_out_ml"] = small
    return parts


def print_meshes(masks, spacing, scale=1.0, smooth=15, progress=None, extra=None, extra_apart=None,
                 extra_union=None):
    """Make aligned color parts and a separate one-color print from the same edits.
    extra: {name: mesh} more parts that are not the model (metal at the skin, when
    chosen), in the same millimeters as the masks' surfaces, each a part of its own.
    For the one-color print they come in two ways: extra_apart, a surface of the
    pieces of them that touch nothing of the model (added as it is), and extra_union,
    (N, 3) z/y/x voxels of the masks of the pieces that do (made one surface with the
    model, so no wall is left inside). With nothing of the model itself there is
    nothing to export, whatever the extras."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Print scale must be a positive, finite number.")
    parts = tissue_meshes(masks, spacing, smooth, progress)
    if not any(m is not None and len(m.faces) for m in parts.values()):
        raise ValueError("Nothing left to export. Widen the height range or undo the last edit.")
    parts.update({k: m for k, m in (extra or {}).items() if m is not None and len(m.faces)})
    placed = place_for_printing(parts, scale)
    del parts
    if not placed:
        raise ValueError("Nothing left to export. Widen the height range or undo the last edit.")
    single = None
    if len(placed) > 1:
        if progress:
            progress("Making the one-color surface")
        for mesh in placed.values():
            # lookups trimesh keeps (edges, adjacency...) can take several times the mesh's own
            # memory; they are worked out again when needed, so free them for the next step
            cache = getattr(mesh, "_cache", None)
            if cache is not None:
                cache.clear()
        gc.collect()
        # Concatenating closed meshes doubles every internal wall. Extract the
        # outside of the labeled voxels instead, without filling real gaps.
        union = masks["bone"] | masks["cartilage"] | masks["calcium"]
        for name in ("discs", "metal"):
            if masks.get(name) is not None:
                union |= masks[name]
        if extra_union is not None and len(extra_union):
            union[tuple(np.asarray(extra_union).T)] = True
        surface = joined_meshes({"all_parts": union}, spacing, smooth,
                                min_piece_ml={"all_parts": 0.03 if smooth else 0}, fill=("all_parts", masks.get("canal")))
        del union
        if extra_apart is not None and len(extra_apart.faces) and surface.get("all_parts") is not None:
            # they touch nothing of the model, so adding their closed surfaces doubles no wall
            # (and a small marker bead isn't dropped as a crumb)
            surface["all_parts"] = trimesh.util.concatenate([surface["all_parts"], extra_apart])
        single = place_for_printing(surface, scale).get("all_parts")
    return placed, single


def assembly_bounds(meshes):
    """Bounds across all placed parts, including the spaces between them."""
    bounds = np.array([m.bounds for m in meshes.values()])
    return bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)


def assembly_size(meshes):
    lo, hi = assembly_bounds(meshes)
    return (hi - lo).tolist()


def shell_counts(mesh: trimesh.Trimesh) -> tuple[int, int]:
    """(separate pieces, sealed hollows inside them): each closed shell of the surface
    is the outside of a piece, or, wound the other way, the wall of a hollow sealed
    inside one (see face_outward)."""
    shells = mesh.split(only_watertight=False, repair=False)    # repair would turn every shell outward
    with np.errstate(invalid="ignore", divide="ignore"):
        hollow = sum(1 for p in shells if p.is_watertight and p.volume < 0)
    return len(shells) - hollow, hollow


def mesh_report(mesh: trimesh.Trimesh) -> dict:
    ext = mesh.bounding_box.extents
    pieces, hollows = shell_counts(mesh)
    return {
        "triangles": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "volume_ml": round(float(mesh.volume) / 1000.0, 1) if mesh.is_watertight else None,
        "size_mm": [round(float(e), 1) for e in ext],
        "pieces": pieces,
        "hollows": hollows,
    }


def print_warnings(report):
    """Separate surfaces can be loose pieces or enclosed cavities. Don't remove either."""
    warnings = []
    parts = list(report["parts"].values())
    if "single_colour" in report:
        parts.append(report["single_colour"])
    for info in parts:
        if not info["watertight"]:
            warnings.append(f"{info['file']} is not watertight. Check the layers in your slicer before printing.")
    whole = report.get("single_colour") or parts[0]
    if whole["pieces"] > 1:
        warnings.append(f"{whole['file']} has {whole['pieces']} separate pieces. Check the slicer preview for "
                        "loose pieces and supports.")
    if whole.get("hollows"):
        warnings.append(f"{whole['file']} has {whole['hollows']} sealed hollow(s) inside it, which can't be seen "
                        "from outside. A slicer prints them as empty spaces (resin printers can trap liquid "
                        "resin in them).")
    return warnings


def _inside(point, tri) -> bool:
    """Is `point` inside the closed shell of triangles `tri`? From the point, a shell
    around it fills the whole view (a solid angle of 4 pi); one beside it fills none."""
    a, b, c = (tri[:, k] - point for k in range(3))
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    num = np.einsum("ij,ij->i", a, np.cross(b, c))
    den = (la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la
           + np.einsum("ij,ij->i", c, a) * lb)
    return bool(abs(np.arctan2(num, den).sum()) > np.pi)      # half the solid angle: 2 pi inside, 0 outside


def _wraps(points, own, vertices, faces, shell, step=1 << 19):
    """For each point, on the wall of shell own[i]: how many times the other shells wrap
    around it. 1 means solid all round (the wall is of a hollow sealed in solid), 0 means
    open space. Counted along the line straight up from the point: +1 where it leaves a
    surface, -1 where it enters one. -99 for a line that runs along an edge or through a
    corner, where the count can't be trusted."""
    count = np.zeros(len(points), np.int64)
    for s in range(0, len(faces), step):          # a part of the surface at a time, to save memory
        tri = vertices[faces[s:s + step]]
        x, y = tri[:, :, 0], tri[:, :, 1]
        xlo, xhi, of = x.min(axis=1), x.max(axis=1), shell[s:s + step]
        for i, (px, py, pz) in enumerate(points):
            if count[i] == -99:
                continue
            near = np.flatnonzero((xlo <= px) & (xhi >= px))
            near = near[(of[near] != own[i]) & (y[near].min(axis=1) <= py) & (y[near].max(axis=1) >= py)]
            if not len(near):
                continue
            a, b, c = (tri[near, k] for k in range(3))
            # which side of each edge the point is on, seen from above
            side = np.stack([(q[:, 0] - p[:, 0]) * (py - p[:, 1]) - (q[:, 1] - p[:, 1]) * (px - p[:, 0])
                             for p, q in ((a, b), (b, c), (c, a))], axis=1)
            up, down = (side > 0).all(axis=1), (side < 0).all(axis=1)
            if (((side >= 0).all(axis=1) | (side <= 0).all(axis=1)) & ~(up | down)).any():
                count[i] = -99
                continue
            hit = np.flatnonzero(up | down)
            z = ((side[hit, 1] * a[hit, 2] + side[hit, 2] * b[hit, 2] + side[hit, 0] * c[hit, 2])
                 / side[hit].sum(axis=1))
            if (z == pz).any():
                count[i] = -99
                continue
            above = hit[z > pz]
            count[i] += int(up[above].sum()) - int(down[above].sum())
    return count


def fill_sealed_hollows(mesh):
    """The surface without its sealed hollows, and what was done: (mesh, info).

    A sealed hollow is a closed inner wall: a pocket inside the solid (mostly marrow
    space) that can't be seen from outside. Only such walls are taken away, so the
    outside of the model stays the same triangle for triangle; what was a hollow simply
    prints solid. Left exactly as found: a hollow with a loose piece inside it (without
    the wall that piece would be buried in solid), any wall that isn't surely sealed
    inside solid, and a surface that isn't cleanly closed (nothing is touched then).

    Only ever done when asked for (a check box in the app, --fill-hollows on the command
    line): the hollows are what the scan showed, and nothing is taken out by default."""
    info = {"filled": 0, "left": 0, "added_ml": 0.0}
    if mesh is None or not len(mesh.faces) or not mesh.is_volume:
        info["skipped"] = True
        return mesh, info
    faces, vertices = np.asarray(mesh.faces), np.asarray(mesh.vertices, float)
    shell = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(faces))
    n = int(shell.max()) + 1
    # each shell's volume, minus for a wall wound to face into a hollow (see face_outward)
    volume = np.zeros(n)
    for s in range(0, len(faces), 1 << 19):
        tri = vertices[faces[s:s + (1 << 19)]]
        volume += np.bincount(shell[s:s + (1 << 19)], minlength=n,
                              weights=np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])))
    del tri
    volume /= 6.0
    hollow = np.flatnonzero(volume < 0)
    if not len(hollow):
        return mesh, info
    of_vertex = np.full(len(vertices), n, np.int64)       # n: a vertex no triangle uses
    of_vertex[faces] = shell[:, None]
    order = np.argsort(of_vertex, kind="stable")
    starts = np.searchsorted(of_vertex[order], np.arange(n + 1))
    used = vertices[order[:starts[n]]]                    # each shell's vertices side by side
    lo, hi = np.minimum.reduceat(used, starts[:n]), np.maximum.reduceat(used, starts[:n])
    del of_vertex, order, used
    by_shell = np.argsort(shell, kind="stable")           # each shell's triangles side by side
    cut = np.searchsorted(shell[by_shell], np.arange(n + 1))
    # sealed inside solid: a point on the hollow's wall has solid all round it once that wall is
    # left out. A line that grazes an edge can't be counted, so another point of the wall is tried.
    sealed = np.full(len(hollow), -99)
    for nth in range(3):
        todo = np.flatnonzero(sealed == -99)
        if not len(todo):
            break
        at = np.array([by_shell[cut[i] + nth * (cut[i + 1] - cut[i]) // 3] for i in hollow[todo]])
        sealed[todo] = _wraps(vertices[faces[at]].mean(axis=1), hollow[todo], vertices, faces, shell)
    solid = volume > 0
    fill = []
    for i, around in zip(hollow, sealed):
        if around != 1:
            continue
        # a loose piece in the hollow: its box is inside the hollow's box, and so is any point of it
        near = np.flatnonzero(solid & (lo >= lo[i]).all(axis=1) & (hi <= hi[i]).all(axis=1))
        wall = vertices[faces[by_shell[cut[i]:cut[i + 1]]]] if len(near) else None
        if not any(_inside(vertices[faces[by_shell[cut[j]], 0]], wall) for j in near):
            fill.append(i)
    del by_shell
    info["left"] = len(hollow) - len(fill)
    if not fill:
        return mesh, info
    keep = ~np.isin(shell, fill)
    out = trimesh.Trimesh(vertices, faces[keep], process=False)
    out.remove_unreferenced_vertices()
    if not (out.is_volume and np.array_equal(out.bounds, mesh.bounds)):
        info.update(left=len(hollow), skipped=True)
        return mesh, info
    info.update(filled=len(fill), added_ml=round(float(-volume[fill].sum()) / 1000.0, 2))
    return out, info


def fill_one_color(placed, single):
    """For an export with "fill sealed hollows" chosen: the one-color surface to save
    (filled where that could be done) and what was done, for report.json and the page.
    The separate parts in `placed`, and so the 3MF, are never changed. A model of one
    part has no one-color file of its own: a filled copy of that part is saved as one,
    when there was anything to fill."""
    name = "all_parts.stl"
    if single is not None:
        single, info = fill_sealed_hollows(single)
    else:
        part = next(iter(placed))
        whole, info = fill_sealed_hollows(placed[part])
        if info["filled"]:
            single = whole
        else:
            name = part + ".stl"
    return single, {"file": name, **info, "note": hollows_note(info, name)}


def filled_viewer_note(info) -> str:
    """For viewer.html, whose one-color download is then the filled surface too."""
    if not info or not info["filled"]:
        return ""
    return (f" The one-color model was saved with {info['filled']} sealed hollow{'' if info['filled'] == 1 else 's'} "
            "filled in, by choice: its outside is unchanged, and the separate parts keep their hollows.")


def hollows_note(info, name="all_parts.stl"):
    """What fill_sealed_hollows did, in plain words, for the log, the page and report.json."""
    if info.get("skipped"):
        return f"No sealed hollows were filled: {name} isn't a clean closed surface, so it was left exactly as it is."
    n, left = info["filled"], info["left"]
    why = "filling could bury a loose piece inside, or the hollow isn't surely sealed in solid"
    if not n:
        return (f"No sealed hollows were filled in {name}: {left} {'was' if left == 1 else 'were'} left as found "
                f"({why})." if left else f"{name} has no sealed hollows to fill.")
    return (f"Filled {n} sealed hollow{'' if n == 1 else 's'} inside {name} ({info['added_ml']} ml of extra solid). "
            "Its outside is unchanged. The 3MF and the separate parts keep their hollows."
            + (f" {left} more {'was' if left == 1 else 'were'} left as found ({why})." if left else ""))


def save_stls(placed, single, out_dir, report, log):
    """Record dimensions after scaling. Only the separate parts go into the 3MF."""
    report["assembly_size_mm"] = assembly_size(placed)
    log("3MF size (X × Y × Z): " + " × ".join(f"{v:.1f}" for v in report["assembly_size_mm"]) + " mm")
    for name, mesh in [*placed.items(), ("all_parts", single)]:
        if mesh is None:
            continue
        filename = name + ".stl"
        path = Path(out_dir) / filename
        mesh.export(str(path))
        # Binary STL has an 80-byte header. Keep all triangle records untouched.
        bridges = report.get("bridge_materials", [])
        if bridges:
            warning = "Artificial " + "/".join(bridges) + " bridges may hide gaps. Check report.json"
            with path.open("r+b") as stream:
                stream.write(warning.encode("ascii").ljust(80))
        info = {"file": filename, **mesh_report(mesh)}
        if left_out_pieces(mesh):
            info["small_pieces_left_out"] = left_out_pieces(mesh)
        if name == "all_parts":
            report["single_colour"] = info
        else:
            report["parts"][name] = info
        log(f"Saved {filename} ({info['triangles']:,} triangles)")
    report["print_warnings"] = print_warnings(report)
    if left_out_note(placed):
        report["print_warnings"].append(left_out_note(placed))
    if report.get("bridge_materials"):
        report["print_warnings"].insert(0, report["repair_note"])
    for warning in report["print_warnings"]:
        log("Warning: " + warning)


def place_for_printing(meshes: dict, scale: float = 1.0) -> dict:
    """Scale every part together and move them as one so the lowest point sits on
    the print bed (z=0), centerd on x/y. Parts keep their positions relative to
    each other, so a two-color print lines up in the slicer."""
    live = {k: m.copy() for k, m in meshes.items() if m is not None}
    if not live:
        return {}
    for m in live.values():
        m.apply_scale(scale)
    lo, hi = assembly_bounds(live)
    shift = np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    for m in live.values():
        m.apply_translation(shift)
    return live
