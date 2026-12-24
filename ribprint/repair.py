"""Fixing holes and gaps before the model is printed.

Real scans have thin or faint spots: a rib whose edge blurs below the bone cutoff,
or cartilage that fades for a few millimeters. Thresholds then leave a break, and
the printed rib or cartilage comes out in pieces. Here we look for two pieces whose
ends are close together, check that the tissue between them is brighter than
muscle (so it is probably faint bone or cartilage, not a real space between
ribs), and bridge the gap with a tube of matching thickness. Only bone is ever bridged:
the same gaps in cartilage are listed and left open, as a gap there can be the very
thing a slipping-rib patient needs to see.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .stopping import check, ndi


def _surface_points(mask_piece: np.ndarray, offset, spacing) -> np.ndarray:
    surf = mask_piece & ~ndi.binary_erosion(mask_piece)
    return (np.argwhere(surf) + offset) * np.array(spacing)


def _paint_segment(mask, p0, p1, radius_mm, spacing):
    """Fill a tube from p0 to p1 (mm, z/y/x) of the given radius."""
    sp = np.array(spacing)
    lo = np.maximum(np.floor((np.minimum(p0, p1) - radius_mm) / sp).astype(int), 0)
    hi = np.minimum(np.ceil((np.maximum(p0, p1) + radius_mm) / sp).astype(int) + 1, mask.shape)
    zz, yy, xx = np.meshgrid(*[np.arange(lo[i], hi[i]) * sp[i] for i in range(3)], indexing="ij")
    pts = np.stack([zz, yy, xx], -1)
    d = p1 - p0
    t = np.clip(((pts - p0) @ d) / max(d @ d, 1e-9), 0, 1)
    dist = np.linalg.norm(pts - (p0 + t[..., None] * d), axis=-1)
    mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= dist <= radius_mm


def _line_hu(hu_s, p0, p1, spacing, n=25):
    t = np.linspace(0.2, 0.8, n)[:, None]        # middle of the gap only
    pts = (p0 + t * (p1 - p0)) / np.array(spacing)
    return ndi.map_coordinates(hu_s, pts.T, order=1)


def _faces_gap(pts_mm: np.ndarray, p_end: np.ndarray, toward: np.ndarray,
               reach_mm: float = 10.0, min_cos: float = 0.6) -> bool:
    """True if the piece around p_end is a rod or tube whose END points along
    `toward`: its local direction lines up with the gap and the piece lies behind
    p_end. Broken rods get rejoined end to end, but neighboring ribs or cartilages
    that just run close and side by side don't get tied together."""
    near = pts_mm[np.linalg.norm(pts_mm - p_end, axis=1) <= reach_mm]
    if len(near) < 8:
        return True                        # tiny piece: no direction to judge
    c = near - near.mean(0)
    _, sv, vt = np.linalg.svd(c, full_matrices=False)
    if sv[0] < 1.5 * sv[1]:
        return True                        # blob-shaped: no clear direction
    axis = vt[0]
    if abs(float(axis @ toward)) < min_cos:
        return False
    return float(((near - p_end) @ toward).mean()) < 0   # the piece is behind its end


def bridge_gaps(bone: np.ndarray, hu_s: np.ndarray, spacing, max_gap_mm: float,
                min_gap_hu: float) -> tuple[np.ndarray, list]:
    """Join pieces of bone across short gaps of brighter-than-muscle tissue.
    Returns (new_mask, list of bridges made)."""
    lab, gaps = _find_gaps(bone, hu_s, spacing, max_gap_mm, min_gap_hu)
    if not gaps:
        return bone.copy(), []

    def radius_at(i, p_mm, reach_mm=12.0):
        """How thick piece i is near point p (mm): the bridge gets the same thickness."""
        c = np.round(p_mm / np.array(spacing)).astype(int)
        r = np.ceil(reach_mm / np.array(spacing)).astype(int)
        win = tuple(slice(max(int(c[a] - r[a]), 0), int(c[a] + r[a] + 1)) for a in range(3))
        local = np.pad(lab[win] == i, 1)
        if not local.any():
            return 1.0
        d = ndi.distance_transform_edt(local, sampling=spacing)
        return float(np.clip(np.percentile(d[local], 90), 1.0, 6.0))
    out = bone.copy()
    for _mark, ia, ib, p0, p1 in gaps:
        _paint_segment(out, p0, p1, min(radius_at(ia, p0), radius_at(ib, p1)), spacing)
    return out, [g[0] for g in gaps]


def open_gaps(cart: np.ndarray, hu_s: np.ndarray, spacing, max_gap_mm: float,
              min_gap_hu: float, bone: np.ndarray) -> list:
    """The short gaps in the cartilage, and between cartilage and bone, with
    brighter-than-muscle tissue in them: places to check on the slices. Each can be a
    real separation, or cartilage too faint to be found. Those with a dark stretch in
    them ("dark_span_mm"), more like a real separation, come first."""
    _lab, gaps = _find_gaps(cart, hu_s, spacing, max_gap_mm, min_gap_hu, other=bone)
    return sorted((g[0] for g in gaps), key=lambda mark: "dark_span_mm" not in mark)


def _find_gaps(mask: np.ndarray, hu_s: np.ndarray, spacing, max_gap_mm: float,
               min_gap_hu: float, other: np.ndarray | None = None,
               min_piece_ml: float = 0.02) -> tuple[np.ndarray, list]:
    """Short gaps between two pieces of `mask`, end to end. If `other` is given (bone, when
    looking at cartilage), gaps between a piece and that count too.
    Returns (the numbered pieces, [(facts about the gap, piece, other piece, from, to)]),
    the two points in mm. Pieces of `other` have negative numbers."""
    lab, n = ndi.label(mask)
    if n == 0:
        return lab, []
    vox_ml = np.prod(spacing) / 1000.0
    objs = ndi.find_objects(lab)
    pieces = []
    for i, sl in enumerate(objs, start=1):
        piece = lab[sl] == i
        if piece.sum() * vox_ml < min_piece_ml:
            continue
        off = np.array([s.start for s in sl])
        pts = _surface_points(piece, off, spacing)
        pieces.append((i, pts, cKDTree(pts)))
    targets = list(pieces)
    if other is not None and other.any():
        olab, on = ndi.label(other)
        for j, sl in enumerate(ndi.find_objects(olab), start=1):
            piece = olab[sl] == j
            off = np.array([s.start for s in sl])
            pts = _surface_points(piece, off, spacing)
            targets.append((-j, pts, cKDTree(pts)))

    # A piece already touching bone only has gaps to other cartilage, never to a
    # second bone (that is the space to the neighboring rib).
    touching = set()
    if other is not None and other.any():
        near_other = ndi.binary_dilation(other)
        touching = set(np.unique(lab[near_other & mask]).tolist()) - {0}
    gaps = []

    def add(ia, ib, p0, p1, profile, gap):
        mark = {"gap_mm": round(gap, 1), "to": "bone" if ib < 0 or other is None else "cartilage",
                "from_voxel": [int(round(v)) for v in (p0 / np.array(spacing))],
                "to_voxel": [int(round(v)) for v in (p1 / np.array(spacing))]}
        if other is not None:
            mark["median_hu"] = round(float(np.median(profile)), 1)
            # The sampled middle 60% can have bright shoulders on both sides
            # of a dark notch. Count a continuous millimeter, not one low sample.
            dark = np.r_[False, profile < min_gap_hu - 10, False]
            starts, ends = np.flatnonzero(dark[1:] != dark[:-1]).reshape(-1, 2).T
            width = max(ends - starts - 1, default=0) * (0.6 * gap / (len(profile) - 1))
            if width >= 1.0:
                mark["dark_span_mm"] = round(float(width), 1)
        gaps.append((mark, ia, ib, p0, p1))

    for ia, pa, _ in pieces:
        to_bone = None           # only the gap to the nearest bone counts, not the one to the rib beside it
        for ib, pb, tb in targets:
            check()
            if ib > 0 and ib <= ia:
                continue
            if ib < 0 and ia in touching:
                continue
            d, j = tb.query(pa, k=1, distance_upper_bound=max_gap_mm)
            ok = np.isfinite(d)
            if not ok.any():
                continue
            k = int(np.argmin(np.where(ok, d, np.inf)))
            gap = float(d[k])
            p0, p1 = pa[k], pb[j[k]]
            if np.all(np.abs(p1 - p0) <= 1.01 * np.array(spacing)):
                continue                         # neighboring voxels: already touching
            profile = _line_hu(hu_s, p0, p1, spacing)
            if not np.isfinite(profile).all() or np.median(profile) < min_gap_hu:
                continue                         # muscle or fat between: a real space
            u = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-6)
            if not _faces_gap(pa, p0, u) or (ib > 0 and not _faces_gap(pb, p1, -u)):
                continue                         # side by side, not a broken end
            if ib < 0:
                if to_bone is None or gap < to_bone[-1]:
                    to_bone = (ib, p0, p1, profile, gap)
                continue
            add(ia, ib, p0, p1, profile, gap)
        if to_bone is not None:
            add(ia, *to_bone)
    return lab, gaps


def loose_pieces(cart: np.ndarray, bone: np.ndarray, spacing, touch_mm: float = 2.0) -> list:
    """Cartilage pieces still not touching bone: places to check by hand."""
    lab, n = ndi.label(cart)
    if n == 0:
        return []
    steps = max(1, int(round(touch_mm / min(spacing))))
    # only the region around the cartilage needs looking at
    idx = np.argwhere(cart)
    lo = np.maximum(idx.min(0) - steps - 1, 0)
    hi = np.minimum(idx.max(0) + steps + 2, cart.shape)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    near = ndi.binary_dilation(bone[box], iterations=steps)
    ids = np.arange(1, n + 1)
    hit = np.zeros(n + 1, bool)
    hit[np.unique(lab[box][near])] = True
    touches = hit[1:]
    objs = ndi.find_objects(lab)
    out = []
    for i in ids[~touches]:
        sl = objs[i - 1]
        m = lab[sl] == i
        c = np.array(ndi.center_of_mass(m)) + [s.start for s in sl]
        out.append({"center_voxel": [int(v) for v in c],
                    "size_ml": round(float(m.sum() * np.prod(spacing) / 1000), 2)})
    return out
