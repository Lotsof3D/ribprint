"""The scan has the last word on what the network calls cartilage.

One rule: a place stays cartilage unless a thin slice of the scan through it, at any angle, is nearer to this scan's
muscle than to its cartilage. A tear is such a dark slice, so it stays open however sure the network is. What is left
beside such a place must be thick enough to be cartilage: grain leaves threads and crumbs in a tear, and one thread
joins its two sides. Nothing is ever added. What is taken out is not proof of a tear: thin or faint cartilage can be as dark, so it is handed back
(`dim`) for the app to say so.

A dark place that separates nothing goes back (put_back): one sealed inside, or a small pit whose surroundings are one
piece. A tear reaches the surface and has two sides, so it is neither.

Tried and dropped (December 2026): lowering the line by what grain does to muscle (closed tears), bigger slices on grainy scans (no gain), comparing with cartilage nearby (no gain),
putting small dark specks back by their size alone (closed real tears)."""
from __future__ import annotations

import numpy as np

from .stopping import check, ndi

SLICE_MM = 2.4                  # radius of the thin round slices
LEAST = 10, 0.6                 # voxels of cartilage a slice needs to count, or this share of all it can have
BLUR_MM = 0.9
THREAD_MM = 3.0                 # thinner than this beside a dark place: a thread or crumb, no cartilage
BESIDE_MM = 1.5
PIT_MM3 = 120.0                 # a dark pit up to this big goes back if all within 2 voxels of it hangs together
                                # (250 closed one more of 80 cut-in tears, 120 none)
TYPICAL = 45.0, 105.0, 25.0     # muscle, cartilage and grain where a scan shows too little to measure its own
LEAST_SHIFT = 0.25              # the slider can't bring the line nearer to muscle or cartilage than this share of the way:
                                # on muscle itself, half of a tear would count as cartilage
GRAINY_HU = 45.0                # more grain than this (a sharpened "lung" or "bone" series; usual series have 15 to 35):
SOFTEN_MM = 0.9                 # its dark grains alone would pass for tears, so each slice is smoothed this much first
AROUND = 12                     # voxels of room around the cartilage


def _slices(spacing):
    """A thin round slice for each of 26 directions about 25 degrees apart: its points in mm, and how many voxels it reads."""
    fine = max(min(spacing), 0.6)
    g = np.arange(-np.ceil(SLICE_MM / fine), np.ceil(SLICE_MM / fine) + 1) * fine
    v, w = (q.ravel() for q in np.meshgrid(g, g, indexing="ij"))
    disc = np.hypot(v, w) <= SLICE_MM
    v, w = v[disc], w[disc]
    k = np.arange(26) + 0.5
    up, turn = k / 26, np.pi * (1 + 5 ** 0.5) * k
    flat = np.sqrt(1 - up ** 2)
    for n in np.stack([up, flat * np.cos(turn), flat * np.sin(turn)], 1):
        a = np.cross(n, (0.0, 1.0, 0.0) if abs(n[1]) < 0.8 else (1.0, 0.0, 0.0))
        a /= np.linalg.norm(a)
        voxels = len(v) * fine ** 2 * float((np.abs(n) * np.array(spacing)).sum()) / float(np.prod(spacing))
        yield v[:, None] * a + w[:, None] * np.cross(n, a), min(max(voxels, 1.0), len(v))


def levels(hu, cart, bone, spacing):
    """How bright this scan's own muscle and cartilage are, and its grain. None if there is too little to tell."""
    h = ndi.gaussian_filter(hu, [BLUR_MM / s for s in spacing])
    lean = (h > 5) & (h < 95) & ~ndi.binary_dilation(cart | bone, iterations=2)
    beside, core, calm = ndi.binary_dilation(cart, iterations=5) & lean, ndi.binary_erosion(cart), ndi.binary_erosion(lean, iterations=3)
    if min(beside.sum(), core.sum(), calm.sum()) < 200:
        return None
    grain = hu[calm]
    return float(np.median(h[beside])), float(np.median(h[core])), float(1.4826 * np.median(np.abs(grain - np.median(grain))))


def put_back(dark, left, spacing):
    """`dark` without the places that separate nothing in `left` (the cartilage and bone that stay)."""
    dark = dark & ~ndi.binary_fill_holes(left)
    full = np.ones((3, 3, 3), bool)
    lab, _ = ndi.label(dark, full)
    small = np.bincount(lab.ravel()) * float(np.prod(spacing)) <= PIT_MM3
    whole, _ = ndi.label(left)
    crumb = np.bincount(whole.ravel()) * float(np.prod(spacing)) < THREAD_MM ** 3      # (a loose speck is no second side)
    crumb[0] = False
    for i, s in enumerate(ndi.find_objects(lab), 1):
        if not small[i]:
            continue
        s = tuple(slice(max(a.start - 3, 0), a.stop + 3) for a in s)
        pit = lab[s] == i
        around = ndi.binary_dilation(pit, full, iterations=2) & left[s]
        around &= ~crumb[whole[s]]
        if ndi.label(around)[1] == 1:
            dark[s][pit] = False
    return dark


def dim(hu: np.ndarray, cart: np.ndarray, bone: np.ndarray, spacing, shift_hu: float = 0.0):
    """Which voxels of `cart` the scan doesn't back up, and the levels used (None if there is no cartilage). Where the
    scan shows too little to measure its own levels, TYPICAL ones are used, and "measured" is False.
    shift_hu moves the line halfway between muscle and cartilage up (stricter) or down."""
    out = np.zeros(cart.shape, bool)
    if not cart.any():
        return out, None
    box = tuple(slice(max(s.start - AROUND, 0), s.stop + AROUND) for s in ndi.find_objects(cart.astype(np.uint8))[0])
    raw, c = hu[box].astype(np.float32), cart[box]
    found, soft = levels(raw, c, bone[box], spacing), 0.0
    if found is not None and found[2] > GRAINY_HU:
        soft = SOFTEN_MM
        raw = ndi.gaussian_filter(raw, [0.0, SOFTEN_MM / spacing[1], SOFTEN_MM / spacing[2]])
        found = levels(raw, c, bone[box], spacing)
    measured = found is not None and found[1] > found[0]
    muscle, usual, grain = found if measured else TYPICAL
    most = (0.5 - LEAST_SHIFT) * (usual - muscle)
    line = (muscle + usual) / 2 + min(max(shift_hu, -most), most)
    raw = np.minimum(raw, usual + 2 * grain)        # or calcium would hide a dark slice beside it
    at, sp, shape = np.argwhere(c), np.array(spacing, float), np.array(c.shape)
    low, total, count = np.full(len(at), np.inf), np.zeros(len(at)), np.zeros(len(at))
    for points, voxels in _slices(spacing):
        check()
        least = min(LEAST[0] * len(points) / voxels, LEAST[1] * len(points))
        for i in range(0, len(at), 20000):
            k = np.round((at[i:i + 20000, None] * sp + points) / sp).astype(int)
            ok = ((k >= 0) & (k < shape)).all(-1)
            k = np.clip(k, 0, shape - 1)
            k = k[..., 0], k[..., 1], k[..., 2]
            ok &= c[k]
            n = ok.sum(1)
            mean = np.where(ok, raw[k], 0).sum(1)
            total[i:i + 20000] += mean
            count[i:i + 20000] += n
            mean /= np.maximum(n, 1)
            low[i:i + 20000] = np.minimum(low[i:i + 20000], np.where(n >= least, mean, np.inf))
    thin = ~np.isfinite(low)                        # too thin for any slice: all the cartilage around it together
    low[thin] = total[thin] / np.maximum(count[thin], 1)
    dark = np.zeros(c.shape, bool)
    dark[tuple(at[low < line].T)] = True
    left = c & ~dark
    thick = ndi.binary_opening(left | bone[box], np.ones([max(1, round(THREAD_MM / s)) for s in spacing], bool))
    dark |= left & ~thick & (ndi.distance_transform_edt(~dark, spacing) <= BESIDE_MM + 0.01)
    out[box] = put_back(dark, (c & ~dark) | bone[box], spacing)
    return out, dict(muscle_hu=muscle, cartilage_hu=usual, grain_hu=grain, line_hu=line, measured=measured, softened_mm=soft)
