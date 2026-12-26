"""The scan has the last word on what the network calls cartilage.

One rule: a place stays cartilage unless a thin slice of the scan through it, at any angle, is nearer to this scan's
muscle than to its cartilage. A tear is such a dark slice, so it stays open however sure the network is. What is left
beside such a place must be thick enough to be cartilage: grain leaves threads and crumbs in a tear, and one thread
joins its two sides. Nothing is ever added. What is taken out is not proof of a tear: thin or faint cartilage can be as dark, so it is handed back
(`dim`) for the app to say so.

Tried and dropped (December 2026): bigger slices on grainy scans (no gain), comparing with cartilage nearby (no gain),
putting small dark specks back (closed real tears)."""
from __future__ import annotations

import numpy as np

from .stopping import check, ndi

SLICE_MM = 2.4                  # radius of the thin round slices
LEAST = 10, 0.6                 # voxels of cartilage a slice needs to count, or this share of all it can have
BLUR_MM = 0.9
THREAD_MM = 3.0                 # thinner than this beside a dark place: a thread or crumb, no cartilage
BESIDE_MM = 1.5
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


def dim(hu: np.ndarray, cart: np.ndarray, bone: np.ndarray, spacing, shift_hu: float = 0.0):
    """Which voxels of `cart` the scan doesn't back up, and the levels used; (None, None) if this scan can't tell.
    shift_hu moves the line halfway between muscle and cartilage up (stricter) or down."""
    out = np.zeros(cart.shape, bool)
    if not cart.any():
        return out, None
    box = tuple(slice(max(s.start - AROUND, 0), s.stop + AROUND) for s in ndi.find_objects(cart.astype(np.uint8))[0])
    raw, c = hu[box].astype(np.float32), cart[box]
    found = levels(raw, c, bone[box], spacing)
    if found is None or found[1] <= found[0]:
        return None, None
    muscle, usual, grain = found
    line = (muscle + usual) / 2 + shift_hu
    raw = np.minimum(raw, usual + 2 * grain)        # or calcium would hide a dark slice beside it
    at, sp, shape = np.argwhere(c), np.array(spacing, float), np.array(c.shape)
    low = np.full(len(at), np.inf)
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
            mean = np.where(ok, raw[k], 0).sum(1) / np.maximum(n, 1)
            low[i:i + 20000] = np.minimum(low[i:i + 20000], np.where(n >= least, mean, np.inf))
    dark = np.zeros(c.shape, bool)
    dark[tuple(at[low < line].T)] = True
    left = c & ~dark
    thick = ndi.binary_opening(left | bone[box], np.ones([max(1, round(THREAD_MM / s)) for s in spacing], bool))
    out[box] = dark | left & ~thick & (ndi.distance_transform_edt(~dark, spacing) <= BESIDE_MM + 0.01)
    return out, dict(muscle_hu=muscle, cartilage_hu=usual, grain_hu=grain, line_hu=line)
