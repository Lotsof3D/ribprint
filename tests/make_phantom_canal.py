"""Three made-up vertebrae with discs, a spinal canal, nerve openings and facet joints.

Each body is a thin shell round spongy bone. The back of a body has a dim patch around its
vein, as real ones do: no wall bright enough to pass for bone between the marrow and the
canal. The whole column can lean to the side and turn, so no slice shows it square.

Coordinates in mm from the middle of the column: u = up along it, v = to the side, y = back.
Made up from formulas only. Truth labels: 1 bone, 2 spongy bone, 3 disc, 4 canal, 5 nerve
opening, 6 joint gap.
"""
import numpy as np
from scipy import ndimage as ndi

PITCH, BODY, SHELL = 28.0, 22.0, 1.2        # from one vertebra to the next, a body's height, its shell
CANAL, JOINT = 8.0, 3.0                     # the canal's radius, the gap in a facet joint


def build(slice_mm=0.8, lean_deg=0.0, marrow_hu=105.0, band=False, noise_sd=10.0, seed=0,
          disc_mm=PITCH - BODY, shell_hu=480.0):
    """Returns (scan in HU, truth, spacing). band: a dark level band through the middle of each
    body, with no end plates beside it. disc_mm: how tall the discs are."""
    tall = PITCH - disc_mm
    sp = (slice_mm, 0.8, 0.8)
    n = int(48 / slice_mm)
    z, y, x = np.ogrid[-n:n + 1, -152:44, -50:51]       # the spine is in the back half, as in a body
    z, y, x = (a.astype(np.float32) * s for a, s in zip((z, y, x), sp))
    a = np.deg2rad(lean_deg)
    u, v = z * np.cos(a) + x * np.sin(a), x * np.cos(a) - z * np.sin(a)
    level = np.round(u / PITCH).clip(-1, 1)
    du = np.abs(u - level * PITCH)                      # from the middle of the nearest vertebra
    dj = np.abs(np.abs(u) - PITCH / 2)                  # from the nearest joint level
    side = np.abs(v)
    oval = np.hypot(v / 19, (y + CANAL + 15.5) / 15)
    canal = np.hypot(v, y) < CANAL
    body = (du <= tall / 2) & (oval <= 1) & ~canal
    inner = (du <= tall / 2 - SHELL) & (np.hypot(v / (19 - SHELL), (y + CANAL + 15.5) / (15 - SHELL)) <= 1) & \
        (np.hypot(v, y) >= CANAL + SHELL)
    vein = body & ~inner & (y > -CANAL - 3) & (side < 5) & (du < 7)
    disc = (dj < disc_mm / 2) & (np.abs(u) < PITCH) & (oval <= 0.95) & ~canal
    pedicle = (side >= CANAL) & (side <= CANAL + 6) & (y >= -CANAL - 5) & (y <= CANAL + 2) & (du <= 8)
    arch = (np.hypot(v, y) >= CANAL) & (side <= CANAL + 6) & (y >= 3) & (y <= CANAL + 5) & (du <= 8)
    hook = (side >= CANAL) & (side <= CANAL + 6) & (dj <= 7) & (np.abs(u) < PITCH)
    front = hook & (y >= CANAL) & (y <= CANAL + 4)
    back = hook & (y >= CANAL + 4 + JOINT) & (y <= CANAL + 9 + JOINT)
    # the front hook grows up from the vertebra below, the back one down from the one above
    up = u - np.sign(u) * PITCH / 2
    front &= up <= 4
    back &= up >= -4
    arch |= (side >= CANAL) & (side <= CANAL + 6) & (y > CANAL + 2) & (y <= CANAL + 9 + JOINT) & (du <= 7)
    joint = hook & (np.abs(up) <= 3) & (y > CANAL + 4) & (y < CANAL + 4 + JOINT)
    nerve = (np.hypot(dj, y - 1) <= 3.5) & (side >= CANAL) & (side <= CANAL + 7) & (np.abs(u) < PITCH)
    bone = (body & ~inner | pedicle | arch | front | back) & ~canal & ~joint & ~nerve
    truth = np.zeros(bone.shape, np.uint8)
    for what, k in ((disc, 3), (bone, 1), (inner & body, 2), (canal & (np.abs(u) < 42), 4), (nerve, 5), (joint, 6)):
        truth[what] = k
    hu = np.full(bone.shape, 40.0, np.float32)
    hu[canal] = 30
    hu[disc] = 90
    hu[bone] = shell_hu
    hu[vein] = marrow_hu
    hu[inner & body] = marrow_hu
    if band:
        hu[inner & body & (du > 3)] = marrow_hu + 100
    hu = ndi.gaussian_filter(hu, [0.45 / s for s in sp])
    grain = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal(hu.shape), 0.7)
    return (hu + grain * (noise_sd / grain.std())).astype(np.float32), truth, sp
