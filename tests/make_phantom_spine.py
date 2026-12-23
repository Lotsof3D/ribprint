"""A fake thin-slice CT of a spine (0.8 mm voxels, like a real thin-slice chest
scan), for testing how vertebrae and the discs between them are found.

From the bottom up: two tall vertebrae with thick discs (lower back), then upper-back
vertebrae whose discs get thinner, tilt (a hunched upper back), and include:
- a vertebra whose spongy middle is as dark as a disc (thin, fatty bone, common in
  older adults), with no end plates around that dark middle: it must not pass for a
  disc, or the vertebra looks split in two;
- a disc 2.4 mm thin and one squashed to 1.6 mm: too thin to show as a gap once the
  scan is blurred, but still a dark line between two bright end plates;
- two vertebrae joined with no disc at all (fused): no joint may be made up there.

Each vertebra has a hard shell (end plates and wall) around spongy bone, an arch
behind it round the spinal canal, and a spinous process; the upper ones have short
ribs coming off each side. Muscle and fat around,
CT blur and grainy noise on top.

Coordinates in mm, LPS: x = patient left, y = posterior, z = up.
Labels in the truth volume: 10 + n for vertebra n (1 at the bottom), 2 disc,
3 the dark middle of the dark vertebra (bone).
"""
import numpy as np
from scipy import ndimage as ndi

SZ = SY = SX = 0.8
NZ, NY, NX = 300, 175, 175
RAD = 18.0                    # vertebral body radius (side to side; 0.85 of it front to back)
# (bottom, top) of each vertebral body in mm at the middle of the body, and the disc above
# it: (thickness mm, tilt in degrees, front up). Thickness 0 = joined with no disc (fused).
VERTEBRAE = [(8.0, 34.0), (43.0, 69.0), (77.0, 101.0), (106.0, 126.0), (129.0, 148.0),
             (150.4, 169.0), (170.6, 189.0), (189.0, 207.0), (209.4, 236.0)]
DISCS = [(9.0, 0.0), (8.0, 0.0), (5.0, 5.0), (3.0, 12.0), (2.4, 18.0), (1.6, 18.0), (0.0, 18.0), (2.4, 20.0)]
DARK = 3                      # vertebra number (from 1) with the disc-dark spongy middle


def joint_heights():
    """Height (mm) of the middle of each joint at the middle of the body: (z, thickness, tilt)."""
    out = []
    for (lo, hi), (nxt, _), (d, tilt) in zip(VERTEBRAE, VERTEBRAE[1:], DISCS):
        out.append(((hi + nxt) / 2, d, tilt))
    return out


def build(seed=0, noise_sd=30.0, return_truth=False):
    rng = np.random.default_rng(seed)
    z = np.arange(NZ) * SZ
    y = (np.arange(NY) - NY / 2) * SY
    x = (np.arange(NX) - NX / 2) * SX
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    vol = np.full((NZ, NY, NX), -1000.0, np.float32)
    truth = np.zeros(vol.shape, np.uint8)
    body = (X / 65) ** 2 + ((Y - 10) / 55) ** 2 <= 1
    vol[body] = -100                                  # fat
    vol[(X / 60) ** 2 + ((Y - 10) / 50) ** 2 <= 1] = 40   # muscle
    yc = -8.0                                         # middle of the vertebral bodies
    in_body = (X ** 2 + ((Y - yc) / 0.85) ** 2) <= RAD ** 2
    # the joints as tilted planes: z of joint k at (y) = zk + tan(tilt) * (yc - y) (front up)
    joints = joint_heights()

    def plane(k):
        zk, _d, tilt = joints[k]
        return zk + np.tan(np.radians(tilt)) * (yc - Y)

    spine = np.zeros(vol.shape, bool)
    which = np.zeros(vol.shape, np.uint8)
    disc = np.zeros(vol.shape, bool)
    shell = np.zeros(vol.shape, bool)
    for n, (lo, hi) in enumerate(VERTEBRAE, start=1):
        # between the joint below (or its own bottom) and the joint above (or its own top)
        below = plane(n - 2) + joints[n - 2][1] / 2 if n > 1 else np.full(Z.shape, lo)
        above = plane(n - 1) - joints[n - 1][1] / 2 if n <= len(joints) else np.full(Z.shape, hi)
        if n > 1 and joints[n - 2][1] == 0:
            below = plane(n - 2)
        if n <= len(joints) and joints[n - 1][1] == 0:
            above = plane(n - 1)
        vb = in_body & (Z >= below) & (Z < above)
        spine |= vb
        which[vb] = n
        # hard shell: end plates (1.2 mm) and the outer wall (1 mm)
        shell |= vb & ((Z < below + 1.2) | (Z >= above - 1.2)
                       | ((X ** 2 + ((Y - yc) / 0.85) ** 2) > (RAD - 1.0) ** 2))
        if n > 1 and joints[n - 2][1] == 0:
            shell &= ~(vb & (Z < below + 1.2))         # fused: no end plates at that joint
        if n <= len(joints) and joints[n - 1][1] == 0:
            shell &= ~(vb & (Z >= above - 1.2))
        # the arch round the canal, and the spinous process (in the vertebra's own height)
        mid = (lo + hi) / 2
        slab = np.abs(Z - mid) <= (hi - lo) / 2 - 2.0
        cy = yc + RAD * 0.85 + 9
        ring = slab & ((X ** 2 + (Y - cy) ** 2) <= 12 ** 2) & ((X ** 2 + (Y - cy) ** 2) > 7.5 ** 2)
        proc = (np.abs(Z - (mid - 3)) <= 4) & (np.abs(X) <= 3.5) & (Y > cy + 10) & (Y < cy + 34)
        # short ribs off each side of the upper-back vertebrae (so the spine has bones to be told from)
        if n >= 3:
            rib = (np.hypot(Z - mid, Y - cy) <= 4.0) & (np.abs(X) >= 10) & (np.abs(X) <= 58)
            proc |= rib
        arch = (ring | proc) & ~vb
        spine |= arch
        which[arch] = n
    for k, (zk, d, tilt) in enumerate(joints):
        if d > 0:
            pk = plane(k)
            disc |= in_body & (np.abs(Z - pk) <= d / 2) & ~spine
    vol[disc] = 90
    vol[spine] = 220                                  # spongy bone
    dark = (which == DARK) & in_body & ~shell
    lo, hi = VERTEBRAE[DARK - 1]
    dark &= np.abs(Z - (lo + hi) / 2) <= 3.5          # a flat band in its middle, well away from the end plates
    vol[dark] = 95                                    # as dark as a disc
    arch_shell = spine & ~ndi.binary_erosion(spine, np.ones((3, 3, 3), bool))
    vol[shell | (arch_shell & ~in_body)] = 650
    vol[(Y > yc + RAD * 0.85 + 1.5) & ((X ** 2 + (Y - (yc + RAD * 0.85 + 9)) ** 2) <= 7.5 ** 2) & body] = 15
    vol[spine] = np.where(shell[spine] | (arch_shell & ~in_body)[spine], 650, vol[spine])
    vol[dark] = 95
    # CT blur and grain
    vol = ndi.gaussian_filter(vol, 0.7 / SZ)
    vol += rng.normal(0, noise_sd, vol.shape).astype(np.float32)
    vol = ndi.gaussian_filter(vol, 0.35 / SZ)   # grain a pixel or so across, as on a real scan
    if not return_truth:
        return vol
    truth[spine] = (10 + which[spine]).astype(np.uint8)
    truth[disc] = 2
    truth[dark] = 3
    return vol, truth
