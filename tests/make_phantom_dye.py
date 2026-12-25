"""Made-up bodies with IV contrast dye in the organs, on top of make_phantom_real.py: kidneys,
spleen, liver, pancreas, thyroid and arteries that take up the dye, and chest muscle brightened
beside a dye-filled arm vein. Dye can make them as bright as bone or as cartilage.

PHASES holds how bright each of them gets (HU) at the times a scan is made after the dye goes in.
build(phase=..., ...) returns (volume, truth, organs): truth as in make_phantom_real.py, organs a
label volume (ORGANS). Options:
  touch      the left kidney lies against rib 11 and the right one against the spine;
  cut        the kidneys are cut by the first slice of the scan;
  soft_bone  old, soft bone: shells about 250 HU around marrow of about 150;
  dye        False: the same body without dye (organs of 30 to 60 HU);
  belly      only the part below the lungs' bases, so no heart and hardly any lung is seen.
"""
import numpy as np
from scipy import ndimage as ndi

import make_phantom_real as R

ORGANS = {"kidneys": 1, "spleen": 2, "liver": 3, "thyroid": 4, "arteries": 5, "muscle": 6, "pancreas": 7}
SPACING = (R.SZ, R.SY, R.SX)
#             blood kidney's rim, middle  spleen liver thyroid muscle pancreas
PHASES = {
    "early":  (420, 230, 130, 150, 75, 200, 105, 130),    # arteries full, organs just filling
    "late":   (190, 215, 200, 125, 112, 150, 65, 110),    # everything evenly lit
    "strong": (600, 330, 220, 190, 95, 260, 110, 170),    # much dye, or a low tube voltage
    "weak":   (260, 165, 110, 115, 80, 140, 60, 95),
}
PLAIN = (45, 32, 28, 48, 58, 100, 50, 38)


def _ball(X, Y, Z, c, r):
    return ((X - c[0]) / r[0]) ** 2 + ((Y - c[1]) / r[1]) ** 2 + ((Z - c[2]) / r[2]) ** 2 <= 1


def build(phase="early", seed=0, noise_sd=18.0, touch=False, cut=False, soft_bone=False, dye=True, belly=False):
    blood, k_rim, k_mid, spleen, liver, thyroid, muscle, pancreas = PHASES[phase] if dye else PLAIN
    vol, truth = R.build(seed=seed, noise_sd=0.0, return_truth=True, real_problems=True, contrast=dye)
    organs = np.zeros(vol.shape, np.uint8)
    z = np.arange(R.NZ) * R.SZ
    y = (np.arange(R.NY) - R.NY / 2) * R.SY
    x = (np.arange(R.NX) - R.NX / 2) * R.SX
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij", sparse=True)
    solid = np.isin(truth, (1, 2, 3, 4, 5))
    room = ~ndi.binary_dilation(solid, iterations=1) if not touch else ~solid
    soft = (vol > -60) & (vol < 90)                       # muscle and organs: not fat, lung or bone
    hu = np.zeros(vol.shape, np.float32)

    def put(mask, name, value):
        mask = mask & room & (organs == 0)
        organs[mask] = ORGANS[name]
        hu[mask] = value
    if dye:
        hu[truth == 10] = blood
        organs[truth == 10] = ORGANS["arteries"]
    zk = 6.0 if cut else 52.0
    for side in (-1, 1):
        ys = float(R.spine_y(zk))
        c = np.array([side * (50.0 if touch and side < 0 else 62.0), ys + (22.0 if touch else 6.0), zk])
        whole = _ball(X, Y, Z, c, (27, 24, 48))
        put(whole & _ball(X, Y, Z, c, (15, 12, 34)), "kidneys", k_mid)
        put(whole, "kidneys", k_rim)
    put(_ball(X, Y, Z, (100, 25, 105), (28, 42, 42)) & soft, "spleen", spleen)
    put(_ball(X, Y, Z, (20, -20, 78), (50, 12, 14)) & soft, "pancreas", pancreas)
    was_liver = np.abs(vol - 58) < 6
    put(was_liver & (X < 50), "liver", liver)
    for side in (-1, 1):
        put(_ball(X, Y, Z, (side * 14.0, -52, R.Z_T1 + 8), (9, 11, 22)), "thyroid", thyroid)
        arm = _ball(X, Y, Z, (side * 95.0, -62, R.Z_T1 - 55), (42, 20, 26)) & soft
        put(arm, "muscle", muscle if side < 0 else 50)    # brightened beside the vein the dye went in through
    if dye:
        # arteries: to the kidneys, spleen and liver, and up the neck
        ao = np.array([float(R.spine_x(60, 0)) + 16, float(R.spine_y(60)) - 20, 66.0])
        lines = [np.stack([ao, [62.0 * s, float(R.spine_y(52)) + 0, 58.0]]) for s in (-1, 1)]
        lines += [np.stack([ao + [0, -4, 20], [92, 10, 100]]), np.stack([ao + [0, -4, 24], [-60, -10, 95]])]
        lines += [np.stack([[s * 24.0, -44, R.Z_T1 - 20], [s * 26.0, -40, R.Z_T1 + 19]]) for s in (-1, 1)]
        tubes = np.zeros(vol.shape, bool)
        for p in lines:
            R.paint_balls(tubes, R.resample(np.asarray(p, float), 1.0), 3.0)
        organs[tubes & ~solid] = 0
        put(tubes & (vol > -400), "arteries", blood)
    if soft_bone:
        b = np.isin(truth, (1, 3)) & (vol > 60)
        # shells from about 600 down to 250, marrow about 150
        vol[b] = np.where(vol[b] > 300, 250 + 0.05 * (vol[b] - 300), np.maximum(vol[b] * 0.25 + 115, 60))
    w = ndi.gaussian_filter((organs > 0).astype(np.float32), [0.6 / s for s in SPACING])
    mean = ndi.gaussian_filter(hu, [0.6 / s for s in SPACING]) / np.maximum(w, 1e-3)
    keep = ndi.gaussian_filter(solid.astype(np.float32), [0.6 / s for s in SPACING]) > 0.5
    vol = np.where(keep, vol, vol * (1 - w) + mean * w).astype(np.float32)
    rng = np.random.default_rng(seed + 100)
    noise = ndi.gaussian_filter(rng.normal(0, 1, vol.shape).astype(np.float32), 0.8)
    vol += noise * (noise_sd / noise.std())
    if belly:
        top = int(115 / R.SZ)
        return vol[:top], truth[:top], organs[:top]
    return vol, truth, organs
