"""The faint rib wall on the lung (ribprint/ribtrace.py): taken where the scan shows it, never across an opening.
Synthetic only. Run: python tests/test_ribtrace.py"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ribprint import ribtrace  # noqa: E402

SP = (0.8, 0.8, 0.8)


def phantom(opening=None, wall=250.0, seed=1):
    """A chest wall on the lung with a rib in it. The rib's side on the lung is one voxel thick.
    Returns (scan, filled bone, bone seen, the thin wall, the opening in it)."""
    z, y, x = np.ogrid[-50:50, -60:40, -80:80]
    box = (np.abs(z) <= 9) & (y > -12) & (y <= 0) & (np.abs(x) <= 30)
    inner = (np.abs(z) <= 7) & (y > -10) & (y <= -1) & (np.abs(x) <= 28)
    thin = (np.abs(z) <= 7) & (y == 0) & (np.abs(x) <= 28)
    if opening is None:
        hole = np.zeros_like(thin)
    elif opening == "crack":
        hole = thin & (x >= 0) & (x < 2)
    else:
        hole = thin & (np.hypot(z * 0.8, x * 0.8) <= opening / 2)
    raw = np.where(y > 0, -870.0, 45.0) + np.zeros(box.shape)
    raw[box] = 450.0
    raw[inner] = -20.0
    raw[thin] = wall
    raw[hole] = 45.0
    grain = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal(raw.shape), 0.7)
    hu = ndi.gaussian_filter(raw, 0.5 / 0.8) + grain * (12 / grain.std())
    return hu.astype(np.float32), box, box & ~inner & ~thin, thin, hole


def taken(hu, bone, seen, exclude=None):
    none = np.zeros_like(bone)
    return ribtrace.seen_walls(hu, bone, seen, bone & ~seen, none if exclude is None else exclude, SP)


def test_faint_wall_on_the_lung():
    hu, bone, seen, thin, _ = phantom()
    walls = taken(hu, bone, seen)
    assert not (walls & ~(bone & ~seen)).any(), "it may only mark filled bone"
    share = walls[thin].mean()
    assert share > 0.5, f"only {share:.0%} of a plain thin wall was found"
    near = np.zeros_like(bone)
    near[:, :, :80] = True
    assert not (taken(hu, bone, seen, near) & near).any(), "a wall was drawn where it must not look"


def test_openings_stay_open():
    for opening in (2, 3, 4, 8, "crack"):
        hu, bone, seen, thin, hole = phantom(opening)
        walls = taken(hu, bone, seen)
        assert walls[hole].mean() <= 0.05, f"opening {opening}: {walls[hole].mean():.0%} of it was closed"
        assert walls[thin & ~hole].mean() > 0.3, f"opening {opening}: the wall round it was lost"


def test_soft_tissue_alone_is_no_wall():
    # a plug of muscle all along the rib instead of its wall
    hu, bone, seen, thin, _ = phantom(wall=45.0)
    share = taken(hu, bone, seen)[thin].mean()
    assert share <= 0.02, f"{share:.0%} of a wall was drawn where there is none"


def test_odd_scans_change_nothing_and_never_stop_the_search():
    """Too few slices, no lung, a lung that lies flat in the slices, no soft tissue, nothing missing: no
    calibration is possible, so nothing is marked. A search must not end in an error over it."""
    hu, bone, seen, _, _ = phantom()
    quiet = np.full_like(hu, 45.0)
    flat = quiet.copy()
    flat[:50] = -870.0                                       # every lung edge lies in a slice
    for name, scan in (("no lung", quiet), ("flat lung", flat), ("only air", np.full_like(hu, -1000.0)),
                       ("only lung round it", np.where(bone, hu, -870.0).astype(np.float32))):
        assert not taken(scan, bone, seen).any(), name
    for n in (1, 2, 5, 12):
        part = slice(50 - n // 2, 50 - n // 2 + n)
        taken(hu[part], bone[part], seen[part])
    assert not taken(hu, bone, bone).any() and not taken(hu, np.zeros_like(bone), np.zeros_like(bone)).any()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print("ok", name)
