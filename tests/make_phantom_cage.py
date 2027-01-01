"""A made-up rib cage as labels only, for tests that need the finished model and not the search: the ribs,
cartilage, breastbone and spine of make_phantom_real.py on a coarser grid, in a second or two.

build() returns (labels, spacing, which): labels as the app has them (1 bone, 2 cartilage, 3 discs, 7 the spinal
canal, filled in), spacing (z, y, x) in mm, and which rib each voxel is on (1 to 12 on the left, 101 to 112 on the right, 0 elsewhere)."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import make_phantom_real as R  # noqa: E402

STEP = 2.0


def build(step=STEP):
    z = np.arange(0.0, 345.0, step)
    y = np.arange(-116.0, 116.0, step)
    x = np.arange(-150.0, 150.0, step) + 0.5 * step
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    labels, which = np.zeros(Z.shape, np.uint8), np.zeros(Z.shape, np.uint8)

    def tube(path, thick):
        """Within half of `thick` of this path, and taller than that by two thirds, as ribs are."""
        path = R.resample(np.asarray(path, float), 1.0)
        box = tuple(slice(max(int((path[:, k].min() - thick - at[0]) / step), 0), int((path[:, k].max() + thick - at[0]) / step) + 2)
                    for k, at in ((2, z), (1, y), (0, x)))
        near = np.stack([X[box], Y[box], 0.6 * Z[box]], -1)
        on = np.zeros(Z.shape, bool)
        on[box] = cKDTree(path * (1, 1, 0.6)).query(near, distance_upper_bound=thick / 2)[0] <= thick / 2
        return on

    spine, canal = np.zeros(Z.shape, bool), np.zeros(Z.shape, bool)
    for lev in range(15):                                          # T1 to L3, and the disc under each
        zc = R.Z_T1 - lev * R.LEVEL - 2 if lev < 12 else R.Z_T1 - 11 * R.LEVEL - 2 - (lev - 11) * 34
        tall, disc = (19, 5) if lev < 12 else (26, 8)
        wide, back = 14 + 6 * min(lev, 11) / 11 + (3 if lev >= 12 else 0), R.spine_y(zc)
        round_ = X ** 2 + ((Y - back) / 0.85) ** 2 <= wide ** 2
        slab, hole = np.abs(Z - zc) <= tall / 2, (np.abs(X) < 7) & (np.abs(Y - back - wide - 9) < 7)
        spine |= slab & (round_ | ((np.abs(X) <= 13) & (Y > back) & (Y < back + wide + 22) & ~hole))
        canal |= hole & (Z <= zc + tall / 2) & (Z >= zc - tall / 2 - disc)
        spine |= (np.abs(Z - zc) <= 5) & (np.abs(X) <= (38 if lev < 12 else 0)) & (np.abs(Y - back - wide - 10) <= 5) & ~hole
        labels[round_ & (Z < zc - tall / 2) & (Z >= zc - tall / 2 - disc)] = 3
    for i in range(1, 13):
        for side, first in ((1, 0), (-1, 100)):
            path = R.rib_path(i, side, 0.0)
            end = path[-1]
            if i <= 7:                                             # to the breastbone, or to the cartilage above
                up = end[2] + R.CART_UP[i - 1]
                to = np.array([side * (16 if i > 1 else 22), R.sternum_y(up) + 3, up])
            elif i <= 10:
                to = above + np.array([0, 0, -5.0])
            else:
                to = end + 12 * (end - path[-8]) / np.linalg.norm(end - path[-8])
            gristle = R.bezier(end, (end + to) / 2 + [side * 8, -6, 0], to)
            above = gristle[int(len(gristle) * 0.55)]
            labels[tube(gristle, 8.0)] = 2
            on = tube(path, 7.5)
            labels[on] = 1
            which[on & (which == 0)] = first + i
    flat = np.abs(Y - R.sternum_y(Z)) <= 5
    top = R.Z_T1 - R.DROP[0]
    labels[flat & (np.abs(X) <= np.where(Z > top - 45, 24, 17)) & (Z < top + 12) & (Z > R.Z_T1 - 6.6 * R.LEVEL - 45)] = 1
    labels[spine] = 1
    labels[canal & (labels == 0)] = 7
    which[labels != 1] = 0
    return labels, (step, step, step), which
