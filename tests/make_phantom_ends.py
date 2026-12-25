"""A small made-up piece of chest wall with thin slices, for the front ends of the ribs.

Three ribs a side run forward from a solid back bone and down toward a breastbone, each a
tube of thin wall round dark, fatty marrow, with its cartilage going on from its front end:
- "closed": bone all the way round, its front end too;
- "open":   no front wall at all: a cup open to its cartilage;
- "window": closed, but with a hole about 6 mm wide in its side wall.
Each kind is on both sides, at different slants. Neighboring ribs are about 5 mm apart.

Coordinates in mm: x = left, y = back, z = up; voxels 0.8 mm. Made up from formulas only.
Truth labels: 1 bone wall, 2 cartilage, 3 marrow, 4 the hole in a wall (or the missing
front wall), with the tissue there set to muscle or, at an open end, cartilage.
"""
import numpy as np
from scipy import ndimage as ndi

SP = (0.8, 0.8, 0.8)
SHAPE = (110, 130, 200)
KINDS = ("closed", "open", "window")
RADIUS, WALL = 6.0, 1.7


def ribs():
    """[(name, side, back end, front end)], in mm (z, y, x)."""
    out = []
    for side in (-1, 1):
        for i, kind in enumerate(KINDS if side < 0 else KINDS[::-1]):
            top = 72.0 - 17.0 * i
            tilt = (6.0, 10.0, 14.0)[i]
            back = np.array([top, 58.0, 80.0 + side * 66.0])
            front = np.array([top - tilt, 24.0, 80.0 + side * 36.0])
            out.append((kind, side, back, front))
    return out


def build(noise_sd=10.0, seed=0, wall_hu=420.0, slices=1):
    """Returns (scan in HU, truth, {(kind, side): that rib's whole tube}). slices > 1 averages
    that many slices into one, as a scan with thicker slices does."""
    rng = np.random.default_rng(seed)
    z, y, x = np.meshgrid(*[np.arange(n) * s for n, s in zip(SHAPE, SP)], indexing="ij", sparse=True)
    vol = np.full(SHAPE, -1000.0, np.float32)
    truth = np.zeros(SHAPE, np.uint8)
    body = (((x - 80) / 79) ** 2 + ((y - 52) / 50) ** 2 <= 1) & np.ones(SHAPE, bool)
    vol[body] = 45
    spine = (np.hypot(x - 80, y - 84) <= 11) & (z > 4) & (z < 84)
    plate = (np.abs(x - 80) <= 72) & (np.abs(y - 62) <= 3) & (z > 4) & (z < 84) & body     # holds the ribs
    breast = (np.abs(x - 80) <= 9) & (np.abs(y - 16) <= 4) & (z > 4) & (z < 84)
    solid = spine | plate | (breast & body)
    vol[solid & body] = 600
    truth[solid & body] = 1
    tubes = {}
    for kind, side, back, front in ribs():
        way = front - back
        length = float(np.linalg.norm(way))
        way = way / length
        rel = (z - back[0], y - back[1], x - back[2])
        along = sum(r * w for r, w in zip(rel, way))
        off = [r - along * w for r, w in zip(rel, way)]
        away = np.sqrt(sum(o * o for o in off))
        tube = (away <= RADIUS) & (along >= 0) & (along <= length)
        inner = (away <= RADIUS - WALL) & (along >= 5) & (along <= length - WALL)
        # the cartilage goes on straight for 14 mm and stops short of the breastbone
        cart = (away <= RADIUS - 0.4) & (along > length) & (along <= length + 14)
        hole = np.zeros(SHAPE, bool)
        if kind == "open":
            hole = (away <= RADIUS - WALL) & (along > length - WALL) & (along <= length)
        elif kind == "window":
            hole = tube & ~inner & (np.abs(along - 0.6 * length) <= 3) & (np.abs(off[2]) <= 3) & (off[0] < 0)
        vol[tube], truth[tube] = wall_hu, 1
        vol[inner], truth[inner] = -20, 3
        vol[cart & ~solid], truth[cart & ~solid] = 115, 2
        vol[hole], truth[hole] = 115 if kind == "open" else 45, 4
        tubes[(kind, side)] = tube
    vol = ndi.gaussian_filter(vol, 0.45 / SP[0])
    noise = ndi.gaussian_filter(rng.normal(0, 1, SHAPE).astype(np.float32), 0.7)
    vol += noise * (noise_sd / noise.std())
    if slices > 1:
        n = SHAPE[0] // slices * slices
        vol = vol[:n].reshape(-1, slices, *SHAPE[1:]).mean(1)
        truth = truth[slices // 2:n:slices]
        tubes = {k: t[slices // 2:n:slices] for k, t in tubes.items()}
    return vol, truth, tubes
