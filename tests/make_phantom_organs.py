"""Small synthetic views of cartilage against an enhanced organ and around the abdomen."""
import numpy as np


def organ(slice_mm, level, noise, cartilage=130, seed=42, center=41):
    """HU, spacing and truth. Use center=36 for broad contact instead of a tangent.

    Stress case: organ(2, 90, 30, cartilage=115, center=36).
    """
    spacing = (slice_mm, 1.2, 1.2)
    z, y, x = np.ogrid[-30:30:slice_mm, 0:112:1.2, -38:38:1.2]
    hu = np.full((z.size, y.size, x.size), 43, np.float32)
    # A dome of liver directly behind the costal margin.
    liver = (z / 26)**2 + ((y - center) / 23)**2 + (x / 34)**2 <= 1
    wall = (z / 7)**2 + ((y - 15) / 5)**2 <= 1
    band = wall & (x < 14) & (x > -29)
    rib = wall & (x >= 14)
    liver &= ~(band | rib)
    hu[liver] = level
    hu[band] = cartilage
    hu[rib] = 510
    hu += noise * np.random.default_rng(seed).standard_normal(hu.shape, dtype=np.float32)
    return hu, spacing, dict(liver=liver, band=band)


def abdomen(slice_mm=2, noise=17, dip=30, seed=52, bend=2):
    """The tip sits dip mm behind the wall. Noise is raw SD before smoothing.

    Stress case: abdomen(2, 14, 30, bend=1) slopes inward along the full band.
    """
    spacing = (slice_mm, 2.0, 2.0)
    z, y, x = np.ogrid[0:156:slice_mm, 0:144:2.0, -72:72:2.0]
    hu = np.full((z.size, y.size, x.size), 40, np.float32)
    truth = {}
    lungs = ((abs(x) - 31) / 24)**2 + ((y - 88) / 39)**2 < 1
    hu[lungs & (z > 51) & (z < 147)] = -800
    # Slender enhanced vessel touching a short loop of bowel.
    vessel = x**2 + (y - 64)**2 <= 7**2
    hu[vessel & (z < 116)] = 350
    bowel = ((z - 14) / 7)**2 + ((y - 53) / 7)**2 <= 1
    truth["bowel"] = bowel & (abs(x) < 22) & ~vessel
    hu[truth["bowel"]] = 110

    # The rib ring above the abdomen, and the collar bones in front of the upper ribs.
    ring = np.hypot(x / 61, (y - 70) / 54)
    hu[(abs(ring - 1) < .085) & (abs(z - 68) < 6)] = 500
    # Posterior arcs at the first two levels. The clavicles project well
    # in front of the upper ribs, so their outline could hide those bands.
    hu[(abs(ring - 1) < .085) & (y > 46) & ((abs(z - 122) < 5) | (abs(z - 101) < 5))] = 500
    hu[((z - 144) / 6)**2 + ((y - 10) / 5)**2 + (x / 64)**4 < 1] = 510
    hu[(abs(x) < 10) & (abs(y - 44) < 8) & (z > 80) & (z < 136)] = 490
    for name, height, front in (("first", 122, 44), ("second", 101, 44),
                                ("low", 35, 16)):
        # The lower left cartilage bows inward; the right follows the wall.
        offset = 0
        if name == "low":
            offset = np.where(x > 0, dip * np.clip((50 - x) / 40, 0, 1)**bend, 0)
        tube = ((z - height) / 7)**2 + ((y - front - offset) / 5.5)**2 <= 1
        hu[tube & (abs(x) >= 50)] = 520
        band = tube & (abs(x) >= 10) & (abs(x) < 50)
        hu[band] = 124
        if name == "low":
            truth["inward"] = band & (x > 0)
            truth["low"] = band & (x < 0)
        else:
            truth[name] = band
    hu[:, :2] = -1000
    hu += noise * np.random.default_rng(seed).standard_normal(hu.shape, dtype=np.float32)
    return hu, spacing, truth
