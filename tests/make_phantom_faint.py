"""Synthetic anterior chest wall. All distances in mm, arrays in LPS (z, y, x)."""
import numpy as np


CART_HU = (60, 66, 72, 80)


def build(slice_mm=1.25, muscle_hu=50, cart_hu=CART_HU, noise_sd=12, seed=317, vessel_hu=320):
    """Return noisy HU, spacing and named truth masks. Levels run from feet to head."""
    spacing = (slice_mm, 0.86, 0.86)
    z, y, x = np.ogrid[0:20 * (len(cart_hu) + 5):slice_mm, 0:56:0.86, 0:80:0.86]
    hu = np.full((z.size, y.size, x.size), -90, np.float32)
    truth = {}

    def paint(name, mask, value):
        truth[name] = np.broadcast_to(mask, hu.shape)
        hu[truth[name]] = value

    # A shallow arc turning back towards the side. Lung behind the wall,
    # mediastinum at the medial edge and a strip of back wall beyond the lung.
    depth = y - (15 + 0.001 * x**2)
    hu[np.broadcast_to(depth > 10, hu.shape)] = -800
    hu[np.broadcast_to(((x < 10) & (depth > 10)) | (y > 51), hu.shape)] = muscle_hu
    paint("sternum", (x < 12) & (abs(depth) < 5) & (z > 22), 480)
    pec = (depth >= -13) & (depth <= -4.5)
    hu[np.broadcast_to(pec & (x >= 12), hu.shape)] = muscle_hu
    paint("bright pec", pec & (x > 22) & (x < 46) & (depth < -6), muscle_hu + 8)
    paint("streak", pec & (x >= 46) & (abs(depth + 8) < 1.5), muscle_hu + 12)
    paint("vessel", (z > 22) & ((x - 16)**2 + (depth - 7.5)**2 <= 1.5**2), vessel_hu)

    # A free lower rib ends in muscle. Above it the intercostals fill the
    # spaces between bony shafts, running up to the ends of the ribs.
    paint("floating muscle", (z < 20) & (abs(depth) < 4.5) & (x >= 12), muscle_hu)
    paint("floating rib", (x >= 55) & ((depth / 4)**2 + ((z - 10) / 6)**2 <= 1), 520)
    truth["floating muscle"] = truth["floating muscle"] & ~truth["floating rib"]
    paint("intercostal", (z >= 20) & (x >= 48) & (abs(depth) < 4), muscle_hu + 10)
    levels = [("fat gap", 80), ("lower", 98)]
    levels += [(f"faint {i}", value) for i, value in enumerate(cart_hu)]
    levels += [("upper", 96), ("muscle gap", 80)]
    for i, (name, value) in enumerate(levels):
        height = z - (30 + 20 * i)
        section = (depth / 4.5)**2 + (height / 6.5)**2 <= 1
        rib = section & (x >= 55)
        paint(name + " rib", rib, 520)
        truth["intercostal"] = truth["intercostal"] & ~section
        band = section & (x >= 12) & (x < 55)
        if name.endswith("gap"):
            # Four columns (3.44 mm) through the full cross-section.
            gap = abs(x - 33.11) < 1.72
            paint(name, band & gap, -90 if name == "fat gap" else muscle_hu)
            paint(name + " medial", band & ~gap & (x < 33.11), value)
            paint(name + " lateral", band & ~gap & (x > 33.11), value)
            # Brighter ends make the two sides easier to see independently.
            hu[band & ((x < 25) | (x > 42))] = 100
        else:
            paint(name, band, value)

    rng = np.random.default_rng(seed)
    hu += noise_sd * rng.standard_normal(hu.shape, dtype=np.float32)
    return hu, spacing, truth
