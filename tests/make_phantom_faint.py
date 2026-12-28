"""Synthetic anterior chest wall. All distances in mm, arrays in LPS (z, y, x)."""
import numpy as np
from scipy import ndimage as ndi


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


def cut_band(width_mm, tilt_deg=0.0, fill=50.0, noise_sd=32.0, seed=1, spacing=(1.5, 1.5, 1.5), cart_hu=115.0,
             across_mm=(9.0, 7.5)):
    """One rib cartilage between two ribs in muscle (50 HU), cut right through at a tilt (width_mm 0: not cut).
    The grain hangs together over a few voxels, as in a CT. across_mm: half the band's height and depth.
    Returns HU, spacing and {"band", "gap", "bone"}; the band lies in the front third, where cartilage is looked for, with the cut in the
    middle of its length."""
    shape = tuple(int(round(v / s)) for v, s in zip((60.0, 66.0, 126.0), spacing))
    z, y, x = np.meshgrid(*((np.arange(n) - n // k) * s for n, s, k in zip(shape, spacing, (2, 3, 2))), indexing="ij")
    rod = (z / across_mm[0]) ** 2 + (y / across_mm[1]) ** 2 <= 1
    bone = rod & (abs(x) > 42)
    tilt = np.radians(tilt_deg)
    # (how much of each voxel the cut takes up: a cut need not begin and end where voxels do)
    cut = np.clip((width_mm / 2 - abs(np.cos(tilt) * x + np.sin(tilt) * z)) / spacing[2] + 0.5, 0, 1) if width_mm else 0 * x
    cut[~rod | bone] = 0
    hu = np.full(shape, 50.0, np.float32)
    hu[rod], hu[bone] = cart_hu, 500
    hu += cut * (fill - cart_hu)
    grain = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal(shape).astype(np.float32), 0.6)
    return hu + noise_sd * grain / grain.std(), spacing, {"band": rod & ~bone & (cut < 0.5), "gap": cut >= 0.5, "bone": bone}


def shaped_band(kind, n):
    """Harder shapes of a cartilage between two ribs, each n with its own voxels, brightness and grain (seed 8720 + n). kind: "partial" (torn
    but for a strip on one side), "touch" (two cartilages side by side that touch along a strip, nothing torn) or "slant" (torn right through
    at an angle). Returns HU, spacing and {"band": the sound cartilage, "tear": within 6 mm of where it is torn, "bone"}."""
    spacing = [(1.1, 1.3, 1.5), (2.6, 1.5, 1.25), (1.5, 1.5, 1.5), (3.5, 1.2, 1.5), (1.25, 1.5, 1.5)][n % 5]
    z, y, x = np.meshgrid(*[(np.arange(round(w / s)) - round(c / s)) * s for s, w, c in zip(spacing, (55, 60, 110), (27, 19, 55))], indexing="ij")
    bright = [85, 95, 105, 115, 130][n % 5]
    height = abs(z) - 7.8 - 0.003 * x * x if kind == "touch" else z - 3 * np.sin(x / 14)
    rod = (height / 8) ** 2 + (y / 6.4) ** 2 <= 1
    bone = rod & (abs(x) > 35)
    far = {"slant": 0.8 * x + 0.6 * y, "partial": x, "touch": x + 200}[kind]
    torn = np.clip((2 - abs(far)) / spacing[2] + 0.5, 0, 1) * rod
    if kind == "partial":
        torn *= height < 3
    hu = np.where(rod, bright, 50.0) + torn * (50 - bright)
    hu[bone] = 505
    grain = ndi.gaussian_filter(np.random.default_rng(8720 + n).normal(size=x.shape), 0.65)
    hu = (hu + grain / grain.std() * (24 if n % 10 < 5 else 34)).astype(np.float32)
    return hu, spacing, {"band": rod & ~bone & (torn < 0.1), "tear": rod & (abs(far) < 6), "bone": bone}
