"""Faint rib cartilage, followed from the end of its rib.

In some people rib cartilage is hardly brighter than muscle (about 65-75 HU next to 50), so no
fixed cut-off tells the two apart. A person still sees it at once: a band that goes on from the
end of a rib and stands out from what lies around it. This looks for just that. The bar is set
from the scan's own muscle, the grain is averaged out along the band (never across it, which would
smear a thin band into the muscle beside it), and only what the scan shows counts: where the
band stops, the cartilage stops."""
from __future__ import annotations

from functools import cache
from itertools import groupby

import numpy as np

from .segment import ndi      # scipy.ndimage on several cores
from .stopping import check

BLUR_MM = 0.9                 # light blur, over lean tissue only (no bone, no fat)
FIND_MM = 1.6                 # a stronger one, only to find where bands start
# bars above the scan's muscle: a band counts at the lowest one at which it has come apart from the muscle around it
STEPS_HU = (9.0, 12.0, 15.0, 19.0, 24.0, 30.0, 40.0, 52.0, 66.0)
MIN_ML = 0.15
MAX_GRAIN_HU = 10.0           # more grain than this left after the light blur hides so small a difference
FREE_MM = 15.0                # a band that ends free is at least this long: a shorter stub looks just like muscle
RIB_AHEAD = 0.75              # drawn on for 22 mm, a band stays inside its rib for at least this share...
RIB_ACROSS_MM2 = 330.0        # ...and the bone there is no wider than a rib (the breastbone is)


def lean_blur(hu, lean, spacing, mm=BLUR_MM):
    """hu blurred over the voxels in `lean` only. Returns (blurred, weight)."""
    sig = [mm / v for v in spacing]
    weight = ndi.gaussian_filter(lean.astype(np.float32), sig)
    total = ndi.gaussian_filter(np.where(lean, hu, 0).astype(np.float32), sig)
    return total, weight


def muscle_level(img, where):
    """The most common brightness of lean tissue, or None where there is too little of it."""
    v = img[where]
    v = v[(v > 15) & (v < 120)]
    if v.size < 1000:
        return None
    n, edges = np.histogram(v, np.arange(15, 121))
    return float(edges[ndi.gaussian_filter1d(n.astype(float), 2).argmax()] + 0.5)


def _cone():
    """Directions within 25 degrees of +x, the middle one first."""
    out = [(1.0, 0.0, 0.0)]
    for tilt in (12.0, 25.0):
        for turn in range(0, 360, 45):
            s = np.sin(np.radians(tilt))
            out.append((np.cos(np.radians(tilt)), s * np.cos(np.radians(turn)), s * np.sin(np.radians(turn))))
    return np.array(out)


def at_rib_end(here, touch, bone, spacing):
    """Whether this piece goes on from the END of a rib, in line with it, as cartilage does:
    drawn on past the place where they meet, the piece runs into the rib and along inside it.
    Muscle that meets a rib at an angle crosses it and comes out on the other side, and muscle
    between two ribs lies along their sides. The breastbone is much wider than a rib.
    touch: where the piece meets the bone. Returns [(where, which way the piece goes), ...]."""
    sp = np.array(spacing)
    lab, n = ndi.label(touch & here, np.ones((3, 3, 3), bool))
    b, h = np.argwhere(bone) * sp, np.argwhere(here) * sp
    starts, cone = [], _cone()
    for i, o in enumerate(ndi.find_objects(lab), start=1):
        check()
        t = (np.argwhere(lab[o] == i) + [a.start for a in o]) * sp
        if len(t) * np.prod(sp) < 15.0:
            continue
        c = t.mean(0)
        far = np.linalg.norm(h - c, axis=1)
        nh = h[(far > 6.0) & (far < 20.0)]
        if len(nh) < 20:
            continue
        way = c - nh.mean(0)
        way /= max(np.linalg.norm(way), 1e-6)
        side = np.cross(way, (0.0, 1.0, 0.0) if abs(way[1]) < 0.9 else (1.0, 0.0, 0.0))
        side /= np.linalg.norm(side)
        rays = cone @ np.stack([way, side, np.cross(way, side)])
        at = c + rays[:, None] * np.arange(5.0, 23.0, 1.5)[None, :, None]
        k = np.round(at / sp).astype(int)
        inside = ((k >= 0) & (k < bone.shape)).all(-1)
        k = np.clip(k, 0, np.array(bone.shape) - 1)
        # (what lies past the edge of the scan can't be seen, so it counts neither way while half can)
        seen = inside.sum(1)
        hit = (bone[k[..., 0], k[..., 1], k[..., 2]] & inside).sum(1) / np.maximum(seen, 1) * (seen * 2 >= inside.shape[1])
        best = int(hit.argmax())
        q = b - c
        d = q @ rays[best]
        off = np.linalg.norm(q - d[:, None] * rays[best], axis=1)
        across = float(((d > 8.0) & (d < 16.0) & (off < 16.0)).sum() * np.prod(sp) / 8.0)
        if hit[best] >= RIB_AHEAD and across <= RIB_ACROSS_MM2:
            starts.append((c, -way))
    return starts


COVERED = 0.5                 # a cross-section with this much of it found already is left as it is
TIP_MM2 = 10.0                # ...and so is one with this much, about a tip 3.5 mm thick
TO_BONE_MM = 7.0              # a band is carried on to a bone this near its end
FADES = 0.35                  # a band can fade along its way, but not further than this toward muscle
SHEET_MM = 2.4                # a tear is looked for as a dark sheet: patches of this radius, at any angle
SHEET_SIGMA = 4.5, 2.5        # ...this many times further below its sides than the grain explains, and beside that
SHEET_GROWS = 2               # how many voxels "right beside" reaches
SHEET_LOOK_MM = 2.0, 3.5, 5.0, 6.5    # how far to each side the band is looked for (a wide tear: the last two)
SHEET_WIDE_MM3 = 25.0         # from this size on, the half-dark voxels around a tear go with it
SHEET_INSIDE = 0.3            # ...if this share of it lies inside the band, not at its surface
SHEET_LEAST = 10, 0.6         # voxels of the band a patch needs to be judged, or this share of all it can have
DIP_SHARE = 0.33              # ...and by at least this share of what the band stands out from muscle by
TORN_SIGMA = 3.0, 4.5         # one layer of voxels this many times the grain below both its sides (or one) is a gap
ROOT_MM = 10.0                # how far a band's end is carried on to the bone it ends at
CLEAR_GRAINS = 2.5            # a band that ends free is brighter than muscle by this many times the grain of a patch
GAP_MM = 12.0                 # past a gap up to this long, the same band is looked for again
GRID_MM, HALF = 0.7, 15       # a cross-section is a square of (2 * HALF + 1) points this far apart
STATION_MM = 1.0              # one cross-section every so often
AREA_MM2 = (14.0, 190.0)      # a rib cartilage's cross-section
EDGE_MM = 1.4                 # how far a band's edge may move out where fat or lung lies behind it
CONTRAST_HU = 7.0             # a cross-section is this much brighter than the lean tissue right around it


class _Scan:
    """What the follower reads: the scan with its noise filtered (hu) and as it is (raw), the lean tissue,
    bone (hard: with the bone left out of the model) and cartilage found already."""

    def __init__(self, hu, raw, lean, bone, hard, cart, spacing, muscle, grain):
        self.sp, self.muscle, self.grain = np.array(spacing), muscle, grain
        self.raw, self.bone, self.hard, self.cart = raw, bone, hard, cart
        self.voxels = [v for _, _, v in _patches(spacing)]
        self.lean_f = lean.astype(np.float32)
        self.hu = np.where(lean, hu, 0).astype(np.float32)
        self.plain = ndi.gaussian_filter(raw.astype(np.float32), [0.6 / v for v in spacing])
        g = np.arange(-HALF, HALF + 1) * GRID_MM
        self.v, self.w = np.meshgrid(g, g, indexing="ij")

    def plane(self, c, u):
        """Points of the square across u at c, (31, 31, 3) in mm."""
        side = np.cross(u, (0.0, 1.0, 0.0) if abs(u[1]) < 0.8 else (1.0, 0.0, 0.0))
        side /= np.linalg.norm(side)
        up = np.cross(u, side)
        return c + self.v[..., None] * side + self.w[..., None] * up

    def read(self, vol, pts, order=1):
        return ndi.map_coordinates(vol, np.moveaxis(pts / self.sp, -1, 0), order=order, mode="constant", cval=0.0)

    def section(self, c, u, reach=(-1.5, -0.5, 0.5, 1.5)):
        """(brightness, points) across u at c, averaged over a few mm along u, not across it."""
        pts = self.plane(c, u)
        num = sum(self.read(self.hu, pts + q * u) for q in reach)
        den = sum(self.read(self.lean_f, pts + q * u) for q in reach)
        num, den = ndi.gaussian_filter(num, 1.0), ndi.gaussian_filter(den, 1.0)
        return np.where(den > 0.3 * len(reach), num / np.maximum(den, 0.1), -100.0), pts

    def torn(self, pts, m, usual, way):
        """Whether the scan itself, not blurred or filtered, shows something darker than the band in this one
        layer of voxels: a gap is a gap however short. (The noise filter takes a gap one voxel wide away, and
        next to bone a blur lifts one to the brightness of cartilage.) Only what the grain can't explain."""
        def layer(far):
            k = np.unique(np.round((pts[m] + far * way) / self.sp).astype(int), axis=0)
            k = k[((k >= 0) & (k < self.raw.shape)).all(1)]
            at = tuple(k.T)
            v = self.raw[at][~self.hard[at]]
            # (where most of the layer is bone already, what is left of it lies beside the rib)
            # (the middle value: toward its end a band can lie a little beside where it was heading, with fat there)
            return (float(np.median(v)), v.size) if v.size >= max(5, 0.4 * len(k)) else (-np.inf, 0)

        here, size = layer(0.0)
        if not size or here >= usual:
            return False
        # darker than the same band a little way off, to both sides (or to one, with bone on the other). Compared
        # with those and not with `usual`: that is from the blurred scan, where the muscle around pulls it down
        sides = []
        for way_off in (-1.0, 1.0):
            near = [v for v, n in (layer(way_off * far) for far in (2.0, 3.5, 5.0)) if n]
            if near:
                sides.append(float(np.median(near)))
        # (a cross-section is several patches wide, and its grain that much lower)
        k = int(np.abs(_directions() @ way).argmax())
        sigma = TORN_SIGMA[0 if len(sides) == 2 else 1]
        least = sigma * self.grain[k] * np.sqrt(np.clip(self.voxels[k] / size, 0.25, 4.0))
        return bool(sides) and min(sides) - here > max(DIP_SHARE * (usual - self.muscle), least)

    def flag(self, mask, pts):
        k = np.round(pts / self.sp).astype(int)
        ok = ((k >= 0) & (k < mask.shape)).all(-1)
        k = np.clip(k, 0, np.array(mask.shape) - 1)
        return mask[k[..., 0], k[..., 1], k[..., 2]] & ok


def _rim(s: _Scan, m, pts):
    """Where a band borders fat or the lung, its edge lies halfway to them, not halfway to muscle: the
    blur over lean tissue takes the mixed voxels there for something darker. Only across the band,
    never along it, or it would creep into a gap."""
    plain = s.read(s.plain, pts)
    steps = int(round(EDGE_MM / GRID_MM))
    dark = ndi.binary_dilation(plain < -20, iterations=steps + 1)
    taken = s.flag(s.hard, pts) | s.flag(s.cart, pts)
    return m | (ndi.binary_dilation(m, iterations=steps) & (plain >= 0) & dark & ~taken)


def _region(img, before, muscle):
    """The part of this cross-section that is the band: at the lowest bar at which it is compact
    and stands out from the lean tissue right around it. Returns ((mask, core brightness) or
    None, what it failed on)."""
    middle = np.zeros(img.shape, bool)
    middle[HALF - 2:HALF + 3, HALF - 2:HALF + 3] = True
    last = "dark"
    for step in (8.0, 10.0, 12.0, 14.0, 17.0, 20.0, 25.0, 30.0, 38.0, 48.0, 60.0, 75.0):
        lab, n = ndi.label(img >= muscle + step)
        if not n:
            return None, last
        look = before if before is not None else middle
        hits = np.bincount(lab[look], minlength=n + 1)
        hits[0] = 0
        j = int(hits.argmax())
        if hits[j] < 0.3 * look.sum():
            return None, last
        m = ndi.binary_fill_holes(lab == j)
        area = m.sum() * GRID_MM ** 2
        if area < AREA_MM2[0]:
            return None, last if last != "dark" else "small"
        edge = m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()
        beside = 70
        if edge or area > AREA_MM2[1]:
            last = "wide"
            if before is None or step < 12.0:
                continue
            # It touches its neighbor or an organ here. A band doesn't grow much from one millimeter to
            # the next, so it is held to the shape it just had, and must still stand out on most sides.
            m = m & ndi.binary_dilation(before, iterations=1)
            m = ndi.binary_opening(m, iterations=1)
            area = m.sum() * GRID_MM ** 2
            if not AREA_MM2[0] <= area <= AREA_MM2[1]:
                continue
            beside = 50
        r = ndi.binary_dilation(m, iterations=6) & ~ndi.binary_dilation(m, iterations=2) & (img > muscle - 25)
        core = float(np.median(img[ndi.binary_erosion(m) if ndi.binary_erosion(m).any() else m]))
        if r.sum() > 0.1 * m.sum() and core - np.percentile(img[r], beside) < CONTRAST_HU:
            last = "flat"
            continue
        # its edge lies at half height: the bar found it, and may be too high or too low for it
        # (halfway to what lies right beside it: the muscle between the ribs can be brighter than most)
        beyond = max(muscle, float(np.median(img[r]))) if r.sum() > 0.1 * m.sum() else muscle
        half = max(muscle + 7.0, (core + beyond) / 2)
        if half > muscle + step:
            lab, n = ndi.label((img >= half) & m)
            if n:
                m = lab == np.bincount(lab[m & (lab > 0)]).argmax()
        elif half < muscle + step:
            near = ndi.binary_dilation(m, iterations=2)
            m = near & (img >= half)
        return (m, core), ""
    return None, last


def _stretch(s: _Scan, start, way, before=None, known=()):
    """Follow a band cross-section by cross-section from where it leaves its rib.
    Each is checked by itself. before, known: the shape and brightness of the same band ahead of a gap.
    Returns (sections [(points, mask, core)], why it ended, their middles, last direction, last shape)."""
    c, u = np.array(start, float), np.array(way, float)
    out, centers, shapes = [], [], []
    level, look = list(known), before is None
    missing = 0.0
    why = "too long"
    for _ in range(int(170 / STATION_MM)):
        check()
        img, pts = s.section(c, u)
        hard = s.flag(s.hard, pts)
        spot = before if before is not None else (np.hypot(s.v, s.w) < 3.0)
        if out and hard[spot].mean() > 0.4:
            why = "bone" if s.flag(s.bone, pts)[spot].mean() > 0.4 else "left out"
            break
        shape = before if len(shapes) < 5 else np.mean(shapes[-7:], 0) >= 0.5
        got, lost = _region(img, shape, s.muscle)
        if got is not None:
            m, core = got
            if len(shapes) >= 5:
                # nor does it widen all at once: that is the muscle or organ it lies on
                m = m & ndi.binary_dilation(shape)
            if m.sum() * GRID_MM ** 2 < AREA_MM2[0] / 2:
                got, lost = None, "small"
        if got is not None:
            # the scan itself, in this one thin section only: a gap is a gap however short
            thin = s.section(c, u, (-0.35, 0.35))[0]
            inner = ndi.binary_erosion(m) if ndi.binary_erosion(m).sum() > 8 else m
            here = float(thin[inner].mean())
            # (against the whole band so far: against its last few mm alone it would fade into muscle unnoticed)
            usual, lately = (float(np.median(v)) for v in (level, level[-12:])) if level else (core, core)
            if len(level) > 3 and here < s.muscle + max(0.5 * (lately - s.muscle), FADES * (usual - s.muscle)):
                got, lost = None, "dip"
            elif any(s.torn(pts + q * u, inner, usual, u) for q in (0.0, 0.5 * STATION_MM)):
                got, lost = None, "torn"
        if got is None:
            if not out and missing < 5.0 and look:
                missing += STATION_MM           # the bone's own blurred edge
                c = c + STATION_MM * u
                continue
            why = lost if out else "nothing"
            break
        level.append(here)
        out.append((pts, _rim(s, m, pts), here))
        middle = pts[m].mean(0)
        centers.append(middle)
        shapes.append(m)
        if len(centers) >= 5:
            q = np.array(centers[-9:])
            d = np.linalg.svd(q - q.mean(0))[2][0]
            d = d * np.sign(d @ u)
            u2 = 0.7 * u + 0.3 * d
            u = u2 / np.linalg.norm(u2)
        shift = middle - c
        c = c + STATION_MM * u + 0.5 * (shift - (shift @ u) * u)
        # the next look starts from this region, moved with the square
        before = m
    return out, why, centers, u, before


def walk(s: _Scan, start, way):
    """The whole band, in stretches: past a gap, the same band is looked for a little farther on, in line
    and with the same cross-section. The gap itself stays empty. Returns (stretches, why it ended)."""
    way = np.array(way, float)
    part, why, centers, u, before = _stretch(s, np.array(start, float) + 1.5 * way, way)
    parts = [part] if part else []
    while part and why not in ("bone", "left out", "too long") and len(parts) < 2:
        for far in np.arange(2.0, GAP_MM + 0.1, 1.0):
            more, end, _, u2, b2 = _stretch(s, centers[-1] + (far + 1.0) * u, u, before,
                                             [v[2] for q in parts for v in q])
            if len(more) * STATION_MM >= (8.0 if end == "bone" else 12.0):
                break
        else:
            break
        part, why, u, before = more, end, u2, b2
        parts.append(part)
    return parts, why


@cache
def _directions():
    """Unit vectors all over half a sphere, about 25 degrees apart."""
    k = np.arange(26) + 0.5
    up, turn = k / 26, np.pi * (1 + 5 ** 0.5) * k
    flat = np.sqrt(1 - up ** 2)
    return np.stack([up, flat * np.cos(turn), flat * np.sin(turn)], 1)


def _patches(spacing):
    """A thin round patch across each of those directions: its points in mm, and how many voxels they read."""
    fine = max(min(spacing), 0.6)
    g = np.arange(-np.ceil(SHEET_MM / fine), np.ceil(SHEET_MM / fine) + 1) * fine
    v, w = (q.ravel() for q in np.meshgrid(g, g, indexing="ij"))
    disc = np.hypot(v, w) <= SHEET_MM
    v, w = v[disc], w[disc]
    for n in _directions():
        a = np.cross(n, (0.0, 1.0, 0.0) if abs(n[1]) < 0.8 else (1.0, 0.0, 0.0))
        a /= np.linalg.norm(a)
        voxels = len(v) * fine ** 2 * float((np.abs(n) * np.array(spacing)).sum()) / float(np.prod(spacing))
        yield n, v[:, None] * a + w[:, None] * np.cross(n, a), min(max(voxels, 1.0), len(v))


def _read(points, spacing, *volumes):
    """The voxels these points lie in, from each volume, and whether they lie in the scan at all."""
    shape = np.array(volumes[0].shape)
    k = np.round(points / np.array(spacing)).astype(int)
    ok = ((k >= 0) & (k < shape)).all(-1)
    k = np.clip(k, 0, shape - 1)
    k = k[..., 0], k[..., 1], k[..., 2]
    return ok, *(v[k] for v in volumes)


def patch_grain(raw, lean, calm, spacing):
    """How much the average of such a patch varies by grain alone, for each direction: measured in this scan's own
    muscle (at the voxels `calm`). Not worked out from single voxels, because in a CT the grain is smeared over
    several. Each patch is compared with those on both its sides, as in tears(), so that one muscle being a
    little brighter than another doesn't count as grain."""
    from . import segment as seg
    # (about 3000 of them, picked slice by slice: a list of all of them would take more memory than the scan)
    count = calm.sum((1, 2))
    every, skip, at = max(1, int(count.sum()) // 3000), 0, []
    for z in np.flatnonzero(count):
        y, x = np.nonzero(calm[z])
        some = slice(skip, None, every)
        at.append(np.stack([np.full(len(y[some]), z), y[some], x[some]], 1))
        skip = (skip - len(y)) % every
    at = np.concatenate(at) * np.array(spacing)
    out = []
    for n, patch, _ in _patches(spacing):
        check()

        def level(far):
            ok, val, soft = _read(at[:, None] + patch + far * n, spacing, raw, lean)
            ok &= soft
            return np.where(ok.mean(1) > 0.8, np.where(ok, val, 0).sum(1) / np.maximum(ok.sum(1), 1), np.nan)

        apart = level(0.0) - (level(3.5) + level(-3.5)) / 2
        apart = apart[np.isfinite(apart)]
        out.append(seg._spread(apart) / np.sqrt(1.5) if len(apart) > 50 else np.inf)
    return np.array(out)


def tears(raw, band, new, hard, spacing, usual, muscle, grain):
    """Where a dark sheet runs through a band, at any angle and also only partway: a tear. Looked for on the scan
    itself, unblurred, around each voxel of `new`: a thin patch about as dark as muscle, with the band (or the
    bone it ends at) on both sides of it. band: all that counts as the band. grain: see patch_grain. Only what
    the grain can't explain, and what lies beside that and looks the same."""
    sp = np.array(spacing)
    out = np.zeros(band.shape, np.uint8)
    at = np.argwhere(new)
    drop = DIP_SHARE * (usual - muscle)
    soft = band & ~hard
    for lo in range(0, len(at), 20000):
        some = at[lo:lo + 20000]
        c = some * sp
        torn = np.zeros(len(some), np.uint8)
        for (_, patch, voxels), n, sigma in zip(_patches(spacing), _directions(), grain):
            check()
            least = min(SHEET_LEAST[0] * len(patch) / voxels, SHEET_LEAST[1] * len(patch))

            def level(which, far):
                ok, val, own, bone = _read(c[which][:, None] + patch + far * n, spacing, raw, soft, hard)
                ok &= own
                count = ok.sum(1)
                return np.where(ok, val, 0).sum(1) / np.maximum(count, 1), count, bone.mean(1)

            mean, count, _ = level(np.arange(len(c)), 0.0)
            hit = np.flatnonzero((torn < 2) & (count >= least) & (mean < usual))
            if not len(hit):
                continue
            # how much brighter the band is to each side of the patch: the second brightest place, so that one
            # bright spot isn't enough. (Bone counts as bright.)
            sides = []
            for side in (1.0, -1.0):
                near = []
                for far in SHEET_LOOK_MM:
                    m, k, bone = level(hit, side * far)
                    near.append(np.where(bone > 0.3, np.inf, np.where(k >= least, m, -np.inf)))
                sides.append(np.sort(near, 0)[-2])
            apart = np.minimum(*sides) - mean[hit]
            by = apart / np.maximum(sigma * np.sqrt(1.5 * len(patch) / count[hit]), 1e-3)
            ok = (apart > drop) & (by > SHEET_SIGMA[1])
            hit = hit[ok]
            torn[hit] = np.maximum(torn[hit], 1 + (by[ok] > SHEET_SIGMA[0]))
        out[tuple(some.T)] = torn
    return ndi.binary_dilation(out == 2, np.ones((3, 3, 3), bool), iterations=SHEET_GROWS, mask=out > 0)


def _torn_part(raw, here, cart, hard, spacing, usual, muscle, grain):
    """What of the band `here` is left out because tears() finds it torn there, with the half-dark voxels around a tear
    that reaches inside the band: at its rim too few voxels are left to judge. A dark voxel at the band's surface
    is just muscle that the edge of a cross-section was rounded out to, and a speck may be grain: these cost no
    more than themselves."""
    full = np.ones((3, 3, 3), bool)
    found = tears(raw, here | cart, here, hard, spacing, usual, muscle, grain)
    plus = ndi.generate_binary_structure(3, 1)
    if spacing[0] > 2 * min(spacing):
        plus[[0, 2]] = False
    inside = ndi.binary_erosion(here | cart | hard, plus)
    spots, _ = ndi.label(found & here, full)
    voxels = np.bincount(spots.ravel())
    wide = ((voxels * np.prod(spacing) >= SHEET_WIDE_MM3)
            & (np.bincount(spots[inside], minlength=len(voxels)) >= SHEET_INSIDE * voxels))
    wide[0] = False
    return found | ndi.binary_dilation(wide[spots], full)


def _around(sections, shape, spacing, more=4):
    """The part of the scan these cross-sections lie in, with a few voxels to spare."""
    p = np.concatenate([q[m] for q, m, _ in sections]) / np.array(spacing)
    lo = np.maximum(np.floor(p.min(0)).astype(int) - more, 0)
    hi = np.minimum(np.ceil(p.max(0)).astype(int) + more + 1, shape)
    return tuple(slice(int(a), int(max(b, a + 1))) for a, b in zip(lo, hi))


def arrives(s: _Scan, sections):
    """Whether a band leads on to a bone or to cartilage already found, or just ends somewhere."""
    pts, m, _ = sections[-1]
    way = pts[HALF, HALF] - sections[-min(6, len(sections))][0][HALF, HALF]
    way = way / max(np.linalg.norm(way), 1e-6)
    free, there = np.ones(int(m.sum()), bool), np.zeros(int(m.sum()), bool)
    for far in np.arange(0.0, TO_BONE_MM + 0.1, 0.5):
        q = pts[m] + far * way
        kept = s.flag(s.bone, q)
        free &= kept | ~s.flag(s.hard, q)         # (what lies behind a vessel left out of the model is not reached)
        there |= free & (kept | s.flag(s.cart, q))
    return bool(there.mean() > 0.4)


def on_to_bone(s: _Scan, section, way, usual):
    """A band's last cross-section, carried on along `way` to the bone it ends at: the search stops a few mm
    out, clear of the bone's blurred edge. Only if the band is there in every layer of voxels: where one is
    darker it is torn off, or ends there, and stays so. Returns (the cross-sections in between, the torn ones)."""
    pts, m, here = section
    out = []
    left = m.copy()                 # (a rib often ends at a slant: each strand of the band stops where it meets bone)
    for far in np.arange(STATION_MM / 2, ROOT_MM, STATION_MM / 2):
        q = pts + far * way
        if (left & s.flag(s.hard, q) & ~s.flag(s.bone, q)).sum() > 0.3 * m.sum():
            return [], []             # something left out of the model lies in between
        left &= ~s.flag(s.bone, q)
        if left.sum() < 0.4 * m.sum():
            return out, []
        inner = ndi.binary_erosion(left) if ndi.binary_erosion(left).sum() > 8 else left
        if s.torn(q, inner, usual, way):
            return [], [(q, left.copy(), here)]
        out.append((q, left.copy(), here))
    return [], []


def paint(box, sections, spacing):
    """The voxels of `box` that these cross-sections cover."""
    first = np.array([a.start for a in box])
    shape = tuple(a.stop - a.start for a in box)
    out = np.zeros(shape, bool)
    sp = np.array(spacing)
    for i, (pts, m, _) in enumerate(sections):
        p = pts[m]
        nxt = sections[min(i + 1, len(sections) - 1)]
        u = nxt[0][HALF, HALF] - pts[HALF, HALF]
        if np.linalg.norm(u) > 1.5 * STATION_MM:
            u = 0.0 * u
        for f in (0.0, 0.5):
            k = np.round((p + f * u) / sp).astype(int) - first
            k = k[((k >= 0) & (k < shape)).all(1)]
            out[tuple(k.T)] = True
    return out


def _beside_bone(s: _Scan, sections):
    """How much of its way a band has bone beside it: muscle between two ribs has it all the way."""
    if len(sections) <= 18:
        return 0.0
    return float(np.mean([ndi.binary_dilation(m, iterations=6)[s.flag(s.hard, p)].any() for p, m, _ in sections[8:-8]]))


def _is_band(s: _Scan, sections, ended, clear):
    """Whether what was followed can be cartilage. clear: from this brightness on it may also end in nothing."""
    if len(sections) * STATION_MM < (6 if ended == "bone" else FREE_MM):
        return False
    core = float(np.median([v[2] for v in sections]))
    return (core >= s.muscle + (20 if ended == "wide" else 9) and _beside_bone(s, sections) <= 0.75
            and (core >= clear or arrives(s, sections)))


def _found_already(sections, pieces, spacing, muscle, usual):
    """What is found already stays as it is: only stretches where most of the band is missing are painted. Two pieces
    found apart are joined only where this one band runs through both, just as bright in between.
    pieces: the cartilage found already, numbered. Returns (which cross-sections to skip, the band's own pieces)."""
    cover, held = [], []
    for p, m, _ in sections:
        k = np.round(p[m] / np.array(spacing)).astype(int)
        k = np.clip(k, 0, np.array(pieces.shape) - 1)
        ids = np.bincount(pieces[tuple(k.T)], minlength=2)
        ids[0] = 0
        # (or as much of it as a thin tip has: a wider look there is the muscle beside it)
        cover.append(1.0 if ids.sum() * GRID_MM ** 2 >= TIP_MM2 else ids.sum() / max(len(k), 1))
        held.append(int(ids.argmax()) if ids.max() > 0.3 * len(k) else 0)
    skip = np.array(cover) >= COVERED
    known = [i for i, h in enumerate(held) if h]
    for i, k in zip(known, known[1:]):
        if held[i] != held[k]:
            for q in range(i, k + 1):
                if sections[q][2] < muscle + 0.75 * (usual - muscle) or k - i < 2:
                    skip[max(q - 1, 0):q + 2] = True
    return skip, np.unique([h for h in held if h])


def _voxels(pts, spacing, shape):
    """The voxels of the scan that these points lie in, as an index."""
    k = np.round(pts / np.array(spacing)).astype(int)
    return tuple(k[((k >= 0) & (k < shape)).all(1)].T)


def _add_band(s: _Scan, parts, start, img, tissue, pieces, done, gaps):
    """Paint a band into `done`, and what the scan shows empty or torn in it into `gaps`.
    parts: its stretches. start: where it leaves its rib. img: the blurred scan."""
    spacing, shape, full = tuple(s.sp), pieces.shape, np.ones((3, 3, 3), bool)
    sections = [v for q in parts for v in q]
    usual = float(np.median([v[2] for v in sections]))
    skip, own = _found_already(sections, pieces, spacing, s.muscle, usual)
    box = _around(sections, shape, spacing)

    def others(box):                                # (no other cartilage is touched)
        return ndi.binary_dilation((pieces[box] > 0) & ~np.isin(pieces[box], own), full, iterations=2)

    # (a cross-section's edge rounds out to voxels that are plainly muscle: more so on thick slices)
    dark = s.lean_f[box].astype(bool) & (img[box] < s.muscle + min(0.1 * max(spacing), 0.4) * (usual - s.muscle))
    dark = ndi.uniform_filter(dark.astype(np.float32), 3) > 0.5
    free = tissue[box] & ~s.hard[box] & (pieces[box] == 0) & (s.plain[box] >= 0) & ~done[box] & ~dark
    mine, i = np.zeros(free.shape, bool), 0
    for q in parts:
        # (a gap shorter than a voxel or two must not close where the voxels are painted)
        apart = ndi.binary_dilation(mine, full)
        # (each unbroken run by itself: painting fills in between cross-sections)
        new = np.zeros(mine.shape, bool)
        for no, run in groupby(zip(q, skip[i:i + len(q)]), key=lambda v: bool(v[1])):
            if not no:
                new |= paint(box, [v[0] for v in run], spacing)
        i += len(q)
        mine |= new & free & ~apart
    done[box] |= mine & ~others(box)
    for a, b in zip(parts, parts[1:]):
        # the same band followed from its other end must not paint over the gap either
        (p0, m0, _), (p1, m1, _) = a[-1], b[0]
        way = p1[HALF, HALF] - p0[HALF, HALF]
        span = float(np.linalg.norm(way))
        for f in np.arange(1.0, span - 0.5, 0.5) / span:
            gaps[_voxels((p0 + f * way)[m0 | m1], spacing, shape)] = True
    # both its ends, on to the bone
    ends = []
    last = sections[-1][0][HALF, HALF] - sections[-min(6, len(sections))][0][HALF, HALF]
    for end, beyond, no in ((sections[0], start - sections[0][0][HALF, HALF], skip[0]), (sections[-1], last, skip[-1])):
        ahead = float(np.linalg.norm(beyond))
        if no or ahead < 0.1:
            continue
        root, torn = on_to_bone(s, end, beyond / ahead, usual)
        for q, m, _ in torn:
            gaps[_voxels(q[ndi.binary_dilation(m, iterations=2)], spacing, shape)] = True
        if root:
            ends += root
            at = _around(root, shape, spacing)
            done[at] |= (paint(at, root, spacing) & tissue[at] & ~s.hard[at] & (pieces[at] == 0) & ~others(at)
                         & (s.plain[at] >= s.muscle + 0.25 * (usual - s.muscle)))
    box = _around(sections + ends, shape, spacing)
    gaps[box] |= _torn_part(s.raw[box], done[box] & ~gaps[box], s.cart[box], s.hard[box], spacing, usual, s.muscle,
                            s.grain)


# a gap right through cartilage found on a blurred copy (gaps_through)
THROUGH_MM = 6.0              # looked for with a patch of this radius, about a rib cartilage's cross-section
THROUGH_LOOKS_MM = (3.5, 1.5), (5.0, 3.0)    # how far off its two sides are, and how thick the dark layer between
THROUGH_SIGMA = 4.0, 2.0      # ...darker than both sides by this many times what the grain explains, and beside that
THROUGH_SHARE = 0.5           # ...and at least this share of the way from them to the soft tissue around: nearer to that
THROUGH_MM2 = 25.0            # ...over at least this much of the patch with cartilage on both sides
THROUGH_BLUR_MM = 1.3         # what is as bright as cartilage on this light blur is given back to its side of a gap
THROUGH_BESIDE_MM = 8.0       # how far around a gap its two sides are told apart
THROUGH_PIECE_MM3 = 60.0      # ...and a side is at least this big: less is a crumb left in the gap
# too faint to be looked at as a gap at all, but dark enough to be said (never cut):
THROUGH_FAINT = 3.0, 0.3      # so many times the grain, and this share of the way to the soft tissue
THROUGH_FAINT_NEAR = 0.35     # ...with at least this share of the places beside it in the same layer saying the same
THROUGH_FAINT_MM3 = 25.0      # ...over this much, all in all
# its two sides are apart where the seam between them is dark all along, read in round places of each radius that fits in it
THROUGH_ROUND_MM = 2.5, 3.5, 4.5, 6.0
THROUGH_HALF = 0.5            # dark: halfway between its typical and its brightest place lies nearer to the soft tissue (0)
                              #    than to cartilage (1)...
THROUGH_GRAIN = 1.64          # ...and the brightest is no brighter than grain makes 1 in 20 places that are half dark (so many times
                              #    its spread). Or: evenly dim, no more uneven than that, and below half by more than the grain
THROUGH_AROUND_MM = 20.0      # which way its two sides run is seen this far around the seam...
THROUGH_LONG = 4.0            # ...where a side is twice as long as it is wide (4 in variance): a shorter one has no clear way
THROUGH_LONG_FAINT = 2.0      # ...or a little longer than wide, where nothing is cut and only a mark is at stake
THROUGH_ALONG = 0.35          # ...and the seam lies along a side if it faces no more than this toward its length (cosine: 20 degrees)
THROUGH_UNCLEAR = 0.2         # where grain changes the biggest that fits by more than this, the scan can't tell: nothing is taken


def _disc(n, radius, fine):
    """Points of a flat round patch across n, about `fine` mm apart."""
    g = np.arange(-np.ceil(radius / fine), np.ceil(radius / fine) + 1) * fine
    v, w = (q.ravel() for q in np.meshgrid(g, g, indexing="ij"))
    disc = np.hypot(v, w) <= radius
    a = np.cross(n, (0.0, 1.0, 0.0) if abs(n[1]) < 0.8 else (1.0, 0.0, 0.0))
    a /= np.linalg.norm(a)
    return v[disc][:, None] * a + w[disc][:, None] * np.cross(n, a)


def _look_across(raw, on, at, way, spacing):
    """Read across a seam at each of the places at (N, 3 voxels), in the directions way (N, 3): how far its darkest layer lies from
    its darker side to it (HU), and how bright that side is, for each of THROUGH_ROUND_MM. The layer may lie up to 1.6 mm off and
    lean a little. A side is read 3.5 and 5 mm off, and the brighter counts: nearer by, a gap of 6 mm is still going on.
    Not a number where less than half of the round place has both its sides on `on`."""
    sp, radii = np.array(spacing, float), np.array(THROUGH_ROUND_MM)
    off, g = np.arange(-7.5, 7.51, 0.5), np.arange(-radii[-1], radii[-1] + 0.1)
    v, w = (q.ravel() for q in np.meshgrid(g, g, indexing="ij"))
    far = np.hypot(v, w)
    v, w, far = (q[far <= radii[-1]] for q in (v, w, far))
    inner = np.flatnonzero(abs(off) <= 1.6)

    def across(n):
        a = np.cross(n, np.where(abs(n[:, 1:2]) < 0.8, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]]))
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        return a, np.cross(n, a)
    dip, side = np.full((2, len(at), len(radii)), np.nan)
    for k in range(0, len(at), 50):
        here, n = at[k:k + 50], way[k:k + 50]
        row, (a, b) = np.arange(len(here)), across(n)
        for lean_a, lean_b in ((0, 0), (0.25, 0), (-0.25, 0), (0, 0.25), (0, -0.25)):
            check()
            m = n + lean_a * a + lean_b * b
            m /= np.linalg.norm(m, axis=1, keepdims=True)
            p, q = across(m)
            x = ((here * sp)[:, None, None] + v[:, None, None] * p[:, None, None] + w[:, None, None] * q[:, None, None]
                 + off[:, None] * m[:, None, None]) / sp
            x = np.moveaxis(x, -1, 0)
            hu = ndi.map_coordinates(raw, x, order=1, mode="nearest")
            there = ndi.map_coordinates(on, x, order=0) > 0
            both = np.logical_and(*(there[:, :, (s * off >= 3.4) & (s * off <= 5.6)].mean(2) >= 0.5 for s in (-1, 1)))
            for i, radius in enumerate(radii):
                use = both & (far <= radius)
                line = (hu * use[:, :, None]).sum(1) / np.maximum(use.sum(1), 1)[:, None]
                three = (line[:, :-2] + line[:, 1:-1] + line[:, 2:]) / 3
                j = inner[three[:, inner - 1].argmin(1)]
                beside = np.minimum(*(np.max([np.mean([line[row, np.clip(j + s * far_off + e, 0, len(off) - 1)] for e in range(-2, 3)],
                                                      axis=0) for far_off in (7, 10)], axis=0) for s in (-1, 1)))
                deep = beside - three[row, j - 1]
                best = (use.sum(1) >= 0.5 * (far <= radius).sum()) & ~(dip[k:k + 50, i] >= deep)
                dip[k:k + 50, i][best], side[k:k + 50, i][best] = deep[best], beside[best]
    return dip, side


def _two_sides(seam, sides):
    """The two sides (labels) that meet at this seam, 0 for one that isn't there."""
    beside = sides[ndi.binary_dilation(seam, np.ones((3, 3, 3), bool))]
    count = np.bincount(beside[beside > 0], minlength=2)
    one, other = np.argsort(-count)[:2]
    return one, other if count[other] else 0


def _where_they_meet(seam, sides, near, spacing):
    """Halfway between the two sides of a seam, all around it, where they are no more than 8 mm apart: the whole of the gap a
    thread is the rest of, open or not. Returns it as a seam, and which side each voxel is nearer to."""
    one, other = _two_sides(seam, sides)
    a, b = (ndi.distance_transform_edt(sides != k, sampling=spacing) for k in (one, other))
    meet = near & (a <= 4.5) & (b <= 4.5) & (abs(a - b) <= 1.25 * np.cbrt(np.prod(spacing)))
    return meet, np.where(near, np.where(a < b, one, other), 0)


def _runs_along(seam, sides, solid, start, spacing, long=THROUGH_LONG):
    """Does this seam lie along both its sides: two cartilages side by side that touch, and no tear across one?
    seam, sides: a box that begins at `start` in solid, the bone and cartilage around with the gap left out."""
    from . import segment as seg
    one, other = _two_sides(seam, sides)
    if not other:
        return False
    sp, at = np.array(spacing, float), np.argwhere(seam)
    middle = at[np.argmin((((at - at.mean(0)) * sp) ** 2).sum(1))] + start
    pad = np.ceil(seg._mm_to_vox(THROUGH_AROUND_MM, spacing)).astype(int)
    lo = np.maximum(middle - pad, 0)
    here = solid[tuple(slice(a, b) for a, b in zip(lo, middle + pad + 1))]
    # (the two sides are only known near the gap: further on, what hangs together with one belongs to the nearer of them)
    known = np.argwhere((sides == one) | (sides == other))
    to = known + start - lo
    ok = ((to >= 0) & (to < here.shape)).all(1)
    mark = np.zeros(here.shape, np.int32)
    mark[tuple(to[ok].T)] = sides[tuple(known[ok].T)]
    lab, n = ndi.label(here, np.ones((3, 3, 3), bool))
    ours = np.zeros(n + 1, bool)
    ours[np.unique(lab[mark > 0])] = True
    ours[0] = False
    nearest = ndi.distance_transform_edt(mark == 0, sampling=spacing, return_distances=False, return_indices=True)
    place = np.argwhere(ours[lab])
    place = place[(((place + lo - middle) * sp) ** 2).sum(1) <= THROUGH_AROUND_MM ** 2]
    which = mark[tuple(nearest)][tuple(place.T)]
    slope = np.stack(np.gradient(ndi.gaussian_filter((sides == one).astype(np.float32), 3.0 / sp)
                                 - ndi.gaussian_filter((sides == other).astype(np.float32), 3.0 / sp), *spacing), -1)[seam]
    slope /= np.maximum(np.linalg.norm(slope, axis=1, keepdims=True), 1e-9)
    for k in (one, other):
        side = place[which == k] * sp
        if len(side) < 10:
            return False
        spread, axes = np.linalg.eigh(np.cov(side.T))
        if spread[2] < long * spread[1] or np.median(abs(slope @ axes[:, 2])) > THROUGH_ALONG:
            return False
    return True


def _faint_marks(faint, raw, taken, cart, hard, usual, around, spacing):
    """Dark layers too faint to be looked at as a gap, where neighboring places agree: a mask of what is worth saying.
    faint: for each angle looked at, (its direction, the places (N, 3) that look dark there). taken: what is cut or in doubt already.
    Left out: what lies within 8 mm of that, the groove between two cartilages side by side (see _runs_along), and a spot that
    is itself hardly darker than the cartilage beside it."""
    from . import segment as seg
    sp, full = np.array(spacing, float), np.ones((3, 3, 3), bool)
    hit, angle, out, solid = np.zeros(cart.shape, bool), np.zeros(cart.shape, np.int16), np.zeros(cart.shape, bool), cart | hard
    reach = np.maximum(np.round(3.0 / sp).astype(int), 1)
    layer = THROUGH_FAINT_NEAR / 2 / (2 * reach.min() + 1)      # (every other voxel is looked at, and one layer of the box counts)
    for k, (_, at) in enumerate(faint, start=1):
        check()
        if len(at) < 3:
            continue
        lo = at.min(0) - reach
        place = np.zeros(at.max(0) - lo + reach + 1, np.float32)
        place[tuple((at - lo).T)] = 1
        agree = at[ndi.uniform_filter(place, 2 * reach + 1, mode="constant")[tuple((at - lo).T)] >= layer]
        hit[tuple(agree.T)], angle[tuple(agree.T)] = True, k
    if taken.any():
        hit &= ~seg._grow(taken, THROUGH_BESIDE_MM, spacing)
    lab, n = ndi.label(ndi.binary_dilation(hit, full), full)
    lab *= hit
    big = np.bincount(lab.ravel(), minlength=n + 1) * 2 * np.prod(sp) >= THROUGH_FAINT_MM3
    pad = np.ceil(seg._mm_to_vox(THROUGH_BESIDE_MM, spacing)).astype(int)
    for i, o in enumerate(ndi.find_objects(lab), start=1):
        check()
        if o is None or not big[i]:
            continue
        box = tuple(slice(max(a.start - p, 0), a.stop + p) for a, p in zip(o, pad))
        mark = lab[box] == i
        spot = mark & cart[box]
        by = cart[box] & seg._grow(mark, 6.0, spacing) & ~seg._grow(mark, 1.0, spacing)
        side = min(float(raw[box][by].mean()), usual) if by.any() else usual
        if not spot.any() or side - raw[box][spot].mean() < THROUGH_FAINT[1] * (side - around):
            continue
        way = np.array(faint[np.bincount(angle[box][mark]).argmax() - 1][0])
        # its two sides: what is found on either side of the layer, next to it
        grid = np.moveaxis(np.indices(mark.shape), 0, -1)
        away = ((grid - np.argwhere(mark).mean(0)) * sp) @ way
        beside = np.where(solid[box] & ~mark & seg._grow(mark, THROUGH_BESIDE_MM, spacing), np.where(away > 0, 1, 2), 0)
        if not _runs_along(mark, beside, solid, np.array([b.start for b in box]), spacing, THROUGH_LONG_FAINT):
            out[box] |= mark
    return out


def _through(seam, sides, raw, solid, around, usual, grain, spacing, beyond=False):
    """Does the scan show a gap all along this seam between two sides: True, False, or None where it looks dark but does not
    settle it. Grain makes some places in sound cartilage as dark as a gap, and a path through the darkest of them is what was
    found. So the question is not how dark the seam is on average but whether it is dark everywhere: a real gap is, up to
    its brightest place. One that is only half dark is still as dark in one place as in the next, but for the grain, where
    cartilage that is dim in places is not. grain: how much it changes the reading of a round place, for each of THROUGH_ROUND_MM.
    beyond: the seam is the whole gap around a thread (see _where_they_meet). It goes on past the cartilage, where there is
    nothing to read, and it has to be dark at its brightest place without any allowance for grain: that place may be a last
    sound bridge."""
    sp = np.array(spacing, float)
    one, other = _two_sides(seam, sides)
    if not other:
        return False
    slope = np.stack(np.gradient(ndi.gaussian_filter((sides == one).astype(np.float32), 3.0 / sp)
                                 - ndi.gaussian_filter((sides == other).astype(np.float32), 3.0 / sp), *spacing), -1)
    at = np.argwhere(seam)
    at = at[np.unique(np.round(at * sp / 2.0).astype(int), axis=0, return_index=True)[1]]
    way = slope[tuple(at.T)]
    steep = np.linalg.norm(way, axis=1)
    at, way = at[steep > 1e-6], (way / np.maximum(steep, 1e-9)[:, None])[steep > 1e-6]
    if not len(at):
        return False
    dip, side = _look_across(raw, solid.astype(np.float32), at, way, spacing)
    # (no brighter than cartilage usually is here: beside calcium, plain cartilage would look like a gap)
    level = []
    for d, s in zip(dip.T, side.T):
        d, s = d[np.isfinite(d)], s[np.isfinite(d)]
        level.append((s - d - around) / max(np.median(np.minimum(s, usual)) - around, 1.0) if len(d) else d)
    # Those that fit in the seam (some 2.5 voxels thick) and could be read along at least half of it. A big one evens out the
    # grain but takes in muscle from around the cartilage, a small one sees where the cartilage goes on: so they all have to agree
    area = seam.sum() * np.cbrt(np.prod(sp)) ** 2 * (len(level[0]) / len(at) if beyond else 1)
    fits = [i for i, radius in enumerate(THROUGH_ROUND_MM)
            if 2 * np.pi * radius ** 2 <= area and len(level[i]) > 0.5 * len(level[0])]
    if not len(level[0]) and 2 * np.pi * THROUGH_ROUND_MM[0] ** 2 <= area:
        return None
    if not fits:
        # a thread of a few voxels, thinner than any cartilage: by itself, dark ones show no gap (see _still_apart)
        if not len(level[0]):
            return None if (raw[seam].mean() - around) / max(usual - around, 1.0) <= THROUGH_HALF else False
        return bool(np.median(level[0]) <= THROUGH_HALF)
    typical, brightest = np.array([np.percentile(level[i], (50, 95)) for i in fits]).T
    if typical[-1] > THROUGH_HALF:
        return False
    share = grain[fits] / (usual - around)
    dark = ((np.maximum(typical, 0) + brightest) / 2 <= THROUGH_HALF).all()
    even = ((typical <= THROUGH_HALF).all() and typical[-1] <= THROUGH_HALF - share[-1]
            and (brightest - typical <= THROUGH_GRAIN * share).all())
    # (what was read must speak for most of the seam, not for a few places of it)
    clear = share[-1] <= THROUGH_UNCLEAR and (beyond or 2 * len(level[0]) >= len(at))
    allowed = 0 if beyond else THROUGH_GRAIN * share
    return True if (dark or even) and (brightest <= THROUGH_HALF + allowed).all() and clear else None


def _still_apart(sheet, cart, raw, light, around, usual, calm, hard, spacing, unsure=None):
    """What of `sheet` stays out of the cartilage. The sheet that shows a gap also takes in some of the cartilage beside
    it: what is bright there (on `light`, a light blur) goes back to its own side, but never so that two sides touch,
    even by a corner. Where the cartilage goes on around it, it is a dark place, not a gap through it, and nothing is
    taken out. Nor where the scan does not show it dark all along the seam where its two sides would meet (see _through):
    where that can't be told, it is marked in `unsure`. So is a seam that lies along two neighbors that touch (see
    _runs_along), and a thread of a few voxels unless the whole gap around it is dark. Bone (hard) can be one of the two sides: that is where a rib ends.
    calm: soft tissue, where the grain is measured."""
    from skimage.segmentation import watershed
    from . import segment as seg
    full, gap, solid, grain = np.ones((3, 3, 3), bool), sheet & cart, cart | hard, None
    out, half = np.zeros_like(gap), around + (1 - THROUGH_SHARE) * (usual - around)
    lab, _ = ndi.label(gap, full)
    pad = np.ceil(seg._mm_to_vox(THROUGH_BESIDE_MM, spacing)).astype(int)
    for n_gap, o in enumerate(ndi.find_objects(lab), start=1):
        check()
        box = tuple(slice(max(a.start - p, 0), a.stop + p) for a, p in zip(o, pad))
        here = lab[box] == n_gap
        near = seg._grow(here, THROUGH_BESIDE_MM, spacing)
        sides, n = ndi.label(solid[box] & ~gap[box] & near, full)
        ok = np.bincount(sides.ravel(), minlength=n + 1) * np.prod(spacing) >= THROUGH_PIECE_MM3
        ok[0] = False
        touch = np.zeros(n + 1, bool)
        touch[np.unique(sides[ndi.binary_dilation(here, full)])] = True
        if (ok & touch).sum() < 2:
            continue
        crumbs = (sides > 0) & ~ok[sides] & touch[sides] & cart[box]
        sides[~ok[sides]] = 0
        mine = here | crumbs
        # (each side grows into the sheet from bright to dark, so they meet where it is darkest)
        wide = mine | (sheet[box] & near)
        sides = watershed(-light[box], sides, full, mask=wide | (sides > 0))
        seam = mine & (ndi.maximum_filter(sides, 3) != ndi.minimum_filter(np.where(sides > 0, sides, n + 1), 3))
        seams, k = ndi.label(seam, full)
        if not k:
            continue
        if grain is None:
            at = np.argwhere(calm)
            at = at[::max(1, len(at) // 300)]
            some = np.array(_directions())
            read = _look_across(raw, (~hard).astype(np.float32), at, some[np.arange(len(at)) % len(some)], spacing)[0]
            grain = np.array([seg._spread(q[np.isfinite(q)]) for q in read.T])
        found, start = [], np.array([b.start for b in box])
        for i in range(1, k + 1):
            one = seams == i
            said = _through(one, sides, raw[box], solid[box], around, usual, grain, spacing)
            if said and one.sum() * np.cbrt(np.prod(spacing)) ** 2 < 2 * np.pi * THROUGH_ROUND_MM[0] ** 2:
                meet, nearer = _where_they_meet(one, sides, near, spacing)
                said = _through(meet, nearer, raw[box], solid[box], around, usual, grain, spacing, beyond=True) or None
            if said and _runs_along(one, sides, solid & ~gap, start, spacing):
                said = None
            found.append(said)
        # what lies nearest to a seam that is a gap: that seam, and all that is dark
        far, at = ndi.distance_transform_edt(~seam, sampling=spacing, return_indices=True)
        near_seam = seams[tuple(at)]
        dark = mine & (seam | ((light[box] < half) & (far <= THROUGH_BESIDE_MM / 2)))
        out[box] |= dark & np.array([False, *(f is True for f in found)])[near_seam]
        if unsure is not None:
            unsure[box] |= dark & np.array([False, *(f is None for f in found)])[near_seam]
    if unsure is not None:
        unsure &= ~out
    return out


def gaps_through(raw, cart, hard, tissue, spacing, unsure=None):
    """Cartilage voxels that lie in a gap the scan itself shows. Thick cartilage is found on a copy blurred over several
    mm: that lifts a gap of up to about 5 mm to the brightness of faint cartilage, and tracing the edges on the lighter
    copy grows both its sides 2.5 mm into it. So wherever cartilage was found, the scan itself (raw, not blurred, noise
    not filtered) is read along a thin layer about as wide as a cartilage, at any angle, and compared with the same
    patch moved a few mm to each side. Only places with cartilage or bone on BOTH sides count (bone is read
    as no brighter than cartilage), whether or not the place in between was found, so grain that let through a few bright
    voxels can't hide a gap. One voxel says nothing in a grainy scan; a whole cross-section does. The grain of such a patch
    is measured in the soft tissue of this scan. Places that look dark but are not settled are marked in `unsure`."""
    from . import segment as seg
    out = np.zeros_like(cart)
    box = seg._bbox(cart, int(np.ceil(26.0 / min(spacing))), cart.shape)
    if box is None:
        return out
    whole, (raw, cart, hard, tissue) = out[box], (v[box] for v in (raw, cart, hard, tissue))
    sp = np.array(spacing, float)
    if not np.isfinite(raw).all():      # (one voxel that is no number would make every average it is in no number either)
        raw = raw[tuple(ndi.distance_transform_edt(~np.isfinite(raw), return_distances=False, return_indices=True))]
    lean = tissue & ~seg._grow(hard, 1.5, spacing) & (raw < 300)
    total, weight = lean_blur(raw, lean, spacing)
    img = np.where(weight > 0.3, total / np.maximum(weight, 0.3), -1000)
    lean &= img > 10
    ring = seg._grow(cart, 10.0, spacing) & ~seg._grow(cart, 5.0, spacing) & lean
    calm = ndi.binary_erosion(lean, iterations=2) & ~seg._grow(cart, 3.0, spacing) & seg._grow(cart, 25.0, spacing)
    if ring.sum() < 100 or calm.sum() < 500:
        return out
    around, usual = float(np.median(img[ring])), float(np.median(raw[cart]))
    total, weight = lean_blur(np.clip(raw, around - 60.0, 260.0), ~hard, spacing, THROUGH_BLUR_MM)
    light = np.where(weight > 0.02, total / np.maximum(weight, 0.02), around)
    del img, ring, total, weight
    # every place looked at is a voxel, so a patch is a fixed list of steps through the scan laid out in one row
    more = int(np.ceil((THROUGH_MM + max(far for far, _ in THROUGH_LOOKS_MM) + 2.0) / min(spacing))) + 1
    shape = tuple(n + 2 * more for n in raw.shape)
    row = np.array([shape[1] * shape[2], shape[2], 1])
    # (one very dark or bright voxel, fat or calcium, must not decide for a whole patch)
    plain = np.clip(raw, around - 60.0, 260.0)
    plain[hard] = usual
    value = np.pad(plain, more).ravel().astype(np.float32)

    def laid_out(on):
        return np.where(np.pad(on, more).ravel(), value, np.float32(np.nan))       # (what doesn't count is no number)

    own, soft, any_soft = laid_out(cart | hard), laid_out(lean), laid_out(~hard)
    del value, lean
    at = np.argwhere(cart)
    at = at[at.sum(1) % 2 == 0] if min(spacing) >= 1.0 else at[(at[:, 1:] % 2 == 0).all(1)]    # (neighbors' patches overlap)
    still = np.argwhere(calm)
    at, still = ((q + more) @ row for q in (at, still[::max(1, len(still) // 1500)]))
    found, near, faint = np.zeros(own.size, bool), np.ones((3, 3, 3), bool), []

    # every voxel some patch reaches, in one row: what a patch reads there is worked out once for all patches
    reach = seg._grow(cart, THROUGH_MM + 1.5 * max(spacing), spacing)
    reach = (np.argwhere(reach) + more) @ row
    slot = np.zeros(own.size, np.int32)
    slot[reach] = np.arange(len(reach))

    def level(places, volume, steps):
        total, count = np.zeros(len(places), np.float32), np.zeros(len(places), np.uint8)
        for o in steps:
            v = volume.take(places + o)
            on = v == v
            total += np.where(on, v, np.float32(0))
            count += on
        return total / np.maximum(count, 1), count > 0

    def three(places, volume, up, down, mid):
        """At each place how bright it is on one side, on the other and in between, and whether all three show there."""
        out = np.zeros((len(places), 4), np.float32)
        for k in range(0, len(places), 100_000):
            check()
            o = places[k:k + 100_000]
            (a, in_a), (b, in_b), (c, in_c) = level(o, volume, up), level(o, volume, down), level(o, any_soft, mid)
            ok = in_a & in_b & in_c
            out[k:k + 100_000] = np.stack([a, b, c, ok], 1) * ok[:, None]
        return out

    def compare(places, patch, read):
        """The same for whole patches: the average of each, and at how many points of the patch all three show."""
        sums = np.zeros((len(places), 4), np.float32)
        for k in range(0, len(places), 20_000):
            o = places[k:k + 20_000]
            for some in np.array_split(patch, -(-len(patch) * len(o) // 100_000)):     # (many points in one go)
                check()
                for one in read((some[:, None] + o).ravel()).reshape(len(some), len(o), 4):
                    sums[k:k + 20_000] += one
        return (sums[:, :3] / np.maximum(sums[:, 3:], 1)).T, sums[:, 3]

    for n in _directions():
        check()
        # (measured at points about a millimeter apart, marked at every voxel)
        patch, every = (np.unique(np.round(_disc(n, THROUGH_MM, max(0.9 * min(spacing), fine)) / sp).astype(int), axis=0) @ row
                        for fine in (1.1, 0.5))
        for far, thick in THROUGH_LOOKS_MM:
            def line(*steps):
                return sorted({int(np.round(h * n / sp).astype(int) @ row) for h in steps})
            up, down, mid = line(far, far + 1.0), line(-far, -far - 1.0), line(*np.arange(-thick / 2 + 0.25, thick / 2, 0.5))
            (a, b, c), points = compare(still, patch, lambda v: three(v, soft, up, down, mid))
            grain = ((a + b) / 2 - c)[points > 0.8 * len(patch)]
            if len(grain) < 50:
                continue
            grain = seg._spread(grain)
            there = three(reach, own, up, down, mid)
            (a, b, c), points = compare(at, patch, lambda v: there[slot[v]])
            del there
            # (no brighter than cartilage usually is here: beside calcium, plain cartilage would look like a gap)
            side = np.minimum(np.minimum(a, b), usual)
            grain = grain * np.sqrt(len(patch) / np.maximum(points, 1))
            some = ((points * np.pi * THROUGH_MM ** 2 / len(patch) >= THROUGH_MM2)
                    & (side - c > np.maximum(THROUGH_SIGMA[1] * grain, THROUGH_SHARE * (side - around))))
            sure = some & (side - c > THROUGH_SIGMA[0] * grain)
            if unsure is not None:
                dim = ((points * np.pi * THROUGH_MM ** 2 / len(patch) >= THROUGH_MM2) & (side > around + 10.0)
                       & (side - c > np.maximum(THROUGH_FAINT[0] * grain, THROUGH_FAINT[1] * (side - around))))
                faint.append((n, np.stack(np.unravel_index(at[dim], shape), 1) - more))
            if not sure.any():
                continue
            # a sure place, and what goes on from it at the same angle and looks the same: near the rim of a gap, or
            # where grain fills it, one patch alone is not enough
            k = np.stack(np.unravel_index(at[some], shape))
            k = tuple(k - k.min(1, keepdims=True) + 1)
            seen, seed = np.zeros((2, *(v.max() + 2 for v in k)), bool)
            seen[k], seed[k] = True, sure[some]
            at_gap = ndi.binary_propagation(seed, near, ndi.binary_dilation(seen, near))[k]
            places, bar = at[some][at_gap], (side - THROUGH_SHARE * (side - around))[some][at_gap]
            # (at the surface of the band a tilted gap has it on one side only)
            beside = level(reach, own, up)[1] | level(reach, own, down)[1]
            for i in range(len(mid)):
                check()
                # only the layers that are dark themselves: the edges of the cartilage beside a gap stay
                dark = places[level(places, any_soft, patch + mid[i])[0] < bar]
                for some in np.array_split(dark, -(-len(dark) * len(every) // 1_000_000)) if len(dark) else ():
                    check()
                    o = (some[:, None] + every).ravel()
                    found[o[beside[slot[o]]] + mid[i]] = True
    found = found.reshape(shape)[(slice(more, -more),) * 3] & ~hard
    whole |= _still_apart(found, cart, plain, light, around, usual, calm, hard, spacing,
                          None if unsure is None else unsure[box])
    if unsure is not None:
        unsure[box] |= _faint_marks(faint, plain, whole | unsure[box], cart, hard, usual, around, spacing) & cart & ~whole
    return out


def follow(hu, bone, hard, cart, tissue, spacing, big, raw, deep=None, log=None):
    """Bands that go on from a rib's end (big: the skeleton), added to the cartilage already found.
    raw: the scan itself, where hu has its noise filtered. Every place painted is checked on it for gaps.
    hard: bone, left-out bone included. tissue: voxels that may be cartilage at all.
    deep: places deep in the belly, where no rib ends (a vessel bright with dye can look like one)."""
    from . import segment as seg
    log = log or (lambda *a: None)
    done, gaps = np.zeros_like(cart), np.zeros_like(cart)
    if not big.any():
        return done
    vox_ml = np.prod(spacing) / 1000
    lean = tissue & ~seg._grow(hard, 1.5, spacing) & (hu > -40) & (hu < 260)
    total, weight = lean_blur(hu, lean, spacing)
    img = np.where(weight > 0.3, total / np.maximum(weight, 0.3), -1000)
    del total, weight
    lean &= img > 10
    inner = ndi.binary_erosion(lean, iterations=2) & ~seg._grow(cart, 3.0, spacing)
    muscle = muscle_level(img, inner)
    if muscle is None:
        return done
    wide, share_w = lean_blur(hu, lean, spacing, FIND_MM)
    line = np.where(share_w > 0.3, wide / np.maximum(share_w, 0.3), -1000)
    del wide, share_w
    if seg._spread((img - line)[inner]) > MAX_GRAIN_HU:      # (between two blurs, so fat in the muscle doesn't count)
        log("Too grainy to follow faint cartilage from the ends of the ribs")
        return done
    grain = patch_grain(raw, lean, inner, spacing)
    del inner
    near = seg._grow(big, 4.0, spacing) & ~seg._grow(big, 1.5, spacing)
    if deep is not None:
        near &= ~deep
    pad = np.ceil(seg._mm_to_vox(24.0, spacing)).astype(int)
    ball = seg._ball(seg._mm_to_vox(1.2, spacing))
    pieces, _ = ndi.label(cart, np.ones((3, 3, 3), bool))
    reader, begun = _Scan(hu, raw, lean, bone, hard, cart, spacing, muscle, grain), []
    # unless it is nearer to the cartilage found so far than to muscle, a band has to lead from one place to
    # another: a brighter strip of muscle starts at a rib too, and ends in nothing. (Halfway between the two, and
    # further in a grainy scan: there grain alone makes such strips.)
    sure = img[ndi.binary_erosion(cart) & lean]
    clear = np.inf
    if sure.size > 200:
        clear = muscle + max((float(np.median(sure)) - muscle) / 2, CLEAR_GRAINS * float(np.median(grain)))
    for step in STEPS_HU:
        check()
        level = muscle + step
        cand = lean & (line >= level) & (img >= level - 4) & (line < 200)
        cand = ndi.binary_opening(cand, structure=ball)
        lab, n = ndi.label(cand)
        if not n:
            continue
        ok = np.bincount(lab.ravel(), minlength=n + 1) * vox_ml >= MIN_ML
        ok[0] = False
        ok &= np.r_[False, seg._labels_hit(lab, n, near)]
        for j, o in enumerate(ndi.find_objects(lab), start=1):
            if not ok[j]:
                continue
            box = tuple(slice(max(a.start - p, 0), a.stop + p) for a, p in zip(o, pad))
            corner = np.array([a.start for a in box]) * np.array(spacing)
            for c, way in at_rib_end(lab[box] == j, near[box], bone[box], spacing):
                c = c + corner
                if any(np.linalg.norm(c - d) < 6.0 for d in begun):
                    continue
                parts, ended = walk(reader, c, way)
                if _is_band(reader, [v for q in parts for v in q], ended, clear):
                    begun.append(c)
                    _add_band(reader, parts, c, img, tissue, pieces, done, gaps)
    done &= ~gaps
    if done.any():
        log(f"Followed faint cartilage from the ends of the ribs ({done.sum() * vox_ml:.1f} ml, in a scan whose "
            f"muscle is {muscle:.0f} HU)")
    return done
