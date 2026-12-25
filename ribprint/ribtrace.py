"""Find a rib's faint wall by adding up the evidence along it.

A front rib's wall on the lung can be a few tenths of a millimeter thick. The scan's blur mixes it with
the lung, so voxel by voxel it reads like soft tissue, and so does an opening plugged with muscle. The
difference is in the shape of the whole profile through the wall, once enough of them are averaged.

Only true gaps on the lung are judged: places on the filled bone's surface with no seen bone anywhere through the wall.
At each one the profiles over a disc of wall DISC_MM in radius are read, straight through the wall, lined up on the lung's edge.
They are never read between slices, and with cubic interpolation in the slice: a straight line
between voxels blurs a thin wall away. Two explanations are then fitted, both with the scan's own blur:
- soft tissue, up to PLUG_HU brighter than usual, of any thickness from 0.6 to 3.2 mm, between the marrow and the outside;
- a thin band brighter than that.
The gain of the second over the first (in chi squared, with the grain measured in this scan's own muscle)
has to beat what the same steps give in this same scan where there is no bone: NULL_SHARE of the places
where soft tissue meets the lung. Walls with soft tissue on both sides are left alone: nothing in a scan
shows what "no wall" looks like right beside a bone there. An opening of 4 mm fails in its middle. Smaller ones and cracks are averaged away by
the disc, so a notch in the wall (_notches) fails too. Nothing within CLEAR_MM of a failing place is taken.
It adds no bone: it tells which part of what the fixes filled the scan backs up.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import ndtr

from .stopping import check, ndi

DEPTH = np.arange(-4.5, 1.51, 0.25)     # mm outward from the surface
DISC_MM = 1.3
PLUG_HU = 10.0
PLUG_MM = (0.6, 1.0, 1.4, 2.0, 2.6, 3.2)
WALL_MM = (0.3, 0.5, 0.8, 1.1)
NULL_SHARE = 99.0     # percent
CLEAR_MM = 1.3
THROUGH_MM = 2.2      # how deep "through the wall" is
LEAST_BAR = 40.0
NOTCH_MM = 2.2        # a small opening or a crack is a notch: darker than the wall this far off on both sides of it...
NOTCH_GRAINS = 2.0    # ...by this many times what grain alone does
STRIP_MM = (0.5, 1.2)  # looked for with narrow strips of wall, turned four ways: half width and half length (sigmas)
EDGE_HU = -400.0
FLAT = 0.4            # a wall seen flatter than this (share of its normal lying in the slice) isn't judged


def _normals(mask, at, spacing):
    """Outward normals at the voxels `at` of a mask."""
    f = ndi.gaussian_filter(mask.astype(np.float32), [1.2 / v for v in spacing])
    n = np.empty((len(at), 3), np.float32)
    top = np.array(f.shape) - 1
    for a in range(3):
        d = np.zeros(3, int)
        d[a] = 1
        n[:, a] = (f[tuple(np.maximum(at - d, 0).T)] - f[tuple(np.minimum(at + d, top).T)]) / spacing[a]
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)


def _read(curves, at, n, spacing, shift):
    """HU at DEPTH (+ shift) through the wall at the voxels `at`, each inside its own slice."""
    flat = np.maximum(np.hypot(n[:, 1], n[:, 2]), 0.05)
    u = (DEPTH[None] + np.reshape(shift, (-1, 1))) / flat[:, None]
    y = at[:, 1:2] + u * (n[:, 1] / flat)[:, None] / spacing[1]
    x = at[:, 2:3] + u * (n[:, 2] / flat)[:, None] / spacing[2]
    out = np.empty(u.shape, np.float32)
    for z in np.unique(at[:, 0]):
        k = at[:, 0] == z
        if z not in curves[1]:
            curves[1][z] = ndi.spline_filter(curves[0][z].astype(np.float32), 3, output=np.float32)
        out[k] = ndi.map_coordinates(curves[1][z], [y[k], x[k]], order=3, prefilter=False, mode="nearest")
    return out


def _lung_edge(v):
    """Where each profile falls into the lung, in mm; nan where it doesn't."""
    fall = (v[:, :-1] >= EDGE_HU) & (v[:, 1:] < EDGE_HU) & (np.abs(DEPTH[:-1]) < 1.45)
    k, i = fall.argmax(1), np.arange(len(v))
    return np.where(fall.any(1), DEPTH[k] + 0.25 * (v[i, k] - EDGE_HU) / np.maximum(v[i, k] - v[i, k + 1], 1), np.nan)


def _patch_means(curves, at, n, want, spacing):
    """Mean profile over the disc of wall round each of `want`. Returns (profiles, judged: it lies on the lung)."""
    if not len(want):
        return np.zeros((0, len(DEPTH))), np.zeros(0, bool)
    x = at * np.array(spacing)
    discs = cKDTree(x).query_ball_point(x[want], DISC_MM)
    used = np.unique(np.concatenate([np.asarray(d, int) for d in discs]))
    used = used[np.hypot(n[used, 1], n[used, 2]) > FLAT]
    e = np.full(len(at), np.nan)
    lined = np.zeros((len(at), len(DEPTH)), np.float32)
    if len(used):
        e[used] = _lung_edge(_read(curves, at[used], n[used], spacing, np.zeros(len(used))))
        used = used[np.isfinite(e[used])]
    if len(used):
        lined[used] = _read(curves, at[used], n[used], spacing, e[used])
    out, ok = np.zeros((len(want), len(DEPTH))), np.zeros(len(want), bool)
    for i, d in enumerate(discs):
        d = np.asarray(d, int)
        d = d[(n[d] @ n[want[i]] > 0.7) & np.isfinite(e[d])]
        if len(d) >= 4 and np.isfinite(e[want[i]]):
            out[i], ok[i] = lined[d].mean(0), True
    return out, ok


def _notches(curves, at, n, want, spacing):
    """How much darker the wall is at each of `want` than on both sides of it, in HU, along the direction where that is
    most so. Far below 0 where one side can't be seen."""
    if not len(want):
        return np.zeros(0)
    x = at * np.array(spacing)
    discs = cKDTree(x).query_ball_point(x[want], NOTCH_MM + 1.2)
    used = np.unique(np.concatenate([np.asarray(d, int) for d in discs]))
    used = used[np.hypot(n[used, 1], n[used, 2]) > FLAT]
    e = np.full(len(at), np.nan)
    if len(used):
        e[used] = _lung_edge(_read(curves, at[used], n[used], spacing, np.zeros(len(used))))
        used = used[np.isfinite(e[used])]
    line = np.full(len(at), np.nan)
    if len(used):
        v = _read(curves, at[used], n[used], spacing, e[used])
        line[used] = v[:, (DEPTH > -1.3) & (DEPTH < -0.4)].mean(1)
    out = np.full(len(want), -1e3)
    for i, d in enumerate(discs):
        d = np.asarray(d, int)
        me = n[want[i]]
        d = d[np.isfinite(line[d]) & (n[d] @ me > 0.6)]
        if len(d) < 6:
            continue
        a = np.cross(me, np.eye(3)[np.abs(me).argmin()])
        a /= np.linalg.norm(a)
        r = x[d] - x[want[i]]
        p, q = r @ a, r @ np.cross(me, a)
        for turn in np.arange(4) * np.pi / 4:
            g, h = p * np.cos(turn) + q * np.sin(turn), q * np.cos(turn) - p * np.sin(turn)
            far = np.exp(-0.5 * (h / STRIP_MM[1]) ** 2)
            w = [far * np.exp(-0.5 * ((g - o) / STRIP_MM[0]) ** 2) for o in (0.0, NOTCH_MM, -NOTCH_MM)]
            if min(s.sum() for s in w) < 0.8:
                continue
            here, one, other = ((s * line[d]).sum() / s.sum() for s in w)
            out[i] = max(out[i], min(one, other) - here)
    return out


def _models(blur, slant, spacing, thick):
    """Profiles of outside, band and marrow for every blur, place of the edge and thickness of the band."""
    flat = np.sqrt(1 - slant ** 2)
    out = []
    for b in (blur - 0.05, blur, blur + 0.05, blur + 0.1):
        s = np.sqrt((b * flat) ** 2 + (spacing[0] ** 2 / 12 + 0.2) * slant ** 2)
        for e in np.arange(-0.3, 0.31, 0.075):
            rise = ndtr((DEPTH - e) / s)
            for t in thick:
                past = ndtr((DEPTH - e + t) / s)
                out.append(np.stack([rise, past - rise, 1 - past], 1))
    return out


def _misfit(y, models, white, cap=None):
    """Least chi squared over the models. cap: band and marrow at most this bright."""
    y = y @ white.T
    best = np.full(len(y), np.inf)
    for m in models:
        m = white @ m
        c = y @ np.linalg.pinv(m).T
        if cap is not None:
            for held in ((1,), (2,), (1, 2)):
                bad = c[:, 1] > cap + 1e-6
                if held != (1,):
                    bad |= c[:, 2] > cap + 1e-6
                if not bad.any():
                    break
                free = [j for j in range(3) if j not in held]
                new = np.full((int(bad.sum()), 3), cap)
                new[:, free] = (y[bad] - cap * m[:, list(held)].sum(1)) @ np.linalg.pinv(m[:, free]).T
                c[bad] = new
        best = np.minimum(best, ((y - c @ m.T) ** 2).sum(1))
    return best


class _Scan:
    """What this scan says about itself: its blur, its soft tissue, its grain, and what "no wall" comes to."""

    def __init__(self, hu, bone, spacing):
        self.spacing, self.ok, self._made = spacing, False, {}
        rng = np.random.default_rng(0)
        depth = max(int(round(24.0 / spacing[0])), 9)
        edge = max(int(round(5.0 / spacing[0])), 2)
        skins, dips, soft, grain = [], [], [], {0.3: [], 0.5: [], 0.7: []}
        around = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(-1, 3)
        for part in (0.25, 0.4, 0.55, 0.7, 0.85):
            check()
            z = int(part * hu.shape[0]) - depth // 2
            if z < 0 or z + depth > hu.shape[0]:
                continue
            h = hu[z:z + depth].astype(np.float32)
            near = ndi.binary_dilation(bone[z:z + depth], iterations=max(int(4.0 / min(spacing[1:])), 1))
            tissue = ndi.binary_opening(h > EDGE_HU, iterations=3)
            plain = (ndi.uniform_filter((np.abs(h - 42) < 45).astype(np.float32), 5) > 0.93) & ~near
            inner = np.zeros_like(near)
            inner[edge:-edge, 20:-20, 20:-20] = True
            curves = (h, {})
            spots = np.argwhere(plain & inner)
            if len(spots) > 500:
                soft.append(float(np.median(h[plain & inner])))
                for slant, got in grain.items():
                    for p in spots[rng.integers(len(spots), size=60)]:
                        a = rng.random() * 2 * np.pi
                        nn = np.array([slant * rng.choice([-1, 1]), *(np.sqrt(1 - slant ** 2) * np.array([np.sin(a), np.cos(a)]))])
                        w = around * np.array(spacing)
                        d = w @ nn
                        k = (np.abs(d) < spacing[1] / 2) & ((w ** 2).sum(1) - d ** 2 < DISC_MM ** 2)
                        v = _read(curves, p + around[k], np.repeat(nn[None], int(k.sum()), 0), spacing, -d[k])
                        if v.min() > -70 and v.max() < 160:
                            got.append(v.mean(0))
            skin = tissue & ndi.binary_dilation(ndi.binary_opening(~tissue, iterations=2)) & ~near & inner
            skin = np.argwhere(skin)
            if len(skin) > 300:
                n = _normals(tissue, skin, spacing)
                good = np.flatnonzero(np.hypot(n[:, 1], n[:, 2]) > 0.55)
                want = rng.permutation(good)[:220]
                m, ok = _patch_means(curves, skin, n, want, spacing)
                ok &= (m[:, -3:].max(1) < -700)
                some = rng.permutation(good)[:120]
                dips.append(_notches(curves, skin, n, some, spacing))
                skins.append((m[ok], np.abs(n[want[ok], 0])))
        if not soft or not skins or min(len(v) for v in grain.values()) < 60 or sum(len(m) for m, _ in skins) < 150:
            return
        self.soft = float(np.median(soft))
        self.white = {}
        for slant, got in grain.items():
            y = np.array(got)
            y = y - y.mean(1, keepdims=True)
            c = y.T @ y / len(y)
            c = 0.95 * c + 0.05 * np.diag(np.diag(c)) + 16.0 * np.eye(len(c))
            self.white[slant] = np.linalg.inv(np.linalg.cholesky(c))
        m = np.concatenate([a for a, _ in skins])
        slants = np.concatenate([a for _, a in skins])
        # the blur, from how steeply soft tissue falls into the lung (away from fat, where a thin layer sharpens it)
        inside = m[:, (DEPTH > -3.6) & (DEPTH < -1.6)].mean(1)
        a, b = np.abs(DEPTH + 0.5).argmin(), np.abs(DEPTH - 0.5).argmin()
        share = (m[:, a] - m[:, b]) / (inside - m[:, -3:].mean(1))
        grid = np.arange(0.3, 1.2, 0.01)
        total = np.interp(-np.clip(share, 0.3, 0.9), -(2 * ndtr(0.5 / grid) - 1), grid)
        plane = (total ** 2 - (spacing[0] ** 2 / 12 + 0.2) * slants ** 2) / (1 - slants ** 2)
        self.blur = float(np.clip(np.sqrt(np.clip(np.median(plane), 0.1, 1)), 0.4, 0.8))
        self.ok = True
        # in soft tissue on the lung the dips are grain (and layers of fat): the usual size of the largest of four
        dips = np.concatenate(dips)
        dips = dips[dips > -900]
        self.notch = float(NOTCH_GRAINS * np.std(dips)) if len(dips) > 100 else 15.0
        self.bar = max(float(np.percentile(self.gain(m, slants), NULL_SHARE)), LEAST_BAR)

    def gain(self, y, slants):
        """How much better a thin bright band explains each profile than soft tissue does."""
        keys = np.array(list(self.white))
        which = np.abs(np.asarray(slants)[:, None] - keys).argmin(1)
        out = np.zeros(len(y))
        for i, slant in enumerate(keys):
            k = which == i
            if not k.any():
                continue
            check()
            if slant not in self._made:
                self._made[slant] = [_models(self.blur, slant, self.spacing, t) for t in (PLUG_MM, WALL_MM)]
            soft, wall = self._made[slant]
            a = _misfit(y[k], soft, self.white[slant], self.soft + PLUG_HU)
            out[k] = a - np.minimum(a, _misfit(y[k], wall, self.white[slant]))
        return out


def _true_gaps(bone, seen, missing, spacing):
    """The voxels of `missing` on the bone's surface with no seen bone within THROUGH_MM behind them."""
    out = np.zeros_like(bone)
    size, pad = 40, max(int(np.ceil(4.0 / spacing[0])), 2) + 1
    for z in range(0, len(bone), size):
        check()
        zs = slice(max(z - pad, 0), z + size + pad)
        q = np.argwhere(missing[z:z + size])
        if not len(q):
            continue
        lo, hi = np.maximum(q.min(0) - 12, 0), q.max(0) + 13
        box = (zs, slice(lo[1], hi[1]), slice(lo[2], hi[2]))
        b = bone[box]
        at = np.argwhere(missing[box] & ndi.binary_dilation(~b))
        at = at[(at[:, 0] + zs.start >= z) & (at[:, 0] + zs.start < z + size)]
        if not len(at):
            continue
        n = _normals(b, at, spacing)
        hit = np.zeros(len(at), bool)
        for d in np.arange(0.4, THROUGH_MM + 0.01, 0.3):
            p = np.round(at - n * (d / np.array(spacing))).astype(int)
            hit |= seen[box][tuple(np.clip(p, 0, np.array(b.shape) - 1).T)]
        out[box][tuple(at[~hit].T)] = True
    return out


def seen_walls(hu, bone, seen, missing, exclude, spacing, log=None, debug=None):
    """The voxels of `missing` (bone the fixes filled) at which the scan does show the rib's wall.
    seen: bone found on the scan. exclude: where not to look (near cartilage: an open rib end is normal).
    hu: the scan itself, not blurred."""
    out = np.zeros_like(bone)
    gaps = _true_gaps(bone, seen, missing & ~exclude, spacing)
    if not gaps.any():
        return out
    scan = _Scan(hu, bone, spacing)
    if not scan.ok:
        return out
    every = np.ones((3, 3, 3), bool)
    air = ndi.binary_dilation(hu < EDGE_HU, structure=every, iterations=2)
    margin = [int(np.ceil(8.0 / v)) + 1 for v in spacing]
    gaps &= air                                    # soft tissue on both sides: not judged
    del air
    lab, _ = ndi.label(gaps, structure=every)
    parts = [(j, o) for j, o in enumerate(ndi.find_objects(lab), start=1) if (lab[o] == j).sum() >= 4]
    for j, o in parts:
        check()
        box = tuple(slice(max(a.start - m, 0), a.stop + m) for a, m in zip(o, margin))
        b = bone[box]
        at = np.argwhere(b & ndi.binary_dilation(~b))
        n = _normals(b, at, spacing)
        x = at * np.array(spacing)
        mine = lab[box][tuple(at.T)] == j
        want = np.flatnonzero(mine)
        y, ok = _patch_means((hu[box], {}), at, n, want, spacing)
        over = np.zeros(len(want))
        if ok.any():
            over[ok] = scan.gain(y[ok], np.abs(n[want[ok], 0])) / scan.bar
        good = over > 1
        if good.any():
            dip = np.full(len(want), -1e3)
            dip[good] = _notches((hu[box], {}), at, n, want[good], spacing)
            good &= dip <= scan.notch
        if good.any() and not good.all():
            good &= cKDTree(x[want[~good]]).query(x[want])[0] > CLEAR_MM
        out[box][tuple(at[want[good]].T)] = True
        if debug is not None:
            debug.append((at[want] + [s.start for s in box], over, good, ok))
    if log:
        log(f"Faint rib walls: {int(out.sum())} of {int(gaps.sum())} voxels of missing wall are shown by the scan "
            f"(blur {scan.blur:.2f} mm, soft tissue {scan.soft:.0f} HU, bar {scan.bar:.0f}, notch {scan.notch:.0f} HU)")
    return out


def mark_walls(hu, bone, cart, hard, fixes, kept, spacing, dye, log=None):
    """The one call from segment(): marks the filled walls that the scan backs up as seen (FIX_WALL), in
    place. The model with fixes stays as it is. hard: calcium and metal. Not on thick slices, and
    not on a scan with contrast dye: a bright vessel along a rib looks just like its wall."""
    from . import segment as seg
    if spacing[0] > seg.WALL_SLICE_MM or dye:
        return
    f = fixes[kept]
    fill = bone[kept] & ((f == seg.FIX_FILLED) | (f == seg.FIX_SEALED))
    seen = (bone[kept] & ~fill) | hard[kept]
    near = ndi.binary_dilation(cart[kept] | hard[kept], structure=np.ones((3, 3, 3), bool), iterations=3)
    f[seen_walls(hu[kept], bone[kept] | hard[kept], seen, fill, near, spacing, log)] = seg.FIX_WALL
