"""Finding bone and costal cartilage in a CT scan, without any AI model.

Bone is easy on CT: it is much brighter than everything else. Costal cartilage is
only a little brighter than muscle (roughly 80-200 HU vs 30-70 HU), so we smooth
the scan, look for cartilage-range tissue that touches bone at the front of the
chest, and throw away anything big enough to be a leak into muscle or organs.
Expect to touch up cartilage by hand on real scans; every threshold is a setting.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from functools import cache, lru_cache

import os
import re
from threading import Lock

import numpy as np
from scipy import ndimage as _plain   # only for the helpers of _share_out, which looks for Stop itself
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import accelerate
from .stopping import check, ndi as _ndi      # scipy.ndimage, noticing Stop between calls (ndi: see _Quick)

# --- the same answers, sooner -------------------------------------------------------------
# scipy.ndimage works on one core, over the whole scan at a time. What follows gives exactly
# its numbers (tests/test_phantom.py compares them), shared out over a few cores in blocks of
# slices. Anything out of the ordinary is handed on to scipy unchanged.
QUICK_VOXELS = 1_000_000      # smaller volumes than this aren't shared out (starting helpers takes time too)...
QUICK_SPREAD = 8_000_000      # ...for _spread_out, which is done sooner than most, not even these...
QUICK_LEAST = 20_000          # ...and the smallest go straight to scipy
QUICK_CORES = 8               # at most this many at once: the computer's memory can't feed more


def _cores() -> int:
    """How many blocks to work on at once: one core is left for the rest of the computer."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:                      # Windows and macOS
        n = os.cpu_count() or 1
    return max(1, min(n - 1, QUICK_CORES))


_helping = ContextVar("ribprint_helping", default=False)      # inside one of _share_out's helpers


def _share_out(work, n: int, least: int = 4, most: int = QUICK_CORES) -> None:
    """work(a, b) for blocks that together cover range(n), a few (`most`) at once. Stop is looked for before every
    block. This only returns, or raises, once every helper has ended: none outlives a stopped step."""
    check()
    cores = 1 if _helping.get() else min(_cores(), most, max(1, n // least))
    size = max(least, -(-n // (4 * cores)))
    blocks = [(a, min(a + size, n)) for a in range(0, n, size)]

    if cores == 1 or len(blocks) == 1:
        for block in blocks:
            check()
            work(*block)
        check()
        return

    def one(block):
        _helping.set(True)
        check()
        work(*block)
    with ThreadPoolExecutor(cores) as pool:     # (each helper gets this step's own stop flag: see stopping.watch)
        jobs = [pool.submit(copy_context().run, one, block) for block in blocks]
        try:
            for job in jobs:
                job.result()
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
    check()


@lru_cache(maxsize=64)
def _rows_of(shape: tuple, raw: bytes) -> tuple | None:
    """A structuring element as rows: [z][y] is how far the row that many slices and rows from the middle
    reaches to each side, -1 for no row. None unless it looks the same from every side, without gaps."""
    s = np.frombuffer(raw, bool).reshape(shape)
    if s.ndim != 3 or not all(k % 2 for k in shape) or not s[tuple(k // 2 for k in shape)]:
        return None
    if not (np.array_equal(s, s[::-1]) and np.array_equal(s, s[:, ::-1]) and np.array_equal(s, s[:, :, ::-1])):
        return None
    cz, cy, cx = (k // 2 for k in shape)
    right = s[cz:, cy:, cx:]                    # (one eighth of it is all of it)
    if any(np.diff(right.astype(np.int8), axis=a).max(initial=0) > 0 for a in range(3)) or cx > 250:
        return None                             # (a gap along one of the directions, or wider than _spread_out counts)
    return tuple(tuple(int(v) for v in row) for row in right[right.any((1, 2))].sum(2) - 1)


def _spread_out(mask: np.ndarray, rows: tuple, outside: bool) -> np.ndarray:
    """binary_dilation of `mask` (or, with `outside`, of what is not in `mask`) by the rows of _rows_of.
    A voxel is reached if, in some row near it, `mask` comes as close as that row of the element reaches."""
    n, _, nx = mask.shape
    out = np.zeros(mask.shape, bool)
    up, most = len(rows) - 1, min(max(map(max, rows)), nx - 1)
    down = [[(z, min(row[y], most)) for z, row in enumerate(rows) if row[y] >= 0] for y in range(len(rows[0]))]

    def work(a, b):
        for lo in range(max(a - up, 0), min(b + up, n), 4):         # (few slices at a time: they stay in the cache)
            hi = min(lo + 4, b + up, n)
            part = ~mask[lo:hi] if outside else mask[lo:hi]
            if not part.any():
                continue
            # how far `mask` is within each row, most + 1 for farther than any row reaches
            away, near = (~part).view(np.uint8), part.copy()
            for w in range(1, most + 1):
                near[:, :, w:] |= part[:, :, :-w]
                near[:, :, :-w] |= part[:, :, w:]
                away += ~near
            flat: dict = {}
            for y, reach in enumerate(down):
                if y >= away.shape[1] or not reach:
                    break
                if y:
                    beside = np.full(away.shape, 255, np.uint8)
                    beside[:, y:] = away[:, :-y]
                    np.minimum(beside[:, :-y], away[:, y:], out=beside[:, :-y])
                else:
                    beside = away
                for z, w in reach:
                    if lo - z < b and hi + z > a:
                        if z in flat:
                            flat[z] |= beside <= w
                        else:
                            flat[z] = beside <= w
            for z, reached in flat.items():
                for way in ((0,) if z == 0 else (z, -z)):
                    k0, k1 = max(lo + way, a), min(hi + way, b)
                    if k0 < k1:
                        out[k0:k1] |= reached[k0 - way - lo:k1 - way - lo]
    _share_out(work, n, max(4, 2 * up), 2 if mask.size >= QUICK_SPREAD else 1)      # (more than two only wait for each other)
    return out


class _Quick:
    """scipy.ndimage as stopping.ndi gives it, with the calls the search leans on shared out over the cores."""

    def __getattr__(self, name):
        return getattr(_ndi, name)

    @staticmethod
    def _rows(mask, structure, more):
        if more or not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.ndim != 3 or mask.size < QUICK_LEAST:
            return None
        s = _ndi.generate_binary_structure(3, 1) if structure is None else np.asarray(structure, bool)
        return _rows_of(s.shape, s.tobytes())

    def binary_dilation(self, input, structure=None, iterations=1, **more):
        found = self._rows(input, structure, more) if iterations >= 1 else None
        if found is None:
            return _ndi.binary_dilation(input, structure, iterations, **more)
        for _ in range(iterations):
            input = _spread_out(input, found, False)
        return input

    def binary_erosion(self, input, structure=None, iterations=1, **more):
        found = self._rows(input, structure, more) if iterations >= 1 else None
        if found is None:
            return _ndi.binary_erosion(input, structure, iterations, **more)
        for _ in range(iterations):
            input = _spread_out(input, found, True)
            np.logical_not(input, out=input)
            for a, k in enumerate((len(found) - 1, max(y for r in found for y, w in enumerate(r) if w >= 0), max(map(max, found)))):
                if k:                           # beyond the scan counts as empty
                    edge = np.moveaxis(input, a, 0)
                    edge[:k] = False
                    edge[-k:] = False
        return input

    def binary_opening(self, input, structure=None, iterations=1, **more):
        if self._rows(input, structure, more) is None:
            return _ndi.binary_opening(input, structure, iterations, **more)
        return self.binary_dilation(self.binary_erosion(input, structure, iterations), structure, iterations)

    def binary_closing(self, input, structure=None, iterations=1, **more):
        if self._rows(input, structure, more) is None:
            return _ndi.binary_closing(input, structure, iterations, **more)
        return self.binary_erosion(self.binary_dilation(input, structure, iterations), structure, iterations)

    def _lines(self, name, input, sizes, **more):
        """A filter made of one pass along each axis: every line of voxels is worked out by itself."""
        out = np.empty(input.shape, input.dtype)
        src, done = input, False
        for axis, size in enumerate(sizes):
            if size is None:
                continue
            done = True
            across = 1 if axis == 0 else 0
            pick = (lambda a, b: np.s_[:, a:b]) if across else (lambda a, b: np.s_[a:b])

            def work(a, b, src=src, axis=axis, size=size, pick=pick):
                getattr(_plain, name)(src[pick(a, b)], size, axis=axis, output=out[pick(a, b)], **more)
            _share_out(work, input.shape[across])
            src = out
        if not done:
            out[...] = input
        return out

    def binary_fill_holes(self, input, structure=None, **more):
        """What is empty and doesn't hang together with the outside is a hole."""
        if more or not isinstance(input, np.ndarray) or input.dtype != bool or input.ndim not in (2, 3) or not input.size:
            return _ndi.binary_fill_holes(input, structure, **more)
        if structure is not None and (np.shape(structure) != (3,) * input.ndim or not np.all(structure)):
            return _ndi.binary_fill_holes(input, structure)
        lab, n = self.label(~input, structure)
        filled = np.ones(n + 1, bool)
        for a in range(input.ndim):
            for end in (0, -1):
                filled[np.take(lab, end, a)] = False
        filled[0] = True
        return filled[lab]

    def label(self, input, structure=None, **more):
        """Blocks of slices numbered by themselves, then the pieces that go on from one to the next given one
        number. scipy numbers pieces in the order in which their first voxels come, and so does this."""
        s = _ndi.generate_binary_structure(3, 1) if structure is None else np.asarray(structure, bool)
        n = len(input)
        cores = _cores() if not _helping.get() else 1
        if (more or not isinstance(input, np.ndarray) or input.dtype != bool or input.ndim != 3 or cores < 2 or n < 16
                or input.size < QUICK_VOXELS or s.shape != (3, 3, 3) or not np.array_equal(s, s[::-1, ::-1, ::-1])):
            return _ndi.label(input, structure, **more)
        lab = np.empty(input.shape, np.int32)
        size = max(8, -(-n // cores))
        cuts = list(range(0, n, size))
        many = [0] * len(cuts)

        def number(a, b):
            for i in range(a, b):
                part = np.s_[cuts[i]:cuts[i] + size]
                many[i] = _plain.label(input[part], s, output=lab[part])
        _share_out(number, len(cuts), 1)
        first = np.concatenate([[0], np.cumsum(many)])      # (piece k of block i is number first[i] + k)
        total = int(first[-1])
        if not total:
            return lab, 0
        pairs = []
        for i, z in enumerate(cuts[1:]):
            below, above = lab[z - 1], lab[z]
            for y, x in np.argwhere(s[2]) - 1:
                a = below[max(-y, 0):min(-y, 0) or None, max(-x, 0):min(-x, 0) or None]
                b = above[max(y, 0):min(y, 0) or None, max(x, 0):min(x, 0) or None]
                hit = (a > 0) & (b > 0)
                a, b = a[hit], b[hit]
                new = np.ones(len(a), bool)                 # (not the same two over and over)
                new[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1])
                pairs.append(np.stack([a[new] + first[i], b[new] + first[i + 1]]))
        a, b = np.concatenate(pairs, axis=1) if pairs else np.zeros((2, 0), int)
        count, group = connected_components(coo_matrix((np.ones(len(a), bool), (a, b)), (total + 1, total + 1)), directed=False)
        lowest = np.full(count, total + 1)
        np.minimum.at(lowest, group, np.arange(total + 1))
        rank = np.empty(count, np.int32)
        rank[np.argsort(lowest)] = np.arange(count)         # (number 0 is by itself and stays 0)
        new = rank[group]

        def renumber(a, b):
            for i in range(a, b):
                part = lab[cuts[i]:cuts[i] + size]
                names = np.concatenate([[0], new[first[i] + 1:first[i + 1] + 1]]).astype(np.int32)
                for z in range(len(part)):
                    part[z] = names[part[z]]
        _share_out(renumber, len(cuts), 1)
        return lab, count - 1

    def gaussian_filter(self, input, sigma, **more):
        if more or not isinstance(input, np.ndarray) or input.dtype != np.float32 or input.ndim != 3 or input.size < QUICK_VOXELS:
            return _ndi.gaussian_filter(input, sigma, **more)
        sig = [sigma] * 3 if np.ndim(sigma) == 0 else list(sigma)
        return self._lines("gaussian_filter1d", input, [v if v > 1e-15 else None for v in sig])

    def uniform_filter(self, input, size=3, **more):
        if more or not isinstance(input, np.ndarray) or input.dtype != np.float32 or input.ndim != 3 or input.size < QUICK_VOXELS:
            return _ndi.uniform_filter(input, size, **more)
        k = [size] * 3 if np.ndim(size) == 0 else list(size)
        return self._lines("uniform_filter1d", input, [v if v > 1 else None for v in k])


    def median_filter(self, input, size=None, **more):
        """The middle one of each voxel and its 26 neighbors (_middle_of_27), a small tile at a time."""
        if more or size != 3 or not isinstance(input, np.ndarray) or input.dtype != np.float32 or input.ndim != 3 \
                or input.size < QUICK_LEAST:
            return _ndi.median_filter(input, size, **more)
        out = np.empty(input.shape, input.dtype)
        nz, ny, nx = input.shape
        deep, wide = 4, max(8, 16384 // nx)     # (tiles that stay in the processor's cache)

        def work(a, b):
            for z in range(a, b, deep):
                check()
                z1 = min(z + deep, b)
                for y in range(0, ny, wide):
                    y1 = min(y + wide, ny)
                    tile = np.pad(input[max(z - 1, 0):z1 + 1, max(y - 1, 0):y1 + 1],
                                  ((int(z == 0), int(z1 == nz)), (int(y == 0), int(y1 == ny)), (1, 1)), mode="edge")
                    if np.isnan(tile.min()):    # (no number: neither more nor less than another)
                        out[z:z1, y:y1] = _plain.median_filter(tile, size=3)[1:-1, 1:-1, 1:-1]
                    else:
                        out[z:z1, y:y1] = _middle_of_27(tile)
        _share_out(work, nz, 4, 2 if input.size >= QUICK_VOXELS else 1)
        return out


def _sort3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple:
    """The least, the middle one and the greatest of three, voxel by voxel."""
    low, high = np.minimum(a, b), np.maximum(a, b)
    mid, high = np.minimum(high, c), np.maximum(high, c)
    return np.minimum(low, mid), np.maximum(low, mid), high


# What is left to compare for the middle of a cube of 27 that is in order along all three directions
# (number 9 z + 3 y + x): of the two places named, the lesser goes to the first and the greater to the second,
# or only one of these ("<", ">") where the other is never needed. The middle one ends in place 13. There are
# only 980 such cubes of zeros and ones, and a network of comparisons that is right for those is right for all numbers.
MIDDLE_STEPS = """14<22 10>12 8<16 4>18 20<24 2>6 14:19 7:12 8:19 15<19 8:13 7:14 7>15 8:12 12:13 8:11 8:21 8>14 6:13 13:14
    14<21 5:18 13:18 11:18 6:18 14<18 14:20 14:15 15:20 13:14 11>13 13<20 13:15 12:15 6<15 12:14 13:14 12>13 5>6 6>13 13<14"""
MIDDLE_STEPS = [(int(a), way, int(b)) for a, way, b in re.findall(r"(\d+)([<>:])(\d+)", MIDDLE_STEPS)]


def _middle_step(cube: list) -> np.ndarray:
    """MIDDLE_STEPS on 27 arrays, which are used up."""
    spare = np.empty_like(cube[13])
    for a, way, b in MIDDLE_STEPS:
        if way == "<":
            np.minimum(cube[a], cube[b], out=cube[a])
        elif way == ">":
            np.maximum(cube[a], cube[b], out=cube[b])
        else:
            np.minimum(cube[a], cube[b], out=spare)
            np.maximum(cube[a], cube[b], out=cube[b])
            cube[a], spare = spare, cube[a]
    return cube[13]


def _middle_of_27(tile: np.ndarray) -> np.ndarray:
    """The median of 3x3x3 voxels, for all of `tile` but its outermost layer. Neighbors have most of
    their 27 in common, so putting them in order along one direction at a time is done once for all."""
    x = _sort3(tile[:, :, :-2], tile[:, :, 1:-1], tile[:, :, 2:])
    y = [_sort3(v[:, :-2], v[:, 1:-1], v[:, 2:]) for v in x]
    cube = [None] * 27
    for i in range(3):
        for j in range(3):
            v = y[i][j]
            cube[3 * j + i::9] = _sort3(v[:-2], v[1:-1], v[2:])
    return _middle_step(cube)


ndi = _Quick()

from . import ribtrace      # noqa: E402  (down here because it uses this ndi too, as bands and spine do)


def _count(lab: np.ndarray, n: int) -> np.ndarray:
    """np.bincount(lab.ravel(), minlength=n + 1) for a numbered volume, without its copy of 8 bytes a voxel."""
    total, one = np.zeros(n + 1, np.int64), Lock()

    def work(a, b):
        mine = np.bincount(lab[a:b].ravel(), minlength=n + 1)
        with one:
            total[:] += mine
    _share_out(work, len(lab), 4, 4 if lab.size >= QUICK_VOXELS else 1)
    return total


def _blur(src: np.ndarray, sigma) -> np.ndarray:
    """accelerate.gaussian_filter, shared out over the cores where no card does it."""
    job = accelerate._active.get()
    return (accelerate if job and job.driver else ndi).gaussian_filter(src, sigma)


def _farther_than(mask: np.ndarray, mm: float, spacing=None, or_just: bool = False) -> np.ndarray:
    """ndi.distance_transform_edt(mask, sampling=spacing) > mm (>= mm with or_just): which voxels of `mask` lie
    farther than that from anything outside it. The whole distance map isn't needed for that: it is slow, and takes about 50
    bytes a voxel. Whatever is outside is spread out by a ball of that size instead."""
    beyond = np.greater_equal if or_just else np.greater
    if mm < 0 or (or_just and mm == 0):         # (no distance is less than nothing)
        return np.ones(mask.shape, bool)
    sp = np.ones(3) if spacing is None else np.array(spacing, float)
    if not (mm / sp).max() < 250:               # a ball too big to be any quicker
        return beyond(ndi.distance_transform_edt(mask, sampling=spacing), mm)
    k = [np.arange(int(np.ceil(mm / v)) + 2) for v in sp]
    far = np.sqrt((k[0][:, None, None] * sp[0]) ** 2 + (k[1][None, :, None] * sp[1]) ** 2 + (k[2][None, None, :] * sp[2]) ** 2)
    # Voxels just mm away may be rounded one way or the other: only where all of them fall on the same side.
    # (And with nothing outside it scipy has an answer of its own)
    close = beyond(far[np.abs(far - mm) < 1e-6 * max(mm, 1.0)], mm)
    if mask.size < QUICK_LEAST or (close.any() and not close.all()) or mask.all():
        return beyond(ndi.distance_transform_edt(mask, sampling=spacing), mm)
    ball = ~beyond(far, mm)
    rows = tuple(tuple(int(v) for v in row) for row in ball[ball.any((1, 2))].sum(2) - 1)
    out = _spread_out(mask, rows, True)
    return np.logical_not(out, out=out)


def _rounds_to(mm: float) -> float:
    """The least distance that is `mm` or more once it is rounded to float32: a hair less than mm."""
    goal = np.float32(mm)
    half = (float(np.nextafter(goal, np.float32(-np.inf))) + float(goal)) / 2.0
    return half if np.float32(half) >= goal else float(np.nextafter(half, np.inf))


def _depth(mask: np.ndarray, spacing) -> np.ndarray:
    """ndi.distance_transform_edt(mask, sampling=spacing).astype(np.float32), worked out only where the mask is
    (bone is a small part of a scan): for each voxel the rows around it are looked at, nearest first, until
    the next is farther away than something outside the mask already seen."""
    def scipys():
        return ndi.distance_transform_edt(mask, sampling=spacing).astype(np.float32)
    box = _bbox(mask, 1, mask.shape)            # (what is nearest to a voxel of the mask is never outside this)
    if mask.size < QUICK_LEAST or box is None or mask.all():
        return scipys()
    sz, sy, sx = (float(v) for v in spacing)
    part = mask[box]
    nz, ny, nx = part.shape
    z, y, x = (q.astype(np.int32) for q in np.nonzero(part))
    # how far each voxel is from the end of its own run along the row; the edge of the scan is no end
    m = len(z)
    count = np.arange(m)
    new = np.ones(m, bool)
    new[1:] = (x[1:] != x[:-1] + 1) | (y[1:] != y[:-1]) | (z[1:] != z[:-1])
    run = np.cumsum(new) - 1
    start = np.flatnonzero(new)
    end = np.append(start[1:], m) - 1
    far = nx + 1
    left = np.where(x[start] == 0, far, 1)[run] + count - start[run]
    right = np.where(x[end] == nx - 1, far, 1)[run] + end[run] - count
    along = np.minimum(np.minimum(left, right), far).astype(np.uint16)
    del count, new, run, start, end, left, right
    square = (np.arange(far + 1) * sx) ** 2
    square[far] = np.inf
    best = np.empty(m, np.float32)
    todo, mm = np.arange(m), 12.0
    while len(todo):
        rz, ry = int(mm / sz) + 1, int(mm / sy) + 1
        if mm > 400 or nx >= 60000:
            return scipys()
        room = np.full((nz + 2 * rz, ny + 2 * ry, nx), far, np.uint16)      # (beyond the scan nothing is outside)
        room[rz:-rz, ry:-ry] = 0
        room[z + rz, y + ry, x] = along
        room = room.ravel()
        step = (ny + 2 * ry) * nx
        rows = sorted(((dz * sz) ** 2 + (dy * sy) ** 2, dz, dy) for dz in range(rz + 1) for dy in range(ry + 1) if dz or dy)
        rows = [r for r in rows if r[0] <= mm * mm]
        ways = [sorted({q * dz * step + w * dy * nx for q in (1, -1) for w in (1, -1)}) for _, dz, dy in rows]
        blocks = [todo[a:a + 30_000] for a in range(0, len(todo), 30_000)]
        more = [None] * len(blocks)

        def work(a, b):
            for i in range(a, b):
                check()
                mine = blocks[i]
                at = (z[mine] + rz).astype(np.int64) * step + (y[mine] + ry) * nx + x[mine]
                least = square[along[mine]]
                for k, ((off, _, _), way) in enumerate(zip(rows, ways)):
                    if k % 8 == 0:              # those that nothing farther can change are done
                        open_ = least > off
                        n = np.count_nonzero(open_)
                        if n < 0.8 * len(mine):
                            best[mine[~open_]] = np.sqrt(least[~open_])
                            mine, at, least = mine[open_], at[open_], least[open_]
                        if not n:
                            break
                    for w in way:
                        np.minimum(least, square[room[at + w]] + off, out=least)
                sure = least <= mm * mm
                best[mine[sure]] = np.sqrt(least[sure])
                more[i] = mine[~sure]
        _share_out(work, len(blocks), 1, 2)
        todo = np.concatenate(more)
        mm *= 2
        del room
    # Adding up in another order can differ in the last of 16 digits: only where float32 can't tell
    top = float(best.max()) * 1.001
    k = [np.arange(int(top / v) + 2) for v in (sz, sy, sx)]
    if np.prod([float(len(v)) for v in k]) > 5e7:
        return scipys()
    every = np.sqrt((k[0][:, None, None] * sz) ** 2 + (k[1][None, :, None] * sy) ** 2 + (k[2][None, None, :] * sx) ** 2)
    if ((every * (1 - 1e-14)).astype(np.float32) != (every * (1 + 1e-14)).astype(np.float32)).any():
        return scipys()
    out = np.zeros(mask.shape, np.float32)
    out[box][z, y, x] = best
    return out


def _median_under(away: np.ndarray, mm: float, exact) -> bool:
    """np.median(exact()) < mm, for distances of which `away` tells which are mm or more. Counting those
    settles it, unless they are exactly half: only then are the distances themselves worked out."""
    if np.isnan(mm):                            # (nothing is less than no number)
        return False
    n = 2 * np.count_nonzero(away)
    return n < away.size if n != away.size else bool(np.median(exact()) < mm)


def _depth_at(flat: np.ndarray, y: np.ndarray, x: np.ndarray, spacing) -> np.ndarray:
    """ndi.distance_transform_edt(flat, sampling=spacing)[y, x].astype(np.float32) for a few pixels of a slice."""
    rim = ~flat
    beside = np.zeros_like(flat)                # (the nearest pixel outside always has one inside next to it)
    beside[1:] |= flat[:-1]
    beside[:-1] |= flat[1:]
    beside[:, 1:] |= flat[:, :-1]
    beside[:, :-1] |= flat[:, 1:]
    rim = np.argwhere(rim & beside)
    if len(rim):
        sp, at = np.array(spacing, float), np.stack([y, x], 1)
        near = rim[cKDTree(rim * sp).query(at * sp)[1]]
        far = np.sqrt((((near - at) * sp) ** 2).sum(1))
        far[~flat[y, x]] = 0.0
        out = far.astype(np.float32)
        # (two equally near can differ in the last of 16 digits: only where float32 can't tell)
        if np.array_equal((far * (1 - 1e-14)).astype(np.float32), out) and np.array_equal((far * (1 + 1e-14)).astype(np.float32), out):
            return out
    return ndi.distance_transform_edt(flat, sampling=spacing)[y, x].astype(np.float32)


def _peaks(d: np.ndarray, h: float, least: float) -> np.ndarray:
    """skimage's h_maxima(d, h) & (d >= least): the tops of a thickness map (float32) that stand out by h.
    skimage sorts every voxel of the scan for it, which is slow and takes more memory than anything else in the
    search. A top at least `least` high is settled by what is higher than least - h, so only that is looked at."""
    out = np.zeros(d.shape, bool)
    if h > float(d.max()) - float(d.min()):
        return out
    at = np.flatnonzero(d > least - h - 0.05)
    top = d.ravel()[at]
    # (as skimage has it: a hair more than h, so that rounding can't leave less)
    level = top - h - 2 * np.finfo(np.float32).resolution * np.abs(top)
    # the numbers of the neighbors that count, among those kept; its own where there is none
    shape = tuple(n + 2 for n in d.shape)       # (padded, so that every voxel has 26 neighbors)
    number = np.full(shape, -1, np.int32)
    where = np.ravel_multi_index(tuple(q + 1 for q in np.unravel_index(at, d.shape)), shape)
    del at
    number = number.ravel()
    number[where] = np.arange(len(where), dtype=np.int32)
    steps = [np.ravel_multi_index(q, shape) - np.ravel_multi_index((1, 1, 1), shape)
             for q in np.ndindex(3, 3, 3) if q != (1, 1, 1)]
    beside = np.empty((len(where), len(steps)), np.int32)
    for k, step in enumerate(steps):
        check()
        other = number[where + step]
        beside[:, k] = np.where(other >= 0, other, np.arange(len(where), dtype=np.int32))
    del number
    # let each level flow on to its neighbors, never above their own height, until nothing changes
    todo = np.arange(len(where), dtype=np.int32)
    waits = np.zeros(len(where), bool)
    while len(todo):
        check()
        new = np.minimum(top[todo], level[beside[todo]].max(1))
        up = new > level[todo]
        level[todo[up]] = new[up]
        waits[beside[todo[up]]] = True
        todo = np.flatnonzero(waits).astype(np.int32)
        waits[todo] = False
    found = (top - level >= h) & (top >= least)
    out[tuple(q - 1 for q in np.unravel_index(where[found], shape))] = True
    return out


@dataclass
class Settings:
    # --- noise cleanup (applied to a copy of the scan; the original is untouched)
    denoise: bool = False           # median filter: removes speckle, but also erodes thin bone shells
    smooth_mm: float = 1.0          # then a light blur for bone
    # --- bone
    bone_hu: float = 200.0          # clearly bone at or above this
    bone_low_hu: float = 150.0      # also keep 'maybe bone' down to this when it joins clear bone. Catches
                                    #    thin walls (breastbone, front rib ends) that blur below bone_hu.
                                    #    0 turns it off.
    thin_smooth_mm: float = -1.0    # in-slice blur for 'maybe bone'. -1 = automatic: the lightest blur that
                                    #    keeps scan noise under thin_noise_hu, so 1-pixel walls survive
                                    #    on clean scans; the step is skipped on scans too noisy for it
    thin_noise_hu: float = 16.0
    thin_wall_hu: float = 45.0      # the front ends of the ribs can have a wall one pixel thick that is
                                    # barely brighter than cartilage (100-250 HU) around dark marrow, so
                                    # they print as open, hollow hooks. Keep a pixel that is this much
                                    # brighter than the tissue on both sides of it (a thin bright wall)...
    thin_wall_min_hu: float = 90.0  # ...and at least this bright...
    thin_wall_reach_mm: float = 5.0  # ...no farther than this from bone already found (0 = off)
    skeleton_min_ml: float = 15.0   # thin walls and thin cartilage (below) only count next to a piece of bone
                                    # at least this big (rib cage, breastbone). Dye in the bowel passes for
                                    # small loose bits of bone, with thin bright folds of bowel wall around it
    bone_close_mm: float = 1.5      # seals pinholes in the bone surface left by noise
    rib_end_close_mm: float = 2.5   # where a rib meets its cartilage, seal gaps in its thin wall up to about
                                    # twice this and fill the marrow, so the rib end is solid (0 = off)...
    rib_end_reach_mm: float = 25.0  # ...for bone within this distance of cartilage (the hollow part of a rib
                                    # end can run this far back from the cartilage)
    rib_end_hull_ml: float = 6.0    # rib ends up to this size are also filled out to their outline in each
                                    # slice, which seals an end whose front wall is missing altogether
    fill_marrow: bool = True        # fill the soft inside of bones so prints are solid
    max_hole_mm2: float = 2500.0    # fill enclosed holes up to this area per slice (a vertebra is ~1500)
    hole_min_hu: float = 90.0       # ...but only if brighter than this on average, so real
                                    #    openings (spinal canal, gaps between bones) stay open
    fill_front_marrow: bool = True  # in the front half, also fill narrow dark holes: the breastbone and
                                    #    rib ends often hold fatty (dark) marrow inside a thin wall
    front_marrow_max_mm: float = 6.0  # ...only holes narrow enough to be marrow (at most this far from
                                      #    the wall), so wide openings stay open
    fill_sealed_ml: float = 60.0    # at the end, fill hollows sealed inside bone on every side (dark fatty
                                    #    marrow the rules above leave), up to this size (a whole lumbar vertebra's
                                    #    marrow fits; a body cavity doesn't); 0 = off. Only empty hollows walled
                                    #    by bone alone, never air: see fill_sealed_hollows
    min_bone_ml: float = 0.3        # drop bone specks smaller than this
    bridge_bone_mm: float = 12.0    # join bone pieces across gaps up to this long...
    bridge_bone_hu: float = 120.0   # ...if the gap is brighter than muscle (faint bone, not a joint space)
    # --- cartilage
    auto_cart_noise: bool = True    # compensate for high measured grain, without moving the HU sliders
    cart_smooth_mm: float = 3.0     # cartilage is faint: find it on a strongly blurred copy...
    cart_edge_smooth_mm: float = 1.0  # ...then trace its true edges on a lightly blurred one
    cart_edge_band_mm: float = 2.5  # how far the edge tracing may move outward
    cart_lo_hu: float = 85.0        # clear cartilage, after smoothing (muscle is ~30-55 there)
    cart_faint_min_hu: float = 65.0  # thin cartilage blurs fainter: pieces joined to clear cartilage are
                                     #    added down to halfway between this scan's cartilage and the
                                     #    tissue around it, but never below this. 0 turns that off.
    cart_faint_margin_hu: float = 25.0  # ...and never less than this above the tissue around it
    cart_hi_hu: float = 200.0
    cage_inset_mm: float = 30.0     # costal cartilage is part of the chest wall: nothing more than this far
                                    #    inside the ring of the ribs counts (organs sit there). 0 = off
    min_cart_ml: float = 0.05
    cart_max_thick_mm: float = 24.0  # cartilage is never thicker than this: anything thicker (heart,
                                     #    liver, other organs) is cut away before pieces are judged
    max_cart_piece_ml: float = 400.0  # a piece bigger than this is a leak; dropped. (All the front
                                      #    cartilage is one joined piece, often 100-200 ml.)
    cart_touch_mm: float = 4.0      # cartilage must come within this of bone
    bone_edge_mm: float = 1.5       # band around bone left out while finding cartilage
    cart_break_mm: float = 1.0      # opening radius that cuts thin bridges into muscle
    bridge_cart_mm: float = 12.0    # list the gaps in the cartilage up to this long...
    bridge_cart_hu: float = 65.0    # ...if the gap is brighter than muscle. They are never joined: a gap can
                                    #    be the very thing a slipping-rib patient needs to see
    cart_thin_max_ml: float = 8.0   # a cartilage only a few mm thick never reaches cart_lo_hu on the strong
                                    # blur. It still counts if it does on the light one (cart_edge_smooth_mm)
                                    # and touches bone: pieces up to this size (0 = off)...
    cart_thin_max_mm: float = 12.0  # ...and no thicker than this
    cart_thin_join_ml: float = 20.0  # faint pieces joined only to such thin cartilage: at most this big
    cart_thin_noise_hu: float = 7.0  # on scans whose lightly blurred copy is grainier than this, thin
                                     # cartilage must also stand out from the tissue right around it...
    cart_thin_grainy_hu: float = 9.0  # ...and grainier than this it is not looked for (noise there
                                      # would look like small bits of cartilage)
    follow_faint: bool = True       # cartilage hardly brighter than muscle: follow it from the end of its rib
                                    # as a band that stands out from this scan's own muscle (see bands.py)
    # --- spinal discs (printed with the cartilage, in the same material)
    find_discs: bool = True
    disc_lo_hu: float = 55.0        # discs are ~70-110 HU, a little brighter than muscle
    disc_hi_hu: float = 200.0
    disc_max_height_mm: float = 16.0  # tallest gap between two vertebrae we treat as a disc
    disc_min_width_mm: float = 18.0   # a disc is a wide, flat, round pad...
    disc_min_ml: float = 0.5
    disc_cut_mm: float = 2.0          # cut links thinner than ~2x this before judging shape
    find_vertebrae: bool = True       # find where one vertebra meets the next, even where the disc is too thin
                                      #    to show as a gap (upper back, worn or squashed discs): its dark line
                                      #    becomes disc. Also gives back to the bone 'discs' in the middle of a
                                      #    vertebra (dark spongy bone with no end plates around it)
    # --- calcium buildup (its own part, printed in a third color)
    find_calcium: bool = True
    calc_hu: float = 200.0            # calcium is at least this bright (cartilage is ~80-150)...
    calc_peak_hu: float = 300.0       # ...with a core at least this bright (ignores noise specks)
    calc_embed_frac: float = 0.5      # a loose spot counts if this share of its surroundings is cartilage/disc
    calc_max_piece_ml: float = 5.0    # loose bright pieces bigger than this are bone, not calcium
    calc_min_ml: float = 0.005
    disc_min_fill: float = 0.3        # ...that fills most of its bounding box (rules out
                                      #    the long curved strips of muscle between ribs)
    disc_layer_mm: float = 10.0       # thin discs merged into bone (thick slices): look for layers up to
                                      #    this tall inside the spine...
    disc_layer_depth_hu: float = 50.0  # ...that are at least this much darker than the bone right above
                                       #    and below them. 0 turns this off.
    disc_keep_hu: float = 120.0       # when filling holes in bone, flat holes between vertebrae
                                      #    darker than this are left open: they are discs
    # --- what goes in the model
    keep_shoulders: bool = False      # False leaves out the shoulder blades, collar bones and arm bones, so
                                      #    the model is the rib cage, spine and breastbone
    shoulder_far_mm: float = 20.0     # ...told apart by where they sit: more than this from the lungs
                                      #    (ribs hug the lungs)...
    shoulder_side_mm: float = 50.0    # ...and more than this to the side of the middle of the chest
    drop_dye: bool = True             # leave out small loose bright pieces deep in the belly, away from the
                                      #    skeleton and not wrapped in cartilage: contrast dye in the bowel,
                                      #    stones, calcified blood vessels. Calcium in cartilage stays.
    dye_depth_mm: float = 30.0        # ...at least this far under the skin...
    dye_gap_mm: float = 20.0          # ...and this far from the skeleton
    contrast_min_mm: float = 16.0     # IV contrast dye in the blood: parts of the bone mask thicker than this
                                      #    (few bones are) are checked, 0 = off...
    contrast_rim_hu: float = 50.0     # ...and are blood if their middle is this much brighter than their own
                                      #    edge (bone has a bright hard shell; a pool of blood fades at its edge)
    contrast_min_ml: float = 5.0      # ...only acted on when at least this much is found
    # --- metal (screws, plates, rods, wires, clips: its own part, printed in a fourth color)
    find_metal: bool = True
    metal_hu: float = 3000.0          # metal is far brighter than any bone: a piece counts only if a core of
                                      #    a few voxels is at least this bright (most scanners store metal as
                                      #    3071, their top value). Dense bone stays under about 2000, but sharp
                                      #    'lung' and 'bone' series push single voxels at its edge near 3000...
    metal_edge_hu: float = 2000.0     # ...and it reaches out through voxels at least this bright...
    metal_reach_mm: float = 1.5       # ...no farther than this from that core (CT blurs metal edges outward)
    metal_halo_mm: float = 1.5        # metal also brightens the voxels right around it: before bone and
                                      #    cartilage are looked for, the metal and this far around it are
                                      #    filled in from the tissue just outside, so bone isn't fattened
    metal_skin_mm: float = 3.0        # metal lying at the skin or outside the body (skin markers, ECG leads
                                      #    and pads, cables, jewelry) is not an implant: never part of the
                                      #    model, but kept apart ("skin_metal") to show, or print if chosen
    # --- possible skin markers that aren't metal (vitamin E or D capsules, plastic markers): small
    #     lumps sitting on the skin, never part of the model, kept apart ("skin_markers") to show
    find_markers: bool = False
    find_canal: bool = True           # fill the space inside the spinal canal as a separate soft part


PASSAGE_MM = 5.0      # dark soft tissue this wide that comes in from outside (the spinal canal, a nerve opening) is
PASSAGE_HU = 65.0     # never filled as marrow. Dark: under this, between muscle or spinal fluid and spongy bone...
PASSAGE_SHARE = 1 / 3  # ...and marrow may lie open to it over at most this share of its outline in a slice
PLATE_LOOK_MM = 5.0   # a disc's end plates: bone this close above and below it...
PLATE_STEP_HU = 45.0  # ...this much brighter than the disc (as in spine.find_joints)
EDGE_NEAR_MM = 3.0    # (judged this far to each side)
BONE_EDGE_HU = 25.0   # filled spongy bone this much brighter than what lies outside it: the scan shows its edge
DISC_TILT_DEG = 40.0  # a disc leans at most this much (as in spine.find_joints)
SPINE_WIDE_MM = 35.0  # these passages, and the joints below, are looked for this far to each side of the spine's
                      # middle: farther out are the ribs, whose dark marrow is no canal
JOINT_MM = 3.2        # sealing pinholes never fills a gap that runs this far both ways between two faces of bone...
JOINT_DIP_HU = 150.0  # ...at least this much brighter than it (gaps in spongy bone: about 100 or less)
OPEN_BALL_MM = 4.0    # in the model as found, an opening this wide in the seen wall opens all the marrow behind
                      # it (see walled_in_marrow). Smaller ones, near the scan's own blur, keep a pit...
OPEN_PIT_MM = 3.2     # ...this deep: through the wall and into the marrow
CANAL_MM = 10.0       # a passage this wide from the first slice to the last is a canal, not a bone's marrow
WALL_ALONG_MM = 20.0  # a thin wall traced next to bone is followed this much further along itself...
WALL_ALONG_HU = 60.0  # ...where it is at least this bright (see thin_walls)
WALL_SLICE_MM = 4.0   # ...and only on slices this thin: thicker ones blur a wall and an opening into the same thing
SHELL_OVER_HU = 35.0  # a closed shell (closed_shells) is at least this much brighter than the scan's soft tissue...
SHELL_GRAINS = 2.5    # ...and this many times the scan's grain...
SHELL_STEPS_HU = (0.0, 12.0, 25.0, 37.0, 50.0)   # ...or brighter still, where only that shows the dark inside
SHELL_LONG_MM = 4.8   # it goes on for this long, and so does the part of it that is missing...
SHELL_SEEN = 0.35     # ...and this much of it is bone found already
SHELL_RIM_MM = 1.8    # ...this deep from the outside
BREAK_DIP_HU = 40.0   # a wall this much darker than bone on both sides of it, within BREAK_REACH_MM, may lie in a break...
BREAK_REACH_MM = 4.0
HOLE_REACH_MM = 2.4   # the same for a small hole in a wall (closed_shells)
BREAK_NEAR_MM = 8.0   # ...and does if it alone joins two pieces of bone, as seen this near (see walls_in_breaks)
DIM_WALL_HU = 25.0    # a wall already seen goes on where the scan is still this much brighter than the marrow on one
                      # side and what lies outside on the other
DIM_WALL_MIN_HU = 50.0      # ...and at least this bright...
DIM_WALL_MM = 2.4     # ...looking this far to each side (see dim_walls)

# What each automatic step added, as marked in segment()'s "fixes" volume (uint8, one
# per voxel). The model "as found" is the model with the guesses among these (see guessed)
# taken back out. What the scan itself shows stays in it: the traced thin walls and the
# marrow walled in by seen bone.
FIX_FILLED = 1        # inside of a bone filled, or a pinhole in its surface sealed (bone)
FIX_BRIDGED = 2       # bone joined across a gap (bone)
FIX_INSIDE = 3        # marrow space inside seen bone, colored in: inferred, not seen (bone): see walled_in_marrow
FIX_SEALED = 4        # rib end made solid where it meets its cartilage (bone)
FIX_WALL = 5          # thin anterior wall traced from intensity ridges
FIX_PAD = 6           # plane fitted to a thin disc line
FIX_MARROW = 7        # apparent disc reclassified as vertebral marrow
FIX_WAS_BONE = 16
FIX_WAS_DISC = 32
FIX_KIND = 7          # the bits above
FIX_WAS_CARTILAGE = 8  # set with FIX_BRIDGED where the bridge was painted over found cartilage
FIX_NAMES = {FIX_FILLED: "filled", FIX_BRIDGED: "bridged", FIX_SEALED: "sealed", FIX_WALL: "wall",
             FIX_PAD: "pad", FIX_MARROW: "marrow", FIX_INSIDE: "inside"}
FIX_SEEN = (FIX_WALL, FIX_INSIDE)      # part of the model as found too: walls followed on the scan, and what they wall in
_GUESSED = np.array([k != 0 and k not in FIX_SEEN for k in range(FIX_KIND + 1)])


def guessed(fixes: np.ndarray) -> np.ndarray:
    """Where an automatic fix added something the scan doesn't show: what the model as
    found leaves out."""
    return _GUESSED[fixes & FIX_KIND]


def fixes_ml(fixes: np.ndarray, spacing) -> dict:
    """How much each automatic fix added, in ml: {"filled": .., "bridged": .., ...}."""
    counts = np.bincount((fixes & FIX_KIND).ravel(), minlength=FIX_KIND + 1)
    vox_ml = float(np.prod(spacing)) / 1000.0
    return {name: round(float(counts[code]) * vox_ml, 2) for code, name in FIX_NAMES.items()}


def export_fixes(fixes, z_range, auto=None, edits=None, no_edit=None, found=False):
    """Count the repair voxels in the masks actually sent to the mesher.
    Search candidates can be outside the selected slices, replaced or disabled."""
    counts = np.zeros(FIX_KIND + 1, np.int64)
    overlap = 0
    if fixes is not None:
        lo, hi = z_range
        for start in range(lo, hi, 16):
            sl = slice(start, min(start + 16, hi))
            selected = fixes[sl]
            if found:
                selected = np.where(guessed(selected), 0, selected)     # none of these are in it
            if auto is not None:
                # A disabled fix restores a different tissue or background.
                kind = selected & FIX_KIND
                expected = np.where(kind == FIX_PAD, 3, 1)
                selected = selected[(auto[sl] == expected) & (edits[sl] == no_edit)]
            counts += np.bincount((selected & FIX_KIND).ravel(), minlength=len(counts))
            overlap += int(np.count_nonzero(selected == (FIX_BRIDGED | FIX_WAS_CARTILAGE)))
    bridges = ["bone"] if counts[FIX_BRIDGED] else []
    note = ""
    if bridges:
        note = ("Artificial bone bridges may hide real separations. "
                "Check the source slices before printing. ")
    if any(counts[k] for k in FIX_NAMES if k not in FIX_SEEN):
        note += "Includes automatic corrections. "
    elif counts[1:].any():
        what = [w for k, w in ((FIX_WALL, "thin bone walls traced on the scan"),
                               (FIX_INSIDE, "marrow behind bone seen on the scan")) if counts[k]]
        note += f"Includes {' and '.join(what)}. "
    note += "Faint tissue can look like a gap. See report.json for the search results and exported fix counts."
    return {"exported_fix_voxels": {name: int(counts[k]) for k, name in FIX_NAMES.items()},
            "exported_bone_bridge_over_cartilage_voxels": overlap, "bridge_materials": bridges,
            "repair_note": note,
            "repair_scope": "Join lists describe the search. Exported counts reflect the selected masks before meshing."}


def fix_pieces(fixes: np.ndarray, spacing) -> dict:
    """Each automatic fix split into its separate pieces (one filled bone inside, one
    bridge, one sealed rib end...), so each kind of fix can be turned down a piece at a
    time, the smallest kept longest. For each kind, by name:
      idx: flat voxel indices, piece by piece, shortest piece first
      starts: where each piece starts in idx (one more entry than there are pieces), so
              keeping the first n pieces adds idx[:starts[n]]
      length_mm: each piece's length along its longest direction, in that order
      ml: each piece's size
      vox, rank: every voxel of the kind in index order, and the place in that order of
              the piece holding it (for finding the piece at a voxel)
    Pieces touch along faces, edges or corners. Works on the marked voxels only, so
    a big scan needs no extra full-size copies."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    shape = fixes.shape
    sp = np.asarray(spacing, float)
    vox_ml = float(np.prod(sp)) / 1000.0
    flat = fixes.reshape(-1)
    nz = np.flatnonzero(flat)
    kinds = flat[nz] & FIX_KIND
    offsets = [(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
               if (dz, dy, dx) > (0, 0, 0)]                 # half of the 26 neighbors: each pair once
    out = {}
    for code, name in FIX_NAMES.items():
        check()
        idx = nz[kinds == code]                           # sorted, as flatnonzero gives them
        n = idx.size
        if n == 0:
            out[name] = {"idx": idx, "starts": np.zeros(1, np.int64), "length_mm": np.zeros(0),
                         "ml": np.zeros(0), "vox": idx, "rank": np.zeros(0, np.int64)}
            continue
        zyx = np.stack(np.unravel_index(idx, shape), 1)
        rows, cols = [], []
        for off in offsets:
            check()
            nb = zyx + off
            ok = np.all((nb >= 0) & (nb < shape), axis=1)
            j = np.ravel_multi_index(nb[ok].T, shape)
            pos = np.searchsorted(idx, j)
            pos[pos == n] = 0
            hit = idx[pos] == j
            rows.append(np.flatnonzero(ok)[hit])
            cols.append(pos[hit])
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        graph = sparse.coo_matrix((np.ones(rows.size, np.int8), (rows, cols)), shape=(n, n))
        m, comp = connected_components(graph, directed=False)
        order = np.argsort(comp, kind="stable")
        counts = np.bincount(comp, minlength=m)
        bounds = np.concatenate([[0], np.cumsum(counts)])
        mm = zyx[order] * sp
        length = np.empty(m)
        for c in range(m):
            check()
            p = mm[bounds[c]:bounds[c + 1]]
            if len(p) < 3:
                length[c] = float(np.ptp(p, axis=0).max()) + float(sp.min())
                continue
            q = p - p.mean(0)
            axis = np.linalg.svd(q, full_matrices=False)[2][0]     # the piece's longest direction
            t = q @ axis
            length[c] = float(t.max() - t.min()) + float(sp.min())
        rank_of = np.empty(m, np.int64)
        by_size = np.lexsort((counts, length))           # shortest first, then smallest
        rank_of[by_size] = np.arange(m)
        piece_order = np.argsort(rank_of[comp], kind="stable")
        sizes = counts[by_size]
        out[name] = {"idx": idx[piece_order], "starts": np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
                     "length_mm": length[by_size], "ml": sizes * vox_ml,
                     "vox": idx, "rank": rank_of[comp]}
    return out


def fix_piece_at(pieces: dict, voxel, shape) -> int:
    """The place (shortest first) of the piece of one kind of fix (an entry of
    fix_pieces) at or right next to a voxel (z, y, x), or -1 if none is there."""
    vox, rank = pieces["vox"], pieces["rank"]
    if vox.size == 0:
        return -1
    c = np.asarray(voxel, int)
    near = [c] + [c + (dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                  if (dz, dy, dx) != (0, 0, 0)]
    for p in near:
        if np.any(p < 0) or np.any(p >= shape):
            continue
        j = int(np.ravel_multi_index(tuple(p), shape))
        k = int(np.searchsorted(vox, j))
        if k < vox.size and vox[k] == j:
            return int(rank[k])
    return -1

FAINT_RING_MM = (5.0, 10.0)   # where to measure the tissue around clear cartilage
GRID_MM = 1.6                 # coarse copy used to judge where bones sit (quicker than full size)
SHOULDER_NEAR_MM = 6.0        # bone this close to the lungs is the inside of a rib: keep
SHOULDER_MID_MM = 15.0        # ...and so is bone this close to the middle (spine, breastbone)
SHOULDER_TOP_MM = 40.0        # collar bones lie around the top of the lungs...
SHOULDER_ABOVE_MM = 60.0      # ...up to this far above it (raised arms are followed from there)
SHOULDER_ARM_MM = 25.0        # bone this far out past the sides of the lungs is an arm
SHOULDER_MIN_ML = 10.0        # smaller finds are left alone
SHOULDER_SPINE_MM = 12.0      # a find reaching this close to the spine is a rib (a shoulder blade stays
                              #    5 cm or more from it): left alone
# IV contrast dye in the blood (contrast_blood)
CONTRAST_POOL_MM = 40.0       # dye counts as there only if a blood part this thick (a heart chamber) is found
CONTRAST_SHELL_MM = ((2.0, 3.2), (2.8, 4.2))      # a bone's shell shows this deep too, under an edge the scan blurs...
CONTRAST_SHELL_HU = 40.0      # ...brighter than the bone's middle by more than this. No blood is (measured on
                              # real scans: blood at most 26 HU, vertebrae at least 75)
CONTRAST_SPOTS_HU = (200.0, 800.0)      # a part whose hardest bits are this much brighter than its middle has bone in
                              # it (blood: at most 160; brighter still is undiluted dye, 980 and up)
CONTRAST_BACK_ML = 0.5        # a hard piece in the blood at least this big is bone (less can be lime in its wall)
CONTRAST_UNDILUTED_HU = 700.0 # ...unless a tenth of it is this much harder still: undiluted dye (958 and up; a
                              # breastbone: at most 456)
CONTRAST_STREAM_HU = 1900.0   # where a twentieth of a part is brighter than this on the scan itself, it is undiluted dye
                              # streaming in, with its streaks (bones of the trunk: at most 1800; teeth and the skull can
                              # be as bright, so only at the height of the lungs)
CONTRAST_LEVEL_SHARE = 0.7    # ...and other thick parts are blood only if at least this share as bright as it...
CONTRAST_LEVEL_MAX = 1.6      # ...and at most this many times as bright
CONTRAST_SPLIT_MM = 0.5       # parts of the bone are split where it narrows by at least this much
CONTRAST_GAP_HU = 120.0       # blood this much brighter than the inside of the bones is followed by brightness...
CONTRAST_DEEP_MM = 2.5        # ...only this deep inside the bone mask (bones' hard shells are at its edge)...
CONTRAST_SMOOTH = 1.0         # ...where no more mottled than the scan's own noise...
CONTRAST_WALL_MM = 5.0        # ...and from there out this far to the vessel's wall
CONTRAST_LUNG_SHARE = 0.6    # a small loose bright piece this much surrounded by lung is a dye-filled vessel
# telling organs from cartilage (organ_tissue)
ORGAN_BELOW_HU = 16.0         # an organ whose specks pass the cut-off is whole this far below it
ORGAN_STANDS_OUT_HU = 10.0    # cartilage against an organ is at least this much brighter than it...
ORGAN_AROUND_MM = 7.5         # ...compared with its average around there (width of the blur)

# telling bowel from cartilage (cartilage_mask, belly)
BELLY_ABOVE_MM = 140.0        # the bones this far above a slice close its ring at the front
BELLY_DEEP_MM = 25.0          # this far inside that ring is deep: real cartilage hardly ever is...
BELLY_SHARE = 0.4             # ...so a piece with more than this share of it that deep isn't one...
ONE_CARTILAGE_ML = 15.0       # ...unless it is no bigger than one cartilage, and runs on into a rib in the wall

BONE_SIDE_MM = 15.0           # thin bone walls are looked for this far beside the lungs (cartilage: rib_cage_limits)

# telling dye-filled blood and organs from bone (dye_filled_parts)
DYE_SHELL_MM = ((1.0, 2.0), (2.0, 3.0))  # a bone is brightest in one of these depths under its surface...
DYE_INNER_MM = (4.0, 6.5)     # ...and darker again here (a bone's shell is 1 to 3 mm thick)
DYE_SHELL_RISE = (0.6, 1.2)   # no shell / surely a shell: how much brighter it is, in units of the scan's noise
DYE_UNEVEN = (2.6, 4.5)       # as even as an organ / surely mottled: times this scan's own muscle
DYE_HARD_SPOTS = 2.0          # the brightest 5% of dye is at most this many times the noise over its inside
DYE_HARD_HU = 50.0            # ...and at most this much, so that noise can't hide a bone's shell
DYE_HARDER = 1.25             # clearly harder than the brightest of the dye
DYE_MAX_NOISE = 40.0          # HU (estimate_noise): above this, noise hides what tells bone from dye
DYE_MAX_HU = 400.0            # brighter dye than this is contrast_blood's; bone this solid can be even too
DYE_MARROW_MM = 4.0           # a rib's marrow is less than twice this across
DYE_JOINED = 0.08             # of its surface: more than this shared with bone is more than touching it
DYE_TOUCH_MM2 = 30.0          # with soft bone, a part of dye that shares more than this with anything else stays
DYE_DARK_HU = 100.0           # dyed organs are brighter than this right through; soft marrow is darker
DYE_BACK_ML = 1.0             # a clearly harder piece this big inside the dye stays, whatever it is
DYE_PROOF_ML = 5.0            # this much must pass all of it before anything is left out
DYE_PROOF_TOUCH = 0.02        # ...and of its surface at most this much touches bone (the end of a swollen rib: 0.04)
# solid, even bone (an ivory vertebra, a swollen rib) looks like dye, but is in line with the skeleton (_in_line)
DYE_LINE_MM = 18.0            # the next bone above and below is within this (a disc is thinner)...
DYE_LINE_SHARE = 0.5          # ...and covers at least this share of it (dye: at most 0.12 both ways; bone: 0.7 and up)
DYE_LINE_CUT = 0.9            # ...where the scan ends on the other side, this share (dye: at most 0.69; bone: 0.96)
DYE_LINE_ENDS = 0.2           # or bone runs into it from opposite sides, each at least this share of its own
                              # cross-section (dye: at most 0.06; bone: 0.38)
DYE_LINE_OPPOSITE = -0.7      # (the cosine between the two directions)
DYE_MAYBE_RISE = 0.3          # like DYE_SHELL_RISE, for a part that may be dye: only a warning hangs on it
DYE_LINE_ML = 100.0           # parts of dye that touch are also looked at as one, up to this size
# an organ that took up dye, standing free of the skeleton (loose_organs). Measured on 18 scans: organs / deep, thick bone
ORGAN_DYE_ML = 10.0           # only in a scan with dye in its blood, or this much of it in the bowel
ORGAN_CORE_MM = 3.0           # bone is cut into lumps where it is thinner than twice this (vessels, a rib just touching)
ORGAN_THICK_MM = 8.0          # half its thickness at least (kidneys: 9 and up; ribs: at most 5.4)
ORGAN_ML = 30.0               # smaller lumps are left alone
ORGAN_SKIN_MM = 40.0          # all but 5% of it is this deep under the skin (kidneys: 43 and up; ribs: at most 37)
ORGAN_GAP_MM = 15.0           # half of it is this far from all other bone (kidneys: 18 and up; most vertebrae: less)
ORGAN_TOUCH = 0.05            # at most this share of its surface touches other bone (kidneys: at most 0.037)
ORGAN_SOFT = 0.5              # its brightest 3% is at most this share of this scan's hard bone (kidneys: at most 0.42;
                              # the softest vertebrae, those of old bone, each taken by itself: 0.56)
ORGAN_HARD = 0.6              # anything in it this hard (the same share)...
ORGAN_HARD_ML = 0.5           # ...and this big, or joined to bone, can be bone against it: kept, with what is around it
# dye in the bowel and other bright bits deep in the belly (loose_dye)
DYE_CART_SHARE = 0.2          # a loose piece this much wrapped in cartilage is calcium in cartilage: keep
CART_VESSELS_MM = 60.0        # the vessels to the arms lie within this of the top of the cartilage search
                              # (10 mm above the lungs): no thin cartilage is followed there
LUNGS_CUT_SHARE = 0.75        # ...unless the scan starts further down: the last slice of lung is this much of the
                              # biggest one (measured: 0.04 to 0.10 at the top of the lungs, at most 0.68 40 mm below)
CART_UNEVEN = 1.32            # thin cartilage is at most this many times as uneven as the scan's clear cartilage
                              # (measured: up to 1.1 times, 1.3 with calcium in it; blurred rib ends 1.35 to 5 times)
CART_UNEVEN_MUSCLE = 1.5      # ...nor this many times as uneven as muscle in the scan (measured: up to 1.2 times;
                              # thin-walled rib 1.9 and 2.1)
CART_ALONG_BONE = 0.4         # ...with bone beside at most this share of its length (measured: up to 0.25; marrow
                              # and other soft pockets in bone 0.5 and more)
CART_GRAINY_MIN_ML = 0.35     # ...and, in scans over cart_thin_noise_hu, at least this big (measured on made-up
                              # scans: clumps of noise in muscle up to 0.17 ml at 9 HU of grain, 0.31 at 10)
CART_WRAPPED = 0.35           # ...and has at most this share of found cartilage around it (measured: tips up to
                              # 0.16, a lit liver 0.54)
CART_TIP_REACH_MM = 25.0      # how far the last, faintest part of a thin cartilage tip is followed
CART_TIP_FINE_MM = 0.6        # ...on a blur this fine
CART_FAT_EDGE_HU = 10.0       # about halfway from cartilage (100-110 HU) to fat (-90)
GRAINY_HU = 10.0              # warn when the lightly blurred scan is grainier than this (sharp 'lung' series)
CART_NOISE_SMOOTH_MM = 0.9    # extra in-slice smoothing before averaging on grainy scans
MUCH_CARTILAGE_ML = 300.0     # warn above this much cartilage (most chests have about 50-200 ml)
SKIN_BITS_MM = 5.0            # a small loose piece no deeper than this lies on the skin (without_skin_bits)
CAGE_BESIDE_MM = 20.0         # bone this far outside the lungs and ribs, seen from above, is no rib cage (cage_bone)
CAGE_FRONT_MM = 45.0          # ...but the breastbone can stand this far in front of them,
CAGE_FRONT_HALF_MM = 30.0     # this far to each side of the middle
CHEST_BELOW_MM = 130.0        # the chest, for the starting height: from this far below the lungs...
CHEST_ABOVE_MM = 40.0         # ...to this far above them


METAL_BODY_HU = 2500.0         # ...and the metal's body reaches out from that core through voxels this bright
METAL_MIN_CORE = 4             # a metal piece has at least this many touching voxels of metal_hu or more
                               # (sharp series push 1 or 2 voxels at the edge of dense bone that high)
METAL_DYE_MM = 3.0             # metal-bright pieces touching blood left out for contrast dye are dye too
METAL_STREAK_MM = 30.0         # how far metal streaks on CT reach, for the warning
METAL_NOTE = ("Only metal is found: screws, plates, rods, wires and clips. Plastic implants (such as PEEK "
              "cages and plates) look much like soft tissue on CT, so they are not in the model, even when "
              "their metal screws are. Very small metal (clips, thin wires) can be missed on thick-slice scans "
              "and then shows as bone. Tooth enamel and fillings show as metal if the scan reaches the mouth.")


MARKER_BUMP_MM = 7.0            # lumps on the body's outline narrower than about twice this are looked at
MARKER_ML = (0.02, 4.0)         # a skin marker's volume...
MARKER_MAX_MM = 25.0            # ...and its greatest length
MARKER_FAT_HU = (-250.0, -30.0)  # an oil capsule (vitamin E or D) reads like fat...
MARKER_DENSE_HU = 150.0         # ...a plastic marker, denser than skin (and below metal)
MARKER_SKIN_HU = (-30.0, 100.0)  # skin's brightness: a marker on the skin isn't covered by skin...
MARKER_COVERED = 0.3            # ...at most this share of its outside, where it meets the air, reads as skin
MARKER_REACH_MM = 6.0           # a thin marker the body's outline lost is looked for this close to the skin
MARKER_PEAK = 90                # a lump reads like its brightest part (this percentile): on a small lump most
                                #    voxels are blurred with the air, which only ever darkens them...
MARKER_CORE_ML = 0.04           # ...but this much of it must truly read as oil or plastic: a solid marker,
                                #    not a thin or fuzzy wisp blurred with the air (a nipple, a fold of skin
                                #    against the table pad, hair, the edge of a gown), which on a real
                                #    0.8 mm scan had at most 0.03 ml that did
MARKER_NOTE = ("Possible skin markers are small lumps on the skin that read like an oil capsule (vitamin E or D) "
               "or a plastic marker. They are picked out by their size, shape and brightness only: check each one "
               "on the slices. A lump can be something else on the skin, and a marker can be missed (one flattened "
               "against the skin, or one on a thick-slice scan).")


def possible_markers(hu: np.ndarray, body: np.ndarray, spacing, s: Settings) -> tuple[np.ndarray, dict]:
    """Small lumps on the skin that may be skin markers that aren't metal: an oil
    capsule (vitamin E or D, about fat's brightness) or a plastic marker (denser than
    skin, far below metal). Never part of the model: for show, and print if chosen.
    A lump is a piece of the body's outline that a disc of MARKER_BUMP_MM, rolled
    round the inside of the outline slice by slice, can't reach. One counts if it is
    marker-sized (MARKER_ML, MARKER_MAX_MM), reads like an oil capsule or a plastic
    marker (its brightest part, MARKER_PEAK, with at least MARKER_CORE_ML of it truly
    reading so), and isn't covered by skin (little of its
    outside, where it meets the air, reads as skin). So skin-colored bumps (a nipple, a
    mole, a skin growth), folds of fat, lumps under the skin and bone just under it
    don't count. Returns ((N, 3) z/y/x voxels, {"pieces", "oil", "dense", "ml"})."""
    none = np.zeros((0, 3), np.int32), {"pieces": 0, "oil": 0, "dense": 0, "ml": 0.0}
    box = _bbox(body, 1, hu.shape)
    if box is None:
        return none
    pad = int(np.ceil(MARKER_REACH_MM / min(spacing[1], spacing[2]))) + 1
    box = (box[0],) + tuple(slice(max(0, d.start - pad), d.stop + pad) for d in box[1:])
    b = body[box]
    h = hu[box]
    sy, sx = float(spacing[1]), float(spacing[2])
    bumps = np.zeros(b.shape, bool)
    for z in range(b.shape[0]):
        if not b[z].any():
            continue
        # the outline, with anything above air just outside it (body_mask's clean-up can take
        # off a thin marker lying on the skin)
        outline = b[z] | ((h[z] > -400) & (ndi.distance_transform_edt(~b[z], sampling=(sy, sx)) <= MARKER_REACH_MM))
        # opening by a disc of MARKER_BUMP_MM, from distances: what the disc can't reach is a lump
        inner = ndi.distance_transform_edt(np.pad(b[z], 1), sampling=(sy, sx))[1:-1, 1:-1] > MARKER_BUMP_MM
        if not inner.any():
            continue
        reach = ndi.distance_transform_edt(~inner, sampling=(sy, sx)) <= MARKER_BUMP_MM
        bumps[z] = outline & ~reach
    bumps &= h < s.metal_edge_hu               # metal is found as metal
    lab, n = ndi.label(bumps, np.ones((3, 3, 3), bool))
    if n == 0:
        return none
    vox_ml = float(np.prod(spacing)) / 1000.0
    keep = np.zeros(n + 1, bool)
    oil = dense = 0
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        piece = lab[sl] == i
        ml = piece.sum() * vox_ml
        size = np.array([d.stop - d.start for d in sl]) * np.asarray(spacing)
        if not MARKER_ML[0] <= ml <= MARKER_ML[1] or size.max() > MARKER_MAX_MM:
            continue
        mid = float(np.percentile(h[sl][piece], MARKER_PEAK))
        is_oil = MARKER_FAT_HU[0] <= mid <= MARKER_FAT_HU[1]
        is_dense = MARKER_DENSE_HU <= mid < s.metal_edge_hu
        if not (is_oil or is_dense):
            continue
        vals = h[sl][piece]
        solid = ((vals >= MARKER_FAT_HU[0]) & (vals <= MARKER_FAT_HU[1]) if is_oil
                 else (vals >= MARKER_DENSE_HU) & (vals < s.metal_edge_hu))
        if solid.sum() * vox_ml < MARKER_CORE_ML:
            continue
        grow = tuple(slice(max(0, d.start - 1), d.stop + 1) for d in sl)
        own = lab[grow] == i
        hg = h[grow]
        # its outside, where it meets the air: skin there means something under the skin (a
        # fold of fat, a lump, bone just under it such as a finger), not a marker on it
        outside = own & ndi.binary_dilation(~b[grow], np.ones((3, 3, 3), bool))
        if not outside.any():
            continue
        skin = (hg[outside] >= MARKER_SKIN_HU[0]) & (hg[outside] <= MARKER_SKIN_HU[1])
        if skin.mean() > MARKER_COVERED:
            continue
        keep[i] = True
        oil += int(is_oil)
        dense += int(is_dense)
    found = keep[lab]
    vox = np.argwhere(found).astype(np.int32) + np.array([d.start for d in box], np.int32)
    return vox, {"pieces": oil + dense, "oil": oil, "dense": dense, "ml": round(float(found.sum() * vox_ml), 2)}


def metal_mask(hu: np.ndarray, body: np.ndarray, spacing, s: Settings) -> tuple[np.ndarray, np.ndarray, dict]:
    """Metal in the scan: (inside, on_skin, info). inside is metal at least
    metal_skin_mm under the skin: implants (screws, plates, rods, sternal wires,
    clips). on_skin is metal at the skin or outside the body (ECG leads and pads,
    cables, jewelry), never part of the model. Found from the scan itself (not a
    blurred copy): a core of at least METAL_MIN_CORE voxels of metal_hu or more, the
    voxels of METAL_BODY_HU or more joined to it, and around those the voxels of
    metal_edge_hu or more up to metal_reach_mm away. Dense contrast dye where it is
    injected can be as bright as metal; segment() leaves out what sits in the dye it
    finds, and warns about the rest.
    info: {"scan_max_hu": brightest value, "can_find": whether the scan stores values
    bright enough to tell metal from bone}."""
    empty = np.zeros(hu.shape, bool)
    top = float(hu.max()) if hu.size else 0.0
    info = {"scan_max_hu": round(top, 0), "can_find": top >= s.metal_hu,
            # many voxels at exactly the brightest value: the scan cuts off brighter ones
            "clipped": bool(top < s.metal_hu and int((hu == top).sum()) >= 20)}
    if not info["can_find"]:
        return empty, empty.copy(), info
    body_hu = min(METAL_BODY_HU, s.metal_hu)
    box = _bbox(hu >= body_hu, int(np.ceil(s.metal_reach_mm / min(spacing))) + 2, hu.shape)
    if box is None:
        return empty, empty.copy(), info
    # the metal's body: voxels at least METAL_BODY_HU bright, joined to a core of at least
    # METAL_MIN_CORE touching voxels of metal_hu or more
    h = hu[box]
    cl, cn = ndi.label(h >= s.metal_hu, np.ones((3, 3, 3), bool))
    big = np.bincount(cl.ravel(), minlength=cn + 1) >= METAL_MIN_CORE
    big[0] = False
    bl, bn = ndi.label(h >= body_hu, np.ones((3, 3, 3), bool))
    with_core = np.zeros(bn + 1, bool)
    with_core[np.unique(bl[big[cl]])] = True
    with_core[0] = False
    c = with_core[bl]
    del cl, bl, h
    if not c.any():
        return empty, empty.copy(), info
    near = ndi.binary_dilation(c, structure=_ball(_mm_to_vox(s.metal_reach_mm, spacing)))
    edge = near & (hu[box] >= s.metal_edge_hu)
    lab, n = ndi.label(edge, np.ones((3, 3, 3), bool))
    if n == 0:
        return empty, empty.copy(), info
    has_core = np.zeros(n + 1, bool)
    has_core[np.unique(lab[c])] = True
    keep = has_core.copy()
    keep[0] = False
    # how deep under the skin each piece sits (median), from the body outline: measured
    # in a box wide enough that skin nearer than metal_skin_mm is always inside it
    pad = int(np.ceil(2 * s.metal_skin_mm / min(spacing))) + 1
    wide = tuple(slice(max(0, b.start - pad), min(dim, b.stop + pad)) for b, dim in zip(box, hu.shape))
    depth = ndi.distance_transform_edt(np.pad(body[wide], 1, constant_values=True), sampling=spacing)[1:-1, 1:-1, 1:-1]
    depth = depth[tuple(slice(b.start - w.start, b.stop - w.start) for b, w in zip(box, wide))]
    idx = np.arange(n + 1)
    deep = np.zeros(n + 1)
    if keep.any():
        deep[idx[keep]] = ndi.median(depth, lab, idx[keep])
    inside_ids = keep & (deep >= s.metal_skin_mm)
    skin_ids = keep & ~inside_ids
    inside, on_skin = empty, empty.copy()
    inside[box] = inside_ids[lab]
    on_skin[box] = skin_ids[lab]
    return inside, on_skin, info


def _metal_left_out(metal, dropped, blood, spacing, info, log):
    """Metal-bright pieces that sit mostly (half or more) within METAL_DYE_MM of
    bone left out of the model go with it: in blood left out for contrast dye they
    are dye at its densest, not metal; in a left-out shoulder or arm, they are part
    of it. Returns (metal kept, info)."""
    vox_ml = float(np.prod(spacing)) / 1000.0
    lab, n = ndi.label(metal, np.ones((3, 3, 3), bool))
    idx = np.arange(1, n + 1)
    size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    gone = np.zeros(n + 1, bool)
    groups = [("with_shoulders_ml", dropped)] if blood is None else \
        [("with_dye_ml", blood), ("with_shoulders_ml", dropped & ~blood)]
    for key, region in groups:
        if not region.any():
            continue
        near = _grow(region, METAL_DYE_MM, spacing)
        share = ndi.sum(near, lab, idx) / np.maximum(size, 1)
        hit = np.zeros(n + 1, bool)
        hit[1:] = (share >= 0.5) & ~gone[1:]
        if hit.any():
            ml = float(np.isin(lab, idx[hit[1:]]).sum() * vox_ml)
            info[key] = round(info.get(key, 0.0) + ml, 2)
            gone |= hit
            log("Left out " + (f"{ml:.2f} ml of metal-bright contrast dye (where it is densest, in the blood "
                               "left out)" if key == "with_dye_ml" else
                               f"{ml:.2f} ml of metal in the shoulders or arms left out"))
    if gone.any():
        metal = metal & ~gone[lab]
    return metal, info


def fill_in_metal(hu: np.ndarray, metal: np.ndarray, spacing, halo_mm: float) -> np.ndarray:
    """A copy of the scan with the metal filled in from the nearest voxel at least
    halo_mm away from it: a screw in a vertebra takes the bone's value, a plate lying
    on soft tissue takes the soft tissue's. Within halo_mm of the metal, a voxel keeps
    the lower of its own value and that one: the metal's glow only ever brightens, and
    this way bone is never copied out into the tissue beside it. Bone and cartilage
    are then looked for on this copy, so the glow doesn't turn into a shell of false
    bone around the metal. Each piece is done in its own small box, so this is quick."""
    out = hu.copy()
    grow = _mm_to_vox(halo_mm, spacing)
    lab, n = ndi.label(metal, np.ones((3, 3, 3), bool))
    pad = int(np.ceil(grow.max())) + 3
    for sl in ndi.find_objects(lab):
        box = tuple(slice(max(0, a.start - pad), min(dim, a.stop + pad)) for a, dim in zip(sl, hu.shape))
        m = ndi.binary_dilation(metal[box], structure=_ball(grow)) if halo_mm > 0 else metal[box]
        if m.all():
            continue
        near = ndi.distance_transform_edt(m, sampling=spacing, return_distances=False, return_indices=True)
        sub, raw = out[box], hu[box]
        fill = raw[tuple(i[m] for i in near)]
        own = metal[box][m]
        sub[m] = np.where(own, fill, np.minimum(raw[m], fill))
    return out


def _ball(radius_vox: np.ndarray) -> np.ndarray:
    r = np.maximum(np.ceil(radius_vox).astype(int), 0)
    zz, yy, xx = np.ogrid[-r[0]:r[0] + 1, -r[1]:r[1] + 1, -r[2]:r[2] + 1]
    rv = np.maximum(radius_vox, 1e-6)
    return (zz / rv[0]) ** 2 + (yy / rv[1]) ** 2 + (xx / rv[2]) ** 2 <= 1.0


def _mm_to_vox(mm: float, spacing) -> np.ndarray:
    return np.array([mm / s for s in spacing])


def _grow(mask: np.ndarray, mm: float, spacing) -> np.ndarray:
    """Quick dilation by about `mm`: small steps sideways (alternating + and square
    shapes, which together make a rounded octagon), then up and down. Much faster
    than one big ball on a full-size scan, and close enough for 'is it near'."""
    nxy = int(round(mm / min(spacing[1], spacing[2])))
    nz = int(round(mm / spacing[0]))
    fast = accelerate.grow(mask, nxy, nz)       # an NVIDIA card, when one is in use: same result
    if fast is not None:
        return fast
    if nxy + nz <= 0 or min(nxy, nz) < 0 or nxy > 250 or mask.dtype != bool or mask.ndim != 3 or mask.size < QUICK_VOXELS:
        return _grow_steps(mask, nxy, nz)
    # the steps in one go: `nxy` rows each way, rounded off by the (nxy + 1) // 2 of them shaped like a +
    return _spread_out(mask, ((*(min(nxy, 2 * nxy - (nxy + 1) // 2 - y) for y in range(nxy + 1)),),) * (nz + 1), False)


def _grow_steps(mask: np.ndarray, nxy: int, nz: int) -> np.ndarray:
    """_grow's steps on the CPU: `nxy` steps sideways, then `nz` slices up and down.
    The GPU form (accelerate.grow) has to match this voxel for voxel, and is checked
    against it at the start of every search."""
    out = mask
    plus = np.zeros((1, 3, 3), bool)
    plus[0] = ndi.generate_binary_structure(2, 1)
    square = np.ones((1, 3, 3), bool)
    for i in range(nxy):
        out = ndi.binary_dilation(out, structure=square if i % 2 else plus)
    if nz > 0:
        out = ndi.binary_dilation(out, structure=np.ones((3, 1, 1), bool), iterations=nz)
    return out


def _front_limit(body: np.ndarray) -> int:
    """Row (y) halfway between the front and the back of the body. Costal cartilage,
    the breastbone and the front rib ends are all in front of it; the spine is behind."""
    ys = np.nonzero(body.any(axis=(0, 2)))[0]
    return int((ys.min() + ys.max()) // 2) if len(ys) else body.shape[1] // 2


def _bbox(mask: np.ndarray, pad: int, shape) -> tuple | None:
    """Bounding box of `mask` as slices, grown by `pad` voxels."""
    if not mask.any():
        return None
    out = []
    for ax in range(3):
        idx = np.nonzero(mask.any(axis=tuple(a for a in range(3) if a != ax)))[0]
        out.append(slice(max(int(idx[0]) - pad, 0), min(int(idx[-1]) + pad + 1, shape[ax])))
    return tuple(out)


def _grid(spacing) -> tuple[list, np.ndarray]:
    """Block sizes for a coarse copy about GRID_MM per voxel, and its voxel size."""
    f = [max(1, int(round(GRID_MM / v))) for v in spacing]
    return f, np.array([v * k for v, k in zip(spacing, f)])


def _block_any(mask: np.ndarray, f) -> np.ndarray:
    """Coarse copy of a mask: a block counts if any voxel in it is set."""
    if all(k == 1 for k in f):
        return mask.copy()
    for axis, k in enumerate(f):                # one direction after the other: many times faster than any() over blocks
        lines = np.moveaxis(mask, axis, 0)
        out = lines[::k].copy()
        for i in range(1, k):
            more = lines[i::k]
            out[:len(more)] |= more             # (the last block can be cut short by the end of the scan)
        mask = np.moveaxis(out, 0, axis)
    return np.ascontiguousarray(mask)


def _block_full(small: np.ndarray, f, shape) -> np.ndarray:
    """A coarse mask back at full size."""
    return small.repeat(f[0], 0).repeat(f[1], 1).repeat(f[2], 2)[:shape[0], :shape[1], :shape[2]]


def _thick_parts(mask: np.ndarray, spacing, across_mm: float) -> np.ndarray:
    """The parts of `mask` thicker than `across_mm` (an opening with a ball of that
    size, done with two distance maps, which is far faster than a big ball)."""
    r = across_mm / 2.0
    pad = int(np.ceil(r / min(spacing))) + 2
    sl = _bbox(mask, pad, mask.shape)
    out = np.zeros_like(mask)
    if sl is None:
        return out
    sub = mask[sl]
    core = _farther_than(sub, r, spacing)
    near = _bbox(core, pad, core.shape)         # (all that lies within r of the core)
    if near is None:
        return out
    out[sl][near] = ~_farther_than(~core[near], r, spacing) & sub[near]
    return out


def _labels_hit(lab: np.ndarray, n: int, mask: np.ndarray) -> np.ndarray:
    """For labels 1..n, whether any of the label's voxels is in `mask`. (Much faster
    than ndi.maximum on a big scan.)"""
    hit = np.zeros(n + 1, bool)
    hit[lab[mask]] = True
    return hit[1:]


def _big_pieces(mask: np.ndarray, spacing, min_ml: float) -> np.ndarray:
    """The pieces of mask (corners touching count as joined) at least min_ml big."""
    lab, n = ndi.label(mask, structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return np.zeros_like(mask)
    big = _count(lab, n) * (np.prod(spacing) / 1000.0) >= min_ml
    big[0] = False
    return big[lab]


def _thinner_than(lab: np.ndarray, which: np.ndarray, spacing, max_mm: float) -> np.ndarray:
    """For labels 1..n (which[i-1] = check it): whether the piece is nowhere thicker
    than max_mm (no point more than max_mm/2 from its edge)."""
    out = np.zeros(len(which), bool)
    objs = ndi.find_objects(lab)
    for i in np.nonzero(which)[0]:
        sl = objs[i]
        if sl is None:
            continue
        piece = np.pad(lab[sl] == i + 1, 1)
        out[i] = 2 * float(ndi.distance_transform_edt(piece, sampling=spacing).max()) <= max_mm
    return out


def _remove_small(mask: np.ndarray, min_ml: float, spacing) -> np.ndarray:
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    vox_ml = np.prod(spacing) / 1000.0
    sizes = _count(lab, n)[1:] * vox_ml
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= min_ml
    return keep[lab]


def estimate_noise(hu: np.ndarray, body: np.ndarray, spacing, img: np.ndarray | None = None) -> float:
    """Rough CT noise level in HU, measured in soft tissue. About 10-25 is a normal
    scan; 40+ is noisy (low-dose, large patient, thick slices). With `img` (a blurred
    copy of `hu`), measures the noise left in that copy instead."""
    sm = _blur(hu, [1.5 / s for s in spacing])
    soft = body & (sm > 0) & (sm < 100)
    soft = ndi.binary_erosion(soft, iterations=2)
    if soft.sum() < 1000:
        return float("nan")
    resid = ((hu if img is None else img) - sm)[soft]
    check()
    middle = np.median(resid)
    check()
    mad = np.median(np.abs(resid - middle))
    # CT noise is grainy, so this residual misses part of it; 1.6 calibrates it
    # back on test scans with known noise.
    return float(1.6 * 1.4826 * mad)


def thin_blur(hu: np.ndarray, spacing, mm: float) -> np.ndarray:
    """Blur within each slice only. Used for thin bone walls, which mostly run up and
    down; blurring up and down too would smear vertebra end plates into thin discs."""
    return _blur(hu, [0.0, mm / spacing[1], mm / spacing[2]]) if mm > 0 else hu


def pick_thin_blur(hu: np.ndarray, body: np.ndarray, spacing, max_noise: float,
                   choices=(0.0, 0.5, 0.7, 1.0)) -> tuple[float | None, float]:
    """The lightest in-slice blur that brings the noise under max_noise, measured on
    a slab from the middle of the scan. Returns (blur_mm, or None if none is enough;
    the scan's noise)."""
    n = hu.shape[0]
    k = max(8, int(round(40.0 / spacing[0])))
    lo = max(0, n // 2 - k // 2)
    slab, bslab = hu[lo:lo + k].astype(np.float32), body[lo:lo + k]
    raw = estimate_noise(slab, bslab, spacing)
    if not np.isfinite(raw):
        return None, raw
    for b in choices:
        img = thin_blur(slab, spacing, b) if b > 0 else None
        if estimate_noise(slab, bslab, spacing, img) <= max_noise:
            return b, raw
    return None, raw


def body_mask(hu: np.ndarray) -> np.ndarray:
    """The patient's body: biggest blob above air, holes filled slice by slice.
    This drops the scanner table, blankets and air outside the body."""
    m = hu > -400
    m = ndi.binary_opening(m, iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = _count(lab, n)[1:]
    m = lab == (1 + int(np.argmax(sizes)))

    def fill(a, b):
        for z in range(a, b):
            m[z] = ndi.binary_fill_holes(m[z])
    _share_out(fill, len(m))
    return m


def denoise(hu: np.ndarray, spacing, smooth_mm: float, median: bool = True) -> np.ndarray:
    """Median filter (kills single-voxel speckle, keeps edges sharp) then a
    Gaussian blur of `smooth_mm`."""
    out = ndi.median_filter(hu, size=3) if median else hu
    if smooth_mm > 0:
        out = _blur(out, [smooth_mm / sp for sp in spacing])
    return out


def masked_smooth(hu: np.ndarray, keep: np.ndarray, spacing, smooth_mm: float,
                  limits=None, margin_mm=0.0, noise_slab=None) -> np.ndarray:
    """Normalized Gaussian in bounded slabs. Leave hu unchanged outside the
    requested cage and optional full-width noise slab. Each crop reads the
    complete SciPy kernel footprint, including weights outside the cage."""
    nz, ny, nx = hu.shape
    sig = [smooth_mm / sp for sp in spacing]
    hz, _, hx = (int(4 * v + 0.5) for v in sig)
    z0, z1, x0, x1 = limits or (0, nz, 0, nx)
    mz, _, mx = np.ceil(_mm_to_vox(margin_mm, spacing)).astype(int)
    z0, z1 = max(0, z0 - mz), min(nz, z1 + mz)
    x0, x1 = max(0, x0 - mx), min(nx, x1 + mx)
    ranges = [(z0, z1, x0, x1)]
    if noise_slab is not None and (z0, z1, x0, x1) != (0, nz, 0, nx):
        lo, hi = noise_slab
        ranges = [(z0, min(lo, z1), x0, x1), (lo, min(nz, hi), 0, nx),
                  (max(hi, z0), z1, x0, x1)]
    out = hu.copy()
    for start, stop, left, right in ranges:
        x = max(0, left - hx)
        end = min(nx, right + hx)
        depth = max(1, 12_000_000 // (ny * (end - x)))
        for a in range(start, stop, depth):
            b, z = min(stop, a + depth), max(0, a - hz)
            box = np.s_[z:b + hz, :, x:end]
            core = np.s_[a - z:b - z, :, left - x:right - x]
            mask = keep[box]
            num = _blur(np.where(mask, hu[box], 0).astype(np.float32, copy=False), sig)
            den = _blur(mask.astype(np.float32), sig)
            np.divide(num[core], den[core], out=out[a:b, :, left:right],
                      where=den[core] > 0.05, casting="unsafe")
            del num, den
    return out


def _narrow(hole: np.ndarray, spacing, max_mm: float) -> bool:
    """True if no point of `hole` is more than max_mm from its edge."""
    # (the middle of the box is no farther than this from its nearest side)
    if min((n + 1) // 2 * v for n, v in zip(hole.shape, spacing)) < max_mm - 1e-6:
        return True
    if hole.ndim != 3:                          # one slice
        return float(ndi.distance_transform_edt(np.pad(hole, 1), sampling=spacing).max()) <= max_mm
    return not _farther_than(np.pad(hole, 1), max_mm, spacing).any()


def _has_end_plates(lab: np.ndarray, which: int, at: tuple, hu: np.ndarray, slice_mm: float) -> bool:
    """Is the flat, dark hole numbered `which` (in the box `at`, dim 0 is up) a disc? True if bone
    clearly brighter than it lies close above AND below: the end plates of two vertebrae. A slice
    of marrow that was not filled has only more marrow there. True too where the scan ends too
    soon to tell."""
    n = max(1, int(round(PLATE_LOOK_MM / slice_mm)))
    at = (slice(max(at[0].start - n, 0), at[0].stop + n), *at[1:])
    hole, hu = lab[at] == which, hu[at]
    hole, hu = hole.reshape(len(hole), -1), hu.reshape(len(hu), -1)
    cols = np.flatnonzero(hole.any(0))
    hole, hu = hole[:, cols], hu[:, cols]
    ends = np.argmax(hole, 0), len(hole) - 1 - np.argmax(hole[::-1], 0)
    inside = float(hu[hole].mean())
    for end, way in zip(ends, (-1, 1)):
        best = -np.inf
        for i in range(1, n + 1):
            at = end + way * i
            ok = (at >= 0) & (at < len(hu))
            if 2 * ok.sum() < len(cols):
                break
            best = max(best, float(np.median(hu[at[ok], np.flatnonzero(ok)])))
        if np.isfinite(best) and best - inside < PLATE_STEP_HU:
            return False
    return True


def _beside_canal(bone: np.ndarray, spacing, from_y: int) -> np.ndarray | None:
    """Where the spine's canal and joints can be: behind row from_y, within SPINE_WIDE_MM of the
    spine's own middle in each slice (it can curve). Broadcasts to the scan's shape; None: no spine."""
    from . import pieces
    line = pieces.spine_line(bone, spacing)
    if line is None:
        return None
    beside = np.abs(np.arange(bone.shape[2])[None] - line[:, 1, None]) * spacing[2] <= SPINE_WIDE_MM
    return beside[:, None, :] & (np.arange(bone.shape[1]) >= from_y)[None, :, None]


def open_passages(bone: np.ndarray, hu_s: np.ndarray, spacing, from_y: int, below_hu: float) -> np.ndarray:
    """The spinal canal, the nerve openings and the soft tissue around the spine: dark tissue
    behind row from_y that a ball PASSAGE_MM wide reaches from outside without crossing bone.
    Judged in 3D, so it holds however the spine is tilted, and where the thin wall between a
    vertebra's marrow and the canal is missing in some slices: the ball stays in dark tissue."""
    out = np.zeros(bone.shape, bool)
    back = np.s_[:, from_y:]
    b, h = bone[back], hu_s[back]
    if not b.any():
        return out
    pixel = min(spacing[1], spacing[2])
    r = max(1, int(round((PASSAGE_MM / pixel - 1) / 2)))
    lab, n = ndi.label(~_swell(b, r, spacing) & (h < PASSAGE_HU))
    edge = np.zeros(n + 1, bool)
    for a in range(3):
        for end in (0, -1):
            edge[np.take(lab, end, a)] = True
    edge[0] = False
    out[back] = _swell(edge[lab], r + 1, spacing, ~b & (h < below_hu))
    return out


def fill_holes_smart(mask: np.ndarray, hu_s: np.ndarray, spacing,
                     max_area_mm2: float, min_mean_hu: float, front_y: int | None = None,
                     front_max_mm: float = 6.0, front_min_hu: float = -250.0,
                     flat_max_mm: float = 0.0, flat_min_hu: float = 120.0,
                     hu_raw: np.ndarray | None = None, passages: np.ndarray | None = None) -> np.ndarray:
    """Fill holes in the bone, slice by slice in the given directions (0 = across,
    1 = front view, 2 = side view), but only holes that are small and bright
    (spongy bone, noise), never dark ones (the spinal canal, the chest cavity, a
    real gap).
    If front_y is given, holes wholly in front of that row are also filled when
    they are dark but narrow (no point more than front_max_mm from the wall) and
    not air: that is fatty marrow inside the breastbone or a rib end. Wide dark
    holes stay open there too.
    flat_max_mm > 0: seen from the front or the side, a thin spinal disc is a flat
    'hole' between two vertebrae, as bright as some marrow. Flat holes (at most
    flat_max_mm tall, much wider than tall) are only filled if brighter than
    flat_min_hu or without the end plates of a disc, so discs stay open. Across the body a vertebra is a ring of bone,
    so its marrow is still filled from that direction. hu_raw: the unblurred scan,
    for judging how dark a thin disc is (a blur mixes in the bright end plates).
    passages (see open_passages) are never filled. Across the body they count as an edge too:
    marrow whose thin back wall is missing in a slice is still filled up to the spinal canal,
    and judged by its own brightness, not by an average with the canal's."""
    out = mask.copy()
    # Only the part of the scan holding bone needs looking at.
    box = _bbox(mask, 1, mask.shape)
    if box is None:
        return out
    m3, h3 = out[box], hu_s[box]
    r3 = hu_raw[box] if hu_raw is not None else h3
    p3 = passages[box] if passages is not None else None
    y_off = box[1].start
    def flat(o, sz, sw) -> bool:
        """Disc-shaped: at most flat_max_mm tall and much wider than tall."""
        tall = (o[0].stop - o[0].start) * sz
        wide = min((o[a].stop - o[a].start) * sw[a - 1] for a in range(1, len(o)))
        return tall <= flat_max_mm and wide >= max(10.0, 2.0 * tall)

    def cavities():
        """Whole cavities sealed in by bone on every side."""
        cav = ndi.binary_fill_holes(m3) & ~m3
        if p3 is not None:
            cav &= ~p3
        lab, n = ndi.label(cav)
        if not n:
            return
        ids = np.arange(1, n + 1)
        at = lab > 0                             # (the rest is nearly all of it)
        mean = ndi.mean(h3[at], lab[at], ids)
        ok = mean >= min_mean_hu
        objs = ndi.find_objects(lab)
        if flat_max_mm > 0 and ok.any():
            dark = ndi.mean(r3[at], lab[at], ids) < flat_min_hu
            for j in np.nonzero(ok & dark)[0]:
                if flat(objs[j], spacing[0], spacing[1:]) and _has_end_plates(lab, j + 1, objs[j], r3, spacing[0]):
                    ok[j] = False                   # a disc sealed in by bone rims
        if front_y is not None:
            for j in np.nonzero(~ok & (mean >= front_min_hu))[0]:
                if objs[j][1].stop + y_off <= front_y:
                    ok[j] = _narrow(lab[objs[j]] == j + 1, spacing, front_max_mm)
        keep = np.zeros(n + 1, bool)
        keep[1:] = ok
        m3[...] = m3 | keep[lab]

    # Across the body first (vertebrae and ribs are rings there), then whole sealed
    # cavities, then from the front and the side.
    for axis in (0, None, 1, 2):
        if axis is None:
            cavities()
            continue
        sp2 = [spacing[a] for a in range(3) if a != axis]
        max_px = max_area_mm2 / np.prod(sp2)
        y_dim = {0: 0, 1: None, 2: 1}[axis]      # which 2D axis is front-to-back
        def across(i, axis=axis, sp2=sp2, max_px=max_px, y_dim=y_dim):
            sl = [slice(None)] * 3
            sl[axis] = i
            sl = tuple(sl)
            m2 = m3[sl]
            if not m2.any():
                return
            p2 = p3[sl] if p3 is not None else None
            if p2 is None:
                holes = ndi.binary_fill_holes(m2) & ~m2
            elif axis == 0:
                holes = ndi.binary_fill_holes(m2 | p2) & ~m2 & ~p2
            else:
                holes = ndi.binary_fill_holes(m2) & ~m2 & ~p2
            if not holes.any():
                return
            lab, n = ndi.label(holes)
            ids = np.arange(1, n + 1)
            area = ndi.sum_labels(holes, lab, ids)
            mean = ndi.mean(h3[sl], lab, ids)
            small = area <= max_px
            if p2 is not None and axis == 0:
                # not walled by bone but by dark tissue: a blood vessel, an organ, cartilage
                rim = np.zeros(n + 1), np.zeros(n + 1)
                for a, b in (np.s_[1:, :], np.s_[:-1, :]), (np.s_[:, 1:], np.s_[:, :-1]):
                    for here, there in ((a, b), (b, a)):
                        at = lab[here]
                        for total, what in zip(rim, (~holes[there], p2[there])):
                            total += np.bincount(at[what], minlength=n + 1)
                small &= rim[1][1:] <= PASSAGE_SHARE * rim[0][1:]
            ok = small & (mean >= min_mean_hu)
            if flat_max_mm > 0 and axis != 0 and ok.any():
                objs = ndi.find_objects(lab)        # 2D: dim 0 is up-down here
                dark = ndi.mean(r3[sl], lab, ids) < flat_min_hu
                for j in np.nonzero(ok & dark)[0]:
                    if flat(objs[j], sp2[0], sp2[1:]) and _has_end_plates(lab, j + 1, objs[j], r3[sl], sp2[0]):
                        ok[j] = False               # flat and disc-dark: a disc, leave it
            if front_y is not None and (y_dim is not None or i + y_off < front_y):
                objs = None
                for j in np.nonzero(small & ~ok & (mean >= front_min_hu))[0]:
                    objs = objs or ndi.find_objects(lab)
                    if y_dim is None or objs[j][y_dim].stop + y_off <= front_y:
                        ok[j] = _narrow(lab[objs[j]] == j + 1, sp2, front_max_mm)
            keep = np.zeros(n + 1, bool)
            keep[1:] = ok
            fill = keep[lab]
            if p2 is not None and axis == 0:
                # beside a passage only what is spongy bone, not the dark tissue that goes on from it
                beside = np.r_[False, rim[1][1:] > 0]
                fill &= ~(beside[lab] & (h3[sl] < PASSAGE_HU))
            m3[sl] = m2 | fill
        # (one slice doesn't depend on another)
        _share_out(lambda a, b: [across(i) for i in range(a, b)], m3.shape[axis])
    out[box] = m3
    return out


_RIDGE_DIRS = ((0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, -1),
               (1, 0, 0), (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1))


def fill_sealed_hollows(bone: np.ndarray, other: np.ndarray, hu: np.ndarray, spacing,
                        max_ml: float, air_hu: float = -300.0, flat_max_mm: float = 0.0,
                        flat_min_hu: float = 120.0) -> tuple[np.ndarray, dict]:
    """Hollows sealed inside bone on every side: the voxels that can't reach the
    outside of the scan, even through a corner or an edge, and that nothing else was
    found in. Most are dark fatty marrow inside a rib or a vertebra, too dark for
    fill_holes_smart (which keeps dark holes open, as they can be real openings).
    Sealed in, they can't be seen on the model, but they make it hollow, count as
    extra surfaces and throw off its volume.
    Returns (the hollows to fill, {"filled": n, "filled_ml": .., "left": n, "left_ml": ..}).
    Left open: hollows that touch anything in `other` (cartilage, a disc, calcium,
    metal, or what was left out of the model, such as dye: a rib-end cup is sealed by
    seal_rib_ends, never here), hollows
    holding air (mean below air_hu) and hollows bigger than max_ml (a sealed-off
    body cavity must never be filled). flat_max_mm > 0: like fill_holes_smart, a flat,
    disc-dark hollow (at most flat_max_mm tall, much wider than tall, darker than
    flat_min_hu, between end plates) can be a disc between two vertebrae walled in by bony
    rims, so it stays open too. A real opening (spinal canal, a gap between bones, a hole through
    a bone) reaches the outside, so it is never sealed in. A joint space sealed all
    round by bone (bone already fused at its edges on the scan) is filled: it can't
    be seen from outside either way, and it shows as a fix on the slices.
    The scan's first and last slices count as a wall, not as a way out: where the scan
    stops part way along a bone (a low rib running on below it, a vertebra cut across),
    the marrow open only there is no opening in the body. Left open, the cut bone
    prints as a hollow tube, a slanting cut through a rib showing as an oval hole."""
    out = np.zeros(bone.shape, bool)
    info = {"filled": 0, "filled_ml": 0.0, "left": 0, "left_ml": 0.0}
    box = _bbox(bone, 1, bone.shape)
    if box is None or max_ml <= 0:
        return out, info
    vox_ml = float(np.prod(spacing)) / 1000.0
    b, o = bone[box], other[box]
    solid = b | o
    every = np.ones((3, 3, 3), bool)
    # with every one of the 26 neighbors counted as a way out, a hollow that only
    # meets the outside at a corner still counts as open. Where the bone reaches the
    # scan's first or last slice, a wall is put beyond it there (see above)
    caps = (1 if box[0].start == 0 else 0, 1 if box[0].stop >= bone.shape[0] else 0)
    walled = np.pad(solid, (caps, (0, 0), (0, 0)), constant_values=True) if any(caps) else solid
    hollow = ndi.binary_fill_holes(walled, structure=every)[caps[0]:walled.shape[0] - caps[1]] & ~solid
    lab, n = ndi.label(hollow, structure=every)
    if not n:
        return out, info
    ids = np.arange(1, n + 1)
    size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    at = lab > 0
    mean = ndi.mean(hu[box][at], lab[at], ids)
    del at
    # hollows next to anything that isn't bone (across a face, an edge or a corner)
    touches_other = np.zeros(n + 1, bool)
    if o.any():
        touches_other[np.unique(lab[ndi.binary_dilation(o, structure=every) & hollow])] = True
    ok = (~touches_other[1:]) & (mean >= air_hu) & (size * vox_ml <= max_ml)
    if flat_max_mm > 0:
        objs = ndi.find_objects(lab)
        for j in np.nonzero(ok & (mean < flat_min_hu))[0]:
            o = objs[j]
            tall = (o[0].stop - o[0].start) * spacing[0]
            wide = min((o[1].stop - o[1].start) * spacing[1], (o[2].stop - o[2].start) * spacing[2])
            if (tall <= flat_max_mm and wide >= max(10.0, 2.0 * tall)
                    and _has_end_plates(lab, j + 1, o, hu[box], spacing[0])):
                ok[j] = False                       # disc-shaped and disc-dark: maybe a disc
    keep = np.zeros(n + 1, bool)
    keep[1:] = ok
    out[box] = keep[lab]
    info = {"filled": int(ok.sum()), "filled_ml": round(float(size[ok].sum() * vox_ml), 2),
            "left": int((~ok).sum()), "left_ml": round(float(size[~ok].sum() * vox_ml), 2)}
    return out, info


def _swell(mask: np.ndarray, steps: int, spacing, within: np.ndarray | None = None) -> np.ndarray:
    """Grow a mask by `steps` pixels in every direction, close to a ball's shape, never
    leaving `within` (so it follows the marrow round a corner and never crosses a wall).
    Steps to the 6 and the 18 nearest voxels take turns."""
    pixel, up = min(spacing[1], spacing[2]), 0.0
    for i in range(steps):
        check()
        up += pixel
        tall = up >= spacing[0] - 1e-6        # slices thicker than pixels: up and down less often
        if tall:
            up -= spacing[0]
        far = 2 if i % 2 else 1               # how many of the three directions one step may use
        step = np.abs(np.indices((3, 3, 3)) - 1)
        out = ndi.binary_dilation(mask, (step.sum(0) <= far) & (tall | (step[0] == 0)))
        if within is not None:
            out &= within
            out |= mask
        mask = out
    return mask


def _near_mean(hu: np.ndarray, where: np.ndarray, spacing) -> np.ndarray:
    """The mean brightness of the voxels of `where` within about EDGE_NEAR_MM of each voxel."""
    size = [2 * int(np.ceil(EDGE_NEAR_MM / v - 0.5)) + 1 for v in spacing]
    w = ndi.uniform_filter(where.astype(np.float32), size)
    v = ndi.uniform_filter(np.where(where, hu, 0).astype(np.float32), size)
    return np.divide(v, w, out=np.full_like(v, np.nan), where=w > 1e-3)


def walled_in_marrow(bone: np.ndarray, fixes: np.ndarray, metal: np.ndarray, spacing,
                     min_piece_ml: float = 0.3, hu: np.ndarray | None = None,
                     from_y: int = 0) -> tuple[np.ndarray, dict]:
    """The filled marrow that lies behind bone SEEN on the scan, so it belongs in the model
    as found. The marrow itself is inferred from the bone round it, not seen: every text says
    it is colored in. The seen wall is the bone no fix added and the traced thin walls.
    Cartilage, discs and calcium are no wall. Metal is no bone either: it proves no marrow and
    joins nothing. But a screw fills the hole it sits in, so that hole is no opening.

    Judged in 3D, once, from the seen wall only, so no fill can hold up another. A ring in
    one slice proves nothing: a cup open to its cartilage is a ring in many slices. Asking
    for a hollow sealed on every side doesn't work either: a rib is one long tube, and one
    pinhole anywhere along it would empty all of it. So what an opening does goes by its size:
    - A ball OPEN_BALL_MM wide rolls in from outside through every opening it fits, however
      far it gets. All it reaches stays out: an open rib end is open down to its marrow, and
      a canal open from end to end.
    - A slit up to two pixels wide (a crack, the gap between two ribs) stays out as far as it goes.
    - Any other opening is too near the scan's own blur to follow. It keeps a pit OPEN_PIT_MM deep.
    (A wall whose voxels meet only at an edge or a corner is closed: a slanting wall one voxel
    thick always looks like that.)

    hu (the scan): behind row from_y (the spine), spongy bone that ends sideways against tissue
    BONE_EDGE_HU darker is closed there: the scan shows where it ends, even with no brighter wall in
    front of it (the back of a vertebra, thin around its vein).

    The first and last slices are no opening (see fill_sealed_hollows), except to a passage CANAL_MM
    wide that runs from one to the other. Marrow never ties two
    separate bones of min_piece_ml or more together.
    Returns (mask, {"openings": how many places the filled bone meets open tissue, "left_out_ml": filled
    bone left out: not walled in, or cut away to keep two bones apart, "inferred_ml": marrow colored in})."""
    out = np.zeros(bone.shape, bool)
    info = {"openings": 0, "left_out_ml": 0.0, "inferred_ml": 0.0}
    kind = fixes & FIX_KIND
    fill = bone & ((kind == FIX_FILLED) | (kind == FIX_SEALED) | (kind == FIX_MARROW)) & ((fixes & FIX_WAS_DISC) == 0)
    pixel = min(spacing[1], spacing[2])
    ball = max(1, int(round((OPEN_BALL_MM / pixel - 1) / 2)))         # its radius, in pixels
    box = _bbox(fill, 2 * ball + 2, bone.shape)
    if box is None:
        return out, info
    f3 = fill[box]
    filled = np.count_nonzero(f3)
    wall = (bone[box] & np.isin(kind[box], (0, FIX_WALL))) | ((fixes[box] & FIX_WAS_BONE) != 0)
    seen = wall | metal[box]
    del kind, fill
    faces, every = ndi.generate_binary_structure(3, 1), np.ones((3, 3, 3), bool)
    beyond = ~seen & ~f3
    # only what reaches the edge is outside: a hollow the fixes left inside a bone is no opening
    lab, n = ndi.label(beyond, structure=every)
    edge = np.zeros(n + 1, bool)
    for a in range(3):
        for end in (0, -1):
            edge[np.take(lab, end, a)] = True
    edge[0] = False
    beyond = edge[lab]
    del lab

    def reached(space, start, structure):
        """The parts of `space` that hang together with `start`."""
        check()
        lab, n = ndi.label(space, structure=structure)
        hit = np.zeros(n + 1, bool)
        hit[lab[start]] = True
        hit[0] = False
        return hit[lab]
    mouth = f3 & ndi.binary_dilation(beyond, structure=faces)      # filled marrow meeting the outside face to face
    def slits():
        """What is up to two pixels wide between seen bone: a crack, the gap between two bones."""
        wide = np.pad(seen, 2)
        return ~_swell(~_swell(wide, 1, spacing), 1, spacing)[2:-2, 2:-2, 2:-2] & f3
    if hu is not None and mouth.any():
        # looked at a voxel away from the seen wall, whose glow would brighten both sides
        glow = ndi.binary_dilation(seen, structure=every)
        in_, out_ = (_near_mean(hu[box], w & ~glow, spacing) for w in (f3, beyond))
        # and only where it faces sideways: what is open at its top or bottom is a passage
        shut = f3 & ndi.binary_dilation(beyond, structure=faces & (np.arange(3)[:, None, None] == 1))
        shut &= (in_ - out_ >= BONE_EDGE_HU) & ~slits()
        del glow, in_, out_
        shut[:, :max(from_y - box[1].start, 0)] = False
        seen |= shut
        f3 = f3 & ~shut
        mouth = f3 & ndi.binary_dilation(beyond, structure=faces)
        shut_, shut = shut, None
    else:
        shut_ = None
    openings = int(ndi.label(mouth, structure=every)[1])
    open_ = _swell(mouth, int(np.ceil(OPEN_PIT_MM / pixel - 1e-6)), spacing, f3)
    # (the swelling also steps across edges, so it slips through a slanting wall that is closed. A pit
    # is only what it reaches face to face)
    open_ = reached(open_, mouth, faces)
    grown = _swell(seen, ball, spacing)
    open_ |= _swell(reached(~grown, beyond, faces), ball, spacing, ~seen) & f3
    if box[0].start == 0 and box[0].stop == bone.shape[0]:
        wide = max(ball, int(round((CANAL_MM / pixel - 1) / 2)))
        lab, n = ndi.label(~_swell(grown, wide - ball, spacing) & f3, structure=faces)
        through = np.intersect1d(lab[0], lab[-1])
        if through.size and through[-1] > 0:
            open_ |= _swell(np.isin(lab, through[through > 0]), wide, spacing, f3)
        del lab
    del grown
    open_ |= reached(slits() | mouth, mouth, every)
    del beyond, mouth
    keep = f3 & ~open_
    del open_
    # each piece of marrow must lie against seen bone. Where one touches two bones (the two sides
    # of a break, say), it is cut through halfway between them, so they stay as apart as on the scan
    vox_ml = float(np.prod(spacing)) / 1000.0
    pieces, pn = ndi.label(wall, structure=every)
    big = _count(pieces, pn) * vox_ml >= min_piece_ml
    big[0] = False
    lab, m = ndi.label(keep, structure=every)
    good = np.zeros(m + 1, bool)
    cut = np.zeros_like(keep)
    for j, o in enumerate(ndi.find_objects(lab), start=1):
        check()
        o2 = tuple(slice(max(a.start - 1, 0), a.stop + 1) for a in o)
        mine, walls = lab[o2] == j, pieces[o2]
        near = np.unique(walls[ndi.binary_dilation(mine, structure=every)])
        good[j] = near[-1] > 0
        if big[near].sum() > 1:
            bone_ = np.where(np.isin(walls, near[big[near]]), walls, 0)
            at = ndi.distance_transform_edt(bone_ == 0, sampling=spacing, return_distances=False, return_indices=True)
            owner = np.where(mine | (bone_ > 0), bone_[tuple(at)], 0)
            del at
            # a voxel next to one that belongs to another bone goes
            low = np.where(owner > 0, owner, np.iinfo(owner.dtype).max)
            cut[o2] |= mine & (ndi.maximum_filter(owner, size=3) != ndi.minimum_filter(low, size=3))
    keep &= good[lab] & ~cut
    if shut_ is not None:
        keep |= shut_ & ndi.binary_dilation(keep, structure=every)
    out[box] = keep
    info = {"openings": openings, "left_out_ml": round(float((filled - np.count_nonzero(out)) * vox_ml), 2),
            "inferred_ml": round(float(np.count_nonzero(out) * vox_ml), 2)}
    return out, info


def ridge_strength(img: np.ndarray, spacing, dists_mm=(1.6, 2.4)) -> np.ndarray:
    """How much brighter each voxel is than the tissue on BOTH sides of it, along the
    direction where that is most true (looking dists_mm away). High on a thin bright
    wall, a pixel or two thick; about zero inside a thick bright part or on its edge,
    where one side is as bright as the voxel itself. The voxel must also be the
    brightest of its two next-door neighbors in that direction, so the blurred rim
    just beside a wall (which looks past the wall into dark marrow) doesn't count."""
    shape = img.shape
    dirs = []
    for d in _RIDGE_DIRS:
        length = float(np.sqrt(sum((d[a] * spacing[a]) ** 2 for a in range(3))))
        ks = sorted({max(1, int(round(mm / length))) for mm in dists_mm})
        dirs.append((d, ks))
    pad = [max(abs(d[a]) * max(ks) for d, ks in dirs) for a in range(3)]
    img = img.astype(np.float32, copy=False)
    p = np.pad(img, [(q, q) for q in pad], mode="edge")

    def at(d, k):
        return p[tuple(slice(pad[a] + k * d[a], pad[a] + k * d[a] + shape[a]) for a in range(3))]
    best = np.full(shape, -np.inf, np.float32)
    for d, ks in dirs:
        check()
        peak = img >= np.maximum(at(d, 1), at(d, -1))
        for k in ks:
            check()
            side = np.maximum(at(d, k), at(d, -k))
            np.maximum(best, np.where(peak, img - side, -np.inf), out=best)
    return best


def _blur_beside_air(t3: np.ndarray, blur_mm: float, spacing, mixed: bool = False) -> None:
    """Blur t3 in each slice, in place, with lung and air left out of it. mixed: leave out the
    voxels right beside them that are half lung too (they drag a thin wall on the lung far down).
    Not for dim_walls: its low limits would then take a small hole on the lung for a wall."""
    if blur_mm <= 0:
        return
    air = t3 < -300
    if mixed:
        air |= (t3 < 0) & ndi.binary_dilation(air, structure=np.ones((3, 3, 3), bool))
    sig = [0.0, blur_mm / spacing[1], blur_mm / spacing[2]]
    num = accelerate.gaussian_filter(np.where(air, 0, t3), sig)
    den = accelerate.gaussian_filter((~air).astype(np.float32), sig)
    ok = ~air & (den > 0.05)
    t3[ok] = num[ok] / den[ok]


def unbacked_walls(bone: np.ndarray, fixes: np.ndarray, followed: np.ndarray) -> np.ndarray:
    """The walls followed along themselves (see thin_walls) that turn out to have no marrow behind
    them, with the bits of filling round them. A thin bright band in soft tissue (muscle, a tendon,
    faint cartilage at the tip of the breastbone) looks just like a wall, but holds no marrow.
    Judged on the fixed model, where a rib that is still open has its marrow too."""
    out = np.zeros_like(bone)
    box = _bbox(followed, 6, bone.shape)
    if box is None:
        return out
    b3, kind, every = bone[box], fixes[box] & FIX_KIND, np.ones((3, 3, 3), bool)
    fill = b3 & np.isin(kind, (FIX_FILLED, FIX_INSIDE, FIX_SEALED, FIX_MARROW))
    # marrow lies deep in bone; a pinhole or notch smoothed over does not
    marrow = fill & ndi.binary_erosion(b3, structure=every)
    backed = ndi.binary_dilation(marrow, structure=every, iterations=3)
    drop = followed[box] & b3 & (kind == FIX_WALL) & ~backed
    drop |= fill & ~backed & ndi.binary_dilation(drop, structure=every)
    out[box] = drop
    return out


def cartilage_under_walls(drop: np.ndarray, cart: np.ndarray, bone: np.ndarray, hu_raw: np.ndarray,
                          low: float, high: float) -> np.ndarray:
    """Which voxels of walls taken out again (drop: unbacked_walls) are cartilage. They were called bone
    before cartilage was looked for, so they never had that label. Being surrounded by cartilage proves
    nothing: the scan itself has to read as cartilage there (low to high, averaged over the voxels next
    to it that aren't bone), and it may not tie two pieces of cartilage together. The rest stays empty."""
    out = np.zeros_like(drop)
    box = _bbox(drop, 3, drop.shape)
    if box is None:
        return out
    d3, c3, every = drop[box], cart[box], np.ones((3, 3, 3), bool)
    soft = (~bone[box]).astype(np.float32)
    share = ndi.uniform_filter(soft, 3)
    mean = ndi.uniform_filter(hu_raw[box] * soft, 3) / np.maximum(share, 1e-3)
    like = d3 & (mean >= low) & (mean < high) & (ndi.uniform_filter(c3.astype(np.float32), 3) > 0.5)
    pieces, _ = ndi.label(c3, structure=every)
    lab, _ = ndi.label(like, structure=every)
    for j, o in enumerate(ndi.find_objects(lab), start=1):
        o = tuple(slice(max(a.start - 1, 0), a.stop + 1) for a in o)
        mine = lab[o] == j
        near = np.unique(pieces[o][ndi.binary_dilation(mine, structure=every)])
        if (near > 0).sum() == 1:
            out[box][o] |= mine
    return out


def _between(img: np.ndarray, spacing, where: np.ndarray, fill: np.ndarray, bone: np.ndarray) -> np.ndarray:
    """Which voxels of `where` have marrow (`fill`) on one side and the outside of the bone on the
    other, both DIM_WALL_HU darker, along some direction within DIM_WALL_MM. Unlike ridge_strength
    it takes a wall several voxels thick and evenly bright. Not in a narrow gap between two much
    brighter places (two bones close together blur into each other and brighten the gap)."""
    out = np.zeros(img.shape, bool)
    at = np.nonzero(where)
    if not len(at[0]):
        return out
    v = img[at]
    good, gap = np.zeros(len(v), bool), np.zeros(len(v), bool)
    for d in _RIDGE_DIRS:
        check()
        length = float(np.sqrt(sum((d[a] * spacing[a]) ** 2 for a in range(3))))
        if length > DIM_WALL_MM:
            continue                          # thick slices: the next one is too far off to tell
        marrow, outside, bright = [], [], []
        for way in (1, -1):
            m, o, b = np.zeros(len(v), bool), np.zeros(len(v), bool), np.zeros(len(v), bool)
            for k in range(1, int(DIM_WALL_MM / length + 0.1) + 1):
                to = tuple(np.clip(at[a] + way * k * d[a], 0, img.shape[a] - 1) for a in range(3))
                side = img[to]
                dark = side <= v - DIM_WALL_HU
                m |= dark & fill[to]
                o |= dark & ~bone[to]
                if k <= 2:
                    b |= side >= v + 60
            marrow.append(m)
            outside.append(o)
            bright.append(b)
        good |= marrow[0] & outside[1] | marrow[1] & outside[0]
        gap |= bright[0] & bright[1]
    out[at] = good & ~gap
    return out


def dim_walls(hu_raw: np.ndarray, bone: np.ndarray, cart: np.ndarray, fixes: np.ndarray, spacing,
              blur_mm: float) -> np.ndarray:
    """The parts of the filled bone's outer rim where the scan does show the wall, too dim for
    thin_walls to start one: beside the lung a wall a pixel thick is blurred down to 50-90 HU,
    or is several voxels thick and only 100-150 HU, but it still stands out from the marrow on one
    side and what lies outside on the other (_between). Taken only
    where it goes on from bone already seen. Looked for only inside what the fixes fill, so it
    adds no bone to the model, joins nothing and takes no cartilage: it only tells which part
    of a fill the scan backs up. An opening has no such line and stays open. Not within two
    voxels of cartilage: where a rib end is open to it, the grain in the cartilage is as strong
    as this, and a few specks across the opening would pass for a closed end. Not on slices over
    4 mm thick either, which blur an opening and a thin wall into the same thing."""
    out = np.zeros(bone.shape, bool)
    if spacing[0] > WALL_SLICE_MM:
        return out
    kind = fixes & FIX_KIND
    fill = bone & ((fixes == FIX_FILLED) | (fixes == FIX_SEALED))
    box = _bbox(fill, 6, bone.shape)
    if box is None:
        return out
    every = np.ones((3, 3, 3), bool)
    b3 = bone[box]
    t3 = hu_raw[box].astype(np.float32)
    _blur_beside_air(t3, blur_mm, spacing)
    line = fill[box] & ndi.binary_dilation(~b3, structure=every, iterations=2) & (t3 >= DIM_WALL_MIN_HU)
    line &= ~ndi.binary_dilation(cart[box], structure=every, iterations=2)
    line &= _between(t3, spacing, line, fill[box], b3)
    seen = b3 & np.isin(kind[box], (0, FIX_WALL))
    lab, n = ndi.label(line | seen, structure=every)
    on = np.zeros(n + 1, bool)
    on[np.unique(lab[seen])] = True
    on[0] = False
    out[box] = line & on[lab]
    return out


def _dips(t3: np.ndarray, at: tuple, spacing, reach_mm: float) -> np.ndarray:
    """Which voxels of `at` have something BREAK_DIP_HU brighter within reach_mm on both sides, along a line."""
    v = t3[at]
    dip = np.zeros(len(v), bool)
    for d in _RIDGE_DIRS:
        check()
        length = float(np.sqrt(sum((d[a] * spacing[a]) ** 2 for a in range(3))))
        bright = []
        for way in (1, -1):
            b = np.zeros(len(v), bool)
            for k in range(1, max(int(reach_mm / length + 0.1), 1) + 1):
                to = tuple(np.clip(at[a] + way * k * d[a], 0, t3.shape[a] - 1) for a in range(3))
                b |= t3[to] >= v + BREAK_DIP_HU
            bright.append(b)
        dip |= bright[0] & bright[1]
    return dip


def walls_in_breaks(hu_raw: np.ndarray, bone: np.ndarray, fixes: np.ndarray, spacing,
                    blur_mm: float) -> np.ndarray:
    """The traced walls that run across a break in a bone. Two bone ends close together blur into
    each other, and what is left between them looks like a faint wall from one to the other. It
    is a dip along the bone, though: much brighter bone on both sides of it, and nothing else
    joining them there. The scan doesn't show bone in it, so in the model as found it stays open.
    A dim place in a real wall has the rest of the wall round it, and stays.
    Calcium or metal across it (a plate) doesn't join them. Nothing is taken out here; the caller
    marks it as a guess."""
    out = np.zeros_like(bone)
    walls = bone & ((fixes & FIX_KIND) == FIX_WALL)
    margin = [int(np.ceil(BREAK_NEAR_MM / v)) for v in spacing]
    box = _bbox(walls, max(margin), bone.shape)
    if box is None:
        return out
    w3, f3 = walls[box], fixes[box]
    t3 = hu_raw[box].astype(np.float32)
    _blur_beside_air(t3, blur_mm, spacing)
    at = np.nonzero(w3)
    dip = _dips(t3, at, spacing, BREAK_REACH_MM)
    del t3
    dips = np.zeros(w3.shape, bool)
    dips[at] = dip
    rest = ((bone[box] & ((f3 & FIX_KIND) == 0)) | ((f3 & FIX_WAS_BONE) != 0) | w3) & ~dips
    every, sub = np.ones((3, 3, 3), bool), out[box]
    need = 50.0 / float(np.prod(spacing))                  # 0.05 ml
    lab, _ = ndi.label(dips, structure=every)
    for j, o in enumerate(ndi.find_objects(lab), start=1):
        check()
        near = tuple(slice(max(a.start - m, 0), a.stop + m) for a, m in zip(o, margin))
        here = lab[near] == j
        pieces, n = ndi.label(rest[near], structure=every)
        big = np.bincount(pieces.ravel(), minlength=n + 1) >= need
        big[0] = False
        if big[np.unique(pieces[ndi.binary_dilation(here, structure=every)])].sum() > 1:
            sub[near] |= here
    return out


def thin_walls(hu_raw: np.ndarray, bone: np.ndarray, body: np.ndarray, spacing,
               s: Settings, blur_mm: float = 0.0, limits: tuple | None = None,
               followed: np.ndarray | None = None) -> np.ndarray:
    """Thin, faint bone walls joined onto bone already found, in the front half of the body.
    The front ends of the ribs are wide and hollow, with a wall that can be a
    pixel thick and barely brighter than cartilage (100-250 HU) around dark, fatty
    marrow. A plain cut-off either loses that wall (the rib ends print as open hooks)
    or swallows the cartilage next to it. A thin wall is told apart by being brighter
    than the tissue on BOTH sides of it; cartilage is evenly bright across.
    A wall found that way is then followed along itself, up to WALL_ALONG_MM: on the lung side a
    rib end can lack all other bone for a centimeter and more. It may get dimmer on the way
    (WALL_ALONG_HU), never lower in contrast, and only where both sides are darker than cartilage,
    so the calcified skin of a cartilage isn't followed. Not on slices over WALL_SLICE_MM. These parts are marked in `followed`
    (a mask, if given): they go again where they turn out to enclose no marrow (unbacked_walls).
    hu_raw: the unblurred scan. blur_mm: the in-slice blur that keeps noise down (lung
    and air are left out of it, so a wall right against the lung keeps its brightness).
    limits: (z0, z1, x0, x1) from rib_cage_limits; walls are only looked for there.
    Behind the middle of the body more is bright and thin next to bone (the windpipe's and the
    gullet's wall, a kidney's edge). A wall is only added there, and anywhere else in the body,
    as the rest of a whole shell: see closed_shells."""
    if s.thin_wall_reach_mm <= 0 or s.thin_wall_hu <= 0:
        return np.zeros_like(bone)
    rows = np.arange(bone.shape[1]) < _front_limit(body)
    return _walls_where(hu_raw, bone, body, spacing, s, blur_mm, limits, followed, rows)


def _over_slices(hu: np.ndarray, spacing) -> np.ndarray:
    """Thin slices averaged over 2.4 mm: a rib's shell runs on through them, grain doesn't."""
    k = max(int(round(2.4 / spacing[0])), 1)
    k -= 1 - k % 2
    return ndi.uniform_filter1d(hu, k, axis=0) if k > 1 else hu


def _wall_level(t: np.ndarray, soft: np.ndarray) -> float | None:
    """How bright a bone's thin wall is at least: clearly over this scan's own soft tissue and grain.
    t: the scan from _over_slices. soft: where to measure (in the body, away from bone and cartilage)."""
    soft = soft & (t > 0) & (t < 150)
    if soft.sum() < 1000:
        return None
    level = float(np.median(t[soft]))
    grain = (t - ndi.uniform_filter(t, (1, 3, 3)))[soft & (np.abs(t - level) < 60)]
    grain = 1.4826 * float(np.median(np.abs(grain - np.median(grain))))
    return max(85.0, level + SHELL_OVER_HU, level + SHELL_GRAINS * grain)


def closed_shells(hu_raw: np.ndarray, bone: np.ndarray, fixes: np.ndarray, other: np.ndarray, body: np.ndarray,
                  spacing, max_mm: float, closed: np.ndarray | None = None) -> np.ndarray:
    """The rest of a bone's thin shell, anywhere in the body, where the scan shows it closed.
    Near its lower end a rib can be a ring one or two pixels thick and little brighter than its
    marrow. The blur thin_walls needs opens such a ring. Here the whole ring is the proof instead
    of the contrast at each voxel: a dark inside, no wider than max_mm to the wall on each side,
    closed in on the scan itself in slice after slice for SHELL_LONG_MM (seen across the body, from
    the front or from the side), with SHELL_SEEN of the ring found as bone already, and the new part
    clearly brighter than the tissue outside it. Only the rim is added, SHELL_RIM_MM deep from the
    outside: grains of spongy bone in the marrow are left as they are, and the inside is never
    filled here. Where the ring is open on the scan, nothing is added.
    other: cartilage, discs, calcium, metal and bone left out: never made bone, and a dark space
    that touches any of it is no marrow (an open rib end, a disc, the calcified skin of a cartilage).
    Not on slices over WALL_SLICE_MM. Returns the new walls; they can lie on filled bone, which is
    then seen bone. closed, if given, is set where a dark space without seen bone is closed in on the scan in at least
    two of the three views, at least one of them across the bone (no more than 250 mm2). See ring_marrow."""
    out = np.zeros_like(bone)
    if spacing[0] > WALL_SLICE_MM:
        return out
    box = _bbox(bone, int(np.ceil(7.0 / min(spacing))) + 2, bone.shape)
    if box is None:
        return out
    every, faces = np.ones((3, 3, 3), bool), ndi.generate_binary_structure(3, 1)
    raw = hu_raw[box].astype(np.float32)
    whole = bone[box]
    seen = whole & ~guessed(fixes[box])
    near = _grow(seen, 7.0, spacing) & body[box] & ~other[box]
    t = _over_slices(raw, spacing)
    low = _wall_level(t, body[box] & ~ndi.binary_dilation(whole | other[box], structure=every, iterations=3))
    if low is None:
        return out
    wall = near & (t >= low) & (raw >= WALL_ALONG_HU)
    inside = [np.zeros_like(whole) for _ in range(3)]
    shut = np.zeros(whole.shape, np.uint8)               # closed in at any size, one bit for each view
    opens = np.zeros(whole.shape, np.uint8)              # in how many of the three views a dark voxel is open
    # only what lies near bone needs counting: a space that reaches further, or the edge, is open
    at = np.flatnonzero(near)
    t_at = t.ravel()[at]
    beyond = ndi.binary_dilation(near, structure=every) & ~near
    for a in range(3):
        for end in (0, -1):
            face = tuple(end if b == a else slice(None) for b in range(3))
            beyond[face] |= near[face]
    # (the first and last slice are no edge to a space seen within them)
    edges = []
    for axis in range(3):
        edge = beyond.copy()
        for end in (0, -1):
            face = tuple(end if b == axis else slice(None) for b in range(3))
            rim = np.zeros(edge[face].shape, bool)
            rim[[0, -1]] = rim[:, [0, -1]] = True
            edge[face] &= ~near[face] | rim
        edges.append(np.flatnonzero(edge))
    del beyond, edge
    for more in SHELL_STEPS_HU:
        dark = ~(near & (seen | (t >= low + more)))
        for axis in range(3):
            check()
            flat = faces.copy()                          # joined within a slice only
            flat[tuple(slice(None, None, 2) if a == axis else 1 for a in range(3))] = False
            lab, n = ndi.label(dark, structure=flat)
            lab = lab.ravel()
            here = lab[at]
            size = np.bincount(here, minlength=n + 1)
            mean = np.bincount(here, weights=t_at, minlength=n + 1) / np.maximum(size, 1)
            area = float(np.prod([spacing[a] for a in range(3) if a != axis]))
            open_ = np.zeros(n + 1, bool)
            open_[lab[edges[axis]]] = True
            ok = ~open_ & (size >= 2) & (size * area <= 2500.0) & (mean < low + more - 20) & (mean > -60)
            ok[0] = False
            shut.ravel()[at] |= ok[here].astype(np.uint8) << axis
            ok &= size * area <= 250.0
            if more == 0:
                opens.ravel()[at] += open_[here] & dark.ravel()[at]
            inside[axis].ravel()[at] |= ok[here]
            del lab, here
    del at, t_at, edges
    # outside is a real space, open in every view: the marrow at an open rib end or in a wide vertebra
    # isn't, nor is a pore in spongy bone
    far = np.where(near, opens == 3, ~(whole | other[box]))
    del opens
    far = ndi.binary_opening(np.pad(far, 1, mode="edge"), structure=every)[1:-1, 1:-1, 1:-1]
    far = _big_pieces(far, spacing, 1.0)
    rim = wall & _grow(far, SHELL_RIM_MM, spacing)
    del far
    marrow = np.zeros_like(whole)
    new = np.zeros_like(whole)
    for _ in range(2):                                   # a wall proven one way helps prove the rest another way
        have = seen | new
        for axis in range(3):
            core = inside[axis] & ~have
            ring3 = np.ones([1 if a == axis else 3 for a in range(3)], bool)
            lab, _n = ndi.label(core, structure=faces)
            for j, o in enumerate(ndi.find_objects(lab), start=1):
                if (o[axis].stop - o[axis].start) * spacing[axis] < SHELL_LONG_MM - 1e-6:
                    continue
                check()
                tight, o = o, tuple(slice(max(a.start - 2, 0), a.stop + 2) for a in o)
                mine = lab[o] == j
                ring = ndi.binary_dilation(mine, structure=ring3) & ~mine & (have[o] | wall[o])
                # (blurred, the ring's inner edge is dimmer than the bone right behind it, which counts)
                if (ring & have[o]).sum() > 0.995 * ring.sum() or \
                        (ring & ndi.binary_dilation(have[o], structure=ring3)).sum() < SHELL_SEEN * ring.sum():
                    continue
                if not _narrow(lab[tight] == j, spacing, max_mm):
                    continue
                o = tuple(slice(max(a.start - 7, 0), a.stop + 7) for a in tight)
                mine = lab[o] == j
                # only where wall is missing: reached from the marrow without crossing bone found already,
                # so the outside of a wall that is whole isn't thickened
                free = wall[o] & ~have[o]
                add = ndi.binary_dilation(mine, structure=ring3, iterations=3, mask=free | mine) & free & rim[o] & ~core[o]
                if not add.any():
                    continue
                beyond = ndi.binary_dilation(mine, structure=ring3, iterations=6) & ~have[o] & ~wall[o] & \
                    ~ndi.binary_dilation(mine | have[o], structure=ring3, iterations=3)
                if beyond.sum() > 10 and \
                        t[o][add].mean() < np.percentile(t[o][beyond], 75) + SHELL_OVER_HU + 10:
                    continue
                new[o] |= add
                marrow[o] |= mine
    # A small hole in a bright wall is blurred to a thin wall's brightness, but it is a dip: the wall is
    # much brighter close by on both sides. It stays open. And a wall is missing over a long stretch:
    # what is shorter stays as it is.
    at = np.nonzero(new)
    dip = _dips(t, at, spacing, HOLE_REACH_MM)
    new[tuple(a[dip] for a in at)] = False
    parts, _n = ndi.label(new, structure=every)
    for j, o in enumerate(ndi.find_objects(parts), start=1):
        if max((a.stop - a.start) * v for a, v in zip(o, spacing)) < SHELL_LONG_MM - 1e-6:
            new[o] &= parts[o] != j
    del parts
    # It completes one bone, and never joins two. Seen from near by, bones are one where they hang
    # together or lie round the same marrow (further off, all ribs and vertebrae hang together).
    # Where a new wall meets two, it is cut halfway. Judged block by block.
    block = [max(int(round(6.0 / v)), 2) for v in spacing]
    margin = [int(np.ceil(5.0 / v)) for v in spacing]
    need = 20.0 / float(np.prod(spacing))                # 0.02 ml
    for bones in (seen | marrow, whole | marrow):
        cut = np.zeros_like(new)
        for b in np.unique(np.argwhere(new) // block, axis=0):
            check()
            o = tuple(slice(max(k * v - m, 0), (k + 1) * v + m) for k, v, m in zip(b, block, margin))
            mine = new[o]
            lab, n = ndi.label(bones[o], structure=every)
            if n < 2:
                continue
            big = np.bincount(lab.ravel(), minlength=n + 1) >= need
            big[0] = False
            if big.sum() < 2 or big[np.unique(lab[ndi.binary_dilation(mine, structure=every)])].sum() < 2:
                continue
            parts, m = ndi.label(mine | big[lab], structure=every)
            meets = np.zeros((m + 1, n + 1), bool)
            meets[parts.ravel(), np.where(big[lab], lab, 0).ravel()] = True
            if (meets[:, 1:].sum(axis=1) < 2).all():
                continue
            bone_ = np.where(big[lab], lab, 0)
            to = ndi.distance_transform_edt(bone_ == 0, sampling=spacing, return_distances=False, return_indices=True)
            owner = np.where(mine | (bone_ > 0), bone_[tuple(to)], 0)
            least = np.where(owner > 0, owner, np.iinfo(owner.dtype).max)
            cut[o] |= mine & (ndi.maximum_filter(owner, size=3) != ndi.minimum_filter(least, size=3))
        new &= ~cut
    out[box] = new
    if closed is not None:
        closed[box] = (inside[0] | inside[1] | inside[2]) & ((shut & 1) + (shut >> 1 & 1) + (shut >> 2) >= 2) & \
            ~seen & ~new & ~_open_space(near & (seen | new | (t >= low)), near, spacing, max_mm)
    return out


def _open_space(walls: np.ndarray, near: np.ndarray, spacing, max_mm: float) -> np.ndarray:
    """The dark space that is no marrow, judged in 3D: all that hangs together with the space away from bone (not
    near) or with the sides of the box, through any passage three voxels wide, and every space with room for
    more than max_mm to the wall on all sides. The spinal canal can look closed in two views of a slice, but it
    leads out between the vertebrae. (The first and last slices are no way out, as everywhere.)"""
    every = np.ones((3, 3, 3), bool)
    room = ndi.binary_opening(np.pad(~walls, 1, mode="edge"), structure=every)[1:-1, 1:-1, 1:-1]
    lab, n = ndi.label(room)
    out = np.zeros(n + 1, bool)
    out[lab[~near]] = True
    for a in (1, 2):
        for end in (0, -1):
            out[np.unique(np.take(lab, end, a))] = True
    wide = ~_swell(walls, int(np.floor(max_mm / min(spacing[1:]))), spacing)
    out[lab[wide]] = True
    out[0] = False
    return ndi.binary_dilation(out[lab], structure=every)


def ring_marrow(closed: np.ndarray, found: np.ndarray, bone: np.ndarray, other: np.ndarray, hu_raw: np.ndarray,
                spacing, max_mm: float, flat_max_mm: float) -> np.ndarray:
    """The marrow no filling step reached, anywhere in the body. Dark, fatty marrow is only filled in the
    front half (fill_holes_smart), as further back a dark ring can be the spinal canal or a nerve opening.
    Here it takes two proofs. A space closed in on the scan itself in two views at least, that nothing outside
    leads into (closed: see closed_shells and _open_space), if it also
    - is no wider than max_mm to the wall, and somewhere more than two voxels wide (a crack or a joint isn't),
    - goes on for SHELL_LONG_MM,
    - lies in one bone, not between two,
    - touches no other tissue (an open rib end, a disc), and isn't flat between two end plates (a disc).
    And then the test of the model as found (walled_in_marrow), against bone in that model only (found):
    what a ball from outside reaches stays empty, in the model with the fixes too. So this never
    fills on a guess, and it runs last: nothing else in either model changes by it."""
    out = np.zeros_like(bone)
    box = _bbox(closed, 4, closed.shape)
    if box is None:
        return out
    c3, b3, o3, every = closed[box], bone[box], other[box], np.ones((3, 3, 3), bool)
    f3, h3 = found[box], hu_raw[box]
    lab, _n = ndi.label(c3, structure=every)
    need = 20.0 / float(np.prod(spacing))                # 0.02 ml
    around = [int(np.ceil(10.0 / v)) for v in spacing]
    for j, o in enumerate(ndi.find_objects(lab), start=1):
        long = [(a.stop - a.start) * v for a, v in zip(o, spacing)]
        if max(long) < SHELL_LONG_MM - 1e-6:
            continue
        check()
        mine = lab[o] == j
        if not (mine & ~b3[o]).any():
            continue
        deep = float(ndi.distance_transform_edt(np.pad(mine, 1), sampling=spacing).max())
        if deep > max_mm or deep < 1.5 * min(spacing[1:]):
            continue
        if flat_max_mm > 0 and long[0] <= flat_max_mm and min(long[1:]) >= max(10.0, 2.0 * long[0]) and \
                _has_end_plates(lab, j, o, h3, spacing[0]):
            continue
        o = tuple(slice(max(a.start - m, 0), a.stop + m) for a, m in zip(o, around))
        mine = lab[o] == j
        skin = ndi.binary_dilation(mine, structure=every)
        if (skin & o3[o]).any():
            continue
        bones, n = ndi.label(f3[o] & ~mine, structure=every)
        big = np.bincount(bones.ravel(), minlength=n + 1) >= need
        big[0] = False
        if big[np.unique(bones[skin])].sum() != 1:
            continue
        fill = mine & ~f3[o]
        kept, _ = walled_in_marrow(f3[o] | fill, np.where(fill, FIX_FILLED, 0).astype(np.uint8), np.zeros_like(fill),
                                   spacing, need * float(np.prod(spacing)) / 1000.0, h3[o], fill.shape[1])
        out[box][o] |= kept & fill
    return out


def _walls_where(hu_raw: np.ndarray, bone: np.ndarray, body: np.ndarray, spacing, s: Settings, blur_mm: float,
                 limits: tuple | None, followed: np.ndarray | None, rows: np.ndarray) -> np.ndarray:
    """thin_walls in one part of the body: the rows (y) given."""
    out = np.zeros_like(bone)
    front = bone & rows[None, :, None]
    box = _bbox(front, int(np.ceil((s.thin_wall_reach_mm + WALL_ALONG_MM) / min(spacing))) + 3, bone.shape)
    if box is None:
        return out
    b3 = bone[box]
    t3 = hu_raw[box].astype(np.float32)
    follow = spacing[0] <= WALL_SLICE_MM
    _blur_beside_air(t3, blur_mm, spacing, mixed=follow)
    wall = (t3 >= min(WALL_ALONG_HU, s.thin_wall_min_hu)) & body[box] & ~b3
    wall &= rows[box[1]][None, :, None]
    if limits is not None:
        z0, z1, x0, x1 = limits
        zz, xx = np.arange(box[0].start, box[0].stop), np.arange(box[2].start, box[2].stop)
        wall &= ((zz >= z0) & (zz < z1))[:, None, None] & ((xx >= x0) & (xx < x1))[None, None, :]
    if not wall.any():
        return out
    ridge = ridge_strength(t3, spacing)
    wall &= ridge >= s.thin_wall_hu
    along = wall & (t3 - ridge < (s.cart_faint_min_hu or s.cart_lo_hu))
    wall &= t3 >= s.thin_wall_min_hu
    del t3, ridge
    wall &= _grow(b3, s.thin_wall_reach_mm, spacing)
    # The blurred rim right around a small bone like a rib is a thin bright ring too.
    # A wall that is really missing reaches further out from the bone found so far,
    # so drop the bits that stay within one voxel of it.
    far = _farther_than(~b3, 1.5)
    lab, n = ndi.label(wall, structure=np.ones((3, 3, 3), bool))
    reach = np.zeros(n + 1, bool)
    reach[np.unique(lab[wall & far])] = True
    reach[0] = False
    wall = reach[lab]
    # only walls joined onto bone (corner to corner counts: thin walls run at any slant),
    # and onto the skeleton, not a small loose bit such as dye in the bowel
    s26 = np.ones((3, 3, 3), bool)
    glab, gn = ndi.label(bone, structure=s26)          # bone pieces in the whole scan
    big = _count(glab, gn) * (np.prod(spacing) / 1000.0) >= max(s.skeleton_min_ml, 0)
    big[0] = False
    g3 = glab[box].copy()
    del glab
    lab, n = ndi.label(wall | b3, structure=s26)
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[big[g3]])] = True
    keep[0] = False
    wall &= keep[lab]
    del lab, far
    # A wall may join a loose bit of a rib end onto its rib, but never joins two big
    # bones (two ribs, a rib and the breastbone).
    # Posterior connections through the spine must not make two distinct
    # anterior ribs look like one. Count substantial front pieces separately,
    # retaining the global test for membership in the skeleton.
    def no_joins(new, pieces, anterior):
        anterior, an = ndi.label(anterior, structure=s26)
        substantial = np.bincount(anterior.ravel(), minlength=an + 1) * np.prod(spacing) / 1000 >= s.min_bone_ml
        substantial[0] = False
        wl, _ = ndi.label(new, structure=s26)
        for j, o in enumerate(ndi.find_objects(wl), start=1):
            check()
            o2 = tuple(slice(max(a.start - 2, 0), min(a.stop + 2, m)) for a, m in zip(o, b3.shape))
            w = wl[o2] == j
            near = ndi.binary_dilation(w, structure=s26)
            touched = np.unique(pieces[o2][near])
            tips = np.unique(anterior[o2][near & big[pieces[o2]]])
            if big[touched].sum() > 1 or substantial[tips].sum() > 1:
                new[o2] &= ~w
    no_joins(wall, g3, front[box])
    # ...and on along itself, through nothing but more of the same wall
    steps = int(np.ceil(WALL_ALONG_MM / min(spacing)))
    more = ndi.binary_dilation(wall, structure=s26, iterations=steps, mask=along | wall) & ~wall if follow else None
    if follow and more.any():
        # number the bone again with the walls on it: each belongs to the bone it touches
        lab, n = ndi.label(wall | b3, structure=s26)
        owner = np.zeros(n + 1, g3.dtype)
        np.maximum.at(owner, lab[b3], np.where(big[g3[b3]], g3[b3], 0))
        no_joins(more, np.where(b3, g3, owner[lab]), front[box] | wall)
        wall |= more
        if followed is not None:
            followed[box] |= more
    out[box] = wall
    return out


def _slice_hulls(mask: np.ndarray, spacing, max_mm: float, each: bool = False) -> np.ndarray:
    """Fill each axial slice of mask out to its convex outline where that outline is at
    most max_mm across; each=True does every separate patch in a slice on its own."""
    from skimage.morphology import convex_hull_image
    out = mask.copy()
    for k in range(out.shape[0]):
        if out[k].sum() < 3:
            continue
        bl, bn = ndi.label(out[k], structure=np.ones((3, 3), bool)) if each else (out[k].astype(np.int32), 1)
        for j, o2 in enumerate(ndi.find_objects(bl), start=1):
            if o2 is None:
                continue
            check()
            blob = bl[o2] == j
            if blob.sum() >= 3 and max((o2[0].stop - o2[0].start - 1) * spacing[1],
                                       (o2[1].stop - o2[1].start - 1) * spacing[2]) <= max_mm:
                out[k][o2] |= convex_hull_image(blob)
    return out


def _tunnels(mask: np.ndarray) -> int:
    """How many holes run right through a 3D mask (rings, handles), corners counting as joined."""
    from skimage.measure import euler_number
    c = ndi.label(mask, structure=np.ones((3, 3, 3), bool))[1]
    v = ndi.label(ndi.binary_fill_holes(mask) & ~mask)[1]
    return int(c + v - euler_number(mask, connectivity=3))


def _fill_2d(mask: np.ndarray) -> np.ndarray:
    """Fill holes slice by slice, in all three directions."""
    out = mask.copy()
    for axis in range(3):
        for i in range(out.shape[axis]):
            sl = [slice(None)] * 3
            sl[axis] = i
            sl = tuple(sl)
            if out[sl].any():
                out[sl] = ndi.binary_fill_holes(out[sl])
    return out


def seal_rib_ends(bone: np.ndarray, cart: np.ndarray, hu_raw: np.ndarray, body: np.ndarray,
                  spacing, s: Settings, hu_s: np.ndarray | None = None) -> np.ndarray:
    """Make the front end of each rib solid where it meets its cartilage. Its thin wall
    can still have gaps there, and the dark marrow inside then shows as holes, or as an
    open cup facing the cartilage. Each rib end near cartilage is closed and filled on
    its own, so two neighboring ribs (or a rib and the breastbone) are never joined.
    hu_s: a lightly blurred copy. With it, cartilage the search missed right by a rib end (a
    dimmer spot in it, say) isn't painted as bone: see _missed_cartilage."""
    if s.rib_end_close_mm <= 0 or s.rib_end_reach_mm <= 0 or not cart.any():
        return bone
    fy = _front_limit(body)
    zone = _grow(cart, s.rib_end_reach_mm, spacing)
    zone[:, fy:] = False
    box = _bbox(zone & bone, 2, bone.shape)
    if box is None:
        return bone
    b3, z3, c3 = bone[box], zone[box], cart[box]
    ok3 = z3 & ~c3 & ~b3 & (hu_raw[box] > -300)       # never into cartilage, lung or air
    ball = _ball(_mm_to_vox(s.rib_end_close_mm, spacing))
    pad = np.array(ball.shape) // 2 + 1
    min_vox = 0.01 * 1000.0 / np.prod(spacing)        # skip specks under 0.01 ml
    hull_vox = s.rib_end_hull_ml * 1000.0 / np.prod(spacing)
    lab, n = ndi.label(b3 & z3, structure=np.ones((3, 3, 3), bool))
    add = np.zeros_like(b3)
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        sl2 = tuple(slice(max(a.start - q, 0), min(a.stop + q, m)) for a, q, m in zip(sl, pad, b3.shape))
        piece = lab[sl2] == i
        if piece.sum() < min_vox:
            continue
        p = np.pad(piece, [(q, q) for q in pad])
        closed = ndi.binary_closing(p, structure=ball)[pad[0]:-pad[0], pad[1]:-pad[1], pad[2]:-pad[2]] | piece
        # A rib end is a rounded oval in each slice across the body; fill it out to that
        # outline where its wall is missing over too wide a stretch to close: first over
        # all of the rib end in the slice (its wall can be in two pieces there), else each
        # piece on its own, else only close the gaps.
        tries = ("all", "each", None) if piece.sum() <= hull_vox else (None,)
        before = b3[sl2] | add[sl2]
        for how in tries:
            c = closed if how is None else _slice_hulls(closed, spacing, 35.0, each=how == "each")
            new = _fill_2d(c) & ok3[sl2] & ~add[sl2]
            if not new.any():
                continue
            if _seal_fits(before, new):
                add[sl2] |= new
                break
        else:
            # one bad spot turns the whole piece down. In a big bone (the breastbone) slots would
            # stay open right through the marrow then, so it is still filled where it lies in bone
            if piece.sum() > hull_vox:
                add[sl2] |= _enclosed_parts(before, _fill_2d(closed) & ok3[sl2] & ~add[sl2], min_vox)
    if hu_s is not None:
        add &= ~_missed_cartilage(add, b3, c3, hu_s[box], spacing, s)
    out = bone.copy()
    out[box] |= add
    return out


def _seal_fits(before: np.ndarray, new: np.ndarray) -> bool:
    """Whether bone `new` makes no ring of bone (around cartilage, say) and joins no two separate bones."""
    every = np.ones((3, 3, 3), bool)
    return _tunnels(before | new) <= _tunnels(before) and \
        ndi.label(before | new, structure=every)[1] >= ndi.label(before, structure=every)[1]


def _enclosed_parts(before: np.ndarray, new: np.ndarray, min_vox: float) -> np.ndarray:
    """The separate parts of a seal with bone nearly all round them (9 of 10 voxels next to them),
    each only if it fits on its own (_seal_fits)."""
    faces = ndi.generate_binary_structure(3, 1)
    out = np.zeros_like(new)
    lab, n = ndi.label(new, structure=faces)
    if not n:
        return out
    size = np.bincount(lab.ravel())
    boxes = ndi.find_objects(lab)
    for i in np.argsort(size[1:])[::-1] + 1:
        check()
        if size[i] < min_vox:
            break
        near = tuple(slice(max(a.start - 1, 0), a.stop + 1) for a in boxes[i - 1])
        part = lab[near] == i
        ring = ndi.binary_dilation(part, structure=faces) & ~part
        if before[near][ring].mean() < 0.9:
            continue
        whole = lab == i
        if _seal_fits(before | out, whole):
            out |= whole
    return out


def _missed_cartilage(add: np.ndarray, bone: np.ndarray, cart: np.ndarray, hu_s: np.ndarray,
                      spacing, s: Settings) -> np.ndarray:
    """The part of a rib end's seal (add) that is as bright as cartilage, more than a thin
    rim, and joined to cartilage already found: cartilage, not bone. It is left out of the
    bone, not added to the cartilage, so no gap in the cartilage is ever closed by this.
    What lies right against dark marrow stays bone: it is the lid that closes the rib end,
    and a thin wall blurred with marrow is as bright as cartilage too."""
    faces = ndi.generate_binary_structure(3, 1)
    low = s.cart_faint_min_hu or s.cart_lo_hu
    like = add & (hu_s >= low) & (hu_s < s.cart_hi_hu)
    if not like.any():
        return like
    thick = ndi.binary_opening(like | cart, structure=_ball(_mm_to_vox(1.0, spacing))) & like
    soft = ndi.binary_propagation(cart, structure=faces, mask=cart | thick) & thick
    marrow = (bone | add) & (hu_s < low)
    return soft & ~ndi.binary_dilation(marrow, structure=faces)


def _joint_gaps(add: np.ndarray, spacing) -> np.ndarray:
    """The part of `add` (what sealing pinholes would fill) that is a gap between two faces of
    bone, such as the joints between the backs of two vertebrae: a layer at least JOINT_MM wide
    both ways, level or slanting. A pinhole or a crack in a thin wall is narrower one way."""
    pts = np.argwhere(add)
    n = [max(2, int(np.ceil(JOINT_MM / v - 0.1))) for v in spacing]
    pad = 2 * max(n)
    a = np.pad(add, pad)
    gap = np.zeros_like(a)
    pts += pad
    for axis in range(3):
        u, v = [i for i in range(3) if i != axis]
        # level, slanting one way at 45 degrees, or level with its sides leaning (a leaning spine)
        for su, sv, lean in ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 0.35), (0, 0, -0.35)):
            off = np.zeros((n[u] * n[v], 3), int)
            off[:, u], off[:, v] = np.divmod(np.arange(n[u] * n[v]), n[v])
            off[:, axis] = np.rint((su * off[:, u] * spacing[u] + sv * off[:, v] * spacing[v]) / spacing[axis])
            off[:, v] += np.rint(lean * off[:, u] * spacing[u] / spacing[v]).astype(int)
            if np.abs(off).max() > pad:
                continue
            # nearly all of it: the faces of a leaning joint are stairs of voxels
            full = np.zeros(len(pts), np.int32)
            for o in off:
                full += a[tuple((pts + o).T)]
            at = pts[full >= 0.85 * len(off)]
            for o in off:
                gap[tuple((at + o).T)] = True
    gap = ndi.maximum_filter(gap, [2 * int(round(JOINT_MM / v)) + 1 for v in spacing]) & a       # with its rim
    return gap[pad:-pad, pad:-pad, pad:-pad]


def _dip(hu: np.ndarray, at: tuple, spacing, reach_mm: float) -> np.ndarray:
    """How much darker each voxel of `at` is than what lies within reach_mm on BOTH sides of it, in
    the direction where that is the most."""
    here = hu[at].astype(np.float32)
    best = np.full(len(here), -np.inf, np.float32)
    for d in _RIDGE_DIRS:
        check()
        length = float(np.sqrt(sum((d[a] * spacing[a]) ** 2 for a in range(3))))
        sides = []
        for way in (1, -1):
            top = np.full(len(here), -np.inf, np.float32)
            for k in range(1, max(int(reach_mm / length + 0.1), 1) + 1):
                to = tuple(np.clip(at[a] + way * k * d[a], 0, hu.shape[a] - 1) for a in range(3))
                np.maximum(top, hu[to], out=top)
            sides.append(top)
        np.maximum(best, np.minimum(*sides) - here, out=best)
    return best


def bone_mask(hu_s: np.ndarray, body: np.ndarray, spacing, s: Settings,
              hu_thin: np.ndarray | None = None, hu_raw: np.ndarray | None = None,
              thin_mm: float = 0.0, limits: tuple | None = None,
              fixes: np.ndarray | None = None, followed: np.ndarray | None = None) -> np.ndarray:
    """hu_s: the scan blurred by smooth_mm. hu_thin: a lighter blur (thin_mm, in each
    slice), used for 'maybe bone' (bone_low_hu) and thin walls so walls one pixel thick
    don't fade away; None skips those steps. fixes, if given (uint8, the scan's shape),
    marks ridge walls with FIX_WALL and added fills with FIX_FILLED. followed: see thin_walls."""
    m = (hu_s >= s.bone_hu) & body
    if s.bone_low_hu > 0 and hu_thin is not None:
        # 'maybe bone' voxels count when they join onto clear bone (hysteresis)
        weak = ((hu_thin >= s.bone_low_hu) & body) | m
        lab, n = ndi.label(weak)
        keep = np.zeros(n + 1, bool)
        keep[lab[m]] = True
        keep[0] = False
        m = keep[lab]
        del lab, weak
        # ...and so do fainter walls a pixel thick next to it (front rib ends)
        walls = thin_walls(hu_raw if hu_raw is not None else hu_thin, m, body, spacing, s,
                           thin_mm if hu_raw is not None else 0.0, limits, followed)
        if fixes is not None:
            fixes[walls] = FIX_WALL
        m |= walls
        del walls
    m = _remove_small(m, s.min_bone_ml, spacing)
    found = m.copy()
    every, fy = np.ones((3, 3, 3), bool), _front_limit(body)
    near = _beside_canal(m, spacing, fy)
    passages = None
    if s.bone_close_mm > 0:
        box = _bbox(m, 4, m.shape)
        if box is not None:
            sub = np.pad(m[box], 3)
            closed = ndi.binary_closing(sub, structure=_ball(_mm_to_vox(s.bone_close_mm, spacing)))[3:-3, 3:-3, 3:-3]
            m[box] = closed
            if near is not None:
                gaps = np.zeros_like(m)
                gaps[box] = _joint_gaps(closed & ~found[box] & near[box], spacing)
                del closed
                m &= ~gaps
                passages = open_passages(m, hu_s, spacing, fy, s.hole_min_hu) & near
                # a joint is much darker than the bone on both sides of it, and it opens to the soft
                # tissue outside: a layer inside spongy bone is none
                lab, n = ndi.label(gaps, every)
                if n:
                    raw = hu_raw if hu_raw is not None else hu_s
                    at = np.nonzero(lab)
                    depth = np.bincount(lab[at], _dip(raw, at, spacing, JOINT_MM), n + 1)
                    real = depth >= JOINT_DIP_HU * np.maximum(np.bincount(lab[at], minlength=n + 1), 1)
                    # (two steps from there, never through a wall: spongy bone behind a shell is close too)
                    reach = ndi.binary_dilation(passages, iterations=2, mask=~m | passages) & gaps
                    outside = np.bincount(lab[reach], minlength=n + 1) >= JOINT_MM / min(spacing[1:])
                    gaps = (real & outside)[lab]
                    m |= (lab > 0) & ~gaps
                    passages |= ndi.binary_dilation(gaps, every)       # and what is left open inside them
                del gaps, lab
    if s.fill_marrow:
        if passages is None and near is not None:
            passages = open_passages(m, hu_s, spacing, fy, s.hole_min_hu) & near
        m = fill_holes_smart(m, hu_s, spacing, s.max_hole_mm2, s.hole_min_hu,
                             front_y=_front_limit(body) if s.fill_front_marrow else None,
                             front_max_mm=s.front_marrow_max_mm,
                             flat_max_mm=s.disc_max_height_mm if s.find_discs else 0.0,
                             flat_min_hu=s.disc_keep_hu, hu_raw=hu_raw,
                             passages=passages)
    m &= body
    if fixes is not None:
        fixes[~m] = 0
        fixes[m & ~found] = FIX_FILLED
    return m


def _spread(values: np.ndarray) -> float:
    """How uneven these values are (like a standard deviation, but a few odd ones don't count)."""
    return 1.48 * float(np.median(np.abs(values - np.median(values))))


def _along_bone(here: np.ndarray, bone: np.ndarray, spacing) -> float:
    """The share of a long piece's length with bone beside it: over a quarter of what lies within 3 mm.
    Rib cartilage has bone at its end. Marrow behind a missed wall, or a soft pocket in a bone, has it all along."""
    away = ndi.distance_transform_edt(~here, sampling=spacing)
    ring = (away > 0) & (away <= 3.0)
    at, beside = np.argwhere(here) * np.array(spacing), np.argwhere(ring) * np.array(spacing)
    if len(at) < 4:
        return 0.0
    axis = np.linalg.eigh(np.cov(at.T))[1][:, -1]
    ends = np.linspace((at @ axis).min(), (at @ axis).max(), 9)
    part = np.digitize(beside @ axis, ends)                       # 1 to 8 along the piece, 0 and 9 past its ends
    every, hard = np.bincount(part, minlength=10)[1:9], np.bincount(part, bone[ring], minlength=10)[1:9]
    return float((hard > 0.25 * every).mean())


def _like_cartilage(here: np.ndarray, known: np.ndarray, img: np.ndarray, tissue: np.ndarray, spacing,
                    s: Settings, hu: np.ndarray | None, uneven: float, bone: np.ndarray | None = None) -> bool:
    """Whether a thin piece as bright as cartilage (on the lightly blurred copy img) can be cartilage:
    - it is brighter by cart_faint_margin_hu than the brighter part (the upper fifth) of the tissue right
      around it, known cartilage aside. Muscle, bowel and organs lit up by dye lie among more of the same;
    - it is not wrapped in cartilage already found (a tip touches it at its root only): between two parts
      of a lit organ taken for cartilage lies more of that organ;
    - it is no more uneven than `uneven` in the scan itself (hu). The front end of a rib whose thin wall
      was missed, dark marrow in a bright rim, is as bright as cartilage once blurred;
    - it has bone at its end, not all along it (_along_bone)."""
    if hu is not None and _spread(hu[here]) > uneven:
        return False
    if bone is not None and _along_bone(here, bone, spacing) > CART_ALONG_BONE:
        return False
    out = _grow(here, 4.0, spacing)
    around = out & ~_grow(here, 1.5, spacing)
    if (around & known).sum() > CART_WRAPPED * around.sum():
        return False
    ring = out & ~_grow(here | known, 1.5, spacing) & tissue
    return bool(ring.sum() > 20 and np.median(img[here]) - np.percentile(img[ring], 80) >= s.cart_faint_margin_hu)


def thin_tips(light: np.ndarray, cart: np.ndarray, img: np.ndarray, tissue: np.ndarray, spacing,
              s: Settings, level: float, top: int, hu: np.ndarray | None = None,
              uneven: float = np.inf, bone: np.ndarray | None = None,
              least_ml: float = 0.0) -> np.ndarray:
    """Where cartilage already found goes on as a thin one. A rib cartilage tapers toward its tip:
    on the strong blur the tip fades into the muscle around it, so what is found stops short,
    by centimeters on slices of 2 mm or more. On the lightly blurred copy it goes on just as bright.
    light: the places cartilage-bright on that copy (img), numbered by piece, cleaned up as in
    cartilage_mask.
    Only what lies farther out than the edge tracing reaches counts (nearer, it is the cartilage's
    own edge), small, thin all through, brighter than `level`, and standing out from the tissue right
    around it (_like_cartilage, which hu, uneven and bone are for). It must go on from the cartilage on the
    light copy itself, and it keeps clear of any other cartilage: the strong blur makes that one too
    fat, so it can reach across a narrow gap the light copy shows.
    least_ml: smaller pieces are left out.
    top: nothing is followed from this slice up. The big vessels to the arms run there, thin and,
    with dye in them, as bright as cartilage."""
    out = np.zeros_like(cart)
    rest = (light > 0) & ~cart & (img >= level)
    far = rest & ~_grow(cart, s.cart_edge_band_mm, spacing)
    box = _bbox(far, int(np.ceil(8.0 / min(spacing))), far.shape)
    if box is None:
        return out
    every = np.ones((3, 3, 3), bool)
    l3, r3, i3, t3 = light[box], rest[box], img[box], tissue[box]
    c3, _ = ndi.label(cart[box], structure=every)
    piece = r3 & _grow(far[box], s.cart_edge_band_mm + 0.5, spacing)
    lab, n = ndi.label(piece)
    vox_ml = np.prod(spacing) / 1000.0
    size = np.bincount(lab[far[box]], minlength=n + 1) * vox_ml
    ok = (size >= s.min_cart_ml) & (size <= s.cart_thin_max_ml)
    ok[0] = False
    ok[1:] &= _labels_hit(lab, n, ndi.binary_dilation(c3 > 0, structure=every))
    ok[np.unique(lab[max(0, top - box[0].start):])] = False
    if ok.any():
        ok[1:] &= _thinner_than(lab, ok[1:], spacing, s.cart_thin_max_mm)
    pad = np.ceil(_mm_to_vox(5.0, spacing)).astype(int)
    for j, o in enumerate(ndi.find_objects(lab), start=1):
        if not ok[j]:
            continue
        check()
        near = tuple(slice(max(a.start - m, 0), a.stop + m) for a, m in zip(o, pad))
        here, cart_near, light_near = lab[near] == j, c3[near], l3[near]
        if here.sum() * vox_ml < least_ml or not _like_cartilage(
                here, cart_near > 0, i3[near], t3[near], spacing, s, None if hu is None else hu[box][near],
                uneven, None if bone is None else bone[box][near]):
            continue
        piece = l3 == light_near[here][0]
        own = np.unique(c3[piece & (c3 > 0)])
        if len(own):
            other = ((cart_near > 0) & ~np.isin(cart_near, own)) | ((light_near > 0) & ~piece[near])
            out[box][near] |= here & ~ndi.binary_dilation(other, structure=every)
    return out


def trace_tips(cart: np.ndarray, before: np.ndarray, tips: np.ndarray, img: np.ndarray, hu: np.ndarray,
               tissue: np.ndarray, spacing, s: Settings, usual: float) -> np.ndarray:
    """The edge of the thin tips (thin_tips), each at its own half height: halfway between the tip and
    the tissue right beside it on the lightly blurred copy img, or the usual edge level of this scan if
    that is lower. A level fit for thick cartilage makes a tip a few mm thick too thin and too short.
    Never closer to that tissue than cart_faint_margin_hu, and no farther out than cart_edge_band_mm.
    The last of a tip, about 2 mm thick, fades even on that copy. It is followed the same way on a
    still finer blur of the scan itself (hu), at its half height and clear of three times the spread of
    the tissue beside it, while it goes on from the tip, is no thicker and no bigger than it, and ends
    within CART_TIP_REACH_MM: what floods on into muscle or an organ is left out.
    before, cart: the cartilage before and after the edge tracing. A piece with such a tip that was
    apart from another one before stays apart: what the tracing put between them goes.
    Returns the cartilage with the tips' edges; `tips` then holds the tips as traced."""
    cart = cart.copy()
    traced = np.zeros_like(cart)
    every = np.ones((3, 3, 3), bool)
    was, _ = ndi.label(before, structure=every)
    lab, _ = ndi.label(tips, structure=every)
    pad = np.ceil(_mm_to_vox(CART_TIP_REACH_MM + 1.0, spacing)).astype(int)
    for j, o in enumerate(ndi.find_objects(lab), start=1):
        check()
        near = tuple(slice(max(a.start - m, 0), a.stop + m) for a, m in zip(o, pad))
        here, was_near, tissue_near = lab[near] == j, was[near], tissue[near]    # views of was and cart
        beside = _grow(here, 4.0, spacing) & ~_grow(here | (was_near > 0), 1.5, spacing) & tissue_near
        if beside.sum() <= 20:
            continue

        def bright(copy, most, spreads):
            mid = float(np.median(copy[beside]))
            level = max(min((float(np.median(copy[here])) + mid) / 2, most), mid + s.cart_faint_margin_hu,
                        mid + spreads * _spread(copy[beside]))
            return tissue_near & (copy >= level) & (copy < s.cart_hi_hu)

        out = ndi.distance_transform_edt(~here, sampling=spacing)
        band = out <= s.cart_edge_band_mm
        ok = bright(img[near], usual, 0)
        edge = ndi.binary_propagation(here & ok, mask=ok & band)
        cart[near] |= edge
        traced[near] |= edge
        fine = ndi.gaussian_filter(hu[near].astype(np.float32), [CART_TIP_FINE_MM / v for v in spacing])
        free = (out <= CART_TIP_REACH_MM) & ~_grow((was_near > 0) & ~here, s.cart_edge_band_mm, spacing)
        far, n = ndi.label(ndi.binary_propagation(edge, mask=edge | (bright(fine, np.inf, 3) & free)) & ~edge)
        if n:
            ids = np.arange(1, n + 1)
            good = np.zeros(n + 1, bool)
            good[1:] = ((ndi.maximum(out, far, ids) > s.cart_edge_band_mm)
                        & (ndi.maximum(out, far, ids) < CART_TIP_REACH_MM - max(spacing))
                        & (np.bincount(far.ravel(), minlength=n + 1)[1:] <= here.sum()))
            thick = 2.0 * float(ndi.distance_transform_edt(edge, sampling=spacing).max())
            good[1:] &= _thinner_than(far, good[1:], spacing, min(thick, s.cart_thin_max_mm))
            on = good[far]
            cart[near] |= on
            traced[near] |= on
            was_near[on] = was_near[here][0]         # part of the tip, however near another cartilage is
    # what the tracing added goes with the piece it lies nearest to; then part those that now touch
    pad = np.ceil(_mm_to_vox(s.cart_edge_band_mm + 1.0, spacing)).astype(int)
    pieces = ndi.find_objects(was)
    for j in np.unique(was[tips]):
        check()
        near = tuple(slice(max(a.start - m, 0), a.stop + m) for a, m in zip(pieces[j - 1], pad))
        was_near, c = was[near], cart[near]             # c is a view: changing it changes cart
        if not ((was_near > 0) & (was_near != j)).any():
            continue
        nearest = ndi.distance_transform_edt(was_near == 0, sampling=spacing, return_distances=False,
                                             return_indices=True)
        mine = was_near[tuple(nearest)] == j
        new = c & (was_near == 0)
        c &= ~(new & ~mine & ndi.binary_dilation(c & mine, structure=every))
        c &= ~(new & mine & ndi.binary_dilation(c & ~mine, structure=every))
    tips[:] = traced & cart
    return cart


def organ_tissue(hu_s: np.ndarray, allowed: np.ndarray, lo: float, across_mm: float, spacing) -> np.ndarray:
    """Where an organ about as bright as the cartilage cut-off `lo` would pass for cartilage. Of a liver or a
    heart lit up a little by contrast dye only the brighter specks pass, and specks are never thick. A little
    below the cut-off (ORGAN_BELOW_HU) the organ is whole again, and thicker than cartilage ever is. Cartilage
    lying against it is brighter than the organ is on average around there (ORGAN_STANDS_OUT_HU), and stays."""
    thick = _thick_parts(allowed & (hu_s >= lo - ORGAN_BELOW_HU), spacing, across_mm)
    out = np.zeros_like(allowed)
    box = _bbox(thick, 1, thick.shape)
    if box is None:
        return out
    thick, img = thick[box], hu_s[box]
    f, sps = _grid(spacing)
    pad = [(0, -n % k) for n, k in zip(img.shape, f)]
    share, total = (np.pad(v, pad).astype(np.float32) for v in (thick, np.where(thick, img, 0)))
    blocks = [v for n, k in zip(share.shape, f) for v in (n // k, k)]
    share, total = (ndi.gaussian_filter(v.reshape(blocks).mean((1, 3, 5)), ORGAN_AROUND_MM / sps) for v in (share, total))
    around = _block_full(np.where(share > 0.02, total / np.maximum(share, 0.02), 0), f, img.shape)
    out[box] = ndi.binary_dilation(thick) & (img < around + ORGAN_STANDS_OUT_HU)
    return out


def cartilage_mask(hu_s: np.ndarray, body: np.ndarray, bone: np.ndarray, spacing,
                   s: Settings, seeds_vox: list | None = None, log=None,
                   tissue: np.ndarray | None = None, limits: tuple | None = None,
                   hu_light: np.ndarray | None = None,
                   exclude: np.ndarray | None = None,
                   inside: np.ndarray | None = None, belly: np.ndarray | None = None,
                   tips: np.ndarray | None = None, grainy: bool = False,
                   hu: np.ndarray | None = None, lungs_cut: bool = False) -> tuple[np.ndarray, float]:
    """Cartilage-range tissue that touches bone in the front half of the body,
    plus any piece containing a hand-placed seed point (z, y, x voxel).
    tissue: voxels that may be cartilage at all (not fat or air). The blurred copy
    gives fat next to cartilage a cartilage-like value, so this keeps it out.
    limits: (z0, z1, x0, x1) from rib_cage_limits; cartilage is only looked for there.
    hu_light: a lightly blurred copy, for cartilage too thin to show on hu_s.
    exclude: bone left out of the model (shoulder blades, say). It is still no
    cartilage, nor is the blurred edge around it, but cartilage touching only it doesn't count.
    inside: places deep inside the rib cage (deep_in_cage), where organs sit: no cartilage
    there. Organs are cut away there only after their thickness is judged, so the thin
    slices of organ left at its edge don't pass for cartilage.
    belly: places deep behind the ribs and breastbone above them. A piece mostly in there (BELLY_SHARE) is
    bowel or another organ; a real cartilage that dips in hangs on its own shallow part, and stays whole.
    tips: an empty mask, filled in with the thin tips that were followed (thin_tips).
    grainy: hu_light has more grain than cart_thin_noise_hu, so a thin piece must also stand out from
    the tissue right around it and lie below the vessels at the top of the chest.
    hu: the scan itself, not blurred, to tell thin cartilage from the blurred end of a rib.
    lungs_cut: the scan starts well below the top of the lungs (lungs_cut_at_top), so the vessels to
    the arms aren't in it, and thin cartilage is followed right up to its last slice.
    Returns (mask, level): level is the cut-off used for faint cartilage."""
    log = log or (lambda *a: None)
    out = np.zeros_like(bone)
    # Front half only: costal cartilage runs from the rib tips to the breastbone.
    front = (slice(None), slice(0, _front_limit(body)), slice(None))
    hu_f, body_f, bone_f = hu_s[front], body[front], bone[front]
    if tissue is not None:
        body_f = body_f & tissue[front]
    if limits is not None:
        z0, z1, x0, x1 = limits
        cage = np.zeros(body_f.shape, bool)
        cage[z0:z1, :, x0:x1] = True
        body_f = body_f & cage
    # Blurred bone edges also fall in the cartilage range and would wrap every rib in
    # a fake shell that links all the cartilage into one blob. Leave out a thin band
    # around bone, then add back the part of that band touching real cartilage.
    inside_f = None if inside is None else inside[front]
    belly_f = None if belly is None else belly[front]
    hard = bone_f if exclude is None else bone_f | exclude[front]
    edge = ndi.binary_dilation(hard, structure=_ball(_mm_to_vox(s.bone_edge_mm, spacing))) & ~hard
    allowed = (hu_f < s.cart_hi_hu) & body_f & ~hard
    del hard
    near_bone = _grow(bone_f, s.cart_touch_mm, spacing)
    vox_ml = np.prod(spacing) / 1000.0

    organs = {}

    def organ(lo):
        if lo not in organs:
            organs[lo] = organ_tissue(hu_f, allowed, lo, s.cart_max_thick_mm, spacing)
        return organs[lo]

    def at_ribs(lab, some, where=None):
        """Which of these pieces go on from the end of a rib, in line with it (see bands.at_rib_end): the size of
        one cartilage for each rib they go on from."""
        from . import bands
        pad = np.ceil(_mm_to_vox(24.0, spacing)).astype(int)
        yes = np.zeros(len(some), bool)
        for i, o in enumerate(ndi.find_objects(lab), start=1):
            if some[i]:
                box = tuple(slice(max(a.start - q, 0), a.stop + q) for a, q in zip(o, pad))
                ring = _grow(bone_f[box], 4.0, spacing)
                if where is not None:
                    ring &= where[box]
                one = lab[box] == i
                ribs = len(bands.at_rib_end(one, ring, bone_f[box], spacing))
                yes[i] = 0 < one.sum() * vox_ml <= ribs * ONE_CARTILAGE_ML
        return yes

    def from_ribs(whole, lost, organ):
        """What the organ check took from cartilage that lies against an organ hardly darker than itself:
        a piece the size of one cartilage that goes on from the end of a rib is no organ. Only where most
        of it went: what is trimmed off a cartilage that stays is the organ."""
        if not lost.any():
            return lost
        lab, n = ndi.label(whole)
        sizes = _count(lab, n) * vox_ml
        some = (sizes >= s.min_cart_ml) & (sizes <= ONE_CARTILAGE_ML) & np.r_[False, _labels_hit(lab, n, near_bone)] \
            & (np.bincount(lab[lost], minlength=n + 1) * vox_ml > 0.5 * sizes)
        some[0] = False
        back = np.zeros_like(lost)
        if not some.any():
            return back
        yes = at_ribs(lab, some)
        around = max(1, int(np.ceil(10.0 / min(spacing))))
        for i, o in enumerate(ndi.find_objects(lab), start=1):
            if not yes[i]:
                continue
            # its edge lies halfway between it and the organ, not where the organ ends
            box = tuple(slice(max(a.start - around, 0), a.stop + around) for a in o)
            one, img = lab[box] == i, hu_f[box]
            beside = lost[box] | organ[box]
            beside &= img < np.percentile(img[one], 50)
            bar = (float(np.median(img[beside])) + float(np.percentile(img[one], 85))) / 2 if beside.sum() > 50 else -np.inf
            core, k = ndi.label(one & (img >= bar))
            rib = _labels_hit(core, k, near_bone[box])
            back[box] |= one & ndi.binary_dilation(np.r_[False, rib][core])
        return back

    def pieces(lo, img=None):
        cand = allowed & ~edge & (hu_f >= lo) if img is None else allowed & ~edge & (img >= lo) & (img < s.cart_hi_hu)
        if s.cart_break_mm > 0:
            ball = _ball(_mm_to_vox(s.cart_break_mm, spacing))
            cand = ndi.binary_opening(cand, structure=ball)
        if s.cart_max_thick_mm > 0:
            # Organs can be cartilage-bright too (more so with contrast dye), but
            # cartilage is never thick: cut away whatever is thicker first.
            cand &= ~_thick_parts(cand, spacing, s.cart_max_thick_mm)
            whole = cand if inside_f is None else cand & ~inside_f
            cand = whole & ~organ(lo)
            cand |= from_ribs(whole, whole & ~cand, organ(lo))
        if inside_f is not None:
            cand &= ~inside_f
        lab, n = ndi.label(cand)
        in_wall = np.zeros_like(cand)            # the part of bowel that lies in the wall
        sizes = _count(lab, n)[1:] * vox_ml if n else np.zeros(0)
        touches = _labels_hit(lab, n, near_bone)
        if belly_f is not None and n:
            # (one cartilage that slopes inward all along still begins at a rib in the wall)
            bowel = np.r_[False, np.bincount(lab[belly_f], minlength=n + 1)[1:] * vox_ml > BELLY_SHARE * sizes]
            some = bowel & np.r_[False, touches & (sizes >= s.min_cart_ml)]
            bowel &= ~at_ribs(lab, some, ~belly_f)
            in_wall = bowel[lab] & ~belly_f
            wall, k = ndi.label(in_wall)
            lab[bowel[lab]] = 0
            sizes[bowel[1:]] = 0.0
            touches &= ~bowel[1:]
            if k:
                # (of a bigger piece, a part in the wall that begins at a rib is cartilage grown together with it)
                ml = np.bincount(wall.ravel(), minlength=k + 1) * vox_ml
                some = np.r_[False, _labels_hit(wall, k, near_bone)] & (ml >= s.min_cart_ml)
                some[0] = False
                keeps = np.flatnonzero(at_ribs(wall, some))
                for i, j in enumerate(keeps, start=n + 1):
                    lab[wall == j] = i
                sizes, touches = np.r_[sizes, ml[keeps]], np.r_[touches, np.ones(len(keeps), bool)]
                n += len(keeps)
        return lab, n, sizes, touches, in_wall

    faint_pass = False
    # 1) clear cartilage, at or above cart_lo_hu, touching bone
    level = tip_level = s.cart_lo_hu
    lab, n, sizes, touches, grown = pieces(level)
    ok = touches & (sizes >= s.min_cart_ml)
    keep = np.zeros(n + 1, bool)
    keep[1:] = ok & (sizes <= s.max_cart_piece_ml)
    big = ok & (sizes > s.max_cart_piece_ml)
    clear = keep[lab]
    # 1b) thin cartilage. One only a few mm thick (often the 1st, or one in the middle
    #     of the chest) blurs into the muscle around it on the strong blur all along
    #     its length, so it never reaches cart_lo_hu and nothing clear joins it. On the
    #     lightly blurred copy it is as bright as any other cartilage.
    thin = np.zeros_like(clear)
    top = bone.shape[0] if limits is None or lungs_cut else max(0, limits[1] - int(round(CART_VESSELS_MM / spacing[0])))
    uneven = np.inf
    if hu is not None and hu_light is not None:
        hu = hu[front]
        sure = hu[ndi.binary_erosion(clear)]
        if sure.size > 200:
            uneven = CART_UNEVEN * _spread(sure)
        # (calcium makes clear cartilage uneven, so muscle, which has none, sets a limit too)
        muscle = hu[ndi.binary_erosion(allowed & (hu_f > 35.0) & (hu_f < 70.0), iterations=2)]
        if muscle.size > 1000:
            uneven = min(uneven, CART_UNEVEN_MUSCLE * _spread(muscle))
        del sure, muscle
    if hu_light is not None and s.cart_thin_max_ml > 0:
        tl, tn, tsz, ttouch, _ = pieces(s.cart_lo_hu, hu_light[front])
        tk = np.zeros(tn + 1, bool)
        tk[1:] = ttouch & (tsz >= s.min_cart_ml) & (tsz <= s.cart_thin_max_ml)
        tk[1:] &= ~_labels_hit(tl, tn, clear)
        if tk.any():
            tk[1:] &= _thinner_than(tl, tk[1:], spacing, s.cart_thin_max_mm)
        if tk.any() and s.skeleton_min_ml > 0:
            big_f = _big_pieces(bone, spacing, s.skeleton_min_ml)[front]
            tk[1:] &= _labels_hit(tl, tn, _grow(big_f, s.cart_touch_mm, spacing))
        if grainy and tk.any():
            tk[np.unique(tl[top:])] = False
            tk[1:] &= tsz >= CART_GRAINY_MIN_ML
            pad = np.ceil(_mm_to_vox(5.0, spacing)).astype(int)
            for i, o in enumerate(ndi.find_objects(tl), start=1):
                if tk[i]:
                    near = tuple(slice(max(a.start - m, 0), a.stop + m) for a, m in zip(o, pad))
                    tk[i] = _like_cartilage(tl[near] == i, clear[near], hu_light[front][near],
                                            allowed[near] & ~edge[near], spacing, s,
                                            None if hu is None else hu[near], uneven, bone[front][near])
        thin = tk[tl]
    # 2) faint parts. Thin cartilage blurs toward the muscle around it, so it can sit
    #    below cart_lo_hu. Set a second cut-off from this scan itself, halfway between
    #    its clear cartilage and the tissue around it (never below cart_faint_min_hu),
    #    and add the fainter pieces that join clear cartilage.
    if (clear.any() or thin.any()) and s.cart_faint_min_hu > 0:
        # The tissue around it: a ring 5-10 mm out. Closer in, the blur has spread the
        # cartilage's own brightness into it and would set the cut-off too high.
        r0, r1 = FAINT_RING_MM
        ref = clear if clear.any() else thin
        box = _bbox(ref, int(np.ceil((r1 + 1) / min(spacing))), ref.shape)
        c3, h3 = ref[box], hu_f[box]
        ring = _grow(c3, r1, spacing) & ~_grow(c3, r0, spacing) & allowed[box] & (h3 > -30)
        if ring.sum() > 100:
            med = float(np.median(h3[ring]))
            mid = (float(np.median(h3[c3])) + med) / 2
            # ...and well clear of the tissue around it
            level = min(s.cart_lo_hu, max(s.cart_faint_min_hu, mid, med + s.cart_faint_margin_hu))
            tip_level = max(tip_level, med + s.cart_faint_margin_hu)
        if level < s.cart_lo_hu - 0.5:
            faint_pass = True
            lab, n, sizes, touches, grown = pieces(level)
            joined = _labels_hit(lab, n, clear)
            keep = np.zeros(n + 1, bool)
            # Reject growth into a large region only for that component. A leak
            # at one rib must not discard independent faint tips elsewhere.
            big = joined & (sizes > s.max_cart_piece_ml)
            keep[1:] = joined & ~big
            thin_limit = min(s.cart_thin_join_ml, s.max_cart_piece_ml)
            keep[1:] |= _labels_hit(lab, n, thin) & ~joined & (sizes <= thin_limit)
            log(f"Checked for faint cartilage down to {level:.0f} HU (clear cartilage starts at {s.cart_lo_hu:.0f})")
    if big.any():
        log(f"Left out {int(big.sum())} very large cartilage-like piece(s) "
            f"({', '.join(f'{v:.0f}' for v in sizes[big])} ml): probably an organ, not cartilage")
    for zyx in seeds_vox or []:
        z, y, x = (int(round(v)) for v in zyx)
        if 0 <= z < lab.shape[0] and 0 <= y < lab.shape[1] and 0 <= x < lab.shape[2] and lab[z, y, x]:
            label = lab[z, y, x]
            if not faint_pass or sizes[label - 1] <= s.max_cart_piece_ml:
                keep[label] = True
            else:
                log("Seed in an oversized faint region ignored to prevent leakage.")
        else:
            log("A cartilage seed was ignored: the search took what is there for an organ, bowel or muscle.")
    cart = keep[lab] | thin
    if faint_pass and big.any():
        cart |= clear  # keep the original clear tissue where growth was rejected
    elif faint_pass and (clear & ~cart).any():
        # ...and a clear cartilage that begins at a rib, where the fainter look around it met an organ
        cl, k = ndi.label(clear)
        ml = np.bincount(cl.ravel(), minlength=k + 1) * vox_ml
        some = (np.bincount(cl[~cart], minlength=k + 1) * vox_ml > 0.5 * ml) & (ml >= s.min_cart_ml) & (ml <= ONE_CARTILAGE_ML)
        some[0] = False
        cart |= at_ribs(cl, some)[cl]
        # ...and what lies in the wall of a clear cartilage that only the fainter look joined to bowel
        cart |= clear & grown
    if thin.any():
        log(f"Found {ndi.label(thin)[1]} thin cartilage piece(s) that only show on the lightly blurred copy")
    if hu_light is not None and s.cart_thin_max_ml > 0 and cart.any():
        on = thin_tips(tl, cart, hu_light[front], allowed & ~edge, spacing, s, tip_level, top,
                       hu, uneven, bone[front], CART_GRAINY_MIN_ML if grainy else 0.0)
        if on.any():
            cart |= on
            if tips is not None:
                tips[front] = on
            log(f"Followed thin cartilage on from {ndi.label(on)[1]} place(s) ({on.sum() * vox_ml:.1f} ml)")
    # Re-attach cartilage to the bone across the left-out edge band.
    grow = ndi.binary_dilation(cart, structure=_ball(_mm_to_vox(s.bone_edge_mm + 0.5, spacing)))
    out[front] = cart | (grow & edge & allowed & (hu_f >= level) & (True if inside_f is None else ~inside_f))
    return out, level


def _flat_shape(piece: np.ndarray, spacing) -> tuple[float, float]:
    """(height in mm, share of its box filled) of a possible disc, measured from its own plane if it
    leans (a curved spine): in an upright box a leaning disc looks tall and mostly empty. Only on
    slices thin enough for spine.find_joints to check it for end plates: marrow can be flat too."""
    from . import spine
    zz, yy, xx = np.nonzero(piece)
    tall, fill = piece.shape[0] * spacing[0], len(zz) / piece.size
    if spacing[0] > spine.PLATE_SLICE_MM:
        return tall, fill
    a = np.c_[np.ones(len(zz)), yy * spacing[1], xx * spacing[2]]
    coef, *_ = np.linalg.lstsq(a, zz * spacing[0], rcond=None)
    if np.degrees(np.arctan(np.hypot(coef[1], coef[2]))) <= DISC_TILT_DEG:
        off = zz * spacing[0] - a @ coef
        own = float(off.max() - off.min()) + spacing[0]
        if own < tall:
            tall, fill = own, max(fill, fill * tall / own)
    return tall, fill


def dark_disc_layers(hu: np.ndarray, bone: np.ndarray, body: np.ndarray, spacing,
                     s: Settings, known: np.ndarray | None = None) -> np.ndarray:
    """Thin discs that the bone step swallowed or left as bare gaps. On scans with
    thick slices (3 mm or more) a thin disc can be a single slice, blurred with the
    bone above and below until it passes for bone. It still shows as a flat layer
    clearly darker than the bone just above and just below it, which spongy bone
    (taller than a disc) does not. Returns those layers where they form a wide,
    flat pad near the middle of the body. A small pad (the dark middle of a small
    upper-chest disc can be narrow) only counts if it lines up with the bigger discs
    found (`known` holds discs found another way), so the joints beside the spine
    and noise in the bone don't pass for discs."""
    out = np.zeros_like(bone)
    if s.disc_layer_depth_hu <= 0 or not bone.any():
        return out
    back = bone.copy()
    back[:, :_front_limit(body)] = False          # the spine is in the back half
    box = _bbox(back, 2, bone.shape)
    if box is None:
        return out
    b3 = back[box]
    h3 = _blur(hu[box].astype(np.float32), [0, 1.5 / spacing[1], 1.5 / spacing[2]])
    n_z = max(3, int(round(s.disc_layer_mm / spacing[0])) + 1)
    # A gray closing up and down raises dark layers thinner than n_z slices to the
    # level of the bone on both sides; the rise is how much darker the layer is.
    level = ndi.grey_closing(h3, size=(n_z, 1, 1))
    valley = level - h3
    pad = n_z + 1
    between = ndi.binary_closing(np.pad(b3, ((pad, pad), (0, 0), (0, 0))),
                                 structure=np.ones((n_z, 1, 1), bool))[pad:-pad]   # bone above and below
    # darker than halfway between that bone and soft tissue: slices that are more
    # bone than disc (the blurred edges of the bone) stay bone
    cand = (between & (valley >= s.disc_layer_depth_hu) & (h3 <= (level + s.disc_lo_hu) / 2)
            & (h3 >= s.disc_lo_hu) & (h3 < s.disc_hi_hu))
    # next to the first and last slice there is no bone beyond to compare with
    edge = n_z // 2 + 1
    if box[0].start < edge:
        cand[:edge - box[0].start] = False
    if box[0].stop > bone.shape[0] - edge:
        cand[cand.shape[0] - (box[0].stop - (bone.shape[0] - edge)):] = False
    # cut thin links sideways (to gaps between the spine's back parts), then give back the edges
    cut = _mm_to_vox(s.disc_cut_mm, spacing)
    cut[0] = 0
    core = ndi.binary_erosion(cand, structure=_ball(cut))
    grow = _mm_to_vox(s.disc_cut_mm + 0.5, spacing)
    grow[0] = 0
    cand = ndi.binary_dilation(core, structure=_ball(grow)) & cand
    lab, n = ndi.label(cand)
    if n == 0:
        return out
    vox_ml = np.prod(spacing) / 1000.0
    min_w = max(10.0, 0.65 * s.disc_min_width_mm)   # the dark middle of a small disc can be narrow
    xs = np.arange(bone.shape[2])
    off = np.array([box[a].start for a in range(3)])
    big, small = [], []                  # (label, center in mm)
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        piece = lab[sl] == i
        ext = [(sl[a].stop - sl[a].start) * spacing[a] for a in range(3)]
        if min(ext[1], ext[2]) < min_w or piece.sum() * vox_ml < s.disc_min_ml:
            continue
        tall, fill = _flat_shape(piece, spacing)
        if tall > s.disc_max_height_mm or fill < s.disc_min_fill:
            continue
        c = np.array([(sl[a].start + sl[a].stop) / 2 for a in range(3)]) + off
        # the spine runs near the middle of the body from side to side (allowing for scoliosis)
        row = body[int(c[0])].any(axis=0)
        mid = xs[row].mean() if row.any() else bone.shape[2] / 2
        if abs(c[2] - mid) * spacing[2] > 60.0:
            continue
        (big if min(ext[1], ext[2]) >= s.disc_min_width_mm else small).append((i, c * np.array(spacing)))
    keep = np.zeros(n + 1, bool)
    line = [c for _i, c in big]          # the spine's path: centers of the clear discs
    if known is not None and known.any():
        klab, kn = ndi.label(known)
        for sl in ndi.find_objects(klab):
            if sl is not None:
                line.append(np.array([(a.start + a.stop) / 2 for a in sl]) * np.array(spacing))
    for i, _c in big:
        keep[i] = True
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    taken = list(line)
    for i, c in sorted(small, key=lambda t: -sizes[t[0]]):
        near = [p for p in line if abs(p[0] - c[0]) <= 80.0]
        if not near:
            continue
        p = min(near, key=lambda q: abs(q[0] - c[0]))
        # in line with the other discs, and a vertebra's height away from each of them
        if (abs(p[1] - c[1]) <= 15.0 and abs(p[2] - c[2]) <= 15.0
                and all(abs(q[0] - c[0]) >= 12.0 for q in taken)):
            keep[i] = True
            taken.append(c)
    found = keep[lab]
    # A disc is one solid pad. Bone left inside its outline (where noise had merged part
    # of the disc into bone) would print as posts through the disc, so in each slice of
    # a layer, bone within the outline of the layer and any disc found there goes too.
    from skimage.morphology import convex_hull_image
    k3 = known[box] if known is not None else np.zeros_like(found)
    objs = ndi.find_objects(lab)
    for i in np.nonzero(keep)[0]:
        sl = objs[i - 1]
        for z in range(sl[0].start, sl[0].stop):
            part = (lab[z, sl[1], sl[2]] == i) | k3[z, sl[1], sl[2]]
            if part.sum() >= 3:
                found[z, sl[1], sl[2]] |= convex_hull_image(part) & b3[z, sl[1], sl[2]]
    out[box] = found
    return out


def disc_mask(hu_c: np.ndarray, body: np.ndarray, bone: np.ndarray, spacing,
              s: Settings) -> np.ndarray:
    """Spinal discs: disc-bright tissue sandwiched between bone above and below,
    shaped like a wide flat pad. Works on curved spines (scoliosis) too, because it
    only looks straight up and down from each spot, not for a straight column."""
    n = int(np.ceil(s.disc_max_height_mm / spacing[0])) + 1
    pad = n + 1
    line = np.ones((n, 1, 1), bool)
    closed = ndi.binary_closing(np.pad(bone, ((pad, pad), (0, 0), (0, 0))), structure=line)[pad:-pad]
    cand = closed & ~bone & body & (hu_c >= s.disc_lo_hu) & (hu_c < s.disc_hi_hu)
    # Clean up sideways only: a disc can be just a few slices thick once the bone
    # around it is found, and an up-down clean-up would erase it.
    side = _mm_to_vox(1.0, spacing)
    side[0] = 0
    cand = ndi.binary_opening(cand, structure=_ball(side))
    # Cut thin links (to muscle by a rib head, say) so each disc is judged on its own
    # shape, then give back the edges the cut took off.
    flat = _mm_to_vox(s.disc_cut_mm, spacing)
    flat[0] = 0                                   # sideways only: discs are thin top-to-bottom
    core = ndi.binary_erosion(cand, structure=_ball(flat))
    lab, k = ndi.label(core)
    out = np.zeros_like(cand)
    vox_ml = np.prod(spacing) / 1000.0
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        piece = lab[sl] == i
        ext = [(sl[a].stop - sl[a].start) * spacing[a] for a in range(3)]   # z, y, x mm
        vol_ml = piece.sum() * vox_ml
        if vol_ml < s.disc_min_ml:
            continue
        tall, fill = _flat_shape(piece, spacing)
        if (vol_ml >= s.disc_min_ml and ext[1] >= s.disc_min_width_mm and ext[2] >= s.disc_min_width_mm
                and tall <= s.disc_max_height_mm + 2 * spacing[0] and fill >= s.disc_min_fill):
            out[sl] |= piece
    if out.any():
        lab_c, _ = ndi.label(cand)
        grow = _mm_to_vox(s.disc_cut_mm + 0.5, spacing)
        grow[0] = 0
        ids = np.unique(lab_c[out])
        out = cand & np.isin(lab_c, ids[ids > 0]) & ndi.binary_dilation(out, structure=_ball(grow))
    return out


def calcium_mask(hu_b: np.ndarray, body: np.ndarray, soft: np.ndarray, spacing,
                 s: Settings, bone: np.ndarray | None = None) -> np.ndarray:
    """Calcium buildup in cartilage or discs, found with a plain rule: a bright spot
    that is not part of a rib or vertebra and is mostly surrounded by cartilage or
    disc tissue. 'Bright' means at least calc_hu, with a core of at least
    calc_peak_hu. Lower both to find fainter calcium (and risk marking plain
    cartilage); raise them to mark only dense calcium.
    Not found automatically: calcium fused onto a rib tip or a vertebra edge, which
    looks the same as bone on CT. The app's paint tool is for those.
    bone: if given, bright bits that lie inside a big piece of found bone are left
    alone: on a thin-walled breastbone or rib end, the wall breaks into bright bits
    that can sit right next to cartilage."""
    out = np.zeros_like(soft)
    if not soft.any():
        return out
    bright = (hu_b >= s.calc_hu) & body
    soft_n = ndi.binary_dilation(soft, iterations=2) & ~bright
    lab, n = ndi.label(bright)
    if n == 0:
        return out
    vox_ml = np.prod(spacing) / 1000.0
    sizes = _count(lab, n)[1:] * vox_ml
    objs = ndi.find_objects(lab)
    blab = big = None
    if bone is not None and bone.any():
        blab, bn = ndi.label(bone)
        big = _count(blab, bn) * vox_ml > s.calc_max_piece_ml
        big[0] = False
    for i in np.nonzero((sizes >= s.calc_min_ml) & (sizes <= s.calc_max_piece_ml))[0] + 1:
        sl = objs[i - 1]
        if hu_b[sl][lab[sl] == i].max() < s.calc_peak_hu:
            continue
        if blab is not None and big[blab[sl][lab[sl] == i]].mean() > 0.5:
            continue                    # part of a rib, the breastbone or a vertebra
        sl2 = tuple(slice(max(a.start - 2, 0), a.stop + 2) for a in sl)
        piece = lab[sl2] == i
        shell = ndi.binary_dilation(piece) & ~bright[sl2]
        if shell.any() and (shell & soft_n[sl2]).sum() / shell.sum() >= s.calc_embed_frac:
            out[sl2] |= piece
    return out


def find_lungs(hu: np.ndarray, body: np.ndarray, spacing) -> tuple:
    """The lungs: pockets of air inside the body of at least 20 ml (most pockets of
    bowel gas are smaller), and the run of slices (lo, hi) where they are big (10 cm2
    or more per slice). The airways above the lungs (and air in the head) are thinner,
    so they stay out of the run; if there are several runs, the one holding the most
    lung counts. Returns (mask, (lo, hi)), or (None, None) if no lungs are seen."""
    air = (hu < -400) & body
    lab, n = ndi.label(air)
    if n == 0:
        return None, None
    sizes = _count(lab, n) * (np.prod(spacing) / 1000.0)
    big = sizes >= 20.0
    big[0] = False
    if not big.any():
        return None, None
    lung = big[lab]
    area = lung.sum(axis=(1, 2)) * spacing[1] * spacing[2] / 100.0     # cm2 per slice
    on = np.concatenate([[False], area >= 10.0, [False]])
    starts = np.nonzero(on[1:] & ~on[:-1])[0]
    ends = np.nonzero(~on[1:] & on[:-1])[0]          # exclusive
    if not len(starts):
        return None, None
    k = int(np.argmax([area[a:b].sum() for a, b in zip(starts, ends)]))
    return lung, (int(starts[k]), int(ends[k]))


def rib_cage_limits(hu: np.ndarray, body: np.ndarray, spacing, below_mm: float = CHEST_BELOW_MM,
                    above_mm: float = 10.0, side_mm: float = 25.0, lungs: tuple | None = None) -> tuple | None:
    """Where costal cartilage can be, judged from the lungs: from just above their top
    to `below_mm` under their lowest slice (the costal margin hangs below the lungs at
    the front), and no more than `side_mm` wider than the lungs. On a whole-body scan this keeps the
    inside of arm and leg bones, the neck and the head from passing for cartilage.
    lungs: find_lungs() result, if already known.
    Returns (z0, z1, x0, x1) slice/column ranges, or None if no lungs are seen."""
    lung, run = lungs if lungs is not None else find_lungs(hu, body, spacing)
    if lung is None:
        return None
    lo, hi = run
    xs = np.nonzero(lung[lo:hi].any(axis=(0, 1)))[0]
    nz, nx = hu.shape[0], hu.shape[2]
    return (max(0, lo - int(round(below_mm / spacing[0]))), min(nz, hi + int(round(above_mm / spacing[0]))),
            max(0, int(xs[0]) - int(round(side_mm / spacing[2]))), min(nx, int(xs[-1]) + 1 + int(round(side_mm / spacing[2]))))


def lungs_cut_at_top(lungs: tuple | None) -> bool:
    """Whether the scan starts partway down the lungs (a scan of the belly, say), well below their top.
    Lungs narrow to a tip at the top, so where the scan cuts them their last slice is still a wide one. (That
    they reach the last slice is not enough: a scan can stop at the shoulders, just short of the tip.)"""
    if lungs is None or lungs[0] is None:
        return False
    lung, (lo, hi) = lungs
    area = np.count_nonzero(lung[lo:hi], axis=(1, 2))
    return bool(area[-1] >= LUNGS_CUT_SHARE * area.max())


def chest_range(lungs: tuple | None, n_slices: int, spacing) -> tuple[int, int]:
    """Slices holding the chest (rib cage and the spine beside it), from the lungs:
    the starting height of the model, so a whole-body scan starts as just the chest.
    The whole scan if no lungs are seen."""
    if lungs is None or lungs[0] is None:
        return 0, n_slices
    lo, hi = lungs[1]
    return (max(0, lo - int(round(CHEST_BELOW_MM / spacing[0]))),
            min(n_slices, hi + int(round(CHEST_ABOVE_MM / spacing[0]))))


def shoulder_bones(bone: np.ndarray, lungs: tuple | None, spacing, s: Settings) -> np.ndarray:
    """The shoulder blades, collar bones and arm bones, to leave out so the model is the
    rib cage, spine and breastbone.

    No shape model: they are told apart by where they sit. Ribs hug the lungs, while a
    shoulder blade lies outside the ribs, behind and to the side; a collar bone runs out
    to the side from the top of the breastbone, around the top of the lungs; and the
    arm bones lie past the sides of the chest (or above it, arms raised). So bone far
    from the lungs (shoulder_far_mm), off to one side (shoulder_side_mm) and in the
    upper chest marks them, behind the middle of the lungs or near their top (not in
    front lower down: there the heart pushes the left lung back from the ribs). Bone
    right next to the lungs (the inside of each rib) or in the middle (spine,
    breastbone) marks what to keep. Each side then claims the bone joined to it; where
    the two meet, the bone is split at its narrowest point between them (a watershed
    on bone thickness), the way bone narrows at a joint. As a safeguard, a find that
    reaches the spine is left alone: that is a rib (lungs that don't fill the rib
    cage, say with fluid around them, can leave a rib far from the lungs).

    Works on a coarse copy (about GRID_MM) to stay quick. Returns the voxels of `bone`
    to leave out: none if no lungs are seen or only part of them is in the scan."""
    out = np.zeros_like(bone)
    if lungs is None or lungs[0] is None or not bone.any():
        return out
    lung, (lo, hi) = lungs
    if (hi - lo) * spacing[0] < 150.0:            # not a whole chest: can't judge
        return out
    from skimage.segmentation import watershed
    f, sps = _grid(spacing)
    b = _block_any(bone, f)
    inrun = np.zeros_like(lung)
    inrun[lo:hi] = lung[lo:hi]
    lg = _block_any(inrun, f)
    del inrun
    ys = np.nonzero(lg.any(axis=(0, 2)))[0]
    xs = np.nonzero(lg.any(axis=(0, 1)))[0]
    y_mid = (ys[0] + ys[-1] + 1) / 2.0
    x_mid = (xs[0] + xs[-1] + 1) / 2.0
    half = (xs[-1] + 1 - xs[0]) / 2.0 * sps[2]     # half the lungs' width, mm
    far, by_lung = _farther_than(~lg, s.shoulder_far_mm, sps), ~_farther_than(~lg, SHOULDER_NEAR_MM, sps)
    del lg
    zi = np.arange(b.shape[0])[:, None, None]
    behind = (np.arange(b.shape[1]) + 0.5 >= y_mid)[None, :, None]
    side = np.abs((np.arange(b.shape[2]) + 0.5 - x_mid) * sps[2])[None, None, :]
    z_from = (lo + 0.45 * (hi - lo)) / f[0]
    z_to = (hi + SHOULDER_ABOVE_MM / spacing[0]) / f[0]
    out_side = b & far & (side > s.shoulder_side_mm) & (zi <= z_to)
    seed = out_side & (zi >= z_from) & (behind | (side > half + SHOULDER_ARM_MM))
    if hi < bone.shape[0]:            # the top of the lungs is in the scan: collar bones are around it
        seed |= out_side & (zi >= (hi - SHOULDER_TOP_MM / spacing[0]) / f[0])
    del out_side
    if not seed.any():
        return out
    markers = np.zeros(b.shape, np.int32)
    markers[b & (by_lung | (side <= SHOULDER_MID_MM))] = 1
    markers[seed] = 2
    del far, by_lung, seed
    thick = ndi.distance_transform_edt(b, sampling=sps)
    ws = watershed(-thick, markers, mask=b)
    check()
    del thick
    drop = ws == 2
    lab, n = ndi.label(drop, structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return out
    ml = np.bincount(lab.ravel(), minlength=n + 1) * (np.prod(sps) / 1000.0)
    ok = ml >= SHOULDER_MIN_ML
    ok[0] = False
    # the spine: bone in the middle, behind the middle of the lungs, at rib height
    spine = (markers == 1) & (side <= SHOULDER_MID_MM) & behind
    spine[:max(0, int((lo - 50.0 / spacing[0]) / f[0]))] = False
    spine[int(np.ceil((hi + 20.0 / spacing[0]) / f[0])):] = False
    del markers
    if spine.any() and ok.any():
        near_spine = ~_farther_than(~spine, SHOULDER_SPINE_MM, sps)
        ok[1:] &= ~_labels_hit(lab, n, near_spine)
    return _block_full(ok[lab], f, bone.shape) & bone


def loose_organs(bone: np.ndarray, hu: np.ndarray, body: np.ndarray, spacing) -> np.ndarray:
    """Whole organs in the bone that stand free of the skeleton: kidneys, mostly, scanned while their outer layer
    is full of dye. That layer round a dimmer middle is built like a bone's hard shell, so dye_filled_parts keeps
    them. But no bone of the trunk that thick lies loose, deep in the body, with nothing hard in it: a bone is held
    by the bones next to it, and has a hard shell somewhere, even where age has made it soft.

    The bone is cut into lumps where it is thin, so the vessels that lead to a kidney don't tie it to the spine.
    A lump goes only if every test passes (see the numbers above) and it isn't in line with bone above and below
    it, as a vertebra is. The biggest lump is always kept. Works on a coarse copy (about GRID_MM), measuring
    brightness at full size. Returns the voxels of `bone` to leave out."""
    out = np.zeros_like(bone)
    if not bone.any():
        return out
    f, sps = _grid(spacing)
    b = _block_any(bone, f)
    ml = float(np.prod(sps)) / 1000.0
    # (where the scan ends is no surface: a bone cut there doesn't get thinner)
    thick = np.pad(b, 1, mode="edge")
    every, faces = np.ones((3, 3, 3), bool), ndi.generate_binary_structure(3, 1)
    core, n = ndi.label(_farther_than(thick, ORGAN_CORE_MM, sps, True)[1:-1, 1:-1, 1:-1], structure=every)
    if n < 2:
        return out
    size = np.bincount(core.ravel(), minlength=n + 1) * ml
    size[0] = 0
    very = np.r_[False, _labels_hit(core, n, _farther_than(thick, ORGAN_THICK_MM, sps, True)[1:-1, 1:-1, 1:-1])]
    del thick
    maybe = np.nonzero(very & (size >= ORGAN_ML * 0.3))[0]
    maybe = [int(i) for i in maybe if i != int(size.argmax())]
    if not maybe:
        return out
    pieces, _k = ndi.label(b, structure=every)
    real = np.bincount(pieces.ravel()) * ml >= 5.0          # (crumbs don't count as bone near it)
    real[0] = False
    real = real[pieces]
    del pieces
    hard_hu = float(np.percentile(hu[bone], 90))
    bd = _block_any(body, f)
    objs = ndi.find_objects(core)
    wide = [int(60.0 / v) + 1 for v in sps]
    near = [int(np.ceil((ORGAN_CORE_MM + 1.0) / v)) + 2 for v in sps]
    for i in maybe:
        check()
        w = tuple(slice(max(0, a.start - p), min(a.stop + p, b.shape[j])) for j, (a, p) in enumerate(zip(objs[i - 1], wide)))
        c = core[w]
        mine = (b[w] & ((c == i) | (c == 0))
                & ~_farther_than(c != i, ORGAN_CORE_MM + 0.5 * max(sps), sps))
        if mine.sum() * ml < ORGAN_ML:
            continue
        zs = np.nonzero(mine.any((1, 2)))[0]
        # (the edge of the scan counts as skin: how much lies beyond it can't be seen)
        skin = np.concatenate([ndi.distance_transform_edt(np.pad(bd[w[0].start + z], 1), sampling=sps[1:])[1:-1, 1:-1][w[1:]]
                               [mine[z]] for z in zs])
        if np.percentile(skin, 5) < ORGAN_SKIN_MM:
            continue
        others = real[w] & ~mine
        ring = ndi.binary_dilation(mine, faces) & ~mine
        if (ring & others).sum() > ORGAN_TOUCH * ring.sum():
            continue
        apart = others & ~ndi.binary_dilation(mine, iterations=2)
        if apart.any() and _median_under(_farther_than(~apart, ORGAN_GAP_MM, sps, True)[mine], ORGAN_GAP_MM,
                                         lambda: ndi.distance_transform_edt(~apart, sampling=sps)[mine]):
            continue
        if _in_line(mine, others, others, 0.0, sps):
            continue
        t = tuple(slice(max(0, a.start - p), min(a.stop + p, b.shape[j])) for j, (a, p) in enumerate(zip(objs[i - 1], near)))
        fs = tuple(slice(a.start * k, min(a.stop * k, bone.shape[j])) for j, (a, k) in enumerate(zip(t, f)))
        inner = tuple(slice(a.start - o.start, a.stop - o.start) for a, o in zip(t, w))
        full = _block_full(mine[inner], f, bone[fs].shape) & bone[fs]
        h = hu[fs]              # (never a filtered copy: that wears away a bone's thin shell, and with it the proof)
        if np.percentile(h[full], 97) > ORGAN_SOFT * hard_hu:
            continue
        lab, k = ndi.label(full & (h > ORGAN_HARD * hard_hu), structure=every)
        if k:
            ends = np.bincount(lab.ravel(), minlength=k + 1) * float(np.prod(spacing)) / 1000.0 >= ORGAN_HARD_ML
            ends[1:] |= _labels_hit(lab, k, ndi.binary_dilation(bone[fs] & ~full, iterations=2))
            ends[0] = False
            ends = ends[lab]
            if ends.any():
                full &= ~_grow(ends, DYE_MARROW_MM, spacing)
        out[fs] |= full
    return out


def loose_dye(bone: np.ndarray, cart: np.ndarray, body: np.ndarray, spacing, s: Settings) -> np.ndarray:
    """Small loose bright pieces deep in the body, away from the skeleton and not
    wrapped in cartilage: contrast dye in the bowel, mostly (also stones and calcified
    blood vessels or lymph nodes). Calcium in costal cartilage is kept: cartilage that
    reaches the ribs or breastbone wraps it. (Bowel wall around dye can be as bright as
    cartilage, but it reaches no rib, so it doesn't count.) A piece counts as loose when
    it is smaller than skeleton_min_ml. Returns the voxels of `bone` to leave out."""
    out = np.zeros_like(bone)
    lab, n = ndi.label(bone, structure=np.ones((3, 3, 3), bool))
    if n < 2:
        return out
    ml = _count(lab, n) * (np.prod(spacing) / 1000.0)
    big = ml >= s.skeleton_min_ml
    big[0] = False
    small = np.nonzero(~big[1:])[0] + 1
    if not big.any() or not len(small):
        return out
    skeleton = big[lab]
    f, sps = _grid(spacing)
    coarse = ~_block_any(skeleton, f)
    away = _farther_than(coarse, s.dye_gap_mm, sps, True)

    @cache
    def to_skel():
        return ndi.distance_transform_edt(coarse, sampling=sps)
    bd = _block_any(body, f)
    depth = np.zeros(bd.shape, np.float32)      # how far under the skin, within each slice: at the small pieces
    for z, spots in enumerate(_block_any(bone & ~skeleton, f)):
        if spots.any():
            check()
            y, x = np.nonzero(spots)
            depth[z, y, x] = _depth_at(bd[z], y, x, sps[1:])
    # cartilage that reaches the skeleton (real costal cartilage)
    anchored = np.zeros_like(cart)
    box = _bbox(cart, int(np.ceil(s.cart_touch_mm / min(spacing))) + 2, cart.shape)
    if box is not None:
        cl, cn = ndi.label(cart[box])
        hit = _labels_hit(cl, cn, _grow(skeleton[box], s.cart_touch_mm, spacing))
        anchored[box] = np.concatenate([[False], hit])[cl]
    del skeleton
    ball = _ball(_mm_to_vox(3.0, spacing))
    pad = np.array(ball.shape) // 2 + 1
    objs = ndi.find_objects(lab)
    for i in small:
        sl = objs[i - 1]
        if sl is None:
            continue
        piece = lab[sl] == i
        zz, yy, xx = np.nonzero(piece)
        at = ((zz + sl[0].start) // f[0], (yy + sl[1].start) // f[1], (xx + sl[2].start) // f[2])
        if np.median(depth[at]) < s.dye_depth_mm or \
                _median_under(away[at], s.dye_gap_mm, lambda: to_skel()[at]):
            continue
        sl2 = tuple(slice(max(a.start - p, 0), a.stop + p) for a, p in zip(sl, pad))
        p2 = lab[sl2] == i
        shell = ndi.binary_dilation(p2, structure=ball) & ~p2
        if shell.any() and (anchored[sl2] & shell).sum() / shell.sum() >= DYE_CART_SHARE:
            continue
        out[sl] |= piece
    return out


def _basin_neighbors(ws: np.ndarray, n: int) -> list[set]:
    """For basins 1..n of a label image, the set of basins each one touches
    (faces, edges or corners)."""
    pairs = set()
    for sh in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1),
               (0, 1, -1), (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)]:
        check()
        a = ws[tuple(slice(max(0, -k), ws.shape[i] - max(0, k)) for i, k in enumerate(sh))]
        b = ws[tuple(slice(max(0, k), ws.shape[i] - max(0, -k)) for i, k in enumerate(sh))]
        hit = (a != b) & (a > 0) & (b > 0)
        if hit.any():
            pairs.update(zip(a[hit].tolist(), b[hit].tolist()))
    out = [set() for _ in range(n + 1)]
    for a, b in pairs:
        out[a].add(b)
        out[b].add(a)
    return out


def _loose_in_lungs(bone: np.ndarray, rest: np.ndarray, air: np.ndarray, spacing, s: Settings) -> np.ndarray:
    """Loose bits of `rest` (what is left of `bone`) sitting in the lungs: dye-filled vessels cut across."""
    out = np.zeros_like(bone)
    lab, k = ndi.label(rest, structure=np.ones((3, 3, 3), bool))
    if k > 1:
        ml = _count(lab, k) * (np.prod(spacing) / 1000.0)
        ball = _ball(_mm_to_vox(2.0, spacing))
        pad = np.array(ball.shape) // 2 + 1
        objs = ndi.find_objects(lab)
        for i in np.nonzero(ml[1:] < s.skeleton_min_ml)[0] + 1:
            sl = objs[i - 1]
            sl2 = tuple(slice(max(a.start - p, 0), a.stop + p) for a, p in zip(sl, pad))
            p2 = lab[sl2] == i
            shell = ndi.binary_dilation(p2, structure=ball) & ~p2 & ~bone[sl2]
            if shell.sum() and (air[sl2] & shell).sum() / shell.sum() >= CONTRAST_LUNG_SHARE:
                out[sl2] |= p2
    return out


def _undiluted(raw: np.ndarray, zs: slice, chest: tuple) -> bool:
    """Whether something on slices `zs` with these brightnesses of the scan itself is undiluted dye: brighter
    than the bones of the trunk, and at the height of the lungs (`chest`), where the big veins are."""
    return chest[0] <= (zs.start + zs.stop) / 2 < chest[1] and float(np.percentile(raw, 95)) > CONTRAST_STREAM_HU


def _shells_in_blood(out: np.ndarray, bone: np.ndarray, hu: np.ndarray, spacing, limit: float,
                     raw: np.ndarray, chest: tuple) -> np.ndarray:
    """The bone in `out`, what contrast_blood is about to leave out: the breastbone can be one part with the
    heart it lies against. What is harder than `limit` and joins bone that stays, or is a piece of
    CONTRAST_BACK_ML by itself, is bone, with the marrow between its walls. Not undiluted dye."""
    back = np.zeros_like(out)
    box = _bbox(out, int(np.ceil(2 * DYE_MARROW_MM / min(spacing))) + 1, out.shape)
    if box is None:
        return back
    whole_back, back = back, back[box]                 # (a view: filling it fills the whole)
    chest = (chest[0] - box[0].start, chest[1] - box[0].start)
    out, bone, hu, raw = out[box], bone[box], hu[box], raw[box]
    lab, k = ndi.label(out & (hu > limit), structure=np.ones((3, 3, 3), bool))
    if not k:
        return whole_back
    check()
    keep = _count(lab, k) * float(np.prod(spacing)) / 1000.0 >= CONTRAST_BACK_ML
    keep[1:] |= _labels_hit(lab, k, ndi.binary_dilation(bone & ~out, iterations=2))
    keep[0] = False
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if keep[i]:
            mine = lab[sl] == i
            keep[i] = (np.percentile(hu[sl][mine], 90) <= limit + CONTRAST_UNDILUTED_HU
                       and not _undiluted(raw[sl][mine], sl[0], chest))
    shell = keep[lab]
    del lab
    if shell.any():
        fs = _bbox(shell, int(np.ceil(2 * DYE_MARROW_MM / min(spacing))) + 1, shell.shape)
        whole = shell[fs] | (bone[fs] & ~out[fs])
        whole = ~_grow(~_grow(whole, DYE_MARROW_MM, spacing), DYE_MARROW_MM, spacing)
        # (near those walls only: bones that stay on both sides of a vein don't make it bone)
        back[fs] = whole & out[fs] & _grow(shell[fs], DYE_MARROW_MM + 0.5, spacing)
    return whole_back


def contrast_blood(bone: np.ndarray, hu: np.ndarray, lungs: tuple | None, spacing, s: Settings,
                   noise: float = 30.0, log=None, raw: np.ndarray | None = None) -> np.ndarray:
    """Blood filled with IV contrast dye: the heart's chambers, the aorta, the lung
    arteries and big veins. Dye makes blood as bright as bone (often 250-600 HU, and
    far brighter where the dye goes in), so without this the heart prints as a big
    lump of bone.

    Told apart from bone by thickness and by its edge. Only a few bones are thicker
    than about 14 mm (vertebral bodies, the top of the breastbone), and every bone
    has a hard shell (cortex) brighter than its spongy inside. A pool of dye-filled
    blood is the other way round: brightest in the middle, fading at its edge where
    it meets the vessel or heart wall. So the bone is shared out into parts at its
    narrowest places (a watershed on thickness), and each thick part whose middle is
    clearly brighter than its own rim (contrast_rim_hu) is blood, unless there is a hard shell a little
    deeper (CONTRAST_SHELL_MM): the outermost voxels of a vertebra can be blurred darker than its middle.

    Safeguards, since nothing real may go: nothing is taken unless a blood part as
    thick as a heart chamber (CONTRAST_POOL_MM) sits between the lungs, which no bone
    is; other thick parts then count only if about as bright as it (a sharpened scan
    or a MIP series can make bone look brighter inside than at its rim too). Thinner
    parts joined only to blood (the branches of the lung arteries) go with it; any part
    joined to real bone stays, so ribs and the back of the vertebrae are never taken, nor is a thin part
    clearly harder than the blood. Undiluted dye is harder too, but far more so (CONTRAST_STREAM_HU). That
    shows only on the scan itself (`raw`): in `hu` what is as bright as metal is filled in from around it.

    A vessel lying against a vertebra (the descending aorta) can come out as one part
    with it. Where the blood is clearly brighter than the inside of the bones, it is
    followed from what was found through smooth (unmottled) voxels at least
    CONTRAST_DEEP_MM inside the bone mask, and then out to its wall. Small loose pieces
    sitting in the lungs (dye-filled vessels cut across) go too. Without dye-filled blood
    found, the scan is left exactly as it was.

    Works on a coarse copy (about GRID_MM) to stay quick, measuring brightness at full
    size. Returns the voxels of `bone` to leave out."""
    from skimage.segmentation import watershed
    log = log or (lambda *a: None)
    out = np.zeros_like(bone)
    if not bone.any() or s.contrast_min_mm <= 0:
        return out
    if lungs is None or lungs[0] is None:          # the heart is found between the lungs
        return out
    raw = hu if raw is None else raw
    f, sps = _grid(spacing)
    b = _block_any(bone, f)
    d = _depth(b, sps)
    r_min = s.contrast_min_mm / 2.0
    if d.max() < r_min:
        return out
    markers, n = ndi.label(_peaks(d, CONTRAST_SPLIT_MM, 2.0), structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return out
    ws = watershed(-d, markers, mask=b)
    check()
    del markers
    ids = np.arange(1, n + 1)
    numbered = ws > 0                           # (looked at alone: the rest is most of the scan)
    peak = np.asarray(ndi.maximum(d[numbered], ws[numbered], ids))
    del numbered
    thick = np.concatenate([[False], peak >= r_min])
    lo, hi = lungs[1]
    xs = np.nonzero(lungs[0][lo:hi].any(axis=(0, 1)))[0]

    def in_chest(core, sl):
        """Whether a part's middle is between the lungs, at their height (where the heart is)."""
        zz, _, xx = np.nonzero(core)
        z = (zz.mean() + sl[0].start) * f[0]
        x = (xx.mean() + sl[2].start) * f[2]
        return lo <= z < hi and xs[0] < x < xs[-1]

    rescued = np.zeros(n + 1, bool)     # what looks like blood by its rim, but has a shell or hard bits: bone
    blood = np.zeros(n + 1, bool)
    mid = np.zeros(n + 1)
    pools = []                          # blood parts as big as heart chambers
    objs = ndi.find_objects(ws)
    for i in np.nonzero(thick)[0]:
        r = float(peak[i - 1])
        pad = int(np.ceil((0.5 * r + 3.0) / min(sps))) + 1
        sl = tuple(slice(max(0, a.start - pad), min(a.stop + pad, ws.shape[j])) for j, a in enumerate(objs[i - 1]))
        mine = ws[sl] == i
        core = mine & (d[sl] >= 0.5 * r)
        near = ndi.binary_dilation(core, structure=_ball((0.5 * r + 2.0) / sps)) & mine
        # measured at full size: the middle of the part, and its rim (bone within 1.5 mm of its edge)
        fs = tuple(slice(a.start * k, min(a.stop * k, bone.shape[j])) for j, (a, k) in enumerate(zip(sl, f)))
        shp = tuple(a.stop - a.start for a in fs)
        bf = bone[fs]
        hf = hu[fs]
        cf = core.repeat(f[0], 0).repeat(f[1], 1).repeat(f[2], 2)[:shp[0], :shp[1], :shp[2]]
        nf = near.repeat(f[0], 0).repeat(f[1], 1).repeat(f[2], 2)[:shp[0], :shp[1], :shp[2]]
        mine_f = _block_full(mine, f, shp)
        inside = hf[cf & _farther_than(bf, 0.5 * r, spacing, True)]
        rim = hf[nf & _farther_than(bf, 0.7, spacing, True) & ~_farther_than(bf, 2.0, spacing, True)]       # just inside the edge: the hard shell, if any
        if inside.size < 20 or rim.size < 20:
            continue
        mid[i] = float(np.median(inside))
        blood[i] = mid[i] > float(np.median(rim)) + s.contrast_rim_hu
        rescued[i] = blood[i]
        stream = blood[i] and _undiluted(raw[fs][mine_f & bf], fs[0], (lo, hi))
        for a, e in CONTRAST_SHELL_MM if blood[i] and not stream else ():
            layer = hf[nf & _farther_than(bf, a, spacing, True) & ~_farther_than(bf, e, spacing, True)]
            if layer.size >= 20 and float(np.median(layer)) > mid[i] + CONTRAST_SHELL_HU:
                blood[i] = False
        # a joint's round head has a thin shell, all in the blurred edge: its hard bits still show (in a part as
        # thick as a heart chamber they are the breastbone against it: see _shells_in_blood)
        if blood[i] and not stream and r < CONTRAST_POOL_MM / 2:
            spots = float(np.percentile(hf[mine_f & bf], 95)) - mid[i]
            blood[i] = not CONTRAST_SPOTS_HU[0] < spots < CONTRAST_SPOTS_HU[1]
        rescued[i] &= not blood[i]
        if blood[i] and r >= CONTRAST_POOL_MM / 2 and in_chest(core, sl):
            pools.append(i)
    # Without dye nothing in the bone is as thick as a heart chamber, so a blood part that
    # big, between the lungs, is needed before anything is taken. Other parts then only count
    # as blood if they are about as bright as it (or brighter, where the dye goes in).
    if not pools:
        return out
    level = float(np.median([mid[i] for i in pools]))
    # Far brighter than the blood pools: undiluted dye where it goes in (a small part of the
    # big vein), or bone on an odd series; kept, as anything in doubt is
    blood &= (mid >= CONTRAST_LEVEL_SHARE * level) & (mid <= CONTRAST_LEVEL_MAX * level)
    # the inside of the bones: thick parts that are not blood and dimmer than it
    blood_mids = [mid[i] for i in np.nonzero(blood)[0]]
    bone_mids = [mid[i] for i in np.nonzero(thick & ~blood)[0] if 0 < mid[i] < level]
    def thin(i):
        """Part i at full size: (its box in the scan, its voxels)."""
        fs = tuple(slice(a.start * k, a.stop * k) for a, k in zip(objs[i - 1], f))
        return fs, _block_full(ws[objs[i - 1]] == i, f, bone[fs].shape) & bone[fs]
    # thinner parts go with whatever thick part they join: bone wins. From the rescued bones that spreads
    # last, and not into undiluted dye: a vein can lie against one, and lead on into the heart
    nb = _basin_neighbors(ws, n)
    state = np.zeros(n + 1, np.int8)            # 1 bone, 2 blood
    state[np.nonzero(thick & ~blood & ~rescued)[0]] = 1
    state[np.nonzero(blood | rescued)[0]] = 2
    for want in (1, 2):
        todo = [i for i in ids if state[i] == want]
        while todo:
            i = todo.pop()
            for j in nb[i]:
                if state[j] == 0:
                    state[j] = want
                    todo.append(j)
    todo = np.nonzero(rescued)[0].tolist()
    state[todo] = 1
    while todo:
        check()
        for j in nb[todo.pop()]:
            if state[j] == 2 and not thick[j]:
                fs, mine = thin(j)
                if not (mine.any() and _undiluted(raw[fs][mine], fs[0], (lo, hi))):
                    state[j] = 1
                    todo.append(j)
    # ...but a thin part clearly harder than the blood is bone, whatever it joins, unless it is undiluted dye
    if not blood_mids:
        return out
    limit = DYE_HARDER * max(level, float(np.percentile(blood_mids, 75))) + 2.0 * noise
    for i in np.nonzero((state == 2) & ~thick)[0]:
        fs, mine = thin(i)
        if (mine.any() and float(np.percentile(hu[fs][mine], 75)) > limit
                and not _undiluted(raw[fs][mine], fs[0], (lo, hi))):
            state[i] = 1
    gone = _block_full(state[ws] == 2, f, bone.shape) & bone
    del ws, d
    blood_ml = float(gone.sum() * np.prod(spacing) / 1000.0)
    if blood_ml < s.contrast_min_ml:
        return out
    out |= gone
    # A vessel lying against a vertebra (the descending aorta) can come out as one part with it.
    # Where dye-filled blood is clearly brighter than the inside of the bones (arterial phase),
    # follow the blood on from what was found, down to halfway between the two.
    if bone_mids and float(np.median(blood_mids)) - float(np.median(bone_mids)) >= CONTRAST_GAP_HU:
        top = float(np.median(blood_mids))
        cut = (top + float(np.median(bone_mids))) / 2.0
        box = _bbox(bone, 2, bone.shape)
        hs = _blur(hu[box], [1.0 / v for v in spacing])
        # never along the edge of the bone: that is where a bone's bright hard shell is
        deep = _farther_than(bone[box], _rounds_to(CONTRAST_DEEP_MM), spacing, True)      # (measured in float32)
        band = deep & (hs >= cut) & (hs <= top + (top - cut))
        cand = band.copy()
        # ...and only where it is as smooth as blood: the spongy inside of a bone is mottled
        h = hu[box].astype(np.float32)
        k = [max(1, int(round(2.0 / v))) * 2 + 1 for v in spacing]
        k[0] = 1
        mu = ndi.uniform_filter(h, k)
        sd = np.sqrt(np.maximum(ndi.uniform_filter(h * h, k) - mu * mu, 0))
        del h, mu
        cand &= sd <= CONTRAST_SMOOTH * noise
        del sd
        lab, k = ndi.label(cand, structure=np.ones((3, 3, 3), bool))
        if k:
            hit = _labels_hit(lab, k, ndi.binary_dilation(out[box]))
            more = np.concatenate([[False], hit])[lab] & ~out[box]
            # out to the vessel's wall, where it is less even (a few mm at most)
            more = ndi.binary_dilation(more, iterations=int(round(CONTRAST_WALL_MM / min(spacing))),
                                       mask=band) & ~out[box]
            # the outer few mm of those vessels, where they fade into the tissue around them
            # (not a bright bone shell they lie against)
            more |= (_grow(more, CONTRAST_DEEP_MM + 0.5, spacing) & bone[box] & ~deep
                     & (hs <= top + (top - cut)) & ~out[box])
            out[box] |= more
            del more
        del hs, cand, lab, deep, band
    out &= ~_shells_in_blood(out, bone, hu, spacing, limit, raw, (lo, hi))
    out |= _loose_in_lungs(bone, bone & ~out, lungs[0], spacing, s)
    log(f"Left out {out.sum() * np.prod(spacing) / 1000.0:.0f} ml of blood made bright by contrast dye "
        "(heart, aorta and lung vessels)")
    return out


def _part_contacts(ws: np.ndarray, spacing) -> tuple[dict, np.ndarray]:
    """How much face area (mm2) each pair of touching parts shares: {part: {other: area}}, and each
    part's whole surface."""
    out: dict = {}
    n = int(ws.max()) + 1
    surface = np.zeros(n)
    for ax in range(3):
        check()
        p = np.moveaxis(ws, ax, 0)
        a, b = p[:-1], p[1:]
        hit = a != b
        face = float(np.prod(spacing)) / float(spacing[ax])
        surface += face * (np.bincount(a[hit], minlength=n) + np.bincount(b[hit], minlength=n))
        hit &= (a > 0) & (b > 0)
        lo, hi = np.minimum(a[hit], b[hit]).astype(np.int64), np.maximum(a[hit], b[hit]).astype(np.int64)
        pairs, count = np.unique(lo * n + hi, return_counts=True)
        for key, c in zip(pairs.tolist(), count.tolist()):
            i, j = divmod(key, n)
            area = out.setdefault(i, {}).get(j, 0.0) + c * face
            out[i][j] = area
            out.setdefault(j, {})[i] = area
    return out, surface


def _unevenness(hu: np.ndarray, spacing) -> np.ndarray:
    """How much the brightness varies from voxel to voxel around each place (a spread, in HU,
    over about 5 mm within the slice)."""
    k = [1] + [max(1, int(round(2.0 / v))) * 2 + 1 for v in spacing[1:]]
    h = hu.astype(np.float32)
    mu = ndi.uniform_filter(h, k)
    return np.sqrt(np.maximum(ndi.uniform_filter(h * h, k) - mu * mu, 0))


def _despeckled(hu: np.ndarray, box: tuple) -> np.ndarray:
    """A median-filtered copy (3 voxels wide) of the scan inside `box`: only for measuring brightness,
    since it also wears down thin bone."""
    sl = tuple(slice(max(0, a.start - 1), a.stop + 1) for a in box)
    h = ndi.median_filter(hu[sl].astype(np.float32), size=3)
    return h[tuple(slice(a.start - b.start, a.start - b.start + a.stop - a.start) for a, b in zip(box, sl))]


def _muscle_unevenness(hu: np.ndarray, bone: np.ndarray, spacing) -> float | None:
    """_unevenness of this scan's own muscle and organs (20 to 110 HU, no fat or bone near), on
    slices about 6 mm apart: how uneven something with no structure of its own looks in this scan."""
    k = [1] + [max(1, int(round(2.0 / v))) * 2 + 1 for v in spacing[1:]]
    slices = range(0, hu.shape[0], max(1, int(round(6.0 / spacing[0]))))
    found = [None] * len(slices)

    def measure(i):
        z = slices[i]
        h = _despeckled(hu, (slice(z, z + 1), slice(0, hu.shape[1]), slice(0, hu.shape[2])))
        mu = ndi.uniform_filter(h, k)
        soft = (mu > 20) & (mu < 110) & (ndi.minimum_filter(h, k) > -20)
        soft[0] &= ~ndi.binary_dilation(bone[z], iterations=2)
        found[i] = _unevenness(h, spacing)[soft]
    _share_out(lambda a, b: [measure(i) for i in range(a, b)], len(slices), 1)
    found = np.concatenate(found)
    return float(np.median(found)) if found.size >= 1000 else None


def _in_line(mine: np.ndarray, others: np.ndarray, sure: np.ndarray, radius: float, sps) -> bool:
    """Whether a part (`mine`, a coarse mask in a box with DYE_LINE_MM of room) is in line with the
    skeleton: `others`, the bone that isn't part of it, lies right above and below it, as at a vertebra, or
    bone runs into it from opposite sides, as at a swollen rib. An organ or a vessel only lies against bone.
    A vessel does run on into brighter vessels, which were kept as bone, so at the ends only `sure` counts:
    bone with a shell or marrow. radius: half the part's thickness, in mm, or 0 to leave the ends out. Where the
    scan ends above or below, the other side alone counts, and has to cover more (DYE_LINE_CUT)."""
    zs = np.nonzero(mine.any((1, 2)))[0]
    lo, hi, reach = zs[0], zs[-1] + 1, max(1, int(round(DYE_LINE_MM / sps[0])))
    seen = mine.any(0)
    sides = [(others[max(0, lo - reach):lo].any(0) & seen).sum() / seen.sum() if lo > 0 else None,
             (others[hi:hi + reach].any(0) & seen).sum() / seen.sum() if hi < mine.shape[0] else None]
    there = [q for q in sides if q is not None]
    if there and min(there) >= (DYE_LINE_SHARE if len(there) == 2 else DYE_LINE_CUT):
        return True
    if radius <= 0:
        return False
    lab, n = ndi.label(ndi.binary_dilation(mine) & sure, structure=np.ones((3, 3, 3), bool))
    face, cross, ends = float(np.prod(sps)) ** (2.0 / 3.0), np.pi * radius ** 2, []
    middle = np.argwhere(mine).mean(0) * sps
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        at = np.argwhere(lab[sl] == i)
        if len(at) * face >= DYE_LINE_ENDS * cross:
            way = (at.mean(0) + [a.start for a in sl]) * sps - middle
            ends.append(way / max(float(np.linalg.norm(way)), 1e-6))
    return any(float(np.dot(a, b)) < DYE_LINE_OPPOSITE for i, a in enumerate(ends) for b in ends[:i])


def dye_filled_parts(bone: np.ndarray, hu: np.ndarray, spacing, s: Settings, noise: float = 30.0,
                     lungs: tuple | None = None, dye_seen: bool = False, log=None,
                     info: dict | None = None) -> np.ndarray:
    """Blood and organs that dye has made about as bright as bone or only a little less: a weakly
    filled heart and aorta, the kidneys, the spleen, the thyroid. contrast_blood needs a heart
    chamber clearly brighter than its own edge; this doesn't ask how bright a part is, but how it is
    built, so it works for weak and uneven dye too, and where the heart isn't in the scan.

    Three things tell them apart, each measured against this scan's own noise:
    - A bone has a hard shell: brightest DYE_SHELL_MM under its surface, darker again further in
      (DYE_INNER_MM). Blood and organs have none, and the scan's blur makes them darker at the edge.
    - The spongy inside of a bone is mottled. Blood and organs are about as even as muscle.
    - A bone has spots much harder than its inside, even where the scan blurs its shell away.
    The bone is shared out at its narrowest places (as in contrast_blood). Nothing at all is done
    unless DYE_PROOF_ML of parts at least contrast_min_mm thick pass all three and hardly touch bone. Unless
    contrast_blood found dye already (dye_seen), those must be brightest inside too, as blood is, since
    a vertebra can be even, and its shell nearly lost in thick slices. Solid bone (an ivory vertebra, a rib
    swollen by fibrous dysplasia) passes all three too, so a part in line with the skeleton (_in_line) is
    bone whatever it looks like. Then
    every part with no shell and an even inside is dye (one with hard spots only if it is brightest inside
    and hardly touches bone). A part with a shell, mottling or hard spots is bone. The rest, too thin to tell or in between, goes
    with the part it shares the widest contact with (a bone is grown to its neighbors, an organ only
    touches them), and stays if there is none.

    A scan noisier than DYE_MAX_NOISE is left as it was: there the noise hides a bone's shell and
    mottling, and bone can't be told from dye. There, and where a part looks like dye but isn't proof
    (brighter than DYE_MAX_HU, not quite brightest inside, or against bone), info["maybe"] is set, for a
    warning.
    Returns the voxels of `bone` to leave out."""
    import heapq

    from skimage.segmentation import watershed
    log = log or (lambda *a: None)
    whole = np.zeros_like(bone)
    box = _bbox(bone, 4, bone.shape)
    if box is None or s.contrast_min_mm <= 0 or not np.isfinite(noise):
        return whole
    noise = max(noise, 1.0)
    info = {} if info is None else info
    everything, all_hu = bone, hu
    bone, hu, out = bone[box], hu[box], whole[box]      # (out is a view: filling it fills whole)
    f, sps = _grid(spacing)
    b = _block_any(bone, f)
    d = _depth(b, sps)
    thick = s.contrast_min_mm / 2.0
    if d.max() < thick:
        return whole
    muscle = _muscle_unevenness(all_hu, everything, spacing)
    if muscle is None:
        return whole
    muscle = max(muscle, 0.5)
    markers, n = ndi.label(_peaks(d, CONTRAST_SPLIT_MM, 2.0), structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return whole
    ws = watershed(-d, markers, mask=b)
    del markers
    numbered = ws > 0
    peak = np.concatenate([[0.0], np.asarray(ndi.maximum(d[numbered], ws[numbered], np.arange(1, n + 1)))])
    del numbered
    del d
    objs = ndi.find_objects(ws)
    vox_ml = float(np.prod(spacing)) / 1000.0
    state = np.zeros(n + 1, np.int8)                    # 1 bone, 2 dye, 0 can't tell
    level, shell_hu, proven, spotted, maybe, lined, built = np.zeros(n + 1), np.zeros(n + 1), [], [], [], [], []
    pad = int(np.ceil(DYE_INNER_MM[1] / min(sps))) + 2

    def part(i, margin=0):
        """Part i at full size: (its box in the scan, its voxels)."""
        sl = tuple(slice(max(0, a.start - margin), min(a.stop + margin, ws.shape[j])) for j, a in enumerate(objs[i - 1]))
        fs = tuple(slice(a.start * q, min(a.stop * q, bone.shape[j])) for j, (a, q) in enumerate(zip(sl, f)))
        bf = bone[fs]
        full = (ws[sl] == i).repeat(f[0], 0).repeat(f[1], 1).repeat(f[2], 2)
        return fs, full[:bf.shape[0], :bf.shape[1], :bf.shape[2]] & bf

    def judge(i):
        """Whether part i is dye, bone or neither for sure."""
        fs, mine = part(i, pad)
        h = _despeckled(hu, fs)
        # how deep each voxel lies; where the scan ends is no surface
        around = np.pad(bone[fs], 1, mode="edge")

        @cache
        def below(mm):
            """What lies at least mm deep."""
            return _farther_than(around, mm, spacing, True)[1:-1, 1:-1, 1:-1]
        deep = mine & below(DYE_INNER_MM[0])
        inside = h[deep & ~below(DYE_INNER_MM[1])]
        shell = [h[mine & below(lo) & ~below(hi)] for lo, hi in DYE_SHELL_MM]
        shell = [float(np.median(q)) for q in shell if q.size >= 20]
        if inside.size < 20 or not shell:
            return
        level[i] = float(np.median(inside))
        shell_hu[i] = float(np.percentile(h[mine], 90))
        rise = (max(shell) - level[i]) / noise
        uneven = float(np.median(_unevenness(h, spacing)[deep])) / muscle
        hard = float(np.percentile(h[mine], 95)) - level[i]
        # (dye is in the bone mask for being bright; a dark inside is there for the walls around it)
        if level[i] < s.bone_low_hu or rise > DYE_SHELL_RISE[1] or uneven > DYE_UNEVEN[1]:
            state[i] = 1
            if level[i] < s.bone_low_hu or rise > DYE_SHELL_RISE[1]:
                built.append(i)
            return
        alike = rise <= DYE_SHELL_RISE[0] and uneven <= DYE_UNEVEN[0]
        if hard > min(DYE_HARD_SPOTS * noise, DYE_HARD_HU):
            # denser dye in the middle of some dye, or a bone
            state[i] = 2 if alike and rise <= 0 else 1
            if state[i] == 2:
                spotted.append(i)
        elif alike and np.percentile(h[mine & below(DYE_SHELL_MM[1][0])], 10) >= DYE_DARK_HU:
            state[i] = 2
            if peak[i] >= thick:
                if level[i] <= DYE_MAX_HU and (dye_seen or rise <= 0):
                    proven.append(i)
                elif rise <= DYE_MAYBE_RISE:
                    maybe.append(i)
        # (else in between, such as a kidney with a dim middle, or partly dark, as an organ and a bone in
        # one part are: its neighbors decide)

    for i in np.nonzero(peak >= thick)[0]:
        check()
        judge(int(i))
    if not proven and not maybe:
        return whole
    for i in np.nonzero((peak >= DYE_INNER_MM[0] + 0.5) & (peak < thick))[0]:
        check()
        judge(int(i))
    touching, surface = _part_contacts(ws, sps)
    room = [int(np.ceil(DYE_LINE_MM / v)) + 1 for v in sps]
    group = np.arange(n + 1)                    # parts of dye that touch, by the lowest number among them
    for i in np.nonzero(state == 2)[0]:
        if group[i] == i:
            near = [int(i)]
            while near:
                for j in touching.get(near.pop(), {}):
                    if state[j] == 2 and group[j] == j and j != i:
                        group[j] = i
                        near.append(j)
    ml = np.bincount(ws.ravel(), minlength=n + 1) * float(np.prod(sps)) / 1000.0
    for g in np.unique(group[state == 2]):
        parts = np.nonzero((group == g) & (state == 2))[0]
        whole_group = [parts] if len(parts) > 1 and ml[parts].sum() <= DYE_LINE_ML else []
        for some in whole_group + [[i] for i in parts]:
            check()
            if peak[some].max() < thick:       # (solid bone thinner than this isn't proof of dye either)
                continue
            sl = tuple(slice(max(0, min(objs[i - 1][k].start for i in some) - room[k]),
                             min(ws.shape[k], max(objs[i - 1][k].stop for i in some) + room[k])) for k in range(3))
            w = ws[sl]
            others = (w > 0) & ~((group[w] == g) & (state[w] == 2))
            alone = float(peak[some[0]]) if len(some) == 1 else 0.0
            if _in_line(np.isin(w, some), others, np.isin(w, built), alone, sps):
                lined.extend(int(i) for i in some)
    state[lined] = 1
    proven, maybe = [[i for i in p if state[i] == 2] for p in (proven, maybe)]

    def on_bone(i):
        return sum(a for j, a in touching.get(i, {}).items() if state[j] == 1) / surface[i]
    if noise > DYE_MAX_NOISE or ml[[i for i in proven if on_bone(i) <= DYE_PROOF_TOUCH]].sum() < DYE_PROOF_ML:
        if ml[proven + maybe].sum() >= DYE_PROOF_ML:
            info["maybe"] = True
        return whole
    info["proven"] = True        # there is dye, whatever is taken out below
    # what is clearly harder than all of the proven dye is bone, even or not: a piece of solid bone has
    # no marrow to show (or it is undiluted dye, which is kept, as anything in doubt is)
    top = DYE_HARDER * max(level[proven])

    def like_bone(h):
        """Whether brightnesses `h` are too hard for this dye, or dark inside (walls around marrow)."""
        return np.percentile(h, 90) > top + 2.0 * noise or np.median(h) < s.bone_low_hu
    state[(state == 2) & (level > top + noise)] = 1
    for i in np.nonzero(state[1:] == 0)[0] + 1:
        fs, mine = part(int(i))
        if mine.any() and like_bone(hu[fs][mine]):
            state[i] = 1
    check()
    # hard spots in an even part can be denser dye in it, or a bone it is one part with: that has more bone
    # joined to it
    for i in spotted:
        if sum(a for j, a in touching.get(i, {}).items() if state[j] == 1) > DYE_JOINED * surface[i]:
            state[i] = 1
    # Soft old bone can have a shell hardly brighter than the dye. Then a rib in one part with the organ it
    # lies against wouldn't be given back below, and a solid bit of rib looks like an artery. So only proven
    # dye that touches nothing else goes.
    bones = shell_hu[(state == 1) & (shell_hu > 0)]
    if not bones.size or np.median(bones) < top + 2.0 * noise:
        log("The bones in this scan are hardly brighter than the contrast dye: only dye that touches no bone is left "
            "out, so organs and blood can still show as bone")
        info["soft_bone"] = True
        state[:] = 1
        state[proven] = 2
        while True:
            check()
            joined = [i for i in np.nonzero(state == 2)[0]
                      if sum(a for j, a in touching.get(int(i), {}).items() if state[j] == 1) > DYE_TOUCH_MM2]
            if not joined:
                break
            state[joined] = 1
    todo = [(-area, int(i), j) for i in np.nonzero(state)[0] for j, area in touching.get(int(i), {}).items()]
    heapq.heapify(todo)
    while todo:
        _area, i, j = heapq.heappop(todo)
        if state[j] == 0:
            state[j] = state[i]
            for q, area in touching.get(j, {}).items():
                if state[q] == 0:
                    heapq.heappush(todo, (-area, j, q))
    out[:] = _block_full(state[ws] == 2, f, bone.shape) & bone
    # a rib lying flat against an organ can come out as one part with it: what is clearly harder than
    # that organ and joins bone that stays, or is a piece of DYE_BACK_ML by itself, is given back, with the
    # marrow between its walls (it can be undiluted dye too: that stays, as anything in doubt does)
    limit = np.where(level > 0, np.minimum(DYE_HARDER * level, top), top) + 2.0 * noise
    hard = out & (hu > _block_full(limit[ws], f, bone.shape))
    lab, k = ndi.label(hard, structure=np.ones((3, 3, 3), bool))
    if k:
        check()
        keep = _count(lab, k) * vox_ml >= DYE_BACK_ML
        keep[1:] |= _labels_hit(lab, k, ndi.binary_dilation(bone & ~out, iterations=2))
        keep[0] = False
        back = keep[lab]
        if back.any():
            fs = _bbox(back, int(np.ceil(2 * DYE_MARROW_MM / min(spacing))) + 1, back.shape)
            back = back[fs] | (bone[fs] & ~out[fs])
            back = ~_grow(~_grow(back, DYE_MARROW_MM, spacing), DYE_MARROW_MM, spacing)
            out[fs] &= ~back
    if lungs is not None and lungs[0] is not None:
        loose = _loose_in_lungs(bone, bone & ~out, lungs[0][box], spacing, s)
        lab, _k = ndi.label(loose, structure=np.ones((3, 3, 3), bool))
        for i, sl in enumerate(ndi.find_objects(lab), 1):
            mine = lab[sl] == i
            if not like_bone(hu[sl][mine]):
                out[sl] |= mine
    if out.any():
        log(f"Left out {out.sum() * vox_ml:.0f} ml of blood and organs made bright by contrast dye (no hard "
            "shell, and as even inside as muscle)")
    return whole


def cage_bone(bone: np.ndarray, lungs: tuple | None, spacing) -> np.ndarray:
    """The part of `bone` that can shape the outline of the rib cage (see deep_in_cage): not a hand or
    forearm resting on the belly, an elbow beside the body or the front of the hips. With those in it
    the outline reaches past the belly wall, so the real rib cartilage in that wall would count as deep
    inside and be left out.

    Ribs hug the lungs, and below the lungs they carry on under them. So the lungs and every piece of
    bone that comes right up to them are looked at from above, as one shape (their convex hull), and
    bone more than CAGE_BESIDE_MM outside that shape doesn't count (CAGE_FRONT_MM in the middle, at the
    height of the lungs: the breastbone can stand well in front of the lungs). Whole pieces of bone, and not just
    the lungs, so ribs around a lung that is collapsed or full of fluid still count. All of `bone` when
    less than a whole chest of lung is seen. Works on a coarse copy (about GRID_MM)."""
    from skimage.morphology import convex_hull_image
    if lungs is None or lungs[0] is None or not bone.any():
        return bone
    lung, (lo, hi) = lungs
    if (hi - lo) * spacing[0] < 150.0:            # not a whole chest: can't judge
        return bone
    f, sps = _grid(spacing)
    run = slice(lo // f[0], -(-hi // f[0]))
    b = _block_any(bone, f)
    lg = _block_any(lung, f)[run]
    lab, n = ndi.label(b[run], structure=np.ones((3, 3, 3), bool))
    by_lung = np.concatenate([[False], _labels_hit(lab, n, _grow(lg, SHOULDER_NEAR_MM, sps))])
    check()
    seen = (lg | by_lung[lab]).any(0)
    beside = ndi.distance_transform_edt(~convex_hull_image(seen), sampling=sps[1:])
    xs = np.nonzero(seen.any(0))[0]
    middle = np.abs(np.arange(b.shape[2]) - (xs[0] + xs[-1]) / 2.0) * sps[2] <= CAGE_FRONT_HALF_MM
    far = np.repeat((beside > CAGE_BESIDE_MM)[None], b.shape[0], 0)
    far[run] = beside > np.where(middle, CAGE_FRONT_MM, CAGE_BESIDE_MM)
    if not (b & far).any():
        return bone
    return bone & ~_block_full(far, f, bone.shape)


def without_skin_bits(bone: np.ndarray, body: np.ndarray, spacing, big_ml: float) -> np.ndarray:
    """`bone` without small loose pieces right at the skin: clips, wires and pads of an ECG. In the outline of the
    rib cage (deep_in_cage) one of those in front of the belly makes the belly wall, with the cartilage in it,
    count as deep inside. Small pieces farther in stay: the front of the chest can be made of them."""
    small = bone & ~_big_pieces(bone, spacing, big_ml)
    lab, n = ndi.label(small, structure=np.ones((3, 3, 3), bool))
    if not n:
        return bone
    z, y, x = np.nonzero(small)
    deep = np.zeros(len(z), np.float32)             # how far under the skin, within each slice
    for k in np.unique(z):
        check()
        here = z == k
        deep[here] = _depth_at(np.pad(body[k], 1), y[here] + 1, x[here] + 1, spacing[1:])
    at_skin = np.concatenate([[False], ndi.median(deep, lab[small], np.arange(1, n + 1)) < SKIN_BITS_MM])
    return bone & ~at_skin[lab]


def deep_in_cage(bone: np.ndarray, limits: tuple | None, spacing, inset_mm: float,
                 above_mm: float = 10.0) -> np.ndarray:
    """Places well inside the rib cage, where cartilage never is: costal cartilage
    lies in the wall of the chest, finishing the ring the ribs make, while the heart,
    liver, stomach and spleen sit inside that ring. Organs there can be as bright as
    cartilage (more so with contrast dye), so they are kept from passing for it.

    In each slice the ring is the outline (convex hull) of the bone around it, taken
    over a slab about 20 mm tall so a slice that only clips a few sloping ribs still
    gets the whole ring (or over more of what is above it: see above_mm). A place counts when it is more than inset_mm inside that
    outline. above_mm: how far up bones count for a slice's ring. In the belly no rib closes the ring at the
    front, but the ribs and breastbone above do. Only within the cartilage search limits (rib_cage_limits). Works on a
    coarse copy (about GRID_MM). Returns a full-size mask."""
    from skimage.morphology import convex_hull_image
    out = np.zeros_like(bone)
    if limits is None or inset_mm <= 0 or not bone.any():
        return out
    z0, z1 = limits[0], limits[1]
    f, sps = _grid(spacing)
    b = _block_any(bone, f)
    half, up = (max(1, int(round(v / sps[0]))) for v in (10.0, above_mm))
    deep = np.zeros(b.shape, bool)
    first = z0 // f[0]

    def work(lo, hi):
        for k in range(first + lo, first + hi):
            sl = b[max(0, k - half):k + up + 1].any(0)
            if sl.sum() < 10:
                continue
            check()
            hull = convex_hull_image(sl)
            deep[k] = ndi.distance_transform_edt(hull, sampling=sps[1:]) > inset_mm
    _share_out(work, max(0, min(b.shape[0], -(-z1 // f[0])) - first))
    return _block_full(deep, f, bone.shape)


def _touching_pieces(mask: np.ndarray, near: np.ndarray, gone: np.ndarray, mm: float, spacing) -> np.ndarray:
    """mask without the pieces that came within mm of `gone` but not of `near`
    (cartilage that only touched pieces just left out)."""
    box = _bbox(mask, int(np.ceil(mm / min(spacing))) + 2, mask.shape)
    if box is None or not gone[box].any():
        return mask
    lab, n = ndi.label(mask[box])
    if n == 0:
        return mask
    hit_gone = _labels_hit(lab, n, _grow(gone[box], mm, spacing))
    hit_near = _labels_hit(lab, n, _grow(near[box], mm, spacing))
    drop = np.concatenate([[False], hit_gone & ~hit_near])
    out = mask.copy()
    out[box] &= ~drop[lab]
    return out


def lung_base_z(hu: np.ndarray, body: np.ndarray) -> int | None:
    """Lowest slice that still has a good amount of lung. Used to guess where the
    lower ribs are."""
    lung = (hu < -500) & body
    area = lung.sum(axis=(1, 2))
    if area.max() == 0:
        return None
    rows = np.nonzero(area > 0.05 * area.max())[0]
    return int(rows.min())


def lower_ribs_range(hu: np.ndarray, body: np.ndarray, spacing,
                     below_mm: float = 90.0, above_mm: float = 70.0) -> tuple[int, int]:
    """Rough slice range holding ribs 8-12 and their cartilage: from about 9 cm
    below the lung base to 7 cm above it. A guess, so the app lets you drag it."""
    zb = lung_base_z(hu, body)
    if zb is None:
        return 0, hu.shape[0]
    lo = max(0, int(zb - below_mm / spacing[0]))
    hi = min(hu.shape[0], int(zb + above_mm / spacing[0]) + 1)
    return lo, hi


CUT_NOTE = ("The program left out cartilage at the dark spots in cartilage_cuts. Some may be sound cartilage. The dark spots in "
            "cartilage_dark_not_cut were left as found, because the scan doesn't settle them. Other gaps may still be hidden, "
            "even outside the marked spots. Compare the model with the slices.")


def cut_report(cuts: list, unsure: list) -> dict:
    """What report.json says about the cartilage left out, and the dark spots left as found. The note is always there: no
    list, empty or not, says that every gap was seen."""
    return {"cartilage_cuts": cuts, "cartilage_dark_not_cut": unsure, "cartilage_cuts_note": CUT_NOTE}


def dark_places(vox: np.ndarray, spacing) -> list:
    """Each separate place among these voxels (N, 3): its middle, the ml and how far it reaches, biggest first. Crumbs no
    more than about 4 mm apart are one place, so the count means something."""
    if not len(vox):
        return []
    pad = np.ceil(_mm_to_vox(2.0, spacing)).astype(int)
    at = tuple((vox - vox.min(0) + pad).T)
    where = np.zeros(np.ptp(vox, axis=0) + 1 + 2 * pad, bool)
    where[at] = True
    number, places = ndi.label(_grow(where, 2.0, spacing), np.ones((3, 3, 3), bool))[0][at], []
    order = np.argsort(number, kind="stable")
    for at in np.split(vox[order], np.flatnonzero(np.diff(number[order])) + 1):
        middle = at[np.argmin((((at - at.mean(0)) * spacing) ** 2).sum(1))]      # (a voxel of the place itself)
        size = np.linalg.norm((np.ptp(at, axis=0) + 1) * spacing)
        places.append({"at_voxel": [int(v) for v in middle], "ml": round(float(len(at) * np.prod(spacing) / 1000), 3),
                       "size_mm": round(float(size), 1)})
    return sorted(places, key=lambda p: -p["ml"])


def segment(hu: np.ndarray, spacing, s: Settings | None = None,
            z_range: tuple[int, int] | None = None, seeds_vox: list | None = None,
            log=None, progress=None, description: str = "", peek=None) -> dict:
    """Run the full CT pipeline. Returns masks for 'bone' and 'cartilage', a
    list of the gaps in bone that were joined and of the places where cartilage was left out
    under 'repairs' (see cut_report), and the short gaps in the cartilage, all left open,
    under 'cartilage_gaps_open'.

    progress(done, text), if given, is called as each step starts: done is the
    rough share of the work finished (0 to 1), text names the step. It may raise
    an exception to stop the run.

    peek(**masks), if given, is handed what has been found so far (bone=,
    cartilage=, discs=, calcium=) each time a step finishes, so the app can show it
    on the slices while the rest is still being worked out. It is for show only and
    changes nothing here. The masks are not copies: read them, never change them,
    and hold them only weakly (weakref), or a big scan keeps old masks in memory.
    Call show() again after any step that makes a new mask, so the view keeps up.

    Each correction, including ridge walls, fitted discs and marrow changes,
    is marked in 'fixes' (FIX_* codes, 0 elsewhere), where it is still
    that tissue at the end. Marking changes nothing in the masks: taking the guesses among
    them (see guessed) back out gives the model as found, from the same search. The walls
    traced on the scan and the marrow behind seen bone (walled_in_marrow, counted under
    'as_found') are marked too, but stay in that model."""
    from . import bands, repair
    s = s or Settings()
    log = log or (lambda *a: None)
    step = progress or (lambda *a: None)
    peeked = peek or (lambda **k: None)

    def show(**masks):
        check()
        peeked(**masks)
    step(0.0, "Smoothing out scan noise")
    body = body_mask(hu)
    vox_ml = np.prod(spacing) / 1000.0
    metal = np.zeros(hu.shape, bool)
    metal_info = {"can_find": False, "scan_max_hu": None, "skin_ml": 0.0, "skin_pieces": 0, "with_dye_ml": 0.0,
                  "with_shoulders_ml": 0.0}
    skin_vox = np.zeros((0, 3), np.int32)
    src = hu
    if s.find_metal:
        step(0.01, "Looking for metal")
        metal, skin, info = metal_mask(hu, body, spacing, s)
        metal_info.update(info)
        if not info["can_find"]:
            log(f"The brightest value in this scan is {info['scan_max_hu']:.0f} HU, too low to tell metal "
                "from bone: no metal looked for")
        if skin.any():
            metal_info["skin_ml"] = round(float(skin.sum() * vox_ml), 2)
            metal_info["skin_pieces"] = int(ndi.label(skin, np.ones((3, 3, 3), bool))[1])
            # kept as voxel positions (small), never in the model: the app can show it, and print
            # it only when chosen
            skin_vox = np.argwhere(skin).astype(np.int32)
            log(f"Metal at the skin or outside the body ({metal_info['skin_pieces']} piece(s), "
                f"{metal_info['skin_ml']:.2f} ml): skin markers, ECG leads or pads, cables or jewelry. "
                "Not part of the model")
        if metal.any() or skin.any():
            # bone and cartilage are looked for with the metal (and its glow) filled in
            src = fill_in_metal(hu, metal | skin, spacing, s.metal_halo_mm)
        del skin
    markers, markers_info = np.zeros((0, 3), np.int32), {"pieces": 0, "oil": 0, "dense": 0, "ml": 0.0}
    if s.find_markers:
        step(0.02, "Looking for skin markers")
        markers, markers_info = possible_markers(hu, body, spacing, s)
        if markers_info["pieces"]:
            log(f"Possible skin markers that aren't metal: {markers_info['pieces']} "
                f"({markers_info['oil']} like an oil capsule, {markers_info['dense']} like a plastic marker). "
                "Not part of the model")
    med = ndi.median_filter(src, size=3) if s.denoise else src        # (src, unfiltered, is for loose_organs)
    hu_b = denoise(med, spacing, s.smooth_mm, median=False)
    hu_t, blur = None, None
    if s.bone_low_hu > 0:
        # Thin bone walls (breastbone, front rib ends) can be a single pixel thick and
        # fade below bone_hu once blurred. On a clean scan, judge 'maybe bone' on a
        # lighter blur; on a noisy one that would pick up noise, so skip it.
        blur = s.thin_smooth_mm
        if blur < 0:
            blur, noise = pick_thin_blur(med, body, spacing, s.thin_noise_hu)
            if blur is None:
                log(f"Scan noise about {noise:.0f} HU: too noisy to look for very thin bone walls")
        if blur is not None:
            step(0.11, "Finding bone")
            hu_t = thin_blur(med, spacing, blur)
    step(0.13, "Finding bone")
    # where the rib cage is, from the lungs: thin rib-end walls and cartilage are only looked for there
    lungs = find_lungs(med, body, spacing)
    limits = rib_cage_limits(med, body, spacing, lungs=lungs)
    bone_limits = rib_cage_limits(med, body, spacing, side_mm=BONE_SIDE_MM, lungs=lungs)
    fixes = np.zeros(hu.shape, np.uint8)
    followed = np.zeros(body.shape, bool)
    bone = bone_mask(hu_b, body, spacing, s, hu_thin=hu_t, hu_raw=med, thin_mm=blur or 0.0,
                     limits=bone_limits, fixes=fixes, followed=followed)
    del hu_t
    show(bone=bone)
    left_out = {"shoulders_ml": 0.0, "dye_ml": 0.0, "contrast_ml": 0.0}
    dropped = np.zeros_like(bone)        # bone left out of the model (still kept out of the cartilage)
    contrast_found = None                # blood made bright by contrast dye, if any
    organs = None                        # what dye_filled_parts took out, if anything (see deep_in_cage below)
    dye_info = {}                        # what dye_filled_parts saw
    if s.contrast_min_mm > 0:
        step(0.3, "Checking for contrast dye in the heart and blood vessels")
        blood = contrast_blood(bone, med, lungs, spacing, s, noise=estimate_noise(med, body, spacing), log=log,
                               raw=hu)
        check()
        # ...and what that misses: weakly filled blood, and organs that take up dye
        organs = dye_filled_parts(bone & ~blood, med, spacing, s, noise=estimate_noise(med, body, spacing),
                                  lungs=lungs, dye_seen=bool(blood.any()), log=log, info=dye_info)
        blood |= organs
        if blood.any():
            bone &= ~blood
            dropped |= blood
            contrast_found = blood
            left_out["contrast_ml"] = round(float(blood.sum() * vox_ml), 1)
        del blood
        show(bone=bone)
    if not s.keep_shoulders:
        step(0.33, "Leaving out the shoulder blades and collar bones")
        sh = shoulder_bones(bone, lungs, spacing, s)
        if sh.any():
            bone &= ~sh
            dropped |= sh
            left_out["shoulders_ml"] = round(float(sh.sum() * vox_ml), 1)
            log(f"Left out the shoulder blades, collar bones and arm bones ({left_out['shoulders_ml']:.0f} ml)")
        del sh
    show(bone=bone)
    if metal.any() and dropped.any():
        metal, metal_info = _metal_left_out(metal, dropped, contrast_found, spacing, metal_info, log)
    # dye seen, whether or not anything was taken out: the steps that follow faint walls keep off such scans
    dye_out = contrast_found is not None
    dye_scan = dye_out or bool(dye_info.get("proven"))
    organs_out = False                   # whether loose_organs takes anything out below
    contrast_found = None
    # Average cartilage only with lean soft tissue: bright bone, or dark fat and lung
    # next to it, would otherwise pull its brightness up or down.
    step(0.37, "Finding cartilage")
    not_bone = ~_grow(bone | dropped, 2.0, spacing) & body & (med > -30)
    tissue = hu_b > -20          # cartilage is never fat or air, even at its edges
    # ...nor deep inside the rib cage (heart, liver, stomach)
    # (Organs taken out of the bone above still count for its outline: without them it shrinks, and the liver
    # around a taken-out vessel or kidney would no longer be inside, and pass for cartilage.)
    # (An arm or hand lying on the belly does not: see cage_bone.)
    inside = belly = None
    if s.cage_inset_mm > 0:
        ring = without_skin_bits(bone if organs is None else bone | organs, body, spacing, s.skeleton_min_ml)
        ring = cage_bone(ring, lungs, spacing)
        inside = deep_in_cage(ring, limits, spacing, s.cage_inset_mm)
        if limits is not None:
            # (only up to the middle of the lungs: higher up the collar bones stand out in front of the ribs)
            half = (max(limits[0], sum(lungs[1]) // 2),) if lungs is not None and lungs[0] is not None else limits[1:2]
            belly = deep_in_cage(ring, limits[:1] + half + limits[2:], spacing, BELLY_DEEP_MM, above_mm=BELLY_ABOVE_MM)
        del ring
    del organs
    if limits is not None:
        z0, z1, x0, x1 = limits
        if z0 > 0 or z1 < hu.shape[0]:
            log(f"Looking for cartilage around the lungs only: {z0 * spacing[0]:.0f}-{z1 * spacing[0]:.0f} mm "
                f"from the bottom of the scan")
    # lightly blurred copy: for thin cartilage, tracing cartilage edges and checking gaps
    light = None
    n = hu.shape[0]
    k = max(8, int(round(40.0 / spacing[0])))
    lo = max(0, n // 2 - k // 2)
    # Tracing reads the outside ring and bridge tests sample towards nearby bone.
    margin = s.cart_edge_band_mm + max(3.0, s.bridge_cart_mm) + max(spacing)
    hu_e = masked_smooth(med, not_bone, spacing, s.cart_edge_smooth_mm or 1.0,
                         limits, margin, (lo, lo + k))
    grain = estimate_noise(med[lo:lo + k], body[lo:lo + k], spacing, hu_e[lo:lo + k])
    # Keep the original measurement for warnings and the thin-tip safety check.
    # Compensate before averaging the selected samples. Blurring just the
    # final edges can spread residual bright noise into neighboring tissue.
    compensate = bool(s.auto_cart_noise and np.isfinite(grain) and grain > GRAINY_HU)
    if compensate:
        log(f"Cartilage noise compensation active ({grain:.1f} HU after a light blur).")
        del hu_e
        cart_src = thin_blur(med, spacing, CART_NOISE_SMOOTH_MM)
        hu_e = masked_smooth(cart_src, not_bone, spacing, s.cart_edge_smooth_mm or 1.0,
                             limits, margin, (lo, lo + k))
    else:
        cart_src = med
    if s.cart_thin_max_ml > 0:
        if np.isfinite(grain) and grain <= s.cart_thin_grainy_hu:
            light = hu_e
        else:
            log(f"Scan too grainy to look for very thin cartilage (noise {grain:.0f} HU after a light blur)")
    # Discs can occur anywhere between bone above and below, including outside
    # lung limits. Keep those slices and columns in the stronger blur too.
    strong_limits = limits
    if limits and s.find_discs:
        bounds = _bbox(bone, 0, bone.shape)
        if bounds:
            z, _, x = bounds
            strong_limits = (min(z.start, limits[0]), max(z.stop, limits[1]),
                             min(x.start, limits[2]), max(x.stop, limits[3]))
    hu_c = masked_smooth(cart_src, not_bone, spacing, s.cart_smooth_mm, strong_limits)
    del cart_src
    if not (compensate and s.find_discs):
        del not_bone
    tips = np.zeros_like(bone)
    cart, cart_level = cartilage_mask(hu_c, body, bone, spacing, s, seeds_vox, log=log, tissue=tissue,
                                      limits=limits, hu_light=light, exclude=dropped, inside=inside, belly=belly, tips=tips,
                                      grainy=grain > s.cart_thin_noise_hu, hu=hu, lungs_cut=lungs_cut_at_top(lungs))
    show(bone=bone, cartilage=cart)
    step(0.62, "Tracing the edges of the cartilage")
    edge_level = cart_level
    box = _bbox(cart, int(np.ceil(s.cart_edge_band_mm / min(spacing))) + 3, cart.shape)
    if s.cart_edge_smooth_mm and box is not None:
        # A strong blur finds cartilage reliably in noise but smears its edges. Re-trace
        # them on a lightly blurred copy, close to what was found, at half height:
        # halfway between the cartilage and the tissue around it.
        # (The thin tips have their own edge level, see trace_tips, and don't move this one.)
        c3, e3, t3 = cart[box] & ~tips[box], hu_e[box], tissue[box] & ~bone[box] & ~dropped[box]
        if inside is not None:
            t3 &= ~inside[box]
        band = ndi.binary_dilation(c3, structure=_ball(_mm_to_vox(s.cart_edge_band_mm, spacing)))
        core = ndi.binary_erosion(c3, structure=_ball(_mm_to_vox(1.0, spacing)))
        ring = _grow(c3, 3.0, spacing) & ~_grow(c3, 1.0, spacing) & t3 & body[box]
        if core.sum() > 50 and ring.sum() > 50:
            edge_level = max(s.cart_faint_min_hu or cart_level,
                             (float(np.median(e3[core])) + float(np.median(e3[ring]))) / 2)
        edge = band & (e3 >= edge_level) & (e3 < s.cart_hi_hu) & t3
        edge = ndi.binary_opening(edge, structure=_ball(_mm_to_vox(1.0, spacing)))
        core &= e3 >= edge_level - 10        # the strong blur also fattens the core a little
        c3 = core | edge
        lab, n = ndi.label(c3)
        if n:
            keep = np.zeros(n + 1, bool)
            keep[np.unique(lab[core | (c3 & ~band)])] = True
            keep[0] = False
            c3 = keep[lab]
        if tips[box].any():
            # (hu_e leaves fat out of its average, so a thin layer of fat only shows on the plain blur)
            c3 = trace_tips(c3, cart[box], tips[box], e3, hu[box],
                            t3 & body[box] & (hu_b[box] >= CART_FAT_EDGE_HU), spacing, s, edge_level)
        del lab, core, edge, ring, tips
        cart = np.zeros_like(cart)
        cart[box] = c3
        del band, c3, e3, t3
    # The blurred copies fill in a gap of a few mm, and the edges are traced into it from both sides: the scan decides
    unsure = np.zeros_like(cart)
    dark = bands.gaps_through(hu, cart, bone | dropped, tissue, spacing, unsure)
    cut_vox, unsure_vox = np.argwhere(dark).astype(np.int32), np.argwhere(unsure).astype(np.int32)
    del unsure
    if dark.any():
        cart &= ~dark
        log(f"Left {dark.sum() * vox_ml:.2f} ml out of the cartilage at dark spots that look like gaps")
    show(bone=bone, cartilage=cart)
    followed_ml = 0.0
    if s.follow_faint:
        # cartilage hardly brighter than this person's muscle is under every cut-off above
        step(0.66, "Following faint cartilage from the ends of the ribs")
        z0, z1, x0, x1 = limits or (0, hu.shape[0], 0, hu.shape[2])
        cage = np.s_[z0:z1, :_front_limit(body), x0:x1]
        may = tissue[cage] & body[cage] & ~dark[cage]
        if inside is not None:
            may &= ~inside[cage]
        big = _big_pieces(bone, spacing, s.skeleton_min_ml)[cage]
        more = bands.follow(med[cage], bone[cage], (bone | dropped)[cage], cart[cage], may, spacing, big,
                            deep=None if belly is None else belly[cage], log=log, raw=hu[cage])
        cart[cage] |= more
        followed_ml = round(float(more.sum() * vox_ml), 1)
        del may, big, more
        show(bone=bone, cartilage=cart)
    del dark
    repairs = {"bone": []}
    step(0.7, "Joining short gaps in bone and checking the cartilage for gaps")
    if s.bridge_bone_mm > 0:
        before = bone
        bone, repairs["bone"] = repair.bridge_gaps(bone, hu_b, spacing, s.bridge_bone_mm, s.bridge_bone_hu)
        new = bone & ~before
        fixes[new] = FIX_BRIDGED
        fixes[new & cart] |= FIX_WAS_CARTILAGE   # a bridge can run through found cartilage
        del before, new
        show(bone=bone, cartilage=cart)
    gaps_open = []      # short gaps in the cartilage: listed and counted, never joined
    if s.bridge_cart_mm > 0:
        gaps_open = repair.open_gaps(cart, hu_e, spacing, s.bridge_cart_mm, s.bridge_cart_hu, bone)
        log(f"Left {len(gaps_open)} short gap(s) in the cartilage open")
    before = bone
    bone = seal_rib_ends(bone, cart, med, body, spacing, s, hu_b)
    fixes[bone & ~before] = FIX_SEALED          # never into cartilage (see seal_rib_ends)
    del before
    cart &= ~bone
    del hu_e, light, tissue, inside, belly
    show(bone=bone, cartilage=cart)
    if s.drop_dye:
        free = loose_organs(bone, src, body, spacing)
        if free.any() and not dye_scan and loose_dye(bone, cart, body, spacing, s).sum() * vox_ml < ORGAN_DYE_ML:
            free[:] = False              # no other sign of dye in this scan: it can be bone, and stays
        if free.any():
            bone &= ~free
            dropped |= free
            cart = _touching_pieces(cart, bone, free, s.cart_touch_mm, spacing)
            show(bone=bone, cartilage=cart)
            organs_out = True            # (said like other dye; the walls are still looked for as before)
            left_out["contrast_ml"] = round(left_out["contrast_ml"] + float(free.sum() * vox_ml), 1)
            log(f"Left out {ndi.label(free, structure=np.ones((3, 3, 3), bool))[1]} organ(s) made bright by contrast dye "
                f"({free.sum() * vox_ml:.0f} ml): thick, deep in the body, free of the skeleton, and nothing hard in them")
        del free
        dye = loose_dye(bone, cart, body, spacing, s)
        if dye.any():
            bone &= ~dye
            dropped |= dye
            cart = _touching_pieces(cart, bone, dye, s.cart_touch_mm, spacing)
            show(bone=bone, cartilage=cart)
            left_out["dye_ml"] = round(float(dye.sum() * vox_ml), 1)
            log(f"Left out {ndi.label(dye, structure=np.ones((3, 3, 3), bool))[1]} loose bright piece(s) deep in "
                f"the body, away from the skeleton ({left_out['dye_ml']:.1f} ml): probably contrast dye in the bowel")
        del dye
    del src
    show(bone=bone, cartilage=cart)
    log(f"Joined {len(repairs['bone'])} gap(s) in bone")
    if s.find_discs:
        step(0.8, "Finding spinal discs")
        if compensate:
            # The cartilage adjustment must not change the disc search image.
            del hu_c
            hu_c = masked_smooth(med, not_bone, spacing, s.cart_smooth_mm, strong_limits)
            del not_bone
    discs = disc_mask(hu_c, body, bone, spacing, s) if s.find_discs else np.zeros_like(bone)
    del hu_c
    layers = was_bone = None
    if s.find_discs and s.disc_layer_depth_hu > 0:
        layers = dark_disc_layers(med, bone, body, spacing, s, known=discs)
        was_bone = layers & bone
        if layers.any():
            bone &= ~layers
            discs |= layers
    discs &= ~bone
    show(bone=bone, cartilage=cart, discs=discs)
    joints, spine_notes = [], []
    if s.find_discs and s.find_vertebrae:
        step(0.86, "Finding the vertebrae and the thin discs between them")
        from . import spine
        line = np.zeros_like(bone)
        thin, marrow, joints, spine_notes = spine.find_joints(med, bone, discs, spacing, log=log, layers=layers,
                                                              lines=line)
        if marrow.any():
            # no disc in the model as found either: the scan shows no end plates there. What was
            # bone until the search for dark layers is simply bone again, and what was an open gap
            # as dark as soft tissue is one again
            discs &= ~marrow
            if was_bone is not None:
                marrow &= ~(layers & ~was_bone & (med < PASSAGE_HU))
            fixes[marrow if was_bone is None else marrow & ~was_bone] = FIX_MARROW
            bone |= marrow
        if line.any():
            # the dark line between two end plates, as the scan shows it: disc, not a guess
            line &= ~(discs | cart | dropped)
            bone &= ~line
            fixes[line] = 0
            discs |= line
        if thin.any():
            # Restore only original tissue when a fitted pad is turned off.
            # A previous fill under the pad was itself a fix, not observed bone.
            changed = thin & ~discs
            old = fixes[changed]
            restore = old & (FIX_WAS_CARTILAGE | FIX_WAS_DISC)
            restore[((old == 0) | (old == FIX_WALL)) & bone[changed]] = FIX_WAS_BONE
            fixes[changed] = FIX_PAD | restore
            bone &= ~thin
            discs |= thin
            del changed
        del thin, marrow, layers, was_bone, line
        show(bone=bone, cartilage=cart, discs=discs)
    if discs.any():
        log(f"Found {ndi.label(discs, np.ones((3, 3, 3), bool))[1]} spinal discs")
    if s.find_calcium:
        step(0.93, "Looking for calcium buildup")
    calc = calcium_mask(hu_b, body, cart | discs, spacing, s, bone | dropped) if s.find_calcium else np.zeros_like(bone)
    if calc.any():
        bone &= ~calc
        cart &= ~calc
        discs &= ~calc
        show(bone=bone, cartilage=cart, discs=discs, calcium=calc)
        log(f"Found {ndi.label(calc)[1]} calcium spot(s), {calc.sum() * np.prod(spacing) / 1000:.2f} ml")
    if metal.any():
        # metal is its own part: never bone, cartilage, disc or calcium (where it was
        # filled in from the bone around it, the bone mask covers it)
        bone &= ~metal
        cart &= ~metal
        discs &= ~metal
        calc &= ~metal
        show(bone=bone, cartilage=cart, discs=discs, calcium=calc, metal=metal)
    if z_range is not None:
        lo, hi = z_range
        for m in (bone, cart, discs, calc, metal):
            m[:lo] = False
            m[hi:] = False
        bone = _remove_small(bone, s.min_bone_ml, spacing)
        joints = [j for j in joints if lo <= j["voxel"][0] < hi]
        spine_notes = [n for n in spine_notes
                       if lo * spacing[0] <= n["from_mm"] and n["to_mm"] < hi * spacing[0]]
    for n in spine_notes:
        log("Worth a look: " + n["text"])
    closed = None
    if s.thin_wall_reach_mm > 0 and s.thin_wall_hu > 0 and blur is not None:
        if dye_scan:
            log("Contrast dye found: faint bone shells are not completed, as organs bright with dye look the same")
        else:
            kept = slice(*z_range) if z_range is not None else slice(None)
            shells, closed = np.zeros_like(bone), np.zeros_like(bone) if s.fill_marrow else None
            shells[kept] = closed_shells(med[kept], bone[kept], fixes[kept],
                                         (cart | discs | calc | metal | dropped)[kept], body[kept], spacing,
                                         s.front_marrow_max_mm, closed[kept] if closed is not None else None)
            bone |= shells
            fixes[shells] = FIX_WALL
            log(f"Thin bone shells completed where the scan shows them closed: {shells.sum() * vox_ml:.2f} ml")
            del shells
            show(bone=bone, cartilage=cart, discs=discs, calcium=calc, metal=metal)
    hollows = {"filled": 0, "filled_ml": 0.0, "left": 0, "left_ml": 0.0}
    if s.fill_marrow and s.fill_sealed_ml > 0:
        # last of all, so the hollows sealed in by every step before (and by the height kept) are found
        step(0.96, "Filling hollows sealed inside the bone")
        sealed, hollows = fill_sealed_hollows(bone, cart | discs | calc | metal | dropped, med, spacing,
                                              s.fill_sealed_ml,
                                              flat_max_mm=s.disc_max_height_mm if s.find_discs else 0.0,
                                              flat_min_hu=s.disc_keep_hu)
        if sealed.any():
            bone |= sealed
            fixes[sealed] = FIX_FILLED
            log(f"Filled {hollows['filled']} hollow(s) sealed inside the bone ({hollows['filled_ml']:.1f} ml)")
        if hollows["left"]:
            log(f"Left {hollows['left']} sealed hollow(s) open ({hollows['left_ml']:.1f} ml): they touch cartilage, "
                "a disc, calcium, metal or something left out, hold air, are shaped like a disc, or are too big "
                "to be marrow")
        del sealed
        show(bone=bone, cartilage=cart, discs=discs, calcium=calc, metal=metal)
    walls_out = {"ml": 0.0, "cartilage_ml": 0.0}
    drop = unbacked_walls(bone, fixes, followed)
    if drop.any():
        bone &= ~drop
        fixes[drop] = 0
        again = cartilage_under_walls(drop, cart, bone, med, max(cart_level, edge_level), s.cart_hi_hu)
        cart |= again
        walls_out = {"ml": round(float(drop.sum() * vox_ml), 3), "cartilage_ml": round(float(again.sum() * vox_ml), 3)}
        log(f"Left out {walls_out['ml']:.2f} ml of thin wall with no marrow behind it. {walls_out['cartilage_ml']:.2f} ml of "
            "that reads as cartilage on the scan and is cartilage in the model; the rest is empty")
        show(bone=bone, cartilage=cart, discs=discs, calcium=calc, metal=metal)
    del followed, drop
    step(0.98, "Checking for loose pieces")
    loose = repair.loose_pieces(cart, bone, spacing)
    warnings = scan_warnings(grain, float(cart.sum() * vox_ml), description, slice_mm=float(spacing[0]),
                             touch_mm2_ml=bone_touching_cartilage(bone, cart, spacing))
    if followed_ml >= FAINT_WARN_ML:
        warnings.append(faint_warning(followed_ml))
    if dye_scan or organs_out:
        warnings += dye_warnings(dye_info.get("soft_bone", False), took_out=dye_out or organs_out, sure=dye_scan)
    elif dye_info.get("maybe"):
        warnings.append(MAYBE_DYE_WARNING)
    if compensate:
        warnings.append("Automatic noise compensation was applied to cartilage. It can change thin tips "
                        "and gaps. Check the slices or turn it off and compare.")
    metal_info["pieces"] = int(ndi.label(metal, np.ones((3, 3, 3), bool))[1]) if metal.any() else 0
    metal_info["ml"] = round(float(metal.sum() * vox_ml), 2)
    if metal_info["pieces"]:
        log(f"Found {metal_info['pieces']} metal piece(s), {metal_info['ml']:.2f} ml")
        at = np.flatnonzero(metal.any((1, 2)))
        warnings += metal_warnings(dye_scan, (int(at[0]) + 1, int(at[-1]) + 1))
    elif metal_info.get("clipped"):
        warnings.append(f"This scan stores nothing brighter than {metal_info['scan_max_hu']:.0f} HU, so metal "
                        "(screws, plates, wires) can't be told apart from bone here: any metal shows as bone.")
    for w in warnings:
        log("Warning: " + w)
    # Keep a mark only where the fix's tissue is still there: later steps (dye, discs,
    # calcium, the height kept) may have taken the voxel, and then the fix is no part
    # of the model.
    kind = fixes & FIX_KIND
    fixes[((kind == FIX_PAD) & ~discs) | ((kind != FIX_PAD) & ~bone)] = 0
    del kind
    # Last, with everything else settled: the marrow behind bone the scan shows is inferred from it.
    # Only in the slices kept: like the scan's own ends, that cut is no opening.
    kept = slice(*z_range) if z_range is not None else slice(None)
    fixes[kept][dim_walls(med[kept], bone[kept], cart[kept], fixes[kept], spacing, blur or 0.0)] = FIX_WALL
    ribtrace.mark_walls(hu, bone, cart, calc | metal, fixes, kept, spacing, dye_scan, log)      # the ribs' faint walls, by evidence added up
    fixes[kept][walls_in_breaks(med[kept], bone[kept], fixes[kept], spacing, blur or 0.0)] = FIX_FILLED
    marrow, as_found = walled_in_marrow(bone[kept], fixes[kept], metal[kept], spacing, s.min_bone_ml,
                                        med[kept], _front_limit(body))
    fixes[kept][marrow] = FIX_INSIDE
    if closed is not None:
        marrow = ring_marrow(closed[kept], (bone & ~guessed(fixes))[kept], bone[kept],
                             (cart | discs | calc | metal | dropped)[kept], med[kept], spacing, s.front_marrow_max_mm,
                             s.disc_max_height_mm if s.find_discs else 0.0)
        # (some of it can be filling the step above left out: count it once, where it is now)
        again = marrow & np.isin(fixes[kept] & FIX_KIND, (FIX_FILLED, FIX_SEALED, FIX_MARROW)) & ((fixes[kept] & FIX_WAS_DISC) == 0)
        as_found["left_out_ml"] = round(max(as_found["left_out_ml"] - float(again.sum() * vox_ml), 0.0), 2)
        as_found["inferred_ml"] = round(as_found["inferred_ml"] + float(marrow.sum() * vox_ml), 2)
        del again
        bone[kept] |= marrow
        fixes[kept][marrow] = FIX_INSIDE
        log(f"Colored in more marrow space, inside seen bone the filling had not reached: {marrow.sum() * vox_ml:.2f} ml")
    del marrow, closed
    log(f"As found: {as_found['inferred_ml']:.0f} ml of marrow space inside seen bone is colored in (inferred from the "
        f"bone round it, not seen itself). {as_found['left_out_ml']:.0f} ml of other filled bone is left out; it meets open "
        f"tissue at {as_found['openings']} place(s)")
    lo, hi, _ = kept.indices(len(cart))
    if s.find_canal:
        from .canal import find_canal

        step(0.99, "Finding the spinal canal")
        try:
            canal, canal_info = find_canal(hu[kept], bone[kept], discs[kept], cart[kept] | calc[kept] | metal[kept],
                                          spacing, log=log, guessed=guessed(fixes[kept]))
        except MemoryError:
            raise
        except Exception as error:      # the canal is an extra: whatever goes wrong here must not cost the whole search
            log(f"Looking for the spinal canal went wrong: {type(error).__name__}: {error}")
            canal = np.zeros_like(bone[kept])
            canal_info = {"found": False, "failed": True, "ml": 0.0, "from_mm": None, "to_mm": None, "missing": [],
                          "open_share": 0.0, "note": "Looking for the spinal canal went wrong, so it is left open."}
        # A fix that took a stretch of the canal for marrow was wrong there: it is no bone. (as_found's count of openings
        # stays as it was: a few of them may have been on that filling.)
        plug = canal & bone[kept]
        if plug.any():
            bone[kept] &= ~plug
            fixes[kept][plug] = 0
            canal_info["taken_from_bone_ml"] = taken = round(float(plug.sum() * vox_ml), 2)
            there = lo + np.flatnonzero(plug.any((1, 2)))
            canal_info["taken_from_bone_mm"] = [float(there[0] * spacing[0]), float((there[-1] + 1) * spacing[0])]
            as_found["left_out_ml"] = round(max(as_found["left_out_ml"] - taken, 0.0), 2)
            log(f"Took {taken:.1f} ml of filled bone back out of the spinal canal, where the filling had taken it for marrow")
        del plug
        if lo or hi != len(cart):
            full = np.zeros_like(bone)
            full[kept] = canal
            canal = full
            for span in [canal_info, *canal_info["missing"]]:
                check()
                if span["from_mm"] is not None:
                    span["from_mm"] += float(lo * spacing[0])
                    span["to_mm"] += float(lo * spacing[0])
        show(bone=bone, cartilage=cart, discs=discs, calcium=calc, metal=metal, canal=canal)
    else:
        canal, canal_info = np.zeros_like(bone), {"found": False, "looked": False}
    # No cut is silent: each is listed, and so is each place left as it was because the scan doesn't settle it
    cut_vox, unsure_vox = (v[(v[:, 0] >= lo) & (v[:, 0] < hi)] for v in (cut_vox, unsure_vox))
    at = tuple(cut_vox.T)
    cut_vox = cut_vox[~(bone[at] | cart[at] | discs[at] | calc[at] | metal[at])]
    unsure_vox = unsure_vox[cart[tuple(unsure_vox.T)]]
    repairs["cartilage_cut"], not_cut = dark_places(cut_vox, spacing), dark_places(unsure_vox, spacing)
    if len(cut_vox) or len(unsure_vox):
        log(f"Cartilage left out at {len(repairs['cartilage_cut'])} dark spot(s); {len(not_cut)} more left as found, because "
            "the scan doesn't settle them")
    return {"bone": bone, "cartilage": cart, "discs": discs, "calcium": calc, "metal": metal, "metal_info": metal_info,
            "canal": canal, "canal_info": canal_info,
            # where the scan looks dark in the cartilage: cut there, or left as found. (N, 3) z/y/x voxels, and the places left
            "cut_voxels": cut_vox, "unsure_voxels": unsure_vox, "cartilage_dark_not_cut": not_cut,
            # metal at the skin or outside the body (skin markers, ECG leads): (N, 3) z/y/x voxels
            "skin_metal": skin_vox,
            # possible skin markers that aren't metal (oil capsules, plastic markers): (N, 3) z/y/x voxels
            "skin_markers": markers, "markers_info": markers_info,
            "body": body, "fixes": fixes, "sealed_hollows": hollows, "as_found": as_found,
            # thin walls taken out again, and how much of them is cartilage instead (see cartilage_under_walls)
            "walls_left_out": walls_out,
            "repairs": repairs, "cartilage_gaps_open": gaps_open,
            # where one vertebra meets the next (see spine.find_joints), and places on the spine worth a look
            "spine_joints": joints, "spine_notes": spine_notes, "loose_cartilage": loose, "left_out": left_out, "warnings": warnings,
            "grain_hu": round(float(grain), 1) if np.isfinite(grain) else None,
            "cartilage_search": {"noise_compensated": compensate,
                                 "noise_smoothing_mm": CART_NOISE_SMOOTH_MM if compensate else 0.0,
                                 "faint_cutoff_hu": round(float(cart_level), 1),
                                 "followed_faint_ml": followed_ml,
                                 "grainy": bool(np.isfinite(grain) and grain > GRAINY_HU)},
            "chest_range": chest_range(lungs, hu.shape[0], spacing)}


THICK_SLICE_MM = 2.9          # slices this far apart make visible steps, and small things fall between them
CALCIFIED_MM2_ML = 85.0       # more bone than this on the cartilage (bone_touching_cartilage): calcium in its skin

SOFT_SERIES_HINT = ("If the scan came with other series, open the soft-tissue one instead (often named CHEST, "
                    "STANDARD, SOFT TISSUE, MEDIASTINUM or BODY, not LUNG or BONE).")


# dye that can't be told from solid bone (dye_filled_parts, info["maybe"]): nothing is taken out for it
FAINT_WARN_ML = 2.0           # this much faint cartilage followed is worth a warning (a made-up healthy chest has 1)
MAYBE_DYE_WARNING = (
    "Part of the bone in this model may be contrast dye, not bone. Something in this scan is thick, bright and even "
    "inside, as dye in a blood vessel, an organ or the bowel is. ribprint couldn't tell it from solid bone, so it was "
    "left in. Compare the model with the slices, and remove what doesn't belong with Delete piece or Erase.")


def faint_warning(ml: float) -> str:
    """What to say where cartilage hardly brighter than muscle was followed (bands.py)."""
    return (f"Some of the cartilage in this scan is hardly brighter than the muscle around it. The search added about "
            f"{ml:.0f} ml of it by following it from the ends of the ribs. A gap or tear in it can be too faint to tell, and "
            "is then shown as cartilage. A gap the model does show can also be a place where the cartilage is just "
            "too faint. Compare the front ends of the ribs with the slices.")


def dye_warnings(soft_bone: bool = False, took_out: bool = False, sure: bool = True) -> list[str]:
    """What to say about every scan with contrast dye: organs can still show, whole ones where the
    bones are hardly brighter than the dye (soft_bone), and real bone can be missing if any blood or organ was
    taken out of the bone (took_out). sure: False where only loose bright parts point to dye."""
    out = [("This scan has contrast dye." if sure else "This scan seems to have contrast dye.") +
           " Dye can make organs, muscle and blood vessels as bright as bone "
           "or cartilage, so pieces of them, even large ones, can still be in the model (such as the heart, the liver, "
           "a kidney, the spleen, the thyroid or a big blood vessel). Beside the ribs, such a piece can look like rib cartilage. "
           "Compare the model with the slices, and remove what doesn't belong with Delete piece or Erase. Cartilage "
           "lying against such an organ can be missing too."]
    if took_out:
        out[0] += (" ribprint takes blood, organs and bowel filled with dye out of the bone. Where they are about as "
                   "bright as the bone, real bone beside them (ribs, spine, breastbone) can be missing from the model. "
                   "So a missing or cut-off bone there may be a mistake of this app, not something in the body. Add "
                   "what is missing with Paint.")
    if soft_bone:
        out.append("The bones in this scan are hardly brighter than the contrast dye. To keep real bone from being taken "
                   "out, organs and blood vessels were mostly left in, so whole ones can show as bone.")
    return out


def metal_warnings(dye_scan: bool, slices: tuple | None = None) -> list[str]:
    """What to say whenever metal is found: what the metal does to the scan around
    it, what can't be found, and on scans with contrast dye, that dye can pass for metal.
    slices: the first and last it was found in, as the app counts them (it can lie above or below the model)."""
    where = "" if slices is None else f" in slice {slices[0]}" if slices[0] == slices[1] else \
        f" between slices {slices[0]} and {slices[1]}"
    out = [f"Metal was found{where} (gray in the model). Metal makes streaks on CT, so bone, cartilage and discs "
           f"within about {METAL_STREAK_MM / 10:.0f} cm of it can come out with false holes or extra bits. "
           "Check that area on the slices. " + METAL_NOTE]
    if dye_scan:
        out.append("This scan has contrast dye. Where dye is injected (arm and neck veins), it can be "
                   "as bright as metal, so a gray metal part there may be dye. Check it on the slices, and delete "
                   "it with Delete piece if it is.")
    return out


def bone_touching_cartilage(bone: np.ndarray, cart: np.ndarray, spacing) -> float:
    """How much of the cartilage's surface is bone, in mm2 for each ml of cartilage. Normally that is only where
    a rib ends; calcium in the skin of the cartilage is as bright as bone, and lies along all of it."""
    ml = np.count_nonzero(cart) * np.prod(spacing) / 1000
    if not ml:
        return 0.0
    area = 0.0
    for axis in range(3):
        a, b = (tuple(s if k == axis else slice(None) for k in range(3)) for s in (slice(1, None), slice(None, -1)))
        faces = np.count_nonzero(cart[a] & bone[b]) + np.count_nonzero(bone[a] & cart[b])
        area += faces * float(np.prod(spacing)) / spacing[axis]
    return float(area / ml)


def scan_warnings(grain_hu: float, cart_ml: float, description: str = "", slice_mm: float = 0.0,
                  touch_mm2_ml: float = 0.0) -> list[str]:
    """Plain-words warnings about scans the rules don't suit: a sharp 'lung' (or bone)
    series is grainy, and its grain passes for cartilage; thick slices make steps and hide small things; and
    calcium in the cartilage can't be told from bone (see bone_touching_cartilage)."""
    out = []
    from .scan_io import safe_series_name, VOLUME_EXTS
    # A volume filename is neither a DICOM reconstruction type nor safe free text.
    description = "" if description.lower().endswith(VOLUME_EXTS) else safe_series_name(description)
    name = description.upper()
    if "MIP" in name.split() or "MIP" in re.split(r"[^A-Z]+", name):
        out.append(f"This series is named \"{description.strip()}\". A MIP (maximum intensity projection) series "
                   "piles many slices into one, so bones come out too thick and blood vessels can look like "
                   "bone. " + SOFT_SERIES_HINT)
    elif any(w in name for w in ("LUNG", "BONE", "SHARP")):
        out.append(f"This series is named \"{description.strip()}\". Lung and bone series are sharpened "
                   "and grainy, so cartilage can come out wrong. " + SOFT_SERIES_HINT)
    elif np.isfinite(grain_hu) and grain_hu > GRAINY_HU:
        out.append(f"This scan is grainy (about {grain_hu:.0f} HU even after a light blur), like a sharpened "
                   "'lung' series, so cartilage can come out wrong. " + SOFT_SERIES_HINT)
    if slice_mm >= THICK_SLICE_MM:
        out.append(f"The slices of this scan are {slice_mm:.1f} mm apart. The model shows that as steps and ridges, "
                   "and thin cartilage, small gaps and tips can be missing, joined or cut off in it. If the scan came "
                   "with a series of thinner slices (1.5 mm or less), open that one instead.")
    if touch_mm2_ml > CALCIFIED_MM2_ML:
        out.append("A lot of the rib cartilage in this model has bone color on it. Most often that is calcium in the "
                   "cartilage, which is common with age: it is as bright as bone, and ribprint can't tell the two apart. "
                   "So the line between bone and cartilage can be ragged or in the wrong place. Compare it with the "
                   "slices. Paint can change the color.")
    if cart_ml > MUCH_CARTILAGE_ML:
        out.append(f"Much more cartilage than usual was found ({cart_ml:.0f} ml; most chests have about 50-200). "
                   "Look for yellow blobs that aren't cartilage (often in the upper belly) and remove them with "
                   "Delete piece or Erase.")
    return out
