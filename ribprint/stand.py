"""A display stand made to measure for the print: a T that goes up inside the rib cage and holds it by the
top pair of ribs, one on each side, on a base with words on its front edge.

How it is fitted (everything at the print's own size, in mm):
  The print hangs on two ribs, and its balance point lies inside the spine, behind any post that stands in
  front of the spine. So it always swings until the spine leans on the post. The stand is made for that
  pose: the model is tipped until the front of the spine touches a flat, upright post both near the arms and
  low down (_lean).
  The stand goes in straight up from below, so all that matters is what is met first going up (_underside).
  Going out from the middle, just in front of the spine, the first bone met is the top rib in the model. An
  arm that ends under it can't touch the next rib, which is lower and farther out. An arm that is too long
  meets a lower rib first and holds the print there, or not at all.
  Each arm gets a shelf cut to its rib, level from side to side and sloping down to the front as first ribs do:
  that keeps the spine pressed against the post. The middle between the arms stands a little higher, inside the
  ring of the two ribs, so the print can't slide off sideways either.
  At the end the print is let down onto the finished stand on the computer, without any friction
  (_settle). If it doesn't stay where it was meant to, no stand is made, and NoStand says why. That is done for
  the one-color print and for the one in parts by themselves: they are a little different where parts meet.

The shapes are made as distance fields (minus inside, plus outside) and turned into closed surfaces with
marching cubes, so no library for cutting and joining solids is needed. Nothing here changes the model.

The stand's own frame: x to the model's left from the middle of the post, y to the back from the post's back
face, z up, first from the model's balance point and in the end from the table."""
from __future__ import annotations

import json
import os
import unicodedata
import uuid
from contextlib import suppress
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh
from scipy import ndimage as ndi
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from . import threemf, tlog

SPINE_PARTS = ("spine", "discs", "spinal_canal")
SOFT_PARTS = ("cartilage", "calcium", "discs", "spinal_canal")      # these never carry the print, wherever they are
FIT_MM = 0.3              # room between a shelf and its rib, and between the post and the spine
CLEAR_MM = 1.5            # everything the arms aren't meant to touch stays this far away (a print at 55% of life size)
POST_MM = 18.0            # the post's width and depth on such a print. Both grow with the print.
SLACK_MM = 0.15           # room round the post in its pocket, on each side
SOFT_MM = 0.4             # and this much more room over the arm for cartilage a rib goes on into, so that bone carries the print
CRUMB_ML = 1.0            # loose pieces smaller than this in the body are not in the stand's way
MAX_LETTERS, MAX_WORD = 60, 30      # in all, and in one word, which can't go on in the next line
MIN_LETTER_MM = 3.3        # capitals smaller than this can't be read once printed
MAX_TIP_DEG = 15.0        # the model is never tipped, or
MAX_TURN_DEG = 20.0       # turned, more than this
SLIDES = "the print wouldn't stay put on a stand made for its top ribs: it would slide or tip"


class NoStand(ValueError):
    """No stand can be made for this model. The message says why, in plain words. It can end up in the log, so it never
    holds anything that was typed: that goes in `typed`, for the screen only."""

    def __init__(self, why, typed=""):
        super().__init__(why)
        self.typed = typed

    def for_screen(self):
        return f"{self}: {self.typed}" if self.typed else str(self)


# ---------- the model ----------
def _shells(mesh):
    """Which separate closed surface each vertex is on, and each one's volume and volume times center."""
    v, f = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
    n = len(v)
    links = coo_matrix((np.ones(2 * len(f), np.int8), (f[:, [0, 1]].ravel(), f[:, [1, 2]].ravel())), shape=(n, n))
    count, of = connected_components(links, directed=False)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    six = np.einsum("ij,ij->i", a, np.cross(b, c))
    vol = np.bincount(of[f[:, 0]], six, count) / 6.0
    mid = np.stack([np.bincount(of[f[:, 0]], six * (a + b + c)[:, k] / 4.0, count) / 6.0 for k in range(3)], 1)
    return of, vol, mid


def _dense(v, f, step):
    """The vertices, and points on every triangle with a side longer than step, so none is farther apart. Also returns
    whose each point is: its own number for a vertex, and the triangle's first corner for the others."""
    t = v[f]
    longest = np.sqrt(np.max(np.sum((t - np.roll(t, 1, axis=1)) ** 2, axis=2), axis=1))
    out, of = [v], [np.arange(len(v))]
    for n in range(2, 9):
        some = (longest > step * (n - 1)) & ((longest <= step * n) | (n == 8))
        if some.any():
            i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
            w = np.stack([i, j, n - i - j], -1).reshape(-1, 3)
            w = w[(w.min(axis=1) >= 0) & (w.max(axis=1) < n)] / n               # all but the corners
            out.append((w @ t[some]).reshape(-1, 3))
            of.append(np.repeat(f[some, 0], len(w)))
    return np.concatenate(out), np.concatenate(of)


def _turn(yaw, pitch):
    """Turned about the upright axis by yaw, then tipped about the left-right axis by pitch (radians)."""
    a, b, c, d = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    return np.array([[1, 0, 0], [0, c, -d], [0, d, c]]) @ np.array([[a, b, 0], [-b, a, 0], [0, 0, 1]])


def _facing(bone):
    """How far the cage is turned about its upright axis (radians): it is wider than it is deep."""
    (xx, xy), (_, yy) = np.cov(bone[:, :2].T)
    clear = np.hypot(xx - yy, 2 * xy) > 0.1 * (xx + yy)
    yaw = 0.5 * np.arctan2(2 * xy, xx - yy)
    return float(yaw) if clear and abs(yaw) <= np.radians(MAX_TURN_DEG) else 0.0


def _lean(front, middle=0.0):
    """How far to tip the model (radians) so that its front, seen from the side, touches a straight upright post at
    two heights, one above `middle` and one below. front: (height, depth) points. None if it can't."""
    chain = []
    for p in front[np.argsort(front[:, 0])]:          # where a straightedge laid on the front would touch
        while len(chain) > 1 and ((chain[-1][0] - chain[-2][0]) * (p[1] - chain[-2][1])
                                  - (chain[-1][1] - chain[-2][1]) * (p[0] - chain[-2][0])) <= 0:
            chain.pop()
        chain.append(p)
    for low, high in zip(chain, chain[1:]):
        if low[0] <= middle < high[0]:
            return float(np.arctan2(high[1] - low[1], high[0] - low[0]))
    return None


def _of_the_spine(strip, spine, pitch, near, step):
    """Which of these points, seen from the side, belong to the spine: what is joined to it in that view, or lies no
    more than `near` in front of it once tipped by pitch (bits of a vertebra can sit in another part).
    spine: which the app counts as spine. In a small child a few of those are the front ends of ribs, so it goes by where
    most of them are. With none, it is whatever is farther back."""
    i, j = (np.floor((a - a.min()) / step).astype(int) for a in strip[:, 1:].T)
    seen = np.zeros((i.max() + 1, j.max() + 1), bool)
    seen[i, j] = True
    of, count = ndi.label(seen, np.ones((3, 3)))
    piece, depth = of[i, j], (strip @ _turn(0.0, pitch).T)[:, 1]
    front = np.full(count + 1, np.inf)
    np.minimum.at(front, piece, depth)
    if spine.any():
        many = np.bincount(piece[spine], minlength=count + 1)
        its = many >= 0.25 * many.max()
        return front[piece] > front[its].min() - near
    middle = np.bincount(piece, depth, count + 1) / np.maximum(np.bincount(piece, minlength=count + 1), 1)
    return middle[piece] > 0.5 * (depth.min() + depth.max())


def _underside(parts, step, reach, deep):
    """Looking straight up from below: the height of the first thing met in each small square (inf for none), and
    what it is (index into parts). parts: [(N, 3) points] in the stand's own frame. Rows go to the front from
    the post's back face, columns to the model's left, with the middle of the post between the middle two."""
    half, ny = int(np.ceil(reach / step)), int(np.ceil(deep / step))
    nx = 2 * half
    low, what = np.full(nx * ny, np.inf), np.full(nx * ny, -1, np.int8)
    for k, p in enumerate(parts):
        i, j = np.floor(p[:, 0] / step).astype(int) + half, np.floor(-p[:, 1] / step).astype(int)
        ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        here = np.full(nx * ny, np.inf)
        np.minimum.at(here, j[ok] * nx + i[ok], p[ok, 2])
        what[here < low] = k
        low = np.minimum(low, here)
    return low.reshape(ny, nx), what.reshape(ny, nx)


def _sides(a):
    """The left and the right half of a picture from below, each with its columns going out from the middle."""
    half = a.shape[1] // 2
    return a[:, half:], a[:, :half][:, ::-1]


def _patches(low, on, jump):
    """Squares of `on` numbered by the smooth surface they are on: two neighbors belong together unless the height
    jumps between them, as it does from one rib to the next."""
    n = low.size
    at = np.arange(n).reshape(low.shape)
    rows, cols = [], []
    for a, b in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                 ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):
        both = on[a] & on[b]
        near = np.zeros(both.shape, bool)
        near[both] = np.abs(low[a][both] - low[b][both]) <= jump
        rows.append(at[a][near])
        cols.append(at[b][near])
    r, c = np.concatenate(rows), np.concatenate(cols)
    _, of = connected_components(coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(n, n)), directed=False)
    return np.where(on, of.reshape(low.shape), -1)


def _top_rib(low, bone, spine, soft, start, reach, jump, rim):
    """One side seen from below, columns going out from the middle: the squares that are the underside of the top rib, the
    first one met. soft: cartilage, which counts too: a top rib that is cartilage here is still the top one. What doesn't
    go out as far as column `reach` is no rib, but something in the neck. What is there in less than 60% of the rows gives
    way to a rib that is there in all of them: it is a side of a vertebra, or too short a rib for an arm to hold. None if
    there is no rib in at least half of the rows."""
    mine = _first_rib(low, bone, soft, start, reach, jump, rim)
    # in a small child the first ribs lie so near the spine that the app counts all or most of them as spine
    every = _first_rib(low, bone | (spine & (np.arange(low.shape[1]) >= reach)), soft, start, reach, jump, rim)
    return mine if every is None or (mine is not None and (every & mine).sum() > 0.67 * every.sum()) else every


def _first_rib(low, hard, soft, start, reach, jump, rim):
    patch = _patches(low, hard | soft, jump)
    out = np.zeros(patch.max() + 2, int)
    np.maximum.at(out, patch, np.broadcast_to(np.arange(low.shape[1]), low.shape))
    rib = (hard | soft) & (out[patch] >= reach)
    first = [patch[r, start + np.argmax(rib[r, start:])] for r in range(len(low)) if rib[r, start:].any()]
    if len(first) < 0.5 * len(low):
        return None
    ids, votes = np.unique(first, return_counts=True)
    rows = np.array([(patch == i).any(axis=1).sum() for i in ids])
    mine, can = patch == ids[np.argmax(2 * votes + rows)], (hard | soft) & (np.arange(low.shape[1]) >= start)
    for row, free in zip(mine & can, can):            # it can go on into the side of a vertebra, which ends before `reach`
        at = np.flatnonzero(row)
        ends = at[np.flatnonzero(np.diff(at) > 3)]
        free[:max(ends[ends < reach], default=-1) + 1] = False
    mine &= can
    for _ in range(4):                                # its rounded edges, which go up steeply
        up = ndi.maximum_filter(np.where(mine, low, -np.inf), 3)
        mine = mine | (can & np.isfinite(up) & (low > up - jump) & (low < up + rim))
    return mine


def _kinds(names):
    """Which of the parts are bone (its number), soft, and spine (lists of numbers). Discs are both: they belong to the
    spine, and carry nothing."""
    return names.index("bone"), *([k for k, n in enumerate(names) if n in some] for some in (SOFT_PARTS, SPINE_PARTS))


def _pose(parts, joined, held, size, scale, top=None):
    """How the print will hang on a stand: turned, tipped, and where the middle of the post (x) and its back face
    (y) go. parts: [(N, 3) points] from the model's balance point. joined: for each, which of them are on the piece that
    hangs on the stand: something loose in front of the spine is no part of the spine, only in the way. Works on a coarse
    picture. held: see _held, whose `found` is set as soon as there is a rib on each side. top: how high the post goes, once that
    is known. Without it, a little higher than the undersides of the top ribs."""
    grow, step = scale / 0.55, float(np.clip(scale / 0.55, 0.6, 1.6))
    bone, soft, spine = _kinds(held.names)
    yaw = _facing(parts[bone])
    turned = [p @ _turn(yaw, 0.0).T for p in parts]
    every = np.concatenate(turned)
    known = np.concatenate([np.full(len(p), n in SPINE_PARTS) for p, n in zip(parts, held.names)])
    firm = known | np.concatenate(joined)
    known_top, top = top, float(np.percentile(turned[bone][:, 2], 99.8))
    near = every[known & (every[:, 2] > 0.6 * top) & (every[:, 2] < top)]
    x0, pitch, leans, reach = float(np.median(near[:, 0])) if len(near) else 0.0, 0.0, False, 160.0 * scale
    top = top if known_top is None else known_top
    for _ in range(20):
        band = firm & (np.abs(every[:, 0] - x0) < size / 2)
        # only as high as the post goes: a voice box can hang down in front of the neck, joined to the spine higher up
        band[band] = (every[band] @ _turn(0.0, pitch).T)[:, 2] < top
        strip = every[band]
        if len(strip):
            strip = strip[_of_the_spine(strip, known[band], pitch, 8.0 * grow, 1.5 * step)]
        new, yb = 0.0, np.inf
        if len(strip):
            k = np.floor(strip[:, 2] / step).astype(int)
            front = np.full(np.ptp(k) + 1, np.inf)
            np.minimum.at(front, k - k.min(), strip[:, 1])
            there = np.flatnonzero(np.isfinite(front))
            lean = _lean(np.stack([(there + k.min() + 0.5) * step, front[there]], 1))
            leans = lean is not None and abs(lean) <= np.radians(MAX_TIP_DEG)
            new = lean if leans else 0.0
            yb = float((strip @ _turn(0.0, new).T)[:, 1].min()) - FIT_MM
        if yb > size / 2:             # the spine is farther back, or there is none: the balance point goes over the arms' middle
            leans, yb = False, size / 2
        low, what = _underside([p @ _turn(0.0, new).T - (x0, yb, 0.0) for p in turned], step, reach, size + 3.0 * grow)
        half, across = low.shape[1] // 2, int(size / 2 / step)
        blocked = (low[:, half - across:half + across] < top - 2.0 * step).any(axis=1)     # the breastbone in the way
        room = int(np.argmax(blocked)) if blocked.any() else len(low)
        if room * step < 0.4 * size:
            raise NoStand("there is too little clear space in front of the spine for a post to go up through the model")
        rows = min(room, int(np.ceil(size / step)))
        ribs = [_top_rib(l[:rows], *(np.isin(w[:rows], k) for k in (bone, spine, soft)), int(np.ceil(size / 3 / step)),
                         int(held.least / step), 2.0 * step, 5.0 * grow) for l, w in zip(_sides(low), _sides(what))]
        if any(r is None for r in ribs):
            raise NoStand("no rib was found on both sides in front of the spine, where the arms would go")
        held.found = True
        inner = [np.median(np.argmax(r[r.any(axis=1)], axis=1)) * step for r in ribs]
        level = max(float(np.percentile(l[:rows][r], 95)) for l, r in zip(_sides(low), ribs)) + 3.0 * grow
        level = level if known_top is None else known_top
        shift = 0.5 * (inner[0] - inner[1])
        done = abs(new - pitch) < 0.004 and abs(shift) < step and abs(level - top) < 1.5 * step
        x0, top, pitch = x0 + (0 if done else shift), 0.5 * (level + top), new
        if done:
            break
    return SimpleNamespace(yaw=yaw, pitch=pitch, x=x0, y=yb, leans=leans, top=top, room=room * step, least=held.least)


# ---------- the sizes ----------
def _shelves(sides, least=-0.4):
    """The shelves that fit closest under both ribs without cutting into them: level from side to side, so that
    the print doesn't slide off sideways, and both with the same slope toward the front, so that it doesn't turn.
    That slope is what presses the spine against the post, so it is never less than `least`.
    sides: (depth, height) of points on each rib's underside. Returns each one's height at the back, and the slope."""
    n = [len(y) for y, _ in sides]
    y, z = (np.concatenate(a) for a in zip(*sides))
    left = np.arange(len(y)) < n[0]
    r = linprog([-n[0], -n[1], -y.sum()], A_ub=np.stack([left, ~left, y], 1).astype(float), b_ub=z,
                bounds=[(None, None), (None, None), (least, 1.2)], method="highs")
    if r.status != 0:
        raise NoStand("the underside of the top ribs is too uneven to rest on")
    return r.x


def _under_edge(y, x):
    """The straight line x = p + q y that stays closest under these points. The arm is printed on its back, so what is made
    from it may not lean by more than 45 degrees."""
    r = linprog([-len(y), -y.sum()], A_ub=np.stack([np.ones(len(y)), y], 1), b_ub=x, bounds=[(None, None), (-1.0, 1.0)],
                method="highs")
    return tuple(r.x) if r.status == 0 else (float(x.min()), 0.0)


def _plane(p, x, y):
    return p[0] + p[1] * x + p[2] * y


def _arms(points, names, pose, size, scale, cut):
    """The stand's sizes, from a fine picture of the model from below. points: as for _pose, close together, turned
    and moved so that the post's back face is at y = 0 and its middle at x = 0. All z from the balance point. cut: how much
    of the middle's top edge at the back is cut off."""
    grow, step = scale / 0.55, _fine(scale)
    clear, side = CLEAR_MM * float(np.clip(grow, 0.6, 1.4)), 0.8 * float(np.clip(grow, 0.6, 1.3))
    deepest = min(size, pose.room - clear)
    # a part of a low vertebra just beside the post isn't in the way: the arms pass it with the print held a little back
    points = [p[(p[:, 1] < -2.5 * grow) | (p[:, 2] > pose.top - 45.0 * grow)] for p in points]
    low, what = _underside(points, step, 160.0 * scale, deepest + 3.0 * clear)
    bone, soft, spine = _kinds(names)
    disc = np.hypot(*np.mgrid[-9:10, -9:10]) * step <= clear
    n = low.shape[1] // 2
    k = (np.arange(n) + 0.5) * step                          # how far out each column is
    u = (np.arange(len(low)) + 0.5) * step                   # how far in front of the back face each row is
    views = []
    for lo, wh in zip(_sides(low), _sides(what)):
        rib = _top_rib(lo, *(np.isin(wh, k) for k in (bone, spine, soft)), int(np.ceil(size / 3 / step)), int(pose.least / step),
                       2.0 * step, 5.0 * grow)
        if rib is None:
            raise NoStand("no rib was found on both sides in front of the spine, where the arms would go")
        gristle = rib & np.isin(wh, soft)
        rib = rib & ~gristle
        # what must stay clear of the arm. The spine, where the rib joins it, only has to be off the shelf, and so does
        # cartilage that the rib goes on into, by a little more. Where it hangs lower than that, the arm ends before it.
        other = np.where(rib, np.inf, lo + np.where(gristle, clear - FIT_MM - SOFT_MM * grow,
                                                    np.where(np.isin(wh, spine), clear - FIT_MM, 0.0)))
        views.append((lo, rib, ndi.minimum_filter(other, footprint=disc, mode="nearest")))
    # how deep the arms can be: as deep as the post, or less where a lower rib comes too close farther in front
    best = None
    for depth in np.arange(deepest, max(0.4 * size, 4.0) - 1e-6, -step):
        rows = u < depth
        on = [rib[rows] for _, rib, _ in views]
        if min(o.any(axis=1).mean() for o in on) < 0.6:
            continue
        *back, slope = _shelves([(-u[rows][np.nonzero(o)[0]], lo[rows][o]) for o, (lo, _, _) in zip(on, views)])
        ends = []
        for o, a, (lo, rib, other) in zip(on, back, views):
            inner = np.where(o.any(axis=1), np.argmax(o, axis=1), n)
            wrong = (other[rows] < a - slope * u[rows, None] + clear) & (np.arange(n) > inner[:, None])
            outer = n - np.argmax(o[:, ::-1], axis=1)[o.any(axis=1)].min()
            ends.append(min(int(np.argmax(wrong.any(axis=0))) if wrong.any() else n, int(outer)))
        even = [min(ends)] * 2                   # both arms the same length, when that holds as well
        for tried in (even, ends):
            over = min(float(o[:, :e].sum(axis=1).mean() * step) for o, e in zip(on, tried))
            if best is None or over > best[0] + 0.02 * grow:
                best = over, float(depth), tried
            if over >= 5.0 * grow:
                break
        if best[0] >= 5.0 * grow:
            break
    if best is None or best[0] < 3.0 * grow:
        raise NoStand("the arms would find too little bone to hold under the top ribs without touching anything else (usual when the "
                      "scan, or the heights you kept, stop below the first ribs)")
    over, depth, ends = best
    f = SimpleNamespace(size=size, depth=depth, clear=clear, over=over, end=[e * step for e in ends], map=(k, u, views))
    near = u < depth + 1.0 * grow
    under, rims, sides = [], [], []
    for stop, (lo, rib, _) in zip(ends, views):
        on = rib[near] & (np.arange(n) < stop + 1.0 * grow / step)
        under.append((-u[np.nonzero(on)[0]], lo[near][on]))
        r = np.flatnonzero(on.any(axis=1))
        inner = np.argmax(on[r], axis=1)
        rims.append(np.polyfit(-u[r], lo[r, inner], 1))
        split = np.searchsorted(u[r], 0.5 * depth)
        sides.append([_under_edge(-u[r[part]], inner[part] * step - side)
                      for part in (slice(None, max(split, 2)), slice(min(split, len(r) - 2), None))])
    # Hanging, the print swings until the bottom of the spine leans on the post, which pushes it back. First ribs
    # that lie nearly level would let it slide off that way: the shelves then slope a little more than the ribs do.
    drop = pose.top - min(p[:, 2].min(initial=np.inf) for p in points)
    *back, slope = _shelves(under, 0.03 + max(-pose.y, 0.0) / drop)
    f.shelf = [(a - FIT_MM - 0.5 * step * abs(slope), 0.0, slope) for a in back]
    # The middle stands higher than the ribs' inner edges, inside the ring. Toward the back it rises as they do, or
    # less, as far as there is room under the top of the spine, which curves forward over it and comes down by a
    # millimeter or two when the print settles. Its top edge at the back is cut off at a slant: the spine leans on the
    # post just below that.
    f.sides, f.cut = sides, cut
    half = [min(p + q * y for p, q in s for y in (0.0, -depth)) for s in sides]
    if min(half) < 0.4 * size:
        raise NoStand("there is no room between the top ribs for the middle of the stand")
    pivot, steepest = 0.6 * depth, max(0.0, 0.5 * (rims[0][0] + rims[1][0]))
    for lift in (2.0 * grow, 1.0 * grow, 0.0):
        left, right = (b - m * pivot + lift for m, b in rims)
        tilt = (left - right) / (half[0] + half[1])
        flat, most, least = left - tilt * half[0], steepest, 0.0
        for sign, s, (lo, rib, other) in zip((1, -1), sides, views):
            deep, out = (a[near] for a in np.broadcast_arrays(u[:, None], k))
            inside = np.all([out < p - q * deep + 0.5 * step for p, q in s], axis=0) & np.isfinite(lo[near])
            deep, out = deep[inside], out[inside]
            room = lo[near][inside] - np.minimum(0.6 * deep, 1.5 * grow) - flat - tilt * sign * out
            back, front = deep < pivot - step, deep > pivot + step
            slanted = np.where(deep < f.cut, (room + f.cut - deep) / pivot, -np.inf)
            most = min([most, *np.maximum(room / np.maximum(pivot - deep, step), slanted)[back]])
            least = max([least, *(-room / np.maximum(deep - pivot, step))[front]])
        if most >= least:
            break
    if most < least:
        raise NoStand("something in the model is in the way between the top ribs, where the middle of the stand would go")
    f.middle = (flat + most * pivot, tilt, most)
    f.half = half
    f.under = min(a - slope * depth for a, _, slope in f.shelf) - 0.6 * size
    return f


def _fine(scale):
    return float(np.clip(0.5 * scale / 0.55, 0.3, 0.8))


# ---------- the shapes ----------
def _round(a, b, r):
    """Where two shapes overlap, with the edge between them rounded by r. a, b: distances, minus inside."""
    return np.minimum(np.maximum(a + r, b + r), 0) + np.hypot(np.maximum(a + r, 0), np.maximum(b + r, 0)) - r


def _bevel(a, b, c):
    """Where two shapes overlap, with the edge between them cut off at a slant, c on each side."""
    return np.maximum(np.maximum(a, b), (a + b + c) * np.sqrt(0.5))


def _flat(p, x, y, z):
    """Distance above a sloping plane."""
    return (z - _plane(p, x, y)) / np.sqrt(1.0 + p[1] ** 2 + p[2] ** 2)


def _post(f, x, y, slack=0.0):
    """The post seen from above, or, with some slack round it, its pocket: rounded in front and only beveled at the
    back, so that it goes in just one way round."""
    r, c = 0.17 * f.size, 0.045 * f.size
    return _bevel(_round(np.abs(x) - f.size / 2, -f.depth - y, r), y, c) - slack


def _arm(f, x, y, z):
    """The T: distance from its surface, minus inside. x, y, z may be arrays of any matching shapes."""
    w, top, half = f.size, 0.05 * f.size, np.sqrt(0.5)

    def beveled(a):
        return (a + y + 0.045 * w) * half
    # front: the T as it is seen from the front. foot: the same with a small bevel round the flat back, which it is printed on.
    # Only the slanted edge and walls that can lean out from there have none: with one, they would lean out too far to print
    # without supports.
    lid = _flat(f.middle, x, y, z)
    lid = np.maximum(lid, (lid + y + f.cut) * half)                      # the slanted edge at the back
    front, foot, bars = f.under - z, np.maximum(beveled(f.under - z), lid), []
    for sign, end, sides, shelf in zip((1, -1), f.end, f.sides, f.shelf):
        out, beside = sign * x, -np.inf
        for p, q in sides:                                               # the middle's side walls
            wall = (out - p - q * y) / np.sqrt(1.0 + q * q)
            beside, foot = np.maximum(beside, wall), np.maximum(foot, beveled(wall) if q >= 0 else wall)
        front = np.maximum(front, beside)
        # An arm ends just inside the middle. Below the middle's top it goes on in there: no edge is rounded where they meet.
        bars.append((np.maximum(_round(out - end, _flat(shelf, x, y, z), top), f.under - z),
                     np.minimum(-beside - 0.03 * w, np.maximum(lid, -beside - 0.34 * w))))
    front, g = _round(front, lid, top), 0.3 * w
    below = z - f.under - 0.5 * g
    bars.append((np.maximum((np.abs(x) - w / 2 - g + f.under - z) * half, below), -np.inf))      # the slanted corners under the arms
    bars.append((np.maximum(_bevel(np.abs(x) - w / 2, f.foot - z, 0.05 * w), below), -np.inf))   # the post
    for bar, inner in bars:
        front, foot = np.minimum(front, np.maximum(bar, inner)), np.minimum(foot, np.maximum(beveled(bar), inner))
    return np.maximum(np.maximum(_round(front, -f.depth - y, 0.17 * w), y), foot)


def _base(f, x, y, z):
    """The base: a square plate with a pocket for the post. z from the table."""
    s, t = f.side_mm / 2, f.thick
    dx, dy, r = np.abs(x) - s + 0.1 * f.side_mm, np.abs(y - f.base_y) - s + 0.1 * f.side_mm, 0.1 * f.side_mm
    plate = np.minimum(np.maximum(dx, dy), 0) + np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) - r
    plate = _bevel(_round(plate, z - t, 0.12 * t), -z, 0.05 * t)
    pocket = np.maximum(_post(f, x, y, SLACK_MM), t - f.pocket - z)
    return np.maximum(plate, -pocket)


def _lines(low, high, places, fine):
    """Where to cut a solid into slices along one direction: `fine` apart near `places` (from, to), where the shape
    bends, and farther apart where it runs straight."""
    out, at = [], low
    while at < high:
        out.append(at)
        ahead = [a for a, b in places if a > at]
        inside = any(a <= at < b for a, b in places)
        at += fine if inside else min([6.0] + [max(a - at, 1e-3) for a in ahead])
    return np.array(out + [high])


def _solid(field, *lines):
    """The closed surface of a shape given by its distance field, cut along these lines (x, y, z)."""
    value = field(*np.meshgrid(*lines, indexing="ij", sparse=True))
    value = np.where(np.abs(value) < 1e-4, 1e-4, value).astype(np.float32)      # never exactly through a corner
    v, faces, _, _ = marching_cubes(value, 0.0, gradient_direction="ascent")
    v = np.stack([np.interp(v[:, k], np.arange(len(at)), at) for k, at in enumerate(lines)], 1)
    mesh = trimesh.Trimesh(v, faces, process=False)
    return mesh if mesh.volume > 0 else trimesh.Trimesh(v, faces[:, ::-1], process=False)


def _arm_lines(f):
    """Close together everywhere but along the post: the other edges run aslant, and a coarse cut would leave the arm thicker or
    thinner there than the one that was tried."""
    w, d, fine = f.size, f.depth, 0.022 * f.size
    top = 1.0 + max(_plane(p, sign * end, y) for sign, end, shelf in zip((1, -1), f.end, f.shelf) for p in (shelf, f.middle) for y in (0.0, -d))
    x = np.arange(-f.end[1] - 1.0, f.end[0] + 1.0 + fine, fine)
    y = np.arange(-d - 0.37, 0.41 + fine, fine)
    return x, y, _lines(f.foot - 0.43, top, [(f.foot - 0.5, f.foot + 0.17 * w + 0.5), (f.under - 0.5 * w, top)], fine)


def _base_lines(f):
    s, r = f.side_mm / 2, 0.1 * f.side_mm + 0.7
    fine, w = 0.45, f.size
    x = _lines(-s - 0.33, s + 0.41, [(-s - 0.5, -s + r), (-0.5 * w - 0.7, -0.33 * w), (0.33 * w, 0.5 * w + 0.7), (s - r, s + 0.5)], fine)
    y = _lines(f.base_y - s - 0.37, f.base_y + s + 0.43, sorted([(f.base_y - s - 0.5, f.base_y - s + r), (-f.depth - 0.7, -f.depth + 0.2 * w),
               (-0.07 * w, 0.7), (f.base_y + s - r, f.base_y + s + 0.5)]), fine)
    z = _lines(-0.39, f.thick + 0.47, [(-0.5, 0.07 * f.thick), (f.thick - f.pocket - 0.5, f.thick - f.pocket + 0.5), (0.86 * f.thick, f.thick + 0.5)], fine)
    return x, y, z


# ---------- the words ----------
def _fonts():
    """The letters to try, best first: the ones that come with the app (plain English letters and signs), then the
    computer's own, which have accents."""
    from PIL import ImageFont
    for name in (None, "arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "NotoSans-Bold.ttf"):
        try:
            yield ImageFont.truetype(name, 100) if name else ImageFont.load_default(100)
        except (OSError, ImportError, TypeError):         # not on this computer, or a Pillow without its own
            pass


def _can_write(font, words):
    """The letters of these words that this font doesn't have (it draws an empty box for them)."""
    def shape(c):
        mask = font.getmask(c)
        return mask.size, bytes(mask)
    box = shape("\uffff")
    return "".join(dict.fromkeys(c for c in words if not c.isspace() and shape(c) == box))


def check_words(words):
    """The words as they will be made (one space between them) and the font for them. Raises NoStand, saying
    which letters can't be made, or that there are too many."""
    words = " ".join(unicodedata.normalize("NFC", str(words)).split())
    if len(words) > MAX_LETTERS:
        raise NoStand(f"the words for the base are too long ({len(words)} letters). Use {MAX_LETTERS} or fewer")
    if not words:
        return "", None
    longest = max(map(len, words.split()))
    if longest > MAX_WORD:
        raise NoStand(f"the words for the base have one that is too long ({longest} letters without a space). Use {MAX_WORD} or fewer")
    # letters that are written from right to left or joined up would come out wrong
    odd = "".join(dict.fromkeys(c for c in words if unicodedata.bidirectional(c) in ("R", "AL", "AN") or unicodedata.combining(c)
                                or not c.isprintable()))
    missing = odd
    if not odd:
        for font in _fonts():
            left = _can_write(font, words)
            if not left:
                return words, font
            missing = left if not missing or len(left) < len(missing) else missing
    raise NoStand("the words for the base have letters that can't be made here", " ".join(missing))


def _layouts(words, font):
    """The ways to set these words on one line, two or three. For each: the text, how wide and how high it is, and how
    tall its capitals are, all in the size the font has."""
    from PIL import Image, ImageDraw
    pen, parts = ImageDraw.Draw(Image.new("L", (1, 1))), words.split(" ")
    _, top, _, bottom = font.getbbox("H")
    for lines in (1, 2, 3):
        for cuts in combinations(range(1, len(parts)), lines - 1):
            text = "\n".join(" ".join(parts[a:b]) for a, b in zip((0, *cuts), (*cuts, len(parts))))
            box = pen.multiline_textbbox((0, 0), text, font=font, spacing=16, align="center")
            yield text, box[2] - box[0], box[3] - box[1], bottom - top


def _room_for(words, thick):
    """How wide a base this thick must be at least, so that these words can be read."""
    words, font = check_words(words)
    sizes = [(wide * MIN_LETTER_MM / tall, high * MIN_LETTER_MM / tall) for _, wide, high, tall in _layouts(words, font)] if words else []
    return min([(wide + 2.0) / 0.8 for wide, high in sizes if high <= 0.66 * thick], default=0.0)


def _lettering(words, wide, high):
    """The words as a flat picture of distances (minus inside a letter, mm), as large as fits, on one line or more.
    Returns it with where its columns (from the middle) and rows (up from the middle) are."""
    from PIL import Image, ImageDraw
    words, font = check_words(words)
    pen, best = ImageDraw.Draw(Image.new("L", (1, 1))), None
    for text, w, h, tall in _layouts(words, font):
        size = min(wide / w, high / h)
        if best is None or size > 1.05 * best[0]:             # another line only when it makes them clearly larger
            best = size, text, size * tall
    size, text, tall = best
    size *= min(1.0, 0.5 * high / tall) if "\n" not in text and tall > 0.62 * high else 1.0
    px, bold = 0.1, font.path is None or "bold" not in str(font.getname()).lower()
    font = font.font_variant(size=size * 100 / px)
    box = pen.multiline_textbbox((0, 0), text, font=font, spacing=0.16 * size * 100 / px, align="center")
    edge = 12
    image = Image.new("L", (int(box[2] - box[0]) + 2 * edge, int(box[3] - box[1]) + 2 * edge))
    ImageDraw.Draw(image).multiline_text((edge - box[0], edge - box[1]), text, fill=255, font=font,
                                         spacing=0.16 * size * 100 / px, align="center")
    ink = np.asarray(image) > 127
    away = (ndi.distance_transform_edt(~ink) - ndi.distance_transform_edt(ink)) * px
    away = ndi.gaussian_filter(away, 1.0) - (np.clip(0.02 * tall, 0.1, 0.25) if bold else 0.0)      # a thin font, made bolder
    away = away[::2, ::2]
    rows, cols = away.shape
    return away, (np.arange(cols) - (cols - 1) / 2) * 2 * px, -(np.arange(rows) - (rows - 1) / 2) * 2 * px


def _words(f, words):
    """The words, standing out from the front edge of the base. They reach a little into it."""
    away, across, up = _lettering(words, 0.8 * f.side_mm - 2.0, 0.66 * f.thick)
    front, out, into = f.base_y - f.side_mm / 2, 0.8, 0.5
    away, up = away[::-1], up[::-1] + 0.5 * f.thick                 # rows from the bottom up
    y = np.array([-out - 0.31, -out + 0.29, into - 0.31, into + 0.29])
    return _solid(lambda *p: np.maximum(away.T[:, None, :], np.maximum(-out - p[1], p[1] - into)),
                  across, y, up).apply_translation((0.0, front, 0.0))


# ---------- the check ----------
def _best_move(push, room, step):
    """The small move (along x, y and z, then turning about them, each up to `step`) that lowers the balance point most
    while no point goes farther than its room. push: how much each of the six takes each point away from the stand.
    None if that can't be worked out."""
    # a tiny cost on every move, so that it doesn't wander where it is free to
    cost = np.full(12, 2e-3) + np.r_[0, 0, 1, 0, 0, 0, 0, 0, -1, 0, 0, 0]
    # a point that is a hair inside the stand comes out of it, or, when the step is too small for that, goes no deeper
    for most in (room, np.maximum(room, 0.0)):
        used = np.zeros(len(room), bool)
        used[np.argsort(room)[:200]] = True           # few of the points matter: the closest, and those a move would take too far
        while True:
            r = linprog(cost, A_ub=np.concatenate([-push[used], push[used]], 1), b_ub=most[used], bounds=(0, step), method="highs")
            if r.status != 0:
                break
            move = r.x[:6] - r.x[6:]
            over = np.where(used, 0.0, -push @ move - most)
            if over.max(initial=0.0) < 1e-6:
                return move
            used[np.argsort(-over)[:200]] = True
    return None


def _settle(f, points, balance, grow, yaw=0.0):
    """Let the print down onto the finished stand without any friction and see where it comes to rest: again and
    again, the small move that lowers its balance point most without any point of it going into the stand.
    points: the print's, near the stand, where they were fitted. yaw: put on turned by this much (radians), from just high
    enough to be clear of the stand. Returns the turn about the balance point, the shift, and how far each point is from the
    stand at the end. None if it can't be put on turned like that. Raises NoStand if it never comes to rest."""
    points = points - balance
    turn, shift, step = _turn(yaw, 0.0), np.zeros(3), 0.6 * grow
    lever = float(np.linalg.norm(points, axis=1).max())
    at = points @ turn.T + balance
    gap = _arm(f, *at.T)
    while yaw and gap.min() < 0:
        shift = shift + (0.0, 0.0, 0.5 * grow)
        if shift[2] > 5.0 * grow:
            return None
        at = at + (0.0, 0.0, 0.5 * grow)
        gap = _arm(f, *at.T)
    score = shift[2] - 4.0 * min(gap.min(), 0.0)
    for _ in range(150):
        near = np.flatnonzero(gap < 2.5 * step + 0.2)
        p, h = at[near], 0.02
        slope = np.stack([(_arm(f, *(p + e).T) - _arm(f, *(p - e).T)) / (2 * h) for e in h * np.eye(3)], 1)
        push = np.concatenate([slope, np.cross(p - balance - shift, slope) / lever], 1)       # turning, in mm at the far end
        move = _best_move(push, gap[near], step)
        if move is None:
            break
        w = move[3:] / lever
        a = np.linalg.norm(w)
        k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        spin = np.eye(3) + k * (np.sin(a) / a if a > 1e-12 else 1.0) + k @ k * ((1 - np.cos(a)) / a ** 2 if a > 1e-6 else 0.5)
        new_turn, new_shift = spin @ turn, shift + move[:3]
        new_at = points @ new_turn.T + new_shift + balance
        new_gap = _arm(f, *new_at.T)
        new_score = new_shift[2] - 4.0 * min(new_gap.min(), 0.0)
        if new_score < score - 1e-4 * grow:
            turn, shift, at, gap, score = new_turn, new_shift, new_at, new_gap, new_score
            if np.linalg.norm(shift) > 12.0 * grow:           # it is on its way down
                break
            continue
        step *= 0.4
        if step < 0.01 * grow:                                # not even the smallest move takes it any lower
            return turn, shift, gap
    raise NoStand(SLIDES)


def _rests(f, points, joined, soft, balances, grow):
    """Raises NoStand unless the print, let down onto the stand straight or a little turned, comes to rest where it was
    fitted, on nothing but the top rib on each side and the post, and can't be pushed off to a side. joined: which points are
    on the piece that hangs on the stand. What is loose only has to be out of the way, and holds nothing. soft: which are
    cartilage, or else carry nothing. Returns, for a print put on straight, how far it moves (mm), turns and tips forward or
    back (degrees), and whether it leans on the post low down."""
    k, u, views = f.map
    end = SimpleNamespace(moved=0.0, turned=0.0, tipped=0.0, leans=True)
    close = _arm(f, *points.T) < 6.0 * grow
    near, joined, soft = points[close], joined[close], soft[close]
    # which of these are on the top ribs: nearer to what was seen of their undersides than to anything else seen
    seen, on = [], []
    for sign, (low, rib, _) in zip((1, -1), views):
        r, c = np.nonzero(np.isfinite(low))
        seen.append(np.stack([sign * k[c], -u[r], low[r, c] + f.height], 1))
        on.append(np.where(rib[r, c], sign, 0))
    away, at = cKDTree(np.concatenate(seen)).query(near)
    on = np.where(away < 5.0 * grow, np.concatenate(on)[at], 0)
    gap = _arm(f, *near.T)
    if gap.min() < -0.1 * grow:
        raise NoStand("the print wouldn't fit onto a stand made for its top ribs")
    for side, sign in (("left", 1), ("right", -1)):
        if joined[(on == sign) & (gap < 1.0 * grow)].sum() < 0.5 * ((on == sign) & (gap < 1.0 * grow)).sum():
            raise NoStand(f"the top rib on the {side} isn't joined to the rest of the model, so it can't carry it (a gap in the "
                          "model is not a sign of an injury by itself)")
    near, on, soft = near[joined], on[joined], soft[joined]
    ours = np.stack([on == 1, on == -1]) & ~soft
    for balance, side in [(b, side) for b in balances for side in (0, 1, -1)]:
        for start in (0.07, 0.035, 0.018):                    # up to 4 degrees, or as far as the stand lets it be turned
            rest = _settle(f, near, balance, grow, side * start)
            if rest is not None:
                break
        else:
            continue
        turn, shift, gap = rest
        arms = np.array([0.0, -0.5 * f.depth, _plane(f.shelf[0], 0.0, -0.5 * f.depth)])
        moved = np.abs((arms - balance) @ turn.T + balance + shift - arms).max()
        yaw, tip, roll = np.degrees([np.arctan2(turn[1, 0], turn[0, 0]), np.arctan2(turn[2, 1], turn[2, 2]), np.arcsin(-turn[2, 0])])
        # besides the top ribs only the spine may touch: the back of the post and the middle of the stand, but not the arms
        x, y, z = ((near - balance) @ turn.T + balance + shift).T
        beside = np.max([(sign * x - p - q * y) / np.sqrt(1.0 + q * q) for sign, s in zip((1, -1), f.sides) for p, q in s], axis=0)
        over = np.where(x > 0, *(_flat(s, x, y, z) for s in f.shelf))
        spine = (on == 0) & (y > -f.cut - 1.0 * grow) & ((beside < 0) | ((beside < 0.2 * grow) & (over > 0.3 * grow)))
        touching = gap < 0.1 * grow
        if gap.min() < -0.1 * grow or moved > max(2.0, 2.5 * grow) or abs(tip) > 4.0 or abs(roll) > 5.0 or abs(yaw) > 12.0:
            raise NoStand(SLIDES)
        if not all((touching & o).any() for o in ours) or (touching & ~spine & ~ours.any(axis=0)).any():
            raise NoStand("the print would rest on something other than its top pair of ribs")
        if side == 0:
            # The shelves are level, so to the sides only the middle holds it: it must stop it while half of what each rib was to lie
            # on is still under it. (One that was put on turned has no more room than this one, but it can start from one side of it.)
            if any(all(_arm(f, x + push, y, z).min() > -0.1 * grow for push in sign * 0.5 * f.over * np.linspace(0.25, 1.0, 4))
                   for sign in (1, -1)):
                raise NoStand(SLIDES)
            low = z < f.foot + 0.6 * (f.middle[0] - f.foot)
            end.leans = end.leans and bool((touching & spine & low).any())
            end.moved, end.tipped = max(end.moved, float(moved)), max(end.tipped, abs(float(tip)))
            end.turned = max(end.turned, *(abs(float(v)) for v in (yaw, tip, roll)))
    return end


# ---------- the whole stand ----------
def _onto(a, b, near):
    """How far to move the points a, as one, so that they lie on the points b: two surfaces of the same model. Raises NoStand
    if they don't come to within `near` of each other."""
    # Not at all, or so that the outlines meet on one side or the other: a speck that only one of them has is on one side.
    ends = [(0.0, b[:, k].min() - a[:, k].min(), b[:, k].max() - a[:, k].max()) for k in range(3)]
    tree, few, some = cKDTree(b), a[::max(len(a) // 300, 1)], a[::max(len(a) // 20000, 1)]
    move = min((np.array(m) for m in product(*ends)), key=lambda m: np.median(tree.query(few + m)[0]))
    for _ in range(20):                               # then by the nearest points
        away, at = tree.query(some + move)
        more = np.median((b[at] - some - move)[away <= np.median(away)], axis=0)
        move = move + more
        if np.abs(more).max() < 0.001 * near:
            break
    if np.median(away) > near:
        raise NoStand("the one-color model and the separate parts couldn't be laid on each other")
    return move


def _held(placed, single, scale):
    """What the stand must hold. names: the model's parts. parts: for each, its points, its triangles, which points are
    on the piece that hangs on the stand (joined), and which of the two prints has them (1: the one-color one, 2: the one
    in parts, 3: both). balance, hollow: that piece's balance point printed solid, and printed as a hollow shell. A real
    print lies between the two. found: whether a rib was found on each side yet (_pose tells).
    The parts and the one-color surface are two ways to print one model, up to half a millimeter apart where parts meet
    (and up to a millimeter anywhere in a scan with thick slices), so the stand must fit both. Each was put in the middle
    of the bed by its own outline, which a speck of metal far out in only one of them moves, so they are first laid on each
    other. Calcium and metal have surfaces of their own inside the model or loose beside it: they are only taken as the
    one-color surface has them, which leaves out specks that touch nothing. Loose crumbs (such as calcium in the big blood
    vessel in front of the spine) don't stay with the print, so they aren't in the way."""
    whole, firm = single if single is not None else placed["bone"], ("bone", "cartilage", *SPINE_PARTS)
    v, f = np.asarray(whole.vertices, float), np.asarray(whole.faces)
    of, volume, moment = _shells(whole)
    if single is not None:
        move = _onto(v, np.concatenate([np.asarray(m.vertices, float) for n, m in placed.items() if n in firm]), 1.2 * scale)
        v, moment = v + move, moment + volume[:, None] * move
    joined = (volume < 0) | (np.arange(len(volume)) == np.argmax(volume))
    crumb = ~joined & (volume < CRUMB_ML * 1000.0 * scale ** 3)
    corners = v[f[joined[of[f[:, 0]]]]]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    held = SimpleNamespace(names=list(placed), parts=[], found=False, balance=moment[joined].sum(axis=0) / volume[joined].sum(),
                           hollow=(corners.mean(axis=1) * area[:, None]).sum(axis=0) / area.sum())
    tree = cKDTree(v)
    # what each point is: the part whose own surface is nearest, a few mm away at most (looking farther is slow)
    part = np.argmin([cKDTree(m.vertices).query(v, distance_upper_bound=5.0 * scale)[0] for m in placed.values()], axis=0)
    for k, (name, m) in enumerate(placed.items()):
        surfaces = [(v, f[part[f[:, 0]] == k], of, 1 if name in firm else 3)]
        if single is not None and name in firm:
            own = np.asarray(m.vertices, float)
            surfaces.append((own, np.asarray(m.faces), of[tree.query(own)[1]], 2))
        points, faces, on, which = [], [], [], []
        for at, corner, piece, made in surfaces:
            used, corner = np.unique(corner[~crumb[piece[corner]].any(axis=1)], return_inverse=True)
            faces.append(corner.reshape(-1, 3) + sum(map(len, points)))
            points.append(at[used])
            on.append(joined[piece[used]])
            which.append(np.full(len(used), made))
        held.parts.append(tuple(map(np.concatenate, (points, faces, on, which))))
    bone = held.parts[held.names.index("bone")][0]
    if not len(bone):
        raise NoStand("there are no ribs in this model")
    # least: how far out from the middle a first rib goes at least: in grown-ups 60 to 85 mm, and bits of bone in the neck no more
    # than 20. A child's go by the size of the body: by its depth too, because shoulders and arms can make it wide.
    wide, deep = (float(np.ptp(np.percentile(a, [1, 99]))) for a in (bone[:, 0], np.concatenate([p[0][:, 1] for p in held.parts])))
    held.least = min(0.14 * wide, 0.2 * deep, 40.0 * scale)
    # everything about the stand is sized for a grown-up's cage at this scale, so a child's counts as a smaller print
    held.scale, held.as_if = scale, scale * float(np.clip(1.25 * min(wide / 290.0, deep / 200.0) / scale, 0.3, 1.0))
    return held


def make(placed, single, scale, words=""):
    """The stand for a print. placed, single: what mesh.print_meshes made, at the size it will be printed.
    words: what goes on the front edge of the base. Returns its parts as they stand on the table (parts: arm, base
    and, with words, words), its sizes for report.json (report), and the turn and shift that put the print on it.
    Raises NoStand, with the reason in plain words, if no stand can hold this print."""
    words, _ = check_words(words)
    if "bone" not in placed:
        raise NoStand("there are no ribs in this model")
    held = _held(placed, single, scale)
    large = np.sqrt(held.as_if / 0.55)
    thick = float(np.clip(18.0 * large, 14.0, 26.0))
    base, usual, first = (thick, _room_for(words, thick)), float(np.clip(POST_MM * large, 8.0, 26.0)), None
    # Where the usual post doesn't fit, a slimmer one can. Cut off deeper, the top of the spine clears it best, but in some
    # chests the middle then has too little height left.
    for size, cut in product((usual, 0.85 * usual, 0.7 * usual), (0.25, 0.14)):
        try:
            stand = _fit(held, size, cut * size, *base)
            break
        except NoStand as e:
            first = first or e
    else:
        # Top ribs that were found, but can't be held, are no reason to begin lower: that would come to the next pair.
        stand = None if held.found else _under_a_neck(held, usual, base)
        if not stand:
            raise first
    if words:
        stand.parts["words"] = _words(stand.sizes, words)
    if not all(m.is_watertight and m.volume > 0 for m in stand.parts.values()):
        raise NoStand("the stand's own shape didn't come out clean")
    return stand


def _under_a_neck(held, size, base):
    """The stand for a model that goes up into the neck, or None. The place for the post is looked for from the top of the model
    down, and there that can end in front of the voice box, or of a neck that leans forward, with the breastbone in the way.
    So here it is begun lower, a little more each time (about 10 mm of the body), down to half as high above the balance point:
    under the longest neck the top ribs are no lower than that."""
    high = float(np.percentile(held.parts[held.names.index("bone")][0][:, 2], 99.8)) - held.balance[2]
    stand, steps = None, int(np.clip(0.05 * high / held.as_if, 10, 20))
    for top in np.linspace(high, 0.5 * high, steps + 1)[1:]:
        try:
            new = _fit(held, size, 0.25 * size, *base, top)
        except NoStand:
            if stand:
                break
            continue
        if new.sizes.over < 5.0 * held.as_if / 0.55:       # a poor hold isn't worth it: it can be on a lower pair of ribs
            continue
        # Arms that aren't as deep as the post can find more room a little lower down. But on the same ribs.
        if stand and (new.sizes.depth <= stand.sizes.depth or abs(new.top - stand.top) > 8.0 * held.as_if):
            break
        stand = new
        if stand.sizes.depth > 0.95 * size:
            break
    return stand


def _fit(held, size, cut, thick, side, top=None):
    """The stand with a post this wide, its top edge at the back cut off by this much, on a base this thick and at least this
    wide, still without words: see make. top: how high the post is taken to go at first, from the balance point."""
    scale, joined, hung = held.as_if, [on for _, _, on, _ in held.parts], [v - held.balance for v, *_ in held.parts]
    grow = scale / 0.55
    for _ in range(8):                      # until the post is as high as it was taken to be for the leaning
        pose = _pose(hung, joined, held, size, scale, top)
        turn, shift = _turn(pose.yaw, pose.pitch), -np.array([pose.x, pose.y, 0.0])
        points, lowest, highest = [], np.inf, -np.inf
        for v, (_, faces, *_) in zip(hung, held.parts):
            v = v @ turn.T + shift
            lowest, highest = v[:, 2].min(initial=lowest), v[:, 2].max(initial=highest)
            y = v[:, 1][faces]
            near = (y.min(axis=1) < 1.0) & (y.max(axis=1) > -size - 8.0 * grow)
            points.append(_dense(v, faces[near], 0.8 * _fine(scale))[0])
        f = _arms(points, held.names, pose, size, scale, cut)
        real = f.middle[0] - f.cut
        if abs(real - pose.top) < 0.7 * grow:
            break
        top = real if top is None else 0.5 * (real + top)
    # up to here heights were counted from the balance point. From here on, from the table.
    f.thick, f.pocket = thick, thick - max(3.0, 0.17 * thick)
    f.height = f.thick + max(8.0, 0.08 * (highest - lowest)) - lowest         # of the balance point
    f.side_mm = max(0.78 * f.height, 4.0 * size, side)
    # The middle of the base. The balance point is about at the front of the spine. Right under it, the base had the chest hanging
    # out over the words, which looked as if they were on the back. So it goes forward from there, until the post is a little
    # behind its middle, but never so far that less than a quarter of it is left behind the balance point.
    f.base_y = max(-pose.y - 0.25 * f.side_mm, -0.5 * f.depth - 0.12 * f.side_mm)
    f.shelf = [(a + f.height, b, c) for a, b, c in f.shelf]
    f.middle = (f.middle[0] + f.height, *f.middle[1:])
    f.under += f.height
    f.foot = f.thick - f.pocket + 0.2
    shift = shift + (0.0, 0.0, f.height) - turn @ held.balance
    every = []
    for name, (v, faces, on, made) in zip(held.names, held.parts):
        v = v @ turn.T + shift
        near = (_arm(f, *v.T) < 3.0 * grow)[faces].any(axis=1)        # an edge of the stand can go in between a triangle's corners
        v, of = _dense(v, faces[near], 0.8 * _fine(scale))
        every.append((v, on[of], np.full(len(v), name in SOFT_PARTS), made[of]))
    every, joined, soft, which = map(np.concatenate, zip(*every))
    balances = [turn @ b + shift for b in (held.balance, held.hollow)]
    ends = [_rests(f, every[has], joined[has], soft[has], balances, grow) for has in (which != 2, which != 1) if has.any()]
    end = {k: max(getattr(e, k) for e in ends) for k in ("moved", "turned", "tipped")}
    leans = all(e.leans for e in ends)
    parts = {"arm": _solid(lambda *p: _arm(f, *p), *_arm_lines(f)), "base": _solid(lambda *p: _base(f, *p), *_base_lines(f))}
    report = {"made_for_print_size_percent": round(100.0 * held.scale, 1), "held_by": HELD_BY,
              "arm_mm": [round(float(v), 1) for v in parts["arm"].extents[[0, 2, 1]]],
              "base_mm": [round(float(v), 1) for v in parts["base"].extents],
              "height_with_print_mm": round(float(highest + f.height), 1),
              "print_tipped_deg": round(float(np.degrees(pose.pitch)), 1), "spine_leans_on_the_post": leans}
    return SimpleNamespace(parts=parts, report=report, turn=turn, shift=shift, sizes=f, top=pose.top, **end)


# ---------- the files ----------
FILES = ("stand.3mf", "stand_arm.stl", "stand_base.stl")
STAND_COLOR, WORDS_COLOR = "#3A3A40", "#F5F5F0"
LONG_MM = 250.0
# (it is the pair that is met first from below, see _top_rib: nothing proves that it is the top one)
HELD_BY = "one rib on each side: normally the top pair, or the next one where a top rib is missing or cut off"


def _lying(arm):
    """The arm on its flat back, the way to print it: no supports, and the layers run along it, so it is strong."""
    v = np.asarray(arm.vertices)
    v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)
    return trimesh.Trimesh(v - (0.0, 0.5 * (v[:, 1].min() + v[:, 1].max()), v[:, 2].min()), arm.faces, process=False)


def _take_away(out):
    """Nothing half made is left of a stand. Returns what to say about the files that couldn't be taken away."""
    left = []
    for name in FILES:
        try:
            (out / name).unlink(missing_ok=True)
        except OSError:
            left.append(name)
    return f"Don't use {' or '.join(left)}: not complete. " if left else ""


def save(placed, single, scale, words, out_dir, report, log=print):
    """Make the stand for these print files (see make), save it beside them, and add what came of it to the report (its
    "stand"), which the page shows. When no stand can be made, that is said, and nothing of it is saved. An extra must not
    cost anyone their model: this comes last, when all of the model's files and report.json are saved, and nothing that
    goes wrong here stops the export. What was typed for the base is in the files' shape only, never in the report or the
    log."""
    out, why = Path(out_dir), ""
    try:
        stand = make(placed, single, scale, words)
        _write(stand, out)
    except NoStand as e:
        why = str(e)
    except OSError:
        tlog.logger.exception("The display stand couldn't be saved")
        why = "its files couldn't be saved"
    except Exception:
        tlog.logger.exception("The display stand failed")
        why = "something went wrong while it was being worked out"
    except BaseException:                         # stopped from outside (Ctrl+C on the command line)
        left = _take_away(out)
        if left:
            log("Warning: " + left)
        raise
    if why:
        left = _take_away(out)
        info = {"made": False, "note": f"No display stand was made: {why}. {left}The model's own files don't depend on it."}
    else:
        r = stand.report
        long, side = r["arm_mm"][1], r["base_mm"][0]
        info = {"made": True, "files": list(FILES), **r, "words_on_the_base": "words" in stand.parts, "note": (
            f"Saved a display stand made to measure for this print at {100 * scale:.0f}% size (stand.3mf, and as STLs). It goes up "
            f"inside the rib cage and holds it by {r['held_by']}. "
            + ("The spine leans on the post. " if r["spine_leans_on_the_post"] else
               "The print may settle a few degrees forward on it. " if stand.tipped > 1.0 else "")
            + f"The arm prints lying on its back, without supports. It is {long:.0f} mm long, and the base is {side:.0f} mm square"
            + (", which is more than many printers' beds hold: lay it corner to corner, or cut it in your slicer and glue it. "
               if max(long, side) > LONG_MM else ". ")
            + "If you change the print's size in your slicer, change the stand by the same percentage.")}
    report["stand"] = info
    new, told = out / f"report-{uuid.uuid4().hex}.json", True       # the one that is there stays whole until this one is
    try:
        with open(new, "x") as f:
            json.dump(report, f, indent=2, default=float)
        os.replace(new, out / "report.json")
    except OSError:
        tlog.logger.exception("report.json couldn't be written again")
        told = False
    finally:
        with suppress(OSError):
            new.unlink(missing_ok=True)
    log(("" if info["made"] else "Warning: ") + info["note"])
    if not told:
        log("Warning: report.json says nothing about the display stand: it couldn't be written again.")


def _write(stand, out):
    """The stand's files: each part the way it prints, and both beside each other in the 3MF."""
    arm, base, lettering = _lying(stand.parts["arm"]), stand.parts["base"], stand.parts.get("words")
    arm.export(str(out / "stand_arm.stl"))
    (trimesh.util.concatenate([base, lettering]) if lettering is not None else base).export(str(out / "stand_base.stl"))
    wide, side = arm.extents[0], base.extents[0]
    # in the middle of a small bed, or, when they are too large for that, from just inside its front left corner
    left = max(threemf.BED_CENTER[0] - 0.5 * (wide + side + 8.0), 5.0)
    middle = max(threemf.BED_CENTER[1], 0.5 * max(arm.extents[1], side) + 5.0)
    threemf.save_objects_3mf([
        ("Stand arm", (left + 0.5 * wide, middle), [("Arm", arm, STAND_COLOR, 1)]),
        ("Stand base", (left + wide + 8.0 + 0.5 * side, middle),
         [("Base", base, STAND_COLOR, 1)] + ([("Words", lettering, WORDS_COLOR, 2)] if lettering is not None else []))],
        str(out / "stand.3mf"), "Display stand")
