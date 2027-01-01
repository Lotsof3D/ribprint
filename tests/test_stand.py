"""Checks the display stand (ribprint/stand.py) on a made-up rib cage: it holds the print by its top pair of ribs
and touches no other rib, the model's own files stay the same, what was typed for its base stays out of the
report and the log, and a model it can't hold gets none, with the reason in plain words.
Run:  python tests/test_stand.py"""
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import make_phantom_cage as C  # noqa: E402
import make_phantom_real as R  # noqa: E402
from ribprint import mesh, scan_io, stand, threemf, tlog  # noqa: E402
from ribprint import segment as seg  # noqa: E402
from ribprint.app import server as srv  # noqa: E402
from ribprint.app.session import NO_EDIT, Session  # noqa: E402

LABELS, SPACING, RIB = C.build()
PARTS = (("bone", 1), ("cartilage", 2), ("discs", 3), ("canal", 7), ("calcium", 4), ("metal", 5))


def places(shape):
    """Where each voxel is in the body (mm, as in make_phantom_real.py; the middle of the body is in the middle)."""
    z, y, x = (np.arange(n) * s + a for n, s, a in zip(shape, SPACING, (0.0, -116.0, 1.0 - shape[2])))
    return z[:, None, None], y[None, :, None], x[None, None, :]


Z, Y, X = places(LABELS.shape)


def prints(labels, scale, body=1.0):
    """The parts and the one-color model an export makes of these labels. body: the body's size, 1 for the grown-up they show."""
    return mesh.print_meshes({n: labels == k for n, k in PARTS}, tuple(s * body for s in SPACING), scale)


def only(keep):
    return np.where(keep, LABELS, 0).astype(np.uint8)


def session(labels):
    s = Session()
    s.scan = scan_io.Scan(np.zeros(labels.shape, np.float32), SPACING, (0, 0, 0))
    s.auto, s.edits = labels.copy(), np.full_like(labels, NO_EDIT)
    s.z_range, s.settings = (0, labels.shape[0]), seg.Settings()
    return s


def export(s, folder, **kw):
    s.export(folder, **kw)
    while s.job["busy"]:
        time.sleep(0.05)
    assert not s.job["error"], s.job["log"]
    return Path(s.last_export_dir), s.last_report


def saved(labels, scale, words, folder, log=lambda *_: None):
    """What came of a stand that is saved beside a model whose report.json is there already."""
    report = {"scale": scale}
    stand.save(*prints(labels, scale), scale, words, folder, report, log=log)
    assert json.loads(Path(folder, "report.json").read_text(encoding="utf-8")) == report and report["scale"] == scale
    return report["stand"]


def refusal(fn):
    try:
        fn()
    except stand.NoStand as e:
        return e
    raise AssertionError("a stand was made")


def away(surface, points, count=150_000):
    """How far each point is from a closed surface, minus when inside it: measured on the finished surface (points spread
    over it closely), not with the module's own formulas."""
    at, face = trimesh.sample.sample_surface(surface, count, seed=0)
    d, i = cKDTree(at).query(points, k=8)
    out = np.einsum("ijk,ijk->ij", points[:, None] - at[i], surface.face_normals[face[i]])
    faced = np.argmax(np.abs(out) / np.maximum(d, 1e-9), axis=1)          # beside an edge, the side that faces the point tells
    return np.where(out[np.arange(len(out)), faced] < 0, -d[:, 0], d[:, 0])


def room(surface, points):
    """How far each point is from the nearest triangle, minus when behind it: exact, where tenths of a mm count, and slower."""
    corners, out = surface.triangles, []
    for p in points:
        way = p - trimesh.triangles.closest_point(corners, np.broadcast_to(p, (len(corners), 3)))
        far = np.linalg.norm(way, axis=1)
        out.append(np.copysign(far.min(), way[far.argmin()] @ surface.face_normals[far.argmin()]))
    return np.array(out)


def distances(r, labels, rib, placed, scale, body=1.0):
    """How close the finished arm comes to each rib (its number in `rib`, 1 to 12 left and 101 to 112 right) and to the rest
    of the print, but for the spine behind the post. Which rib is which comes from the labels, not from stand.py."""
    at = np.argwhere(labels > 0)
    which = np.where(labels == 1, rib, 0)[tuple(at.T)]
    at = (at * SPACING)[:, ::-1] * body
    lo, hi = mesh.assembly_bounds(placed)
    ribs = cKDTree((at - (at.min(0) + at.max(0)) / 2) * scale + (0, 0, (hi[2] - lo[2]) / 2))      # as the print is placed
    out = {}
    for name, part in placed.items():
        v = np.asarray(part.vertices)
        of = which[ribs.query(v)[1]] if name in ("bone", "spine") else np.zeros(len(v), int)
        front = v[:, 1] < v[:, 1].max() - 90 * scale * body
        d = away(r.parts["arm"], v @ r.turn.T + r.shift)
        for i in np.unique(of):
            if i > 0:
                out[int(i)] = min(d[of == i].min(), out.get(int(i), np.inf))
            elif name != "spine" and (front & (of == 0)).any():
                out[f"{name}, no rib"] = d[front & (of == 0)].min()
    return out


def body(labels, rib=RIB, scale=0.55, size=1.0, held=(1, 101)):
    """The stand for a body: it touches these ribs and nothing else."""
    placed, single = prints(labels, scale, size)
    r = stand.make(placed, single, scale)
    gap, grow = distances(r, labels, rib, placed, scale, size), scale / 0.55 * min(1.0, 1.25 * size)
    assert max(gap.pop(k) for k in held) < 0.9 * grow and min(gap.values()) > 0.9 * grow, sorted(gap.items(), key=lambda g: g[1])[:4]
    return r


def heavier():
    """The made-up body with its weight farther back, as people's is, so that the spine leans on the post. And its ribs."""
    back = Y - R.spine_y(Z)
    more = (np.abs(X) < 30) & (back > 20) & (back < 60) & (Z > 12) & (Z < 335) & ((back < 26) | (np.abs(X) % 8 < 4))
    return np.where(more, 1, LABELS), np.where(more, 0, RIB)


def farthest_off(part, shape, sizes):
    """How far the surface of a part of the stand gets from the formula it was cut from (mm)."""
    return np.abs(shape(sizes, *trimesh.sample.sample_surface(part, 200_000, seed=0)[0].T)).max()


def prints_without_supports(part):
    """Whether next to nothing of it leans out by more than 50 degrees from upright higher than the third layer (the first ones
    are about as high as the surface's triangles). part: as it lies on the bed."""
    out = (part.face_normals[:, 2] < -np.sin(np.radians(50.0))) & (part.triangles[:, :, 2].max(axis=1) > 0.6)
    return part.area_faces[out].sum() < 0.0015 * part.area


def sticks_out(sizes, layer=0.5, square=0.15):
    """How far any layer of the arm, lying on its back, reaches out beyond the one 0.5 mm below it (mm). What leans out by 45
    degrees or less gives 0.6 at most: four squares. This sees a narrow lip too, which is next to nothing of the whole surface."""
    x = np.arange(-sizes.end[1] - 1.0, sizes.end[0] + 1.0, square)[:, None]
    z = np.arange(sizes.under - 1.0, max(h for h, _, _ in sizes.shelf) + 0.2 * sizes.size + 3.0, square)
    solid = [stand._arm(sizes, x, -up, z) < 0 for up in np.arange(0.1, sizes.depth, layer)]
    return square * max(ndi.distance_transform_cdt(~below, "chessboard")[above].max(initial=0) for below, above in zip(solid, solid[1:]))


def test_which_rib_is_the_top_one():
    """Seen from below, going out from the middle: the rib met first in most of the rows, and not a side of a vertebra that is
    met before it in some of them, or that it runs on into. Its cartilage counts: the next rib never passes for the top one."""
    low, bone, soft = np.full((16, 60), np.inf), np.zeros((16, 60), bool), np.zeros((16, 60), bool)

    def put(rows, cols, height, what=bone):
        low[rows, cols], what[rows, cols] = height, True
    every, first, second = slice(None), slice(30, 40), slice(46, 56)
    put(every, first, 100.0)
    put(every, second, 80.0)
    top = np.zeros_like(bone)
    top[every, first] = True

    def found():
        return stand._first_rib(low, bone, soft, 6, 20, 2.0, 5.0)
    assert (found() == top).all()
    put(slice(0, 9), slice(10, 24), 90.0)                       # met first in more than half of the rows, but not there in 60%
    assert (found() == top).all()
    put(slice(9, 16), slice(8, 14), 100.0)                      # joined to it by the last row
    put(15, slice(8, 40), 100.0)
    top[15, 8:40] = True
    assert (found() == top).all()
    bone[every, first], soft[every, first] = False, True        # and all of it cartilage but for that
    assert (found() == top).all()
    for a, none in ((low, np.inf), (bone, False), (soft, False)):           # only without it, the next one is the top one
        a[every, first] = a[9:, :30] = none
    top[:], top[every, second] = False, True
    assert (found() == top).all()
    put(every, first, 100.0)
    put(slice(0, 3), slice(40, 46), 99.0)                       # where they nearly touch, none of the first one is lost
    put(slice(3, 6), slice(46, 49), 98.0)
    assert found()[every, first].all()


def test_the_arm_prints_as_it_was_tried():
    """On arms as steep and uneven as some chests need too: the files hold the very shape that the print is let down on, which is
    a formula (cut from it too coarsely, an arm came out 1.3 mm thicker where two walls meet), and it prints on its back
    without supports."""
    for size, deep, under, end, slope, high, middle, edges in (
            (18.0, 16.5, 211.0, 45.0, 1.2, (251.0, 242.0), (248.5, 0.2, 0.5), (((20.0, -1.5), (37.0, 0.75)), ((14.0, -1.5), (40.0, 0.75)))),
            (18.0, 16.0, 200.0, 39.0, 0.65, (221.0, 227.0), (232.0, -0.1, 0.65), (((30.0, 0.2), (34.0, 0.75)), ((25.5, -0.5), (34.0, 0.7)))),
            (24.0, 24.0, 407.0, 70.0, 0.4, (435.0, 432.0), (442.0, 0.0, 0.25), (((47.5, -0.4), (54.0, 0.15)), ((48.5, -0.4), (56.0, 0.3)))),
            # with the inner ends of the arms free above the slanted edge at the back
            (18.0, 16.0, 200.0, 50.0, 0.65, (230.0, 229.0), (232.0, 0.0, 0.65), (((38.0, 1.5), (32.0, 0.75)), ((38.0, 1.5), (32.0, 0.75))))):
        back, front = np.linspace(-0.5 * deep, 0.0, 20), np.linspace(-deep, -0.5 * deep, 20)
        walls = [[stand._under_edge(y, p + q * y) for y, (p, q) in zip((back, front), side)] for side in edges]        # beside ribs that run like this
        for (y, (p, q)), (a, b) in zip([w for side in edges for w in zip((back, front), side)], [w for side in walls for w in side]):
            assert (a + b * y <= p + q * y + 1e-6).all() and np.isclose(a + b * y, p + q * y, atol=1e-6).any() and abs(b) < 1.000001
        for cut in (0.25, 0.14):
            f = SimpleNamespace(size=size, depth=deep, cut=cut * size, foot=3.3, under=under, end=(end, end), sides=walls,
                                shelf=[(h, 0.0, slope) for h in high], middle=middle)
            arm = stand._solid(lambda *p: stand._arm(f, *p), *stand._arm_lines(f))
            assert arm.is_watertight and arm.body_count == 1 and farthest_off(arm, stand._arm, f) < 0.35, (size, cut)
            assert prints_without_supports(stand._lying(arm)) and (cut < 0.2 or sticks_out(f) < 0.7), (size, cut)
            # from one end to the other the front is flat, with no groove where an arm meets the middle
            x = np.linspace(-end + 0.2 * size, end - 0.2 * size, 400)
            assert np.allclose(stand._arm(f, x, -deep, under + 0.3 * size), 0.0, atol=0.05), (size, cut)


def test_it_holds_the_print_by_its_top_ribs_only():
    """At every size: the arm touches the first rib on each side and keeps clear of every other rib, the
    breastbone and the cartilage."""
    for scale in (0.4, 0.55, 1.0):
        grow = scale / 0.55
        placed, single = prints(LABELS, scale)
        r = stand.make(placed, single, scale, "Rib cage model 1")
        arm, base, words = (r.parts[k] for k in ("arm", "base", "words"))
        assert all(m.is_watertight and m.is_winding_consistent and m.volume > 0 for m in r.parts.values())
        assert arm.body_count == base.body_count == 1
        assert farthest_off(arm, stand._arm, r.sizes) < 0.35 and farthest_off(base, stand._base, r.sizes) < 0.35
        gap = distances(r, LABELS, RIB, placed, scale)
        assert max(gap.pop(1), gap.pop(101)) < 0.8 * grow, gap
        assert len(gap) >= 22 and min(gap.values()) > 1.2 * grow, sorted(gap.items(), key=lambda g: g[1])[:4]

        # no part of the print is inside the stand, in either of the files it can be printed from
        for m in (*placed.values(), single):
            v = np.asarray(m.vertices) @ r.turn.T + r.shift
            assert away(arm, v).min() > -0.05 and away(base, v).min() > 3.0
        # the post goes into its pocket with a little room all round
        foot, f = np.asarray(arm.vertices), r.sizes
        assert f.thick - f.pocket < foot[:, 2].min() < f.thick - f.pocket + 0.5
        foot = foot[(foot[:, 2] > f.foot + 0.2 * f.size) & (foot[:, 2] < f.thick - 1.0)]          # above its rounded lower edge
        pocket, (x, y, z) = base.copy(), base.triangles_center.T
        pocket.update_faces((np.abs(x) < 0.6 * f.size) & (np.abs(y + 0.5 * f.depth) < 0.6 * f.depth) & (z > 1.0))
        free = room(pocket, foot)
        assert 0.08 < free.min() and abs(np.median(free) - 0.15) < 0.02 and free.max() < 0.22, (free.min(), free.max())
        # it stands by itself: see test_the_words_are_in_front for how far forward the base is
        side, middle = base.extents[0], r.turn @ single.center_mass + r.shift
        assert abs(middle[0]) < 0.05 * side and side > 0.6 * middle[2]
        # the words are on the front edge, in the base's own height
        assert np.isclose(words.bounds[0, 1], base.bounds[0, 1] - 0.8, atol=0.1), (words.bounds, base.bounds)
        assert words.bounds[0, 2] > 1.0 and words.bounds[1, 2] < base.bounds[1, 2] - 1.0
        # large, and in the middle but for the room that a letter leaves beside itself
        assert 0.4 * side < words.extents[0] < 0.85 * side and abs(words.bounds[:, 0].mean()) < 0.6, (side, words.bounds)

        # the arm prints on its back, which is all flat on the bed
        flat = stand._lying(arm)
        on_bed = flat.area_faces[(flat.face_normals[:, 2] < -0.95) & (flat.triangles_center[:, 2] < 0.05)].sum() / flat.area
        assert on_bed > 0.2 and prints_without_supports(flat) and prints_without_supports(base), on_bed
        assert np.allclose(flat.extents, r.report["arm_mm"], atol=0.06)


def test_the_words_are_in_front():
    """The words are on the side the chest is on, and that looks like the front: more of the base is in front of the post than
    behind it. Right under the balance point, the base had the chest hanging out over the words, as if they were on the back.
    But the print still stands well, a small one too: its balance point is over the middle half of the base."""
    for labels, scale in ((LABELS, 0.55), (heavier()[0], 0.25)):
        placed, single = prints(labels, scale)
        r = stand.make(placed, single, scale, "Front")
        base, words, post = r.parts["base"].bounds[:, 1], r.parts["words"].bounds[:, 1].mean(), (-r.sizes.depth, 0.0)
        chest, spine = ((np.asarray(placed[n].vertices) @ r.turn.T + r.shift)[:, 1].mean() for n in ("cartilage", "spine"))
        assert abs(words - base[0]) < 1.0 and chest < post[0] < post[1] < spine, (words, base, chest, spine)
        assert post[0] - base[0] > 1.3 * (base[1] - post[1]), (base, post)
        for m in (single, trimesh.util.concatenate(list(placed.values()))):
            assert abs((r.turn @ m.center_mass + r.shift)[1] - base.mean()) < 0.27 * np.ptp(base), base


def test_it_rests_on_the_whole_surface():
    """An edge of the stand can go in between the corners of the print's triangles, which are large when the slices are thick
    or the print is. Where the print comes to rest, no part of a triangle is deeper in the stand than the check allows."""
    labels, spacing, _ = C.build(3.0)
    of, _ = ndi.label(labels, np.ones((3, 3, 3)))                                    # the lowest vertebrae are loose: nothing holds them
    labels = np.where(of == np.argmax(np.bincount(of[labels > 0])), labels, 0)
    for scale in (0.55, 1.0):
        placed, single = mesh.print_meshes({n: labels == k for n, k in PARTS}, spacing, scale)
        settle, came = stand._settle, []

        def watched(f, points, balance, *a):
            came.append((f, balance, settle(f, points, balance, *a)))
            return came[-1][2]
        stand._settle = watched
        try:
            r = stand.make(placed, single, scale)
        finally:
            stand._settle = settle
        points = np.concatenate([trimesh.sample.sample_surface(placed[n], 700_000, seed=0)[0] for n in ("bone", "spine")])
        points = points @ r.turn.T + r.shift
        points = points[stand._arm(r.sizes, *points.T) < 3.0]
        came, deepest = [c for c in came if c[0] is r.sizes][-6:], []                # the ones of the print made from these parts
        for f, balance, rest in came:
            if rest is not None:
                turn, shift, _ = rest
                deepest.append(stand._arm(f, *((points - balance) @ turn.T + balance + shift).T).min())
        assert len(deepest) >= 4 and len(points) > 5000 and min(deepest) > -0.1 * scale / 0.55, (scale, deepest)


def test_other_bodies_and_other_things_in_the_model():
    """It is the first ribs that are found with shoulders and arms kept in the model, and in a small child, where the app
    counts them as spine. Specks and crumbs that fall off the print change nothing, and something larger in front of the
    spine is no part of the spine."""
    def ball(labels, z, before, wide, label):
        """something loose, `before` mm in front of the spine"""
        front = Y[(LABELS[int(z / 2)] == 1)[None].any(axis=(0, 2))[None, :, None] & (Y > 0)].min()
        return np.where((X ** 2 + (Y - front + before + wide / 2) ** 2 + (Z - z) ** 2 < (wide / 2) ** 2) & (labels == 0), label, labels)

    more = ((0, 0), (0, 0), (60, 60))
    wide, rib = np.pad(LABELS, more), np.pad(RIB, more)
    z, y, x = places(wide.shape)
    x = np.abs(x)
    shoulder = (((x - 205) ** 2 + (y - 10) ** 2 + (z - 318) ** 2 < 22 ** 2) | ((np.abs(y - 60) < 4) & (x > 75) & (x < 205) & (z > 200) & (z < 325))
                | ((np.hypot(x - 208 - 0.12 * (318 - z), y - 15) < 12) & (z < 318)))
    body(np.where(shoulder & (wide == 0), 1, wide), rib)

    plain = body(LABELS)
    assert not plain.report["spine_leans_on_the_post"] and plain.tipped > 1.0
    # 0.5 ml of bone, which the stand doesn't go round, and two surgical clips. The one in front of the chest is too small for
    # the one-color surface, so the parts lie elsewhere on the bed than that does
    crumb, more = ball(LABELS, 110, 4, 10.0, 1), ((0, 0), (20, 0), (0, 0))
    clips = np.pad(ball(crumb, 150, 20, 3.0, 5), more)
    clips[50:52, 2:4, 75] = 5
    placed, single = prints(clips, 0.55)
    assert single.bounds[0, 1] - placed["bone"].bounds[0, 1] < -8.0
    r = body(clips, np.pad(np.where(crumb != LABELS, 99, RIB), more), held=(1, 101, 99))
    assert np.allclose(r.report["arm_mm"], plain.report["arm_mm"], atol=1.1) and abs(r.report["print_tipped_deg"] - plain.report["print_tipped_deg"]) < 0.3
    why = refusal(lambda: stand.make(*prints(ball(LABELS, 150, 4, 15.4, 1), 0.55), 0.55))
    assert "too little clear space in front of the spine" in str(why), why

    (heavy, rib), settle, came = heavier(), stand._settle, []

    def watched(*a):
        came.append((a[-1], settle(*a)))
        return came[-1][1]
    stand._settle = watched
    try:
        r = body(heavy, rib)
    finally:
        stand._settle = settle
    assert r.report["spine_leans_on_the_post"] and r.tipped < 0.5
    # either print of it, solid or hollow, was let down straight and turned each way, by less where 4 degrees isn't possible
    def landed():
        return [round(float(np.degrees(yaw))) for yaw, rest in came if rest is not None][-12:]
    assert np.sign(landed()).tolist() == [0, 1, -1] * 4 and any(rest is None for _, rest in came), came
    stand._settle = lambda *a: came.append((a[-1], settle(*a) if abs(a[-1]) < 0.02 else None)) or came[-1][1]
    try:
        body(heavy, rib)
    finally:
        stand._settle = settle
    assert landed() == [0, 1, -1] * 4, came
    # a small child. Put on turned, this one starts from one side of the room it has, which is no reason to refuse it
    body(heavy, rib, scale=1.0, size=0.5)


def test_a_model_that_goes_up_into_the_neck():
    """The post goes up behind the voice box and under a neck that leans forward, to the same first ribs. When only a lower place
    to begin finds one, arms on the same ribs that reach deeper are taken, but no poor hold and no other ribs."""
    for lean, low, before, joined in ((25, 340, 34, False), (40, 355, 38, True)):       # the voice box loose, and joined to the neck
        labels, rib = (np.pad(a, ((0, 40), (0, 0), (0, 0))) for a in heavier())
        z, y, x = places(labels.shape)
        y = y - R.spine_y(R.Z_T1) + np.clip(z - R.Z_T1, 0, None) * np.tan(np.radians(lean))
        neck = (z > R.Z_T1) & (x ** 2 + y ** 2 < 12 ** 2)
        box = (np.abs(np.hypot(x, y + before) - 10) < 2) & (z > low) & (z < low + 60)
        if joined:
            box |= (np.abs(x) < 4) & (y < 0) & (y > -before) & (z > low + 30)
        labels = np.where((neck | box) & (labels == 0), 1, labels)
        r = body(labels, rib)
        assert r.report["spine_leans_on_the_post"] and r.sizes.depth == r.sizes.size and abs(r.report["print_tipped_deg"]) < 3.0, r.report

    held = SimpleNamespace(names=["bone"], parts=[(np.array([[0.0, 0.0, 130.0]]),)], balance=np.array([0.0, 0.0, 30.0]), as_if=0.55)
    fitted = stand._fit

    def taken(*fits):
        """What is taken of the stands that come out lower and lower (over, depth, height; None for a refusal, and so are the rest)."""
        begun = []

        def fit(held, size, cut, thick, side, top):
            begun.append(top)
            if len(begun) > len(fits) or not fits[len(begun) - 1]:
                raise stand.NoStand("none here")
            over, depth, height = fits[len(begun) - 1]
            return SimpleNamespace(sizes=SimpleNamespace(over=over, depth=depth), top=height, number=len(begun))
        stand._fit = fit
        try:
            r = stand._under_a_neck(held, 18.0, (18.0, 0.0))
        finally:
            stand._fit = fitted
        assert max(begun) < 100.0 and (np.diff(begun) < 0).all()
        return r and r.number, begun
    none, begun = taken()
    assert none is None and min(begun) == 50.0 and np.diff(begun).min() > -11.0, begun
    good, shallow, deeper = (8.0, 18.0, 70.0), (8.0, 10.0, 70.0), (8.0, 14.0, 68.0)
    for fits, number in (((None, good), 2), (((4.0, 18.0, 70.0), good), 2), ((shallow, deeper, good), 3), ((shallow, None, good), 1),
                         ((shallow, shallow, good), 1), ((shallow, (8.0, 18.0, 58.0)), 1)):
        assert taken(*fits)[0] == number, fits


def test_a_stand_that_would_miss_is_never_made():
    """The last check stands alone: arms that reach the next rib, that sit too low on one side, or so high that the print
    wouldn't go on, are refused there, whatever went wrong before it. So are a rib that only one of the two ways to print
    the model has, cartilage that would carry the print, and a sum that couldn't be worked out. A disc or the filled spinal
    canal carries it no more than cartilage does."""
    placed, single = prints(LABELS, 0.55)
    fitted = stand._arms

    def spoiled(change):
        def arms(*a):
            f = fitted(*a)
            change(f)
            return f
        return arms
    for change in (lambda f: f.end.__setitem__(slice(None), [e + 14.0 for e in f.end]),
                   lambda f: f.shelf.__setitem__(0, (f.shelf[0][0] - 6.0, *f.shelf[0][1:])),
                   lambda f: f.shelf.__setitem__(slice(None), [(a + 3.0, b, c) for a, b, c in f.shelf]),
                   lambda f: f.sides.__setitem__(slice(None), [[(p - 6.0, q) for p, q in side] for side in f.sides])):       # room to slide
        stand._arms = spoiled(change)
        try:
            assert "the print would" in str(refusal(lambda: stand.make(placed, single, 0.55)))
        finally:
            stand._arms = fitted

    other = prints(np.where((RIB == 1) & (Y > -20), 0, LABELS), 0.55)
    for both in ((other[0], single), (placed, other[1])):
        assert "the print would" in str(refusal(lambda: stand.make(*both, 0.55)))

    # first ribs that go on into cartilage over the arms: bone carries the print. With too little of it, the next ribs aren't
    # taken for the top ones, and nothing is looked for lower down
    def gristle_from(x, label):
        return prints(np.where(np.isin(RIB, (1, 101)) & (np.abs(X) > x), label, LABELS), 0.55)
    lower, stand._under_a_neck = stand._under_a_neck, None
    try:
        for x, label in ((49, 2), (43, 2), (49, 3), (49, 7)):
            assert "too little bone to hold under the top ribs" in str(refusal(lambda: stand.make(*gristle_from(x, label), 0.55))), (x, label)
    finally:
        stand._under_a_neck = lower
    for part, label in (("cartilage", 2), ("discs", 3), ("spinal_canal", 7)):
        gristle = gristle_from(60, label)
        r = stand.make(*gristle, 0.55)
        v = np.asarray(gristle[0][part].vertices)
        over = v[(np.abs(v[:, 0]) > 60 * 0.55) & (v[:, 2] > v[:, 2].max() - 25)] @ r.turn.T + r.shift
        assert 0.6 < away(r.parts["arm"], over).min() < 4.0, part
    checked = stand._rests
    try:
        stand._rests = lambda f, points, joined, soft, *a: checked(f, points, joined, np.ones_like(soft), *a)
        assert "something other than its top pair of ribs" in str(refusal(lambda: stand.make(placed, single, 0.55)))
    finally:
        stand._rests = checked

    # ribs that are found on the way to a place with too little room count as found too
    x, y = np.meshgrid(np.r_[-50:-12, 28:50] + 0.5, np.r_[-9:9] + 0.5)
    v = np.concatenate([np.stack([x.ravel(), y.ravel(), np.full(x.size, 40.0)], 1), [[9.5, 5.5, -10.0]]])
    held = SimpleNamespace(names=["bone"], least=25.0, found=False)
    why = refusal(lambda: stand._pose([v], [np.ones(len(v), bool)], held, 18.0, 0.55))
    assert "too little clear space" in str(why) and held.found, why

    # the solver gives up, at once or part way down
    working = stand.linprog
    for good in (0, 3):
        left = [good]

        def gives_up(cost, **kw):
            left[0] -= len(cost) == 12                          # one of the let-down's sums, not of the fit's
            return working(cost, **kw) if left[0] >= 0 else SimpleNamespace(status=4, x=None)
        try:
            stand.linprog = gives_up
            assert "wouldn't stay put" in str(refusal(lambda: stand.make(placed, single, 0.55)))
        finally:
            stand.linprog = working


def test_model_files_are_the_same_with_a_stand():
    """Asked for in the app, a stand is saved beside the model, whose own files don't change by a byte. What was
    typed for the base is in the stand's shape only: no file, report or log holds it."""
    typed = "Griselda Quuxley ribs"         # long words: among the letters of the viewer's packed parts a short one can turn up by chance
    s = session(LABELS)
    with tempfile.TemporaryDirectory() as tmp:
        tlog.setup(folder=os.path.join(tmp, "log"))
        plain_dir, plain = export(s, tmp, scale=0.55)
        with_dir, rep = export(s, tmp, scale=0.55, stand=typed)
        info = rep["stand"]
        assert info["made"] and info["words_on_the_base"] and info["made_for_print_size_percent"] == 55.0, info
        assert info["note"] in s.job["log"] and s.job["result"]["stand"] == info and "stand" not in plain
        assert {f.name for f in with_dir.iterdir()} - {f.name for f in plain_dir.iterdir()} == set(info["files"]) == set(stand.FILES)

        def content(path):
            if path.suffix == ".html":                          # its packed parts start with the time they were packed
                return re.sub(rb'"H4sI.{10}', b'"H4sI', path.read_bytes())
            if path.suffix != ".3mf":
                return path.read_bytes()
            with zipfile.ZipFile(path) as z:
                return b"".join(n.encode() + z.read(n) for n in z.namelist())
        for f in plain_dir.iterdir():
            if f.name != "report.json":
                assert content(f) == content(with_dir / f.name), f.name
        told = json.loads((with_dir / "report.json").read_text(encoding="utf-8"))
        assert told.pop("stand") == info
        assert told.keys() == json.loads((plain_dir / "report.json").read_text(encoding="utf-8")).keys()
        for text in [content(f) for f in with_dir.iterdir()] + [tlog.report_text("").encode(), "".join(s.job["log"]).encode()]:
            assert b"Griselda" not in text and b"Quuxley" not in text

        # the page asks for it with a real "checked" only, and words that can't be made are said at once, before any work
        app = srv.App()
        app.session = s
        httpd, url = srv.start(app, 0)
        try:
            def post(**body):
                req = urllib.request.Request(url.split("/?")[0] + "/api/export", data=json.dumps({"folder": tmp, "scale": 0.55, **body}).encode(),
                                             headers={"X-Ribprint-Key": app.token, "Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=30).read()
                while s.job["busy"]:
                    time.sleep(0.05)
                return s.last_report.get("stand")
            assert post(stand="true", stand_words="x") is None and post(stand=False, stand_words="x") is None
            info = post(stand=True)
            assert info["made"] and not info["words_on_the_base"], info
            folders = len(os.listdir(tmp))
            try:
                post(stand=True, stand_words="Quuxley \u6f22")
                raise AssertionError("made letters it can't make")
            except urllib.error.HTTPError as e:
                code, said = e.code, json.loads(e.read())["error"]
            assert code == 400 and said == "No display stand can be made: the words for the base have letters that can't be made here: \u6f22.", said
            assert len(os.listdir(tmp)) == folders and not s.job["busy"]
            assert "Quuxley" not in tlog.report_text("") and "\u6f22" not in tlog.report_text("")
        finally:
            httpd.shutdown()
            tlog.closed_normally()
    page, js = ((srv.WEB / n).read_text(encoding="utf-8") for n in ("app.html", "app.js"))
    assert '<input type="checkbox" id="makeStand" aria-describedby="standHint">' in page          # no "checked"
    assert 'stand: $("#makeStand").checked' in js and "res.stand.note" in js


def test_files():
    """stand.3mf holds two objects side by side on the bed, however small that is, the words as a part of their own on the
    second filament. The STLs are the same shapes, lying the way they print."""
    with tempfile.TemporaryDirectory() as tmp:
        middle, threemf.BED_CENTER = threemf.BED_CENTER, (60.0, 60.0)
        try:
            info = saved(LABELS, 0.55, "Ribs", tmp)
        finally:
            threemf.BED_CENTER = middle
        assert sorted(os.listdir(tmp)) == sorted([*info["files"], "report.json"])
        core = "{%s}" % threemf.CORE_NS
        with zipfile.ZipFile(os.path.join(tmp, "stand.3mf")) as z:
            assert z.testzip() is None
            model, config = ET.fromstring(z.read("3D/3dmodel.model")), ET.fromstring(z.read("Metadata/model_settings.config"))
        objects = {o.get("id"): o for o in model.iter(core + "object")}
        assert [o.get("name") for o in objects.values()] == ["Arm", "Base", "Words", "Stand arm", "Stand base"]
        boxes, loaded = [], {}
        for item in model.iter(core + "item"):
            move = np.array(item.get("transform").split()[9:], float)
            parts = [objects[c.get("objectid")] for c in objects[item.get("objectid")].iter(core + "component")]
            v = []
            for o in parts:
                v.append(np.array([[p.get(k) for k in "xyz"] for p in o.iter(core + "vertex")], float))
                f = np.array([[t.get(k) for k in ("v1", "v2", "v3")] for t in o.iter(core + "triangle")], int)
                loaded[o.get("name")] = trimesh.Trimesh(v[-1], f, process=False)
            v = np.concatenate(v) + move
            boxes.append((v.min(0), v.max(0)))
        assert all(m.is_watertight and m.volume > 0 for m in loaded.values())
        assert np.allclose([lo[2] for lo, _ in boxes], 0, atol=1e-3)
        assert boxes[1][0][0] - boxes[0][1][0] > 5, boxes                       # apart on the bed
        assert min(lo[:2].min() for lo, _ in boxes) > 4                         # and not off its front or its left side
        named = {(p.get("id"), m.get("value")) for p in config.iter("part") for m in p if m.get("key") == "name"}
        assert named == {(i, o.get("name")) for i, o in objects.items() if o.find(core + "mesh") is not None}
        filament = {p.get("id"): next(m.get("value") for m in p if m.get("key") == "extruder") for p in config.iter("part")}
        assert [filament[i] for i, o in objects.items() if i in filament] == ["1", "1", "2"]
        arm, base = (trimesh.load_mesh(os.path.join(tmp, n)) for n in ("stand_arm.stl", "stand_base.stl"))
        assert np.isclose(arm.volume, loaded["Arm"].volume, rtol=1e-4) and np.allclose(arm.extents, info["arm_mm"], atol=0.06)
        assert np.isclose(base.volume, loaded["Base"].volume + loaded["Words"].volume, rtol=1e-4) and abs(base.bounds[0, 2]) < 0.01


def test_a_model_it_cant_hold_gets_none():
    """No stand rather than a poor one: said in plain words, with the model's own files saved as usual, and none
    of the stand's. The same when something breaks while it is made."""
    first = (LABELS == 2) & (Y < 0) & (Z > R.Z_T1 - 1.6 * R.LEVEL)          # the cartilage of the first ribs
    cases = {"no ribs in this model": only((LABELS == 2) & (Y < 18)),
             "no rib was found on both sides": only(X > -15),
             "wouldn't stay put": only(Z > R.Z_T1 - 2.5 * R.LEVEL),
             "top rib on the left isn't joined to the rest": only(~((RIB == 1) & (Y > 0) & (X < 52)) & ~(first & (X > 0)))}
    with tempfile.TemporaryDirectory() as tmp:
        for why, labels in cases.items():
            said = []
            info = saved(labels, 0.55, "Ribs", tmp, said.append)
            assert not info["made"] and why in info["note"], (why, info)
            assert info["note"].startswith("No display stand was made: ") and said == ["Warning: " + info["note"]]
            assert os.listdir(tmp) == ["report.json"]

    # nothing at all where the spine would be
    assert "no rib was found on both sides" in str(refusal(lambda: stand.make({"bone": trimesh.creation.box((50, 40, 180))}, None, 0.55)))

    def broken(*a, **kw):
        raise RuntimeError("no such thing")
    s = session(only(X > -15))
    making, writing = stand.make, threemf.save_objects_3mf
    with tempfile.TemporaryDirectory() as tmp:
        plain = {f.name for f in export(s, tmp, scale=0.4)[0].iterdir()}
        folder, rep = export(s, tmp, scale=0.4, stand="")
        assert not rep["stand"]["made"] and {f.name for f in folder.iterdir()} == plain
        try:
            stand.make = broken
            folder, rep = export(s, tmp, scale=0.4, stand="")
            assert "something went wrong" in rep["stand"]["note"] and {f.name for f in folder.iterdir()} == plain
        finally:
            stand.make = making

        def full(*a, **kw):
            raise OSError(28, "No space left on device", tmp)

        def last(objects, path, title):                         # after its STLs, and after all that is the model's own
            there.append({f.name for f in Path(path).parent.iterdir()})
            full()
        there, s, removing, replacing = [], session(LABELS), Path.unlink, os.replace
        threemf.save_objects_3mf = last
        try:
            folder, rep = export(s, tmp, scale=0.4, stand="")
            note = rep["stand"]["note"]
            assert "its files couldn't be saved" in note and "Don't use" not in note and tmp not in note, note
            files = {f.name for f in folder.iterdir()}
            assert there == [files | {"stand_arm.stl", "stand_base.stl"}] and files >= plain, there
            Path.unlink = lambda self, **kw: full() if self.name == "stand_arm.stl" else removing(self, **kw)
            info = saved(LABELS, 0.4, "", tmp)
            assert not info["made"] and "Don't use stand_arm.stl: not complete." in info["note"], info
            # no room to write report.json again: the one of the model stays, whole
            threemf.save_objects_3mf, Path.unlink, os.replace = writing, removing, full
            folder, rep = export(s, tmp, scale=0.4, stand="")
            told = json.loads((folder / "report.json").read_text(encoding="utf-8"))
            assert rep.pop("stand")["made"] and told == json.loads(json.dumps(rep, default=float)), told.keys()
            assert {f.name for f in folder.iterdir()} == files | set(stand.FILES)
            assert "Warning: report.json says nothing about the display stand: it couldn't be written again." in s.job["log"]
        finally:
            threemf.save_objects_3mf, Path.unlink, os.replace = writing, removing, replacing


def test_words():
    """The words are made as large as fits, over more lines when that helps, and closed. What can't be made or read
    is said, without repeating what was typed where it could be logged."""
    assert stand.check_words("  Rib\n cage   No. 1 ")[0] == "Rib cage No. 1" and stand.check_words(" ") == ("", None)
    for bad, why, typed in (("x " * 31, "too long (61 letters)", ""), ("a " + "x" * 31, "one that is too long (31 letters", ""), ("scan \u05e9\u05dc", "letters that can't be made here", "\u05e9 \u05dc"),
                            ("a\u0007b", "letters that can't be made here", "\u0007"), ("\u6f22 2026", "letters that can't be made here", "\u6f22")):
        e = refusal(lambda: stand.check_words(bad))
        assert why in str(e) and e.typed == typed and not (typed and typed in str(e)), (str(e), e.typed)

    def tall(words, wide=80.0, high=12.0):
        away, across, up = stand._lettering(words, wide, high)
        ink = away < 0
        assert ink.any() and not ink[[0, -1]].any() and not ink[:, [0, -1]].any()        # whole letters, nothing cut off
        r, c = np.nonzero(ink)
        assert np.ptp(across[c]) <= wide + 0.5 and np.ptp(up[r]) <= high + 0.5
        gaps = np.diff(np.flatnonzero(ink.any(1)))
        return np.ptp(up[r]), 1 + int((gaps > 1).sum())
    assert tall("HI")[1] == 1 and tall("HI")[0] > tall("HI THERE ALL OF YOU")[0]
    long = "THE RIB CAGE OF THE SKELETON AT OUR SCHOOL"
    assert tall(long)[1] == 2
    # the base is made wide enough for them to be read, however small the print
    assert stand._room_for("", 14.0) == 0 and stand._room_for("Ribs", 14.0) < 40 < stand._room_for(long, 14.0) < 110
    for words in (long, "W" * 30, "Ribs", "a " * 30):
        side = stand._room_for(words, 14.0)
        assert tall(words, 0.8 * side - 2.0, 0.66 * 14.0)[0] > 0.9 * stand.MIN_LETTER_MM * (0.7 if words.islower() else 1.0), words
    # seen from the front they are the right way round and the right way up: the foot of an L is at the bottom right
    v = stand._words(SimpleNamespace(side_mm=100.0, thick=18.0, base_y=0.0), "L").vertices
    foot, head = (v[np.abs(v[:, 2] - z) < 0.4, 0] for z in (v[:, 2].min(), v[:, 2].max()))
    assert foot.max() > head.max() + 1.0 and abs(foot.min() - head.min()) < 0.3, (foot.max(), head.max())


def test_command_line():
    """--stand takes the words, or none. They are checked before anything is read, and kept out of the log. The
    converter puts what came of it in report.json."""
    from ribprint import __main__ as cli, pipeline
    from ribprint.app import selftest
    asked, real = [], pipeline.convert
    with tempfile.TemporaryDirectory() as tmp:
        scan, argv = os.path.join(tmp, "scan"), sys.argv
        selftest.write_dicom(selftest.fake_chest(), scan)
        try:
            pipeline.convert = lambda *a, **kw: asked.append(kw["stand"])
            for more in ([], ["--stand"], ["--stand", "Zelda Quuxley"]):
                sys.argv = ["ribprint", scan, os.path.join(tmp, "none"), *more]
                cli.main()
            assert asked == [None, "", "Zelda Quuxley"], asked
            sys.argv = ["ribprint", scan, os.path.join(tmp, "none"), "--stand", "x" * 99]
            err, sys.stderr = sys.stderr, open(os.path.join(tmp, "said.txt"), "w+", encoding="utf-8")
            try:
                cli.main()
                raise AssertionError("took words that are too long")
            except SystemExit as e:
                sys.stderr.seek(0)
                assert e.code == 2 and "too long (99 letters)" in sys.stderr.read()
            finally:
                sys.stderr.close()
                sys.stderr = err
            assert len(asked) == 3 and "Zelda" not in tlog.report_text("")
        finally:
            sys.argv, pipeline.convert = argv, real
        said, out = [], os.path.join(tmp, "out")
        rep = real(scan, out, scale=0.55, stand="Ribs", make_viewer=False, log=said.append)       # four ribs: too few
        assert rep["stand"] == json.loads(Path(out, "report.json").read_text(encoding="utf-8"))["stand"]
        assert not rep["stand"]["made"] and "Warning: " + rep["stand"]["note"] in said
        assert not set(stand.FILES) & set(os.listdir(out)) and set(stand.FILES) < set(pipeline.OUTPUT_FILES)

        # stopped by hand while the stand is saved, or with nowhere left to write what came of it: the model stays, whole, and
        # nothing half made does
        def half_made(made, folder):
            Path(folder, "stand_arm.stl").write_text("half")
            raise KeyboardInterrupt

        def full(text):
            if "display stand" in text:
                raise OSError(28, "No space left on device")
        def stuck(self, **kw):
            if self.exists():
                raise PermissionError(13, "in use")
        model, making, writing, removing = sorted(os.listdir(out)), stand.make, stand._write, Path.unlink
        for n, (what, log, error, remove) in enumerate(((half_made, said.append, KeyboardInterrupt, removing), (half_made, said.append, KeyboardInterrupt, stuck),
                                                        (writing, full, OSError, removing))):
            stand.make, stand._write, Path.unlink = (lambda *a: None) if what is half_made else making, what, remove
            folder = os.path.join(tmp, f"out{n}")
            said.clear()
            try:
                real(scan, folder, scale=0.55, stand="Ribs", make_viewer=False, log=log)
                raise AssertionError("went on")
            except error:
                pass
            finally:
                stand.make, stand._write, Path.unlink = making, writing, removing
            assert sorted(set(os.listdir(folder)) - ({"stand_arm.stl"} if remove is stuck else set())) == model, os.listdir(folder)
            assert any("Don't use stand_arm.stl: not complete." in t for t in said) == (remove is stuck)       # what can't be taken away is named
            told = json.loads(Path(folder, "report.json").read_text(encoding="utf-8"))
            assert told.keys() == rep.keys() - (set() if what is writing else {"stand"})


if __name__ == "__main__":
    t0 = time.time()
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or name in sys.argv[1:]):
            t = time.time()
            fn()
            print(f"  {name} ({time.time() - t:.0f}s)", flush=True)
    print(f"Display stand test passed ({time.time() - t0:.0f}s)")
