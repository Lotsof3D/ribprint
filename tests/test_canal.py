"""Run directly with python tests/test_canal.py. Made-up bodies only: they are drawn from formulas, so
where their canal runs is known exactly."""
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ribprint import canal, stopping
from ribprint.canal import find_canal
from ribprint.segment import Settings, guessed, segment
from ribprint.stopping import Stopped, watch
import make_phantom_canal

EVERY = 30.          # mm from one vertebra to the next: 24 of its body, 6 of the disc on top


def body(tall=210., sacrum=0., spacing=(1.5, 1.2, 1.2), lean=0., askew=0., side=0., no_arch=(), no_roof=(), faded=(),
         hollow=(), hollow_sacrum=0., before=3., wall=260., marrow=110., slope=.8, bends=False, hips=False, over=0., half=70.):
    """A made-up spine, `tall` mm of it, with `over` mm of nothing on top. Heights are in mm from the bottom.
    sacrum: so much of it is a sacrum, which leans back; its canal narrows, and nerve holes lead out at both sides.
    lean: how far the sacrum leans to the side (degrees); askew: the whole body; side: how far the spine bends (mm).
    no_arch, no_roof: stretches where the arches, or only their backs, are missing; faded: where only specks of them
    are left. hollow: stretches where the bodies hold soft marrow, with a back wall too faint for the bone search.
    hollow_sacrum: so many mm of soft marrow in front of the sacrum's canal, and before: so many mm of bone in front of that;
    wall, marrow: how bright its back wall is (HU; 500: found by the bone search) and what lies in it. slope: how far
    the sacrum leans back for every mm down; bends: it bends back more and more.
    half: half the width of the picture (mm).
    Returns a dict: hu, bone, discs, taken, spacing, canal, and h, back, left: every voxel's height, and how far behind
    and to the left of the canal's middle it is (mm)."""
    dz, sy, sx = spacing
    h = (np.arange(int((tall+over)/dz))+.5)*dz
    down = np.maximum(0, sacrum-h)                                      # how far below the top of the sacrum
    course = lambda down: .75*slope*down + .03*np.maximum(0, down-35)**2 if bends else slope*down
    y = (np.arange(int((140+course(sacrum))/sy))+.5)*sy - (72 + 6*np.sin(h/45) + course(down))[:, None]
    x = (np.arange(int(2*half/sx))+.5)*sx - (half + np.tan(np.deg2rad(askew))*(h-tall/2) - np.tan(np.deg2rad(lean))*down
                                             + side*np.sin(np.pi*h/tall))[:, None]
    h, down, back, left = h[:, None, None], down[:, None, None], y[:, :, None], x[:, None]
    out, low, up = abs(left), h < sacrum, h < tall
    share = down/max(sacrum, 1)
    wide, deep = np.where(low, 15-9*share, 11.), np.where(low, 8-5*share, 8.)       # half the canal's width and depth
    inside = (np.hypot(left/wide, back/deep) < 1) & up
    ring = np.hypot(left/(wide+5), back/(deep+5)) < 1
    at = lambda stretches: np.any([(h >= a) & (h < b) for a, b in stretches] or [h < 0], axis=0)
    t = (h-sacrum) % EVERY
    # a vertebra: a body, and an arch with a process behind over the middle of its height, on two pedicles
    front = np.hypot(left/20, (back+deep+14)/15) < 1
    soft = (np.hypot(left/18, (back+deep+13)/14) < 1) & (t > 1.5) & (t < 22.5) & at(hollow)
    arch = ((ring & (back > -deep-3)) | ((out < 3) & (back > 0) & (back < deep+18))) & (t >= 4) & (t <= 20)
    arch &= ~at(no_arch) & ~(at(no_roof) & (back > -2)) & ~(at(faded) & (np.random.default_rng(2).random(ring.shape) > .15))
    pedicles = (out > 10) & (out < 18) & (back > -deep-12) & (back < 0) & (t >= 8) & (t <= 20) & ~at(no_arch)
    bone = (front & (t < 24) & ~soft) | arch | pedicles
    # the sacrum: one bone with a thick roof and an end plate; every 22 mm a nerve hole runs forward and out from the canal
    block = (out < 45) & (back > -deep-max(hollow_sacrum, 9)-before) & (back < deep*np.sqrt(np.maximum(0, 1-(left/(wide+5))**2)) + 5)
    holes = (np.hypot((down-14) % 22 - 6, back+.7*(out-wide)+3) < 5) & (out > wide-3) & (down > 8)
    soft = np.where(low, (out < 16) & (back > -deep-hollow_sacrum) & (back < -deep-.01) & (down > 3), soft) & up & ~inside
    bone = np.where(low, block & ~holes & ~soft & ~(at(no_roof) & (back > 0) & (out < wide+5)), bone) & up & ~inside
    shell = soft & ndi.binary_dilation(inside, np.ones((1, 3, 1)))          # the back wall of what is hollow
    if wall >= 500:
        bone |= shell
    if hips:
        bone |= (out > 47) & (out < 62) & (back > -45) & (back < 25) & (h < sacrum+35)
    discs = front & (t >= 24) & ~low & up & ~inside
    fat = (inside & (share > .4)) | (holes & low)
    hu = np.select([bone, discs, inside & (share <= .4), fat, shell & (share > .4), shell, soft],
                   [500, 90, 15, -80, wall, 260, np.where(low, marrow, 110)], 50).astype(np.float32)
    hu = ndi.gaussian_filter(hu, (0, .6/sy, .6/sx))
    hu += np.random.default_rng(1).normal(0, 20, hu.shape).astype(np.float32)
    return dict(hu=hu, bone=bone, discs=discs, taken=np.zeros(hu.shape, bool), spacing=spacing, canal=inside, h=h, back=back, left=left)


def drawn(p, more=False, less=False):
    """The same body with more bone, or less of it, where that isn't in the canal."""
    more, less = more & ~p["canal"] & ~p["discs"], less & p["bone"]
    return {**p, "bone": (p["bone"] | more) & ~less, "hu": np.select([more, less], [np.float32(600), np.float32(50)], p["hu"])}


def moved(p, back):
    """The same body with every slice moved back: so many mm at each height. (h, back and left are gone: draw first.)"""
    rows = np.rint(np.ravel(back)/p["spacing"][1]).astype(int)
    shape = len(rows), p["hu"].shape[1]+rows.max(), p["hu"].shape[2]
    out = dict(hu=np.random.default_rng(4).normal(50, 20, shape).astype(np.float32), spacing=p["spacing"],
               **{k: np.zeros(shape, bool) for k in ("bone", "discs", "taken", "canal")})
    for k in ("hu", "bone", "discs", "taken", "canal"):
        for new, old, r in zip(out[k], p[k], rows):
            new[r:r+len(old)] = old
    return out


def run(p, **changes):
    p = {**p, **changes}
    return find_canal(p["hu"], p["bone"], p["discs"], p["taken"], p["spacing"], guessed=p.get("guessed"))


def filled(p, wrong_mm2=25., size=1.):
    """Look for the canal, and check what always has to hold: nothing is filled outside it, no other tissue is painted
    over (but for bone that only an automatic fix put there: p["guessed"]), and every open stretch is named, but nothing
    else. size: the body's, next to an adult's.
    Returns (mask, info, how much of the canal is filled in every slice, NaN where there is none)."""
    given = {k: p[k].copy() for k in ("hu", "bone", "discs", "taken", "guessed") if k in p}
    mask, info = run(p)
    assert all(np.array_equal(p[k], v, equal_nan=k == "hu") for k, v in given.items()), "the input was changed"
    json.dumps(info, allow_nan=False)
    sure = p["bone"] & ~p["guessed"] if "guessed" in p else p["bone"]
    assert mask.dtype == bool and not mask[sure | p["discs"] | p["taken"]].any()
    dz, sy, sx = p["spacing"]
    near = 2*max(1, round(1.5*size/sy))+1
    wrong = (mask & ~ndi.maximum_filter(p["canal"], (1, near, near))).sum((1, 2))*sy*sx
    assert wrong.max() <= wrong_mm2*size**2, f"{wrong.max():.0f} mm2 filled outside the canal at {wrong.argmax()*dz:.0f} mm"
    there = p["canal"].any((1, 2))
    share = np.where(there, (mask & p["canal"]).sum((1, 2))/np.maximum(1, p["canal"].sum((1, 2))), np.nan)
    named = np.zeros(len(mask), bool)
    for m in info["missing"]:
        a, b = round(m["from_mm"]/dz), round(m["to_mm"]/dz)
        assert m["text"] and 0 <= a < b <= len(mask) and not mask[a:b].any() and not named[a:b].any()
        named[a:b] = True
    slack = max(10*size, 1.5*dz)
    assert (there & (np.nan_to_num(share) < .3) & ~named).sum()*dz <= slack, f"an open stretch isn't named: {info['missing']}"
    assert (named & ~there).sum()*dz <= slack, f"named where there is no canal: {info['missing']}"
    zs = np.flatnonzero(mask.any((1, 2)))
    assert info["found"] == bool(len(zs)) == (not info["note"])
    if len(zs):
        assert np.allclose((info["from_mm"], info["to_mm"], info["ml"]), (zs[0]*dz, (zs[-1]+1)*dz, mask.sum()*dz*sy*sx/1000))
        assert 0 <= info["open_share"] < 1
    return mask, info, share


def silent(p, **changes):
    """Nothing is filled, and nothing is named."""
    mask, info = run(p, **changes)
    json.dumps(info, allow_nan=False)
    assert mask.shape == {**p, **changes}["bone"].shape and not mask.any()
    assert not info["found"] and info["note"] and not info["missing"], info


def test_whole():
    # straight, bent to the side, and lying askew: filled from end to end, and not into the nerve openings
    for p in (body(), body(side=35, half=90), body(askew=9)):
        mask, info, share = filled(p)
        assert np.nanmin(share[2:-2]) > .7 and np.nanmean(share) > .93 and not info["missing"]


def test_openings():
    # a dim patch in the back wall, facet joints and nerve openings, with four slice thicknesses
    for dz, lean in ((.8, 0), (1.5, 20), (3, 0), (5, 20)):
        hu, truth, spacing = make_phantom_canal.build(dz, lean, noise_sd=70)
        bone, discs, taken = (truth == 1) | (truth == 2), truth == 3, np.zeros(truth.shape, bool)
        taken[:, 152, 50] = True
        hu[taken] = 3000
        mask, info = find_canal(hu, bone, discs, taken, spacing)
        assert info["found"] and info["open_share"] > 0 and ndi.label(mask)[1] == 1
        assert not mask[bone | discs | taken | (truth == 6)].any()
        z, y, x = np.ogrid[:len(mask), :mask.shape[1], :mask.shape[2]]
        canal_ = (abs((z-len(mask)//2)*dz) <= 30) & (truth == 4) & ~taken       # it is drawn on past the last arches
        assert mask[canal_].mean() > .97
        side = abs((x-50)*.8*np.cos(np.deg2rad(lean)) - (z-len(mask)//2)*dz*np.sin(np.deg2rad(lean)))
        assert not mask[(truth == 5) & (side >= 8+spacing[2])].any(), (dz, lean)        # one voxel of rounding at the wall


def test_sacrum():
    # it narrows and opens into its nerve holes: straight, leaning 8 degrees to each side, and hollow
    for lean, hollow in ((-8, 17), (0, 0), (0, 17), (8, 17)):
        mask, info, share = filled(body(250, sacrum=100, lean=lean, hollow_sacrum=hollow, hips=True))
        assert np.nanmean(share) > .8 and info["from_mm"] <= 30, (lean, hollow, np.nanmean(share), info["missing"])


def test_tail_bone():
    # below the sacrum comes the tail bone, and at both sides the hips go on: there is no canal to name
    p = body(260, sacrum=110, hips=True)
    gone = p["h"] < 45
    p = drawn({**p, "canal": p["canal"] & ~gone}, less=gone & (abs(p["left"]) < 45))
    mask, info, share = filled(drawn(p, more=gone & (np.hypot(p["left"]/7, p["back"]/5) < 1)))
    assert np.nanmean(share) > .9 and all(m["from_mm"] >= 35 for m in info["missing"])


def test_beside_the_canal():
    # the sacrum's canal is closed by bone from its top on, and a tunnel beside it leads down and out: that isn't the canal
    p = body(250, sacrum=100)
    h, back, left = p["h"], p["back"], p["left"]
    low, down = h < 94, np.maximum(0, 100-h)
    x, y = 10+.5*down, -3-.2*down
    tunnel = low & (np.hypot((left-x)/8, (back-y)/7) < 1)
    round_it = low & ((np.hypot((left-x)/14, (back-y)/13) < 1) | ((abs(left-x) < 20) & (back-y > -26) & (back-y < -7)))
    p = {**p, "canal": p["canal"] & ~low, "discs": p["discs"] & ~tunnel}
    p = drawn(p, more=(round_it | (low & (np.hypot(left/14, back/8) < 1))) & ~tunnel, less=tunnel)
    mask, info = run({**p, "hu": np.where(tunnel, np.float32(-60), p["hu"])})
    assert 90 <= info["from_mm"] <= 100 and info["missing"][0]["to_mm"] == info["from_mm"]
    assert (mask & tunnel).sum() <= 100          # where it leaves the canal the two still touch


def test_behind_the_marrow():
    # the way runs straight on into a hollow body, while the canal bends back behind it, no more than a thin crescent: with
    # nothing between the two, and with a wall. In a sacrum that is a wall, however straight the way goes on behind it
    p = body(230, sacrum=100, hips=True)
    h, back, left, down = p["h"], p["back"], p["left"], np.maximum(0, 75-p["h"])
    for bends, wall in ((.05, 0), (.4, 3)):
        canal_ = p["canal"] & ((h >= 75) | (back > 4-bends*down))
        marrow = (h < 75-wall) & (h > 45) & (np.hypot(left/8, (back+.8*down)/6) < 1) & ~canal_
        q = drawn({**p, "canal": canal_, "discs": p["discs"] & ~marrow}, more=p["canal"] & ~marrow, less=marrow)
        mask, info = run({**q, "hu": np.where(marrow, np.float32(15), q["hu"])} if wall else q)
        assert not (mask & marrow & (h < 67 if not wall else h > 0)).any()
        assert info["from_mm"] <= 80 and info["missing"][0]["to_mm"] == info["from_mm"]


def test_hollow_sacra():
    # Soft marrow in front of the canal, and only a thin wall between them. Every one of these leads a simpler search
    # astray: (how much is filled at least, the size of the body, how it is made)
    for least, size, made in (
            # so upright that only the lowest disc shows where the sacrum begins
            (.9, 1., dict(tall=230, sacrum=110, askew=5, hollow_sacrum=17, marrow=-60, slope=.35, spacing=(3., 1.2, 1.2))),
            # it bends back and gets thin at the end, where only part of its walls is seen
            (.8, 1., dict(tall=210, sacrum=110, askew=-5, hollow_sacrum=15, wall=200, slope=.35, bends=True, hips=True,
                          no_arch=((140, 170),), hollow=((110, 200),))),
            (.8, 1., dict(tall=190, sacrum=90, lean=-8, askew=-5, hollow_sacrum=12, wall=500, slope=.5, bends=True, hips=True,
                          hollow=((90, 180),))),
            (.5, 1., dict(tall=230, sacrum=110, lean=-8, askew=5, hollow_sacrum=12, wall=200, slope=.35, bends=True, hips=True,
                          no_arch=((140, 170),), hollow=((110, 200),), spacing=(3., 1.2, 1.2))),
            # the wall in front ends, and the way goes on in the marrow
            (.8, 1., dict(tall=250, sacrum=100, lean=8, askew=5, side=15, hollow_sacrum=8, marrow=70, slope=.5, bends=True,
                          hollow=((100, 190),))),
            # the way leads through the wall, into the marrow
            (.8, 1., dict(tall=180, sacrum=80, hollow_sacrum=12, wall=500, marrow=30, bends=True, hips=True)),
            # its first arch is open, and what is bright before the bone is marrow
            (.7, 1., dict(tall=190, sacrum=90, hollow_sacrum=8, wall=500, marrow=70, slope=.35, bends=True, no_roof=((64, 90),),
                          hollow=((90, 180),), spacing=(3., 1.2, 1.2))),
            # its first arch is open, and the marrow as dark as the canal: the way slips through the wall between them, which
            # leans more than its own thickness from slice to slice; where a stretch of the way is only guessed; and where so
            # little of the wall lies in one slice that it could be a speck
            (.5, 1., dict(tall=200, sacrum=80, lean=-8, askew=5, side=-15, hollow_sacrum=12, before=12., wall=500, marrow=10,
                          slope=.6, bends=True, no_roof=((54, 80),), spacing=(5., 1.2, 1.2))),
            (.6, 1., dict(tall=200, sacrum=80, askew=5, hollow_sacrum=10, before=12., wall=500, marrow=-60, slope=.6, bends=True,
                          hips=True, no_arch=((0, 25),), no_roof=((54, 80),), hollow=((80, 170),), spacing=(5., 1.2, 1.2))),
            (.5, 1., dict(tall=210, sacrum=80, side=-15, hollow_sacrum=12, before=12., wall=500, marrow=10, slope=.6, bends=True,
                          no_arch=((0, 25),), no_roof=((54, 80),), hollow=((80, 170),), spacing=(3., 1.2, 1.2))),
            # a good wall in front, and behind it marrow that looks like the canal but for its brightness
            (.8, 1., dict(tall=190, sacrum=90, side=-15, hollow_sacrum=12, before=12., marrow=100, slope=1.2, hips=True,
                          hollow=((90, 180),), spacing=(5., 1.2, 1.2))),
            # the same, and the way runs off so far that it leaves the window that follows it
            (.7, 1., dict(tall=190, sacrum=100, lean=-8, side=-15, hollow_sacrum=15, before=12., marrow=90, bends=True,
                          hollow=((100, 190),), spacing=(3., 1.2, 1.2))),
            # two hollow spaces one behind the other: the canal is the rear one
            (.8, 1., dict(tall=210, sacrum=90, side=-15, hollow_sacrum=8, slope=.5, bends=True, hips=True, no_arch=((0, 25),),
                          spacing=(3., 1.2, 1.2))),
            # marrow as dark as fat on both sides of a line
            (.8, 1., dict(tall=230, sacrum=80, lean=8, side=-15, hollow_sacrum=17, wall=200, marrow=-60, bends=True,
                          no_arch=((0, 25),), hollow=((80, 170),))),
            # small bodies, one of them with thick slices
            (.5, .7, dict(tall=250, sacrum=100, lean=8, side=-15, hollow_sacrum=17, wall=500, marrow=30, bends=True,
                          no_arch=((130, 160),), hollow=((100, 190),), spacing=(5., 1.2, 1.2))),
            (.8, .55, dict(tall=220, sacrum=110, askew=5, side=-15, hollow_sacrum=12, before=12., marrow=-60, slope=.5, hips=True,
                           hollow=((110, 200),), spacing=(3., 1.2, 1.2)))):
        p = body(**made)
        mask, info, share = filled({**p, "spacing": tuple(size*s for s in p["spacing"])}, wrong_mm2=32, size=size)
        assert np.nanmean(share) > least, (np.nanmean(share), made)


def test_open_arch():
    # the first arch of the sacrum never closed: the canal's back stays where it is between the arches above and below
    p = body(250, sacrum=100, no_roof=((74, 100),))
    mask, info, share = filled(p)
    assert np.nanmean(share[46:70]) > .7 and not (mask & (p["back"] > 11)).any()
    # with arches on one side only nothing holds it: open, and named
    mask, info, share = filled(body(no_roof=((120, 210),)))
    assert info["to_mm"] <= 125 and info["missing"][-1]["to_mm"] >= 200


def test_hollow_bodies():
    # soft marrow right in front of the canal, and between them a wall that only shows in the brightness
    mask, info, share = filled(body(240, hollow=((60, 180),)))
    assert np.nanmean(share) > .9


def test_skull():
    for over in (15, 70):          # the scan ends just above the opening of the skull, and farther up in it
        p = body(180, over=over)
        ball = np.sqrt((p["left"]/62)**2 + ((p["back"]+10)/72)**2 + ((p["h"]-243)/65)**2)
        hole = (np.hypot(p["left"]/14, p["back"]/14) < 1) & (p["h"] < 215)
        p = drawn(p, more=(ball < 1) & (ball > .94) & ~hole)
        funnel = (np.hypot(p["left"]/17, p["back"]/17) < 1) & (p["h"] > 165) & (p["h"] < 187)      # it widens into the opening
        mask, info, share = filled({**p, "canal": p["canal"] | (funnel & ~p["bone"])})
        assert 175 <= info["to_mm"] <= 186 and not info["missing"]
    # without the arches of the neck: open, and named up to the skull, but no farther
    mask, info, share = filled(drawn(p, less=(p["h"] > 120) & (p["h"] < 178) & (p["back"] > -6)))
    assert info["to_mm"] <= 126 and 170 <= info["missing"][-1]["to_mm"] <= 192


def shin(x, y):
    """A shin bone from above: a triangle with a thick, sharp front edge, and marrow behind it."""
    return (y > -19) & (y < 11) & (abs(x) < (y+19)*.62) & (abs(x) < 14) & ~(np.hypot(x/6.5, (y-1)/7) < 1)


def test_other_bones():
    none = np.zeros((160, 90, 90), bool)
    z, y, x = np.ogrid[-80:80, -45:45, -45:45]
    r = np.hypot(x, y)
    tube = (r > 8) & (r < 14)
    front, behind = ((np.hypot(x/20, (way*y+22)/15) < 1) & (r > 8) for way in (1, -1))
    # a hip: a hollow in thick bone, with holes at both sides. For a quarter of its height it looks like a vertebra
    hip = (tube | front | (behind & (abs(z) > 20))) & ~((z % 12 < 4) & (abs(x) > 6) & (abs(y) < 8))
    # another: for more than half of its height it looks like a vertebra, but the holes aren't there
    other = (tube | front | (behind & (z < -10))) & ~((z < -20) & (z % 20 < 5) & (abs(x) > 6) & (abs(y) < 8))
    for shape in (shin(x, y), tube, tube | front, r < 20, hip, other):
        bone = none | shape
        silent(dict(hu=np.where(bone, np.float32(800), np.float32(40)), bone=bone, discs=none, taken=none, spacing=(1.5, 1., 1.)))
    # legs as tall as the spine and longer: only the spine is filled, wherever they lie
    p = body(600, half=100, spacing=(3., 1.2, 1.2))
    gone = p["h"] < 330
    legs = p["h"] < 310
    p = {**drawn(p, less=gone), "discs": p["discs"] & ~gone, "canal": p["canal"] & ~gone}
    p["hu"] = np.where(gone, np.float32(40), p["hu"])
    mask, info, share = filled(drawn(p, more=legs & (shin(p["left"]-60, p["back"]) | shin(p["left"]+60, p["back"]))))
    assert np.nanmean(share) > .9
    # a whole body: far below the spine lies a bone that looks just like a canal from above
    p = body(870, spacing=(3., 1.2, 1.2))
    gone, far, r = p["h"] < 600, (p["h"] > 150) & (p["h"] < 300), np.hypot(p["left"], p["back"])
    p = {**drawn(p, less=gone), "discs": p["discs"] & ~gone, "canal": p["canal"] & ~gone}
    p["hu"] = np.where(gone, np.float32(40), p["hu"])
    mask, info, share = filled(drawn(p, more=far & (r > 8) & ((r < 14) | (np.hypot(p["left"]/20, (p["back"]+22)/15) < 1))))
    assert np.nanmean(share) > .9 and not info["missing"]
    # with ribs all round, joined to the spine, and no arches in the upper half: the chest isn't the skull
    p = body(half=100, no_arch=((122, 210),))
    ribs = abs(np.hypot(p["left"]/85, (p["back"]+45)/55)-1) < .07
    mask, info, share = filled(drawn(p, more=ribs & ((p["h"]+.3*p["back"]) % 30 < 9)))
    assert np.nanmean(share[:76]) > .9 and info["missing"][-1]["to_mm"] >= 200


def test_collarbones():
    # thick bone at both sides of the neck isn't the pelvis: everything below it is still found
    p = body(240, side=20, half=95)
    p = drawn(p, more=(p["h"] > 205) & (abs(p["left"]) > 30) & (abs(p["left"]) < 75) & (abs(p["back"]+15) < 22))
    mask, info, share = filled(p)
    assert np.nanmean(share) > .93 and not info["missing"]


def test_filled_by_a_fix():
    # an automatic fix took a stretch of the canal for marrow and filled it up with bone: in the middle, in the middle and
    # half of it farther up, at each end, all of it. The canal is found all the same, and it takes that bone back
    p = body(240)
    h, left = p["h"], p["left"]
    for where in ((h > 85) & (h < 135), (h > 85) & (h < 165) & ((h < 110) | (left < 0)), h > 190, h < 50, h > 0):
        plug = p["canal"] & where
        mask, info, share = filled({**p, "bone": p["bone"] | plug, "guessed": plug})
        assert np.nanmin(share) > .7 and np.nanmean(share) > .93 and not info["missing"]
    # what a fix filled rightly stays bone: the marrow of vertebrae with no back wall to be seen, a wall made even, and a
    # broken vertebra that bulges far into the canal
    p = body(240, hollow=((60, 180),), wall=60., marrow=20.)
    h, canal_ = p["h"], p["canal"]
    marrow = body(240)["bone"] & ~p["bone"]
    even = canal_ & ~ndi.binary_erosion(canal_, np.ones((1, 3, 3), bool)) & (h > 85) & (h < 135)
    for deep in (0, 7, 10):
        right = marrow | even | (canal_ & (h > 92) & (h < 112) & (p["back"] < deep-8))
        mask, info, share = filled({**p, "bone": p["bone"] | right, "guessed": right, "canal": canal_ & ~right})
        assert not mask[right].any() and np.nanmean(share) > .93 and not info["missing"], (deep, np.nanmean(share))
    # also where it takes up four fifths of it, soft or not: that is no plug, as it leaves the back of the canal free
    for q in (p, body(240)):
        right = (body(240)["bone"] & ~q["bone"]) | (canal_ & (h > 92) & (h < 112) & (p["back"] < 4))
        mask, info, _ = filled({**q, "bone": q["bone"] | right, "guessed": right, "canal": canal_ & ~right})
        assert info["found"] and not mask[right].any()


def test_streaks():
    # streaks of metal, or coarse grain, that pass for bone in the canal: level, slanting, and as specks. It goes straight on
    # past them, so what lies below isn't lost
    p = body(240)
    h, left, canal_ = p["h"], p["left"], p["canal"]
    specks = np.random.default_rng(5).random(canal_.shape) < .25
    for least, streak in ((.98, abs(h-102) < .8), (.98, abs(h-102-.3*left) < 1.6), (.85, (abs(h-100) < 12) & specks)):
        streak = streak & canal_
        mask, info, share = filled({**p, "bone": p["bone"] | streak, "canal": canal_ & ~streak,
                                    "hu": np.where(streak, np.float32(300), p["hu"])})
        assert np.nanmean(share) > least, (np.nanmean(share), info["missing"])
    # but where the canal is closed, and the way leads through a wall into a hollow farther forward and out of it again, that
    # hollow is the marrow of a vertebra
    p = body(210)
    h, left, canal_, forward = p["h"], p["left"], p["canal"], p["back"]+10
    shut = (h > 87) & (h < 117)
    hollow = (h > 90) & (h < 114) & (np.hypot(left/8, forward/6) < 1)
    wall = shut & ~hollow & (canal_ | (np.hypot(left/13, forward/11) < 1))
    mask, info = run(drawn({**p, "canal": canal_ & ~shut, "discs": p["discs"] & ~hollow}, more=wall, less=hollow))
    assert info["found"] and not (mask & hollow).any()


def test_bent_back():
    # the scan ends in the middle of a hunched back, which leans as far as a sacrum does. It is none: there are discs all the
    # way down. The canal gets narrower there, and the cord is brighter than what is round it: that isn't its front wall
    p = body(210)
    h, back = p["h"], p["back"]
    thick = p["canal"] & (h < 90) & (back < -3)
    p = drawn({**p, "canal": p["canal"] & ~thick}, more=thick)
    cord = p["canal"] & (np.hypot(p["left"]/5, (back-1)/4) < 1)
    bend = ndi.gaussian_filter1d(.6*np.maximum(0, 120-h.ravel()), 8)
    mask, info, share = filled(moved({**p, "hu": p["hu"]+np.float32(60)*cord}, bend))
    assert np.nanmean(share[:60]) > .9 and not info["missing"]


def test_gas_in_the_bowel():
    # right beside a hollow sacrum at both sides: nothing may take it for lungs there, and so the sacrum for a hunched back,
    # or its soft marrow is filled in. A pocket not quite as dark as gas is, and a darker one
    p = body(230, sacrum=110, hollow_sacrum=15, marrow=-60, slope=.35)
    h, tissue = p["h"], ~p["bone"] & ~p["discs"] & ~p["canal"]
    beside = np.hypot((abs(p["left"])-37)/14, (p["back"]+15)/17) < 1
    for top, dark in ((150, -900), (190, -965)):
        gas = np.random.default_rng(3).normal(dark, 40, h.shape[:1]+p["hu"].shape[1:]).astype(np.float32)
        mask, info, share = filled({**p, "hu": np.where(beside & tissue & (h > 110) & (h < top), gas, p["hu"])})
        assert np.nanmean(share) > .9 and not info["missing"]


def test_scan_ends():
    # the scan ends before the canal is seen closed again: its sides are open, but front and back go on right up to the end
    def open_above(tall):
        p = body(tall)
        h, back, left = p["h"], p["back"], p["left"]
        roof = (h > 140) & (back > 0) & (np.hypot(left/16, back/13) < 1)          # arches that overlap
        return drawn(p, more=roof, less=(h > 170) & (back <= 0) & (back > -12) & (abs(left) > 9))
    mask, info, share = filled(open_above(210))
    assert np.nanmin(share[2:-2]) > .7 and not info["missing"]
    # but not for longer than a vertebra
    mask, info, share = filled(open_above(240))
    assert 165 <= info["to_mm"] <= 180 and info["missing"][-1]["to_mm"] == 240
    # nor within a sacrum, where the canal ends somewhere itself: below the last closed ring its roof is open to the end
    p = body(230, sacrum=110, hollow_sacrum=15, wall=500, marrow=-60, hips=True)
    p = drawn(p, less=(p["h"] < 51) & (p["back"] > 0) & (abs(p["left"]) < 7))
    mask, info, share = filled({k: v[14:] if isinstance(v, np.ndarray) else v for k, v in p.items()})
    assert np.nanmean(share[20:]) > .9 and info["missing"][0]["from_mm"] == 0 and info["from_mm"] > 20


def test_open_stretches():
    # arches missing at the bottom, at the top, and in the middle: that is named, and all the rest is filled
    for a, b in ((0, 88), (122, 210), (92, 178)):
        tall = 270 if a == 92 else 210
        p = body(tall, no_arch=((a, b),))
        mask, info, share = filled(p)
        h = p["h"].ravel()
        assert np.nanmean(share[(h < a-8) | (h > b+8)]) > .85 and np.nanmean(share[(h > a+8) & (h < b-8)]) < .1, (a, b)
        assert len(info["missing"]) == 1 and max(abs(info["missing"][0]["from_mm"]-a), abs(info["missing"][0]["to_mm"]-b)) < 14
    assert ndi.label(mask.any((1, 2)))[1] == 2
    # no arches at all, only bodies and discs: there is a spine, so all of it is named
    mask, info, share = filled(body(no_arch=((0, 210),)))
    assert not info["found"] and info["missing"]


def test_only_the_sacrum():
    # only its narrow canal is seen, and everything above it has to be named. A large hollow in the sacrum isn't the inside
    # of a skull, for discs lie above it, and neither is the marrow of the topmost vertebra, however small a canal this is
    p = body(210, sacrum=100, before=30, no_arch=((100, 210),), spacing=(3., 1.2, 1.2))
    wide = drawn(p, less=(p["h"] > 78) & (p["h"] < 88) & (abs(p["left"]) < 40) & (p["back"] > -40) & (p["back"] < -12))
    short = body(150, sacrum=110, hollow=((110, 150),), no_arch=((118, 140),))
    for p, tall in ((wide, 210), (short, 150)):
        mask, info, share = filled(p)
        assert 50 < info["to_mm"] < 80 and info["missing"][-1]["to_mm"] >= tall-5, info


def test_without_discs():
    # the openings for the nerves, vertebra after vertebra, show a spine too
    p = body(240)
    mask, info, share = filled({**p, "discs": p["discs"] & False})
    assert np.nanmean(share) > .85


def test_sizes_and_slices():
    p = body(250, sacrum=100, lean=6, hips=True)
    mask, info, share = filled({**p, "spacing": tuple(.7*s for s in p["spacing"])}, size=.7)
    assert np.nanmean(share) > .8 and info["from_mm"] <= 21
    mask, info, share = filled(body(255, sacrum=100, lean=6, hips=True, spacing=(7.5, 1.2, 1.2)), wrong_mm2=90)
    assert np.nanmean(share) > .7


def test_mirror():
    p = body(250, sacrum=100, lean=8, side=15, hollow_sacrum=17)
    mask, info = run(p)
    other, same = run(p, **{k: p[k][:, :, ::-1] for k in ("hu", "bone", "discs", "taken")})
    assert (mask ^ other[:, :, ::-1]).sum() < .02*mask.sum()
    assert abs(info["from_mm"]-same["from_mm"]) <= 3 and abs(info["to_mm"]-same["to_mm"]) <= 3
    # and each side is looked at over the same directions as the other
    for one, other in ((canal.RIGHT, canal.LEFT), canal.NERVES):
        assert set((60-one) % 120) == set(other % 120)


def test_odd_input():
    p = body(150)
    none = np.zeros(p["bone"].shape, bool)
    silent(p, bone=none, discs=none)
    for cut in (np.s_[:0], np.s_[:1], np.s_[:3], np.s_[:, :1], np.s_[:, :, :2]):
        silent(p, **{k: p[k][cut] for k in ("hu", "bone", "discs", "taken")})
    # a few rows that aren't numbers don't hide the wall in front of soft marrow
    p = body(230, sacrum=90, hollow_sacrum=8, hollow=((90, 180),), spacing=(3., 1.2, 1.2))
    p["hu"][::3, ::25] = np.nan
    p["hu"][1::3, ::25] = np.inf
    mask, info, share = filled(p)
    assert np.nanmean(share) > .9


def test_stop():
    p = body(250, sacrum=100)

    class Asked:
        """A stop flag that notes when it is asked, and says stop from the `stop`-th time on."""
        def __init__(self, stop=1e9):
            self.stop, self.times = stop, []

        def is_set(self):
            self.times.append(time.perf_counter())
            return len(self.times) >= self.stop

    whole = Asked()
    with watch(whole):
        run(p)
    assert np.diff(whole.times).max() < .5             # never long without asking
    for stop in np.linspace(1, len(whole.times), 8).astype(int):
        asked = Asked(stop)
        try:
            with watch(asked):
                run(p)
        except Stopped:
            assert len(asked.times) == stop
            continue
        raise AssertionError("Stop was ignored")
    assert canal.ndi is stopping.ndi


def test_in_the_search():
    hu, truth, spacing = make_phantom_canal.build(3, noise_sd=60)
    kept = (3, len(hu)-3)
    off = segment(hu, spacing, Settings(find_canal=False), z_range=kept)
    shown = []
    on = segment(hu, spacing, z_range=kept, peek=lambda **masks: shown.append("canal" in masks))
    assert not off["canal"].any() and off["canal_info"] == {"found": False, "looked": False}
    assert shown[-1] and on["canal"][truth == 4].mean() > .8
    zs = np.flatnonzero(on["canal"].any((1, 2)))
    assert kept[0] <= zs[0] <= zs[-1] < kept[1]
    assert on["canal_info"]["from_mm"] == zs[0]*spacing[0] and on["canal_info"]["to_mm"] == (zs[-1]+1)*spacing[0]
    # whatever goes wrong in find_canal: it is said, and the rest of the search comes out as usual
    lines, real, problem = [], canal.find_canal, None

    def broken(*args, **kw):
        raise problem
    canal.find_canal = broken
    try:
        problem = IndexError("made up")
        failed = segment(hu, spacing, z_range=kept, log=lines.append)
        for problem in (MemoryError(), Stopped()):          # these two aren't its own fault: they pass
            try:
                segment(hu, spacing, z_range=kept)
            except type(problem):
                continue
            raise AssertionError(f"{type(problem).__name__} was swallowed")
    finally:
        canal.find_canal = real
    assert not failed["canal"].any() and failed["canal"].shape == hu.shape
    assert failed["canal_info"] == {
        "found": False, "failed": True, "ml": 0.0, "from_mm": None, "to_mm": None, "missing": [], "open_share": 0.0,
        "note": "Looking for the spinal canal went wrong, so it is left open."}
    assert [line for line in lines if "went wrong" in line] == ["Looking for the spinal canal went wrong: IndexError: made up"]
    for name in ("bone", "discs", "metal", "cartilage", "calcium", "fixes"):
        assert np.array_equal(off[name], on[name]) and np.array_equal(off[name], failed[name]), name
        if name != "fixes":
            assert not on["canal"][on[name]].any()


def test_taken_back_in_the_search():
    # the neck of this body lies in its front half, and there one of the search's own fixes takes the canal for the marrow of
    # a rib end and fills it up. What is taken back is no bone any more, in either model, and that is said
    p = body(240, half=50, spacing=(3., 1.2, 1.2))
    p = moved(moved(p, 24+0*p["h"]), np.interp(p["h"], [100, 190], [72, 0]))
    hu, spacing, canal_ = p["hu"], p["spacing"], p["canal"]
    neck = canal_ & (np.arange(len(hu))[:, None, None] > 62)
    lines = []
    off, on = segment(hu, spacing, Settings(find_canal=False)), segment(hu, spacing, log=lines.append)
    assert off["bone"][neck].mean() > .5 and on["canal"][neck].mean() > .9, (off["bone"][neck].mean(), on["canal"][neck].mean())
    gone = off["bone"] & ~on["bone"]
    assert gone.any() and on["canal"][gone].all() and guessed(off["fixes"])[gone].all() and not on["fixes"][gone].any()
    assert np.array_equal(on["bone"], off["bone"] & ~gone) and np.array_equal(on["fixes"][~gone], off["fixes"][~gone])
    for name in ("discs", "metal", "cartilage", "calcium"):
        assert np.array_equal(off[name], on[name]), name
    for name in ("bone", "discs", "metal", "cartilage", "calcium"):
        assert not on["canal"][on[name]].any(), name
    ml = gone.sum()*np.prod(spacing)/1000
    assert abs(on["canal_info"]["taken_from_bone_ml"]-ml) < .01
    there = np.flatnonzero(gone.any((1, 2)))*spacing[0]
    assert np.allclose(on["canal_info"]["taken_from_bone_mm"], (there[0], there[-1]+spacing[0]))
    assert abs(off["as_found"]["left_out_ml"]-ml-on["as_found"]["left_out_ml"]) < .02
    assert [line for line in lines if "back out of the spinal canal" in line and f"{ml:.1f} ml" in line]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
