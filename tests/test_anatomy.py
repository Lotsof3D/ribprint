"""The networks that name the parts (ribprint/anatomy.py), and the scan's last word on them (ribprint/evidence.py).
Synthetic only. Run: python tests/test_anatomy.py   (the real networks are only run if onnxruntime is installed)"""
import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ribprint import anatomy, evidence, segment as seg  # noqa: E402

SP = (1.0, 0.8, 0.8)


def grainy(raw, sd, seed=1):
    g = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal(raw.shape), 0.6)
    return (ndi.gaussian_filter(raw.astype(np.float32), 0.5) + g * (sd / g.std())).astype(np.float32)


def bar(tear_mm=0.0, slant=0.0, sd=20.0, seed=1):
    """A cartilage 12 mm thick in muscle, with a tear through it as dark as muscle. (scan, cartilage as a network that
    sees no tear paints it, the middle of the tear)."""
    z, y, x = (g * s for g, s in zip(np.ogrid[-30:30, -40:40, -70:70], SP))
    cart = (np.hypot(z, y) <= 6) & (np.abs(x) <= 50)
    away = np.abs(x + slant * y)
    raw = np.where(cart & ~(away < tear_mm / 2), 110.0, 40.0)
    return grainy(raw, sd, seed), cart, cart & (away <= 0.5) & (np.hypot(z, y) <= 4.5)


def joined(m):
    lab, _ = ndi.label(m)
    ends = [set(np.unique(lab[:, :, s])) - {0} for s in (slice(15, 25), slice(-25, -15))]
    return bool(ends[0] & ends[1])


def test_a_tear_stays_open_however_sure_the_network_is():
    for tear in (4.0, 6.0):
        for slant in (0.0, 0.5):
            for seed in range(4):
                hu, cart, mid = bar(tear, slant, seed=seed)
                dim, _ = evidence.dim(hu, cart, np.zeros_like(cart), SP)
                assert joined(cart) and not joined(cart & ~dim), f"a tear {tear} mm wide was painted over (slant {slant}, grain {seed})"
                assert dim[mid].mean() > 0.9, f"{dim[mid].mean():.0%} of a {tear} mm tear was seen"


def test_no_thread_joins_a_tear():
    """Bright grain can leave a thread across a tear. Beside a dark place it goes; bone and whole cartilage don't."""
    hu, cart, _ = bar(6.0, sd=25.0)
    x = np.arange(-70, 70) * SP[2]
    hu[29:31, 37:43, np.abs(x) < 5] = 300                  # 2 mm thick, bright enough for every slice through it
    real, evidence.THREAD_MM = evidence.THREAD_MM, 0.0
    try:
        before = joined(cart & ~evidence.dim(hu, cart, np.zeros_like(cart), SP)[0])
    finally:
        evidence.THREAD_MM = real
    dim, _ = evidence.dim(hu, cart, np.zeros_like(cart), SP)
    assert before and not joined(cart & ~dim), f"joined by the thread without this step: {before}"


def test_only_what_separates_nothing_goes_back():
    """A bubble sealed inside and a small pit go back. A cut, a big notch, and a cut with a pit beside it stay."""
    block = np.zeros((24, 24, 80), bool)
    block[4:20, 4:20, 4:76] = True
    one = (1.0, 1.0, 1.0)

    def dark(*places):
        d = np.zeros_like(block)
        for p in places:
            d[p] = True
        return d & block
    bubble, pit = np.s_[8:14, 8:14, 20:30], np.s_[10:14, 4:8, 40:45]
    cut, notch = np.s_[:, :, 58:59], np.s_[4:12, 4:14, 30:36]
    for d, stays in ((dark(bubble), False), (dark(pit), False), (dark(cut), True), (dark(notch), True)):
        assert evidence.put_back(d, block & ~d, one).any() == stays
    both = dark(cut, bubble, pit)
    assert (evidence.put_back(both, block & ~both, one) == dark(cut)).all()
    # a thin tip that came off: small beside what it came off from, but a second side
    body, tip, gap = np.s_[4:20, 4:20, 4:30], np.s_[11:13, 11:13, 33:45], np.s_[10:14, 10:14, 30:33]
    left = np.zeros_like(block)
    left[body] = left[tip] = True
    d = np.zeros_like(block)
    d[gap] = True
    assert (evidence.put_back(d, left, one) == d).all(), "a tip that came off was joined again"
    beside = dark(cut, np.s_[10:14, 4:8, 55:58])
    assert (evidence.put_back(beside, block & ~beside, one) == beside).all()


def test_whole_cartilage_stays_whole():
    for seed in range(4):
        hu, cart, _ = bar(seed=seed)
        dim, levels = evidence.dim(hu, cart, np.zeros_like(cart), SP)
        assert joined(cart & ~dim) and dim[ndi.binary_erosion(cart, iterations=2)].mean() < 0.01
        assert abs(levels["cartilage_hu"] - 110) < 8 and abs(levels["muscle_hu"] - 40) < 8, levels
        assert not (dim & ~cart).any(), "it may only take away"


def test_a_sharpened_series_is_not_shredded():
    """Grain of 70 HU and more, as in a lung series: whole cartilage stays whole, and a tear open."""
    def sharp(tear):
        hu, cart, _ = bar(tear, sd=5.0)
        g = np.random.default_rng(3).standard_normal(hu.shape)
        g = ndi.gaussian_filter(g, (0.3, 0.5, 0.5)) - ndi.gaussian_filter(g, (0.3, 1.1, 1.1))
        hu = (hu + g * (75 / g.std())).astype(np.float32)
        assert evidence.levels(hu, cart, np.zeros_like(cart), SP)[2] > evidence.GRAINY_HU
        return cart, evidence.dim(hu, cart, np.zeros_like(cart), SP)[0]
    cart, dim = sharp(0.0)
    kept = 1 - dim[ndi.binary_erosion(cart, iterations=2)].mean()
    assert joined(cart & ~dim) and kept > 0.9, f"{kept:.0%} of whole cartilage kept"
    cart, dim = sharp(5.0)
    assert not joined(cart & ~dim)


def test_calcium_beside_a_tear_hides_nothing():
    hu, cart, mid = bar(4.0)
    x = np.arange(-70, 70) * SP[2]
    hu[25:35, 36:44, (x > 3) & (x < 7)] = 700
    dim, _ = evidence.dim(hu, cart, np.zeros_like(cart), SP)
    assert not joined(cart & ~dim)


def test_the_slider_moves_the_line():
    hu, cart, _ = bar(4.0)
    none = np.zeros_like(cart)
    loose, usual, strict = (evidence.dim(hu, cart, none, SP, k)[0].sum() for k in (-20, 0, 20))
    assert loose < usual < strict, (loose, usual, strict)


def test_the_slider_cannot_close_a_tear_in_faint_cartilage():
    """Cartilage of 50 HU in muscle of 40: a few HU down is all the way to muscle."""
    _, cart, mid = bar()
    x = np.abs(np.arange(-70, 70) * SP[2])
    for seed in range(4):
        hu = grainy(np.where(cart & (x >= 3), 50.0, 40.0), 3.0, seed)
        for shift in (0, -5, -40):
            dim, found = evidence.dim(hu, cart, np.zeros_like(cart), SP, shift)
            assert found["line_hu"] > found["muscle_hu"] + 1 and not joined(cart & ~dim), (shift, found)


def test_a_dark_thread_too_thin_for_any_slice_goes():
    hu, cart, _ = bar(6.0)
    x = np.abs(np.arange(-70, 70) * SP[2])
    drawn = cart & (x >= 3)
    drawn[30, 40] |= cart[30, 40]                          # all the network draws across the tear: one voxel thick
    dim, _ = evidence.dim(hu, drawn, np.zeros_like(cart), SP)
    assert joined(drawn) and not joined(drawn & ~dim)


def test_too_little_to_measure_is_checked_all_the_same():
    """A sliver of cartilage: usual levels are used, that is said, and a tear in it stays open."""
    hu, cart, _ = bar(6.0)
    z, y, x = (g * s for g, s in zip(np.ogrid[-30:30, -40:40, -70:70], SP))
    few = cart & (np.hypot(z, y) <= 1.7) & (np.abs(x) <= 14)
    dim, found = evidence.dim(hu, few, np.zeros_like(cart), SP)
    assert not found["measured"] and dim[few & (np.abs(x) < 1.5)].all()
    assert evidence.dim(hu, cart, np.zeros_like(cart), SP)[1]["measured"]
    assert evidence.dim(hu, np.zeros_like(cart), np.zeros_like(cart), SP)[1] is None


def test_the_spine_is_looked_for_where_ribs_show_on_one_side_only():
    ribs = np.zeros((100, 200, 300), bool)
    ribs[20:80, 20:150, 10:60] = True
    across = range(300)[anatomy._spine_box(ribs)[2]]
    assert across[0] <= 120 and across[-1] >= 180, across
    ribs[20:80, 20:150, 240:290] = True
    assert len(range(300)[anatomy._spine_box(ribs)[2]]) <= anatomy.SPINE_WIDE


def test_what_was_filled_in_is_no_calcium():
    """Two calcified ends with a gap as dark as muscle that the bone search fills in: it stays a gap."""
    sys.path.insert(0, str(ROOT / "tests"))
    import make_phantom as mp
    vol, spacing = mp.build(slipping_rib=True).copy(), (mp.SZ, mp.SY, mp.SX)
    _, truth = mp.build(return_truth=True)
    cut, _, _ = mp.slipping_rib_cut()
    back = (np.arange(mp.NY) - mp.NY / 2 > 0)[None, :, None]
    parts = np.select([(truth == 2) | (truth == 5), truth == 1, (truth == 3) & back, (truth == 3) & ~back],
                      [anatomy.CARTILAGE, anatomy.RIB, anatomy.SPINE, anatomy.STERNUM], anatomy.BACK).astype(np.uint8)
    real, filled = seg.bone_mask, np.zeros(truth.shape, bool)
    gap = cut & (truth == 2)

    def bone_mask(*a, **k):
        bone = real(*a, **k)
        filled[gap & ~bone] = True                         # as closing between two bright ends does
        k["fixes"][filled] = seg.FIX_FILLED
        return bone | filled
    seg.bone_mask = bone_mask
    try:
        r = seg.segment(vol, spacing, parts=parts)
    finally:
        seg.bone_mask = real
    assert filled.any() and not (r["calcium"] & filled).any()
    assert (r["cartilage"] | r["calcium"])[filled].mean() < 0.05


def test_no_long_way_through_thick_slices():
    """Bone may go on a few mm past what the networks named, also where slices are 5 mm apart."""
    bone, parts = np.zeros((20, 60, 60), bool), np.zeros((20, 60, 60), np.uint8)
    bone[:, 25:35, 25:35] = True
    parts[:5, 25:35, 25:35] = anatomy.RIB
    for sz in (5.0, 3.0, 1.0):
        other, _ = seg.other_bone(bone, parts, (sz, 0.5, 0.5))
        far = ((bone & ~other).any((1, 2)).sum() - 5) * sz
        assert 0 < far <= max(sz, seg.OTHER_REACH_MM + 1), f"{far} mm past it with slices {sz} mm apart"


def test_bone_that_goes_with_the_ribs_and_spine():
    """The head of a rib and the tip of the breastbone aren't named by the networks and stay. An artery full of dye
    and a collar bone go. Calcium inside a cartilage is calcium."""
    parts, bone = np.zeros((80, 160, 160), np.uint8), np.zeros((80, 160, 160), bool)
    z, y, x = np.ogrid[:80, :160, :160]
    spine = np.hypot(y - 120, x - 80) <= 15
    rib = (np.abs(z - 50) <= 5) & (np.abs(y - 120) <= 5) & (x >= 95) & (x <= 150)
    chest = (np.abs(y - 20) <= 5) & (np.abs(x - 80) <= 14) & (z >= 40)
    tip = (np.abs(y - 20) <= 3) & (np.abs(x - 80) <= 5) & (z >= 15) & (z < 40)
    artery = np.hypot(y - 85, x - 60) <= 10
    collar = (np.abs(z - 76) <= 3) & (np.abs(y - 20) <= 4) & (x > 100) & (x < 150)
    cart = (np.abs(z - 55) <= 6) & (np.abs(y - 20) <= 6) & (x > 20) & (x < 64)
    chalk = (np.abs(z - 55) <= 2) & (np.abs(y - 20) <= 2) & (x > 30) & (x < 45)
    for m in (spine, rib, chest, tip, artery, collar, chalk):
        bone |= np.broadcast_to(m, bone.shape)
    parts[np.broadcast_to(cart, bone.shape)] = anatomy.CARTILAGE
    parts[np.broadcast_to(spine, bone.shape)] = anatomy.SPINE
    parts[rib & (x >= 108)] = anatomy.RIB
    parts[np.broadcast_to(chest, bone.shape)] = anatomy.STERNUM
    other, white = seg.other_bone(bone, parts, (1.0, 1.0, 1.0))
    kept = bone & ~other & ~white
    for name, m, want in (("rib with its head", rib, True), ("spine", spine, True), ("breastbone", chest, True), ("its tip", tip, True),
                          ("artery", artery, False), ("collar bone", collar, False), ("calcium", chalk, False)):
        share = kept[np.broadcast_to(m, bone.shape)].mean()
        assert share > 0.97 if want else share < 0.05, f"{name}: {share:.0%} kept"
    assert white[chalk].all() and not white[~np.broadcast_to(chalk, bone.shape)].any()
    collar_too, _ = seg.other_bone(bone, parts, (1.0, 1.0, 1.0), np.broadcast_to(collar, bone.shape))
    assert not collar_too[collar].any(), "asked to keep the shoulders, and didn't"


class _Fake:
    """Stands in for a network: names a place by its brightness alone, so where the answer lands can be checked."""
    def __init__(self, file):
        self.spine = file == anatomy.SPINE_FILE

    def run(self, _, given):
        low, high, mean, std = anatomy.SPINE_HU if self.spine else anatomy.RIBS_HU
        hu = given["scan"][0, 0] * std + mean
        assert given["scan"].dtype == np.float32 and given["scan"].shape == (1, 1, 128, 128, 128)
        at = [0.0, 900.0] if self.spine else [0.0, 300.0, 600.0, 120.0]
        return [np.stack([-np.abs(hu - a) / 50 for a in at])[None].astype(np.float32)]


def test_the_answer_lands_where_it_belongs(monkey=None):
    real, anatomy._session = anatomy._session, lambda file, threads=None: _Fake(file)
    try:
        for spacing in ((1.5, 1.5, 1.5), (0.8, 0.9, 0.9), (3.0, 1.2, 1.2)):
            shape = tuple(int(s / x) for s, x in zip((160, 230, 320), spacing))
            z, y, x = (np.arange(n) * s for n, s in zip(shape, spacing))
            z, y, x = z[:, None, None], y[None, :, None], x[None, None]
            want = np.zeros(shape, np.uint8)
            want[np.broadcast_to((np.abs(y - 170) < 14) & (np.abs(x - 165) < 14), shape)] = anatomy.SPINE
            want[(np.abs(z - 60) < 9) & (np.abs(y - 120) < 45) & ((np.abs(x - 60) < 9) | (np.abs(x - 270) < 9))] = anatomy.RIB
            want[(np.abs(z - 60) < 30) & (np.abs(y - 40) < 9) & (np.abs(x - 165) < 20)] = anatomy.STERNUM
            want[(np.abs(z - 100) < 9) & (np.abs(y - 40) < 9) & (np.abs(x - 90) < 25)] = anatomy.CARTILAGE       # one side only
            hu = np.array([0, 300, 600, 120, 900], np.float32)[want]
            body = np.zeros(shape, bool)
            body[:, 4:-3, 5:-2] = True
            told = []
            got = anatomy.find_parts(hu, spacing, body, progress=told.append)
            for k in (anatomy.RIB, anatomy.STERNUM, anatomy.CARTILAGE, anatomy.SPINE):
                inner = ndi.distance_transform_edt(want == k, spacing) > 3.1
                assert (got[inner] == k).mean() > 0.98, f"part {k} at {spacing}: {(got[inner] == k).mean():.0%} where it belongs"
            assert told == sorted(told) and told[-1] <= 1
        assert anatomy.find_parts(np.zeros((40, 60, 60), np.float32), (1.5, 1.5, 1.5)) is None, "a chest was found in nothing"
    finally:
        anatomy._session = real


def test_the_whole_search_with_a_network_that_sees_no_tear():
    """A fake chest with a rib cartilage cut through. A network that paints straight across the cut must not close it."""
    sys.path.insert(0, str(ROOT / "tests"))
    import make_phantom as mp
    spacing = (mp.SZ, mp.SY, mp.SX)
    vol = mp.build(slipping_rib=True)
    _, truth = mp.build(return_truth=True)          # the same chest, whole: all this network knows
    cut, end_a, end_b = mp.slipping_rib_cut()
    back = (np.arange(mp.NY) - mp.NY / 2 > 0)[None, :, None]
    parts = np.select([(truth == 2) | (truth == 5), truth == 1, (truth == 3) & back, (truth == 3) & ~back],
                      [anatomy.CARTILAGE, anatomy.RIB, anatomy.SPINE, anatomy.STERNUM], anatomy.BACK).astype(np.uint8)
    assert (parts[cut & (truth == 2)] == anatomy.CARTILAGE).all(), "this network should not see the cut"
    r = seg.segment(vol, spacing, parts=parts)
    assert r["named_by"] == "networks"

    def vox(p):
        return int(round(p[2] / mp.SZ)), int(round(p[1] / mp.SY + mp.NY / 2)), int(round(p[0] / mp.SX + mp.NX / 2))
    lab, _ = ndi.label(r["cartilage"] | r["bone"] & cut, np.ones((3, 3, 3)))
    a, b = lab[vox(end_a)], lab[vox(end_b)]
    assert a > 0 and b > 0 and a != b, f"the two ends of the cut: {a}, {b}"
    whole = ndi.binary_erosion(truth == 2) & ~ndi.binary_dilation(cut, iterations=3)
    share = (r["cartilage"] | r["calcium"] | r["bone"])[whole].mean()
    assert share > 0.85, f"only {share:.0%} of the cartilage found"
    assert not (r["cartilage"] & (parts != anatomy.CARTILAGE)).any()
    assert len(r["unsure"]), "what was left out as too dark has to be handed on"
    plain = seg.segment(vol, spacing, seg.Settings(find_calcium=False), parts=parts)
    assert r["calcium"].any() and not plain["calcium"].any()
    assert (plain["cartilage"] | plain["bone"])[r["calcium"]].mean() > 0.95, "calcium that isn't asked for stays in the model"


def test_no_networks_is_said():
    real, anatomy.available = anatomy.available, lambda: False
    try:
        parts, why = anatomy.look(np.zeros((4, 4, 4), np.float32), SP, lambda *a: None)
        assert parts is None and "missing" in why and "older rules" in why
    finally:
        anatomy.available = real


def test_nothing_goes_out():
    """No outside calls: these files import nothing that could make one, and the real networks load and run while every
    attempt to open a connection ends the program."""
    allowed = {"__future__", "os", "numpy", "onnxruntime", "stopping", "segment", None}
    for name in ("anatomy", "evidence"):
        for node in ast.walk(ast.parse((ROOT / "ribprint" / f"{name}.py").read_text(encoding="utf-8"))):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                used = {a.name.split(".")[0] for a in node.names} if isinstance(node, ast.Import) else {node.module}
                assert used <= allowed, f"{name}.py imports {used - allowed}"
    assert "disable_telemetry_events()" in (ROOT / "ribprint" / "anatomy.py").read_text(encoding="utf-8")
    if not anatomy.available():
        print("  (onnxruntime or the networks aren't here: the real ones were not run)")
        return
    code = """
import os, sys
def watch(event, args):
    if event.startswith(("socket.connect", "socket.getaddrinfo", "socket.sendto", "urllib", "http", "subprocess", "os.system")):
        print("OUTSIDE CALL", event, args, flush=True); os._exit(3)
sys.addaudithook(watch)
import numpy as np
from ribprint import anatomy
hu = np.full((40, 60, 60), 40, np.float32)
assert anatomy.find_parts(hu, (1.5, 1.5, 1.5)) is None
s = anatomy._session(anatomy.SPINE_FILE)
assert s.run(None, {"scan": np.zeros((1, 1, 128, 128, 128), np.float32)})[0].shape[1] == 2
print("quiet")
"""
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0 and "quiet" in done.stdout, done.stdout + done.stderr


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
