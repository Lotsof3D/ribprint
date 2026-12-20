"""The NVIDIA path of the tissue search, checked on any computer (no NVIDIA card needed).
Run:  python tests/test_acceleration.py
      python tests/test_acceleration.py --require-gpu    also on this computer's own NVIDIA
                                                         card; fails if it has none
      python tests/test_acceleration.py --require-gpu --timing    and time it against the CPU

An NVIDIA card may only ever make the search faster: the model has to come out the same,
voxel for voxel. FakeCuda below stands in for NVIDIA's driver library and runs ribprint's
two kernels in NumPy, written out from ribprint/filters.cu line for line. So everything
around the kernels is tested here: cutting a volume into batches that overlap, the memory
budget, the check against the CPU at the start of every search, and going back to the CPU
when anything at all goes wrong. What it cannot test is the compiled kernels themselves
(ribprint/filters.ptx): those only run on a real card, which is what --require-gpu is for,
and what the app's own check does at the start of every search.
"""
import ctypes as c
import hashlib
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ribprint import accelerate as acc, segment  # noqa: E402
from ribprint.app.selftest import SPACING, fake_chest, write_dicom  # noqa: E402

MASKS = ("bone", "cartilage", "calcium", "metal", "discs", "fixes")
READY = "Graphics card ready: Test card gave the same numbers as the CPU in a check just now."


# ---------- a stand-in for NVIDIA's driver ----------

def _reflect(i, n):
    i = i % (2 * n)
    return np.where(i < n, i, 2 * n - 1 - i)


def blur_kernel(src, axis, radius, weight):
    """filters.cu's blur: in doubles, the center first, then the pairs from the outside
    in, mirrored at the ends, and rounded to float32 once at the end."""
    x = np.moveaxis(src, axis, 0).astype(np.float64)
    at = np.arange(len(x))
    v = weight[0] * x
    for k in range(radius, 0, -1):
        v += weight[k] * (x[_reflect(at - k, len(x))] + x[_reflect(at + k, len(x))])
    return np.ascontiguousarray(np.moveaxis(v.astype(np.float32), 0, axis))


def grow_kernel(src, mode, radius):
    """filters.cu's grow: mode 0 one step in a plus shape within the slice, 1 in a square,
    2 up and down by `radius` slices. Nothing comes in over the edge."""
    out = src.copy()
    if mode == 2:
        for d in range(1, radius + 1):
            out[d:] |= src[:-d]
            out[:-d] |= src[d:]
        return out
    out[:, :, 1:] |= src[:, :, :-1]
    out[:, :, :-1] |= src[:, :, 1:]
    out[:, 1:] |= src[:, :-1]
    out[:, :-1] |= src[:, 1:]
    if mode:
        out[:, 1:, 1:] |= src[:, :-1, :-1]
        out[:, 1:, :-1] |= src[:, :-1, 1:]
        out[:, :-1, 1:] |= src[:, 1:, :-1]
        out[:, :-1, :-1] |= src[:, 1:, 1:]
    return out


class FakeCuda:
    """NVIDIA's driver library, as far as ribprint uses it. Its "graphics memory" is
    ordinary memory, filled with junk when handed out, and it notes what a real driver
    would only crash on or hide: reading or writing past the end of a buffer, a buffer
    used after it was freed, and anything left behind when the search is over."""
    NAME = "Test card"

    def __init__(self, free_mb=4096.0, fail=None, wrong=None):
        self.room, self.total = int(free_mb * acc.MIB), 6144 * acc.MIB
        self.fail = dict(fail or {})    # {"cuInit": (0, 100)}: after 0 good calls, answer error 100
        self.wrong = wrong              # "blur" or "grow": a card that gets one number wrong
        self.buffers, self.contexts, self.peak = {}, 0, 0
        self.count, self.problems, self.left_behind = {}, [], 0

    def __getattr__(self, name):        # every driver call, found by name as ctypes finds it
        if not name.startswith("cu"):
            raise AttributeError(name)

        def call(*args):
            done = self.count.get(name, 0)
            self.count[name] = done + 1
            after, code = self.fail.get(name, (None, 0))
            if after is not None and done >= after:
                if isinstance(code, Exception):
                    raise code
                return code
            return getattr(self, "_" + name)(*args) or 0
        return call

    def used(self):
        return sum(len(b) for b in self.buffers.values())

    def block(self, address, size):
        for start, held in self.buffers.items():
            if start <= address and address + size <= start + len(held):
                return held[address - start:address - start + size]
        self.problems.append(f"{size} bytes used outside the buffers")
        return np.zeros(size, np.uint8)

    def _cuInit(self, flags):
        pass

    def _cuDeviceGet(self, device, index):
        device._obj.value = 0

    def _cuDeviceGetName(self, name, size, device):
        name.value = self.NAME.encode()

    def _cuCtxCreate_v2(self, context, flags, device):
        self.contexts += 1
        context._obj.value = 1

    def _cuCtxDestroy_v2(self, context):
        self.contexts -= 1
        self.left_behind += len(self.buffers)
        self.buffers.clear()

    def _cuModuleLoadData(self, module, code):
        if code != (ROOT / "ribprint" / "filters.ptx").read_bytes():
            self.problems.append("not the shipped kernels")
        module._obj.value = 2

    def _cuModuleGetFunction(self, function, module, name):
        function._obj.value = {b"grow": 11, b"blur": 12}[name]

    def _cuMemGetInfo_v2(self, free, total):
        free._obj.value, total._obj.value = max(0, self.room - self.used()), self.total

    def _cuMemAlloc_v2(self, out, size):
        if size.value > self.room - self.used():
            return 2                    # CUDA_ERROR_OUT_OF_MEMORY
        held = np.full(size.value, 0xA5, np.uint8)
        self.buffers[held.ctypes.data] = held
        self.peak = max(self.peak, self.used())
        out._obj.value = held.ctypes.data

    def _cuMemFree_v2(self, buffer):
        if self.buffers.pop(buffer.value, None) is None:
            self.problems.append("freed a buffer that isn't there")

    def _cuMemcpyHtoD_v2(self, to, source, size):
        self.block(to.value, size.value)[:] = np.frombuffer(c.string_at(source.value, size.value), np.uint8)

    def _cuMemcpyDtoH_v2(self, to, source, size):
        c.memmove(to.value, self.block(source.value, size.value).ctypes.data, size.value)

    def _cuLaunchKernel(self, function, grid, gy, gz, threads, ty, tz, shared, stream, params, extra):
        def arg(i, kind):
            return kind.from_address(params[i]).value
        source, to = arg(0, c.c_void_p), arg(1, c.c_void_p)
        nx, ny, nz, how, radius = (arg(i, c.c_int) for i in range(2, 7))
        n = nx * ny * nz
        if grid * threads < n:
            self.problems.append("not every voxel was given a thread")
        if function.value == 12:
            weight = self.block(arg(7, c.c_void_p), 8 * (radius + 1)).view(np.float64)
            out = blur_kernel(self.block(source, 4 * n).view(np.float32).reshape(nz, ny, nx), how, radius, weight)
            if self.wrong == "blur":            # off by the smallest step a float32 can take
                out.flat[n // 2] = np.nextafter(out.flat[n // 2], np.float32(np.inf))
            self.block(to, 4 * n).view(np.float32)[:] = out.ravel()
        else:
            out = grow_kernel(self.block(source, n).reshape(nz, ny, nx) != 0, how, radius)
            if self.wrong == "grow":
                out.flat[n // 2] ^= True
            self.block(to, n)[:] = out.ravel()


class card:
    """`with card(...) as fake:` the search finds this stand-in instead of a real driver.
    On leaving, nothing may be left behind and nothing may have been used out of bounds."""
    def __init__(self, **kw):
        self.fake = FakeCuda(**kw)

    def __enter__(self):
        self.patch = patch.object(acc, "_load", return_value=self.fake)
        self.patch.start()
        return self.fake

    def __exit__(self, kind, error, trace):
        self.patch.stop()
        if kind is None:
            f = self.fake
            assert not f.problems, f.problems
            assert f.contexts == 0 and not f.buffers and not f.left_behind, (f.contexts, len(f.buffers), f.left_behind)


def sample(shape=(37, 85, 101), seed=6):
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray((rng.standard_normal(shape, dtype=np.float32) * 400)[:, ::-1])


def scipy_adds_like_the_kernels():
    """The kernels add each pair, multiply, then add: two roundings. A SciPy built to do
    the last two in one step (a fused multiply-add, as on some ARM computers) rounds once
    and can differ in the last digit. The app's check then turns the card down, which is
    right, and the tests below expect exactly that."""
    src = sample((9, 31, 33), seed=2)
    steps, _ = acc._blur_steps((1.3, 0.9, 1.7))
    out = src
    for axis, radius, weight in steps:
        out = blur_kernel(out, axis, radius, weight)
    return bool(np.array_equal(out, ndi.gaussian_filter(src, (1.3, 0.9, 1.7))))


# ---------- the tests ----------

def test_kernels_are_the_ones_on_record():
    """The compiled kernels are a file nobody can read by eye. packaging/filters.sha256
    ties that file to the source it was compiled from (the build also recompiles it and
    compares: packaging/compile_filters.py --check)."""
    source = (ROOT / "ribprint" / "filters.cu").read_bytes().replace(b"\r\n", b"\n")
    ptx = (ROOT / "ribprint" / "filters.ptx").read_bytes()
    record = dict(line.split()[::-1] for line in
                  (ROOT / "packaging" / "filters.sha256").read_text(encoding="ascii").splitlines())
    assert record == {"ribprint/filters.cu": hashlib.sha256(source).hexdigest(),
                      "ribprint/filters.ptx": hashlib.sha256(ptx).hexdigest()}, "run packaging/compile_filters.py"
    assert b"\r" not in ptx, "filters.ptx must be stored byte for byte (see .gitattributes)"
    # two entry points, and no fused multiply-add anywhere: it would round differently from the CPU
    assert b".visible .entry blur(" in ptx and b".visible .entry grow(" in ptx
    assert b"fma" not in ptx.lower()
    # the only driver library ever loaded is NVIDIA's own, from the system folder on Windows
    code = (ROOT / "ribprint" / "accelerate.py").read_text(encoding="utf-8")
    assert code.count("WinDLL(") == 1 and 'c.WinDLL("nvcuda.dll", winmode=0x800)' in code
    assert code.count("CDLL(") == 1 and 'c.CDLL("libcuda.so.1")' in code


def test_no_nvidia_card_is_the_ordinary_case():
    """Most computers have no NVIDIA card. That is not a failure and isn't worded as one:
    the search runs on the CPU as it always did, and says nothing unless the card was asked for."""
    src = sample((20, 40, 44))
    want = ndi.gaussian_filter(src, [1.1, 0.9, 0.65])
    for mode, lines in (("auto", 0), ("gpu", 1), ("cpu", 0), ("no such choice", 0)):
        used = acc.DEFAULT_MODE if mode == "no such choice" else mode      # an unknown choice is the default one
        state, said = {}, []
        with patch.object(acc, "_load", side_effect=OSError("libcuda.so.1: cannot open shared object file")) as load:
            with acc.search(mode, said.append, state):
                assert np.array_equal(acc.gaussian_filter(src, [1.1, 0.9, 0.65]), want)
                assert acc.grow(src > 300, 2, 1) is None                 # the caller does it on the CPU
            assert load.call_count == (0 if used == "cpu" else 1)        # CPU only never even looks
        assert state["backend"] == "CPU" and "reason" not in state and "device" not in state, state
        assert state.get("no_gpu", False) is (used != "cpu") and state["blur"] == state["grow"] == 0
        assert state["mode"] == used and acc.DEFAULT_MODE == "cpu"       # a card is only used when someone chooses it
        assert len(said) == lines and not any("libcuda" in line for line in said), said
    # a driver with no card to drive (its error 100) is the same ordinary case
    for mode, lines in (("auto", 0), ("gpu", 1)):
        state, said = {}, []
        with card(fail={"cuInit": (0, 100)}):
            with acc.search(mode, said.append, state):
                assert np.array_equal(acc.gaussian_filter(src, [1.1, 0.9, 0.65]), want)
        assert state.get("no_gpu") is True and "reason" not in state and state["backend"] == "CPU", state
        assert said == ["No NVIDIA graphics card found, so this search runs on the CPU."][:lines], said
    # outside a search nothing is ever sent to a card
    with card() as fake:
        assert np.array_equal(acc.gaussian_filter(src, [1.1, 0.9, 0.65]), want) and not fake.count


def room_for(slices, array):
    """Graphics memory free (MiB) that makes the driver cut `array` into batches of this many
    slices: it keeps 512 MiB free and shares half of the rest between two buffers."""
    return 512 + 4 * slices * array[0].nbytes / acc.MIB


def check_filters(make_card):
    """Both filters, cut into batches of many sizes, against the CPU."""
    src = sample()
    wide = sample((23, 170, 202), seed=9) > 1240
    for slices, sigma in ((None, [1.1, 0.9, 0.65]), (None, [0, 1.25, 1.75]), (None, 2.0), (None, [3.5, 0.2, 0.2]),
                          (19, [1.1, 0.9, 0.65]), (9, [1.1, 0.9, 0.65]),       # 9: one kept, four more each side
                          (3, [0, 1.25, 1.75])):                               # no overlap needed here
        state = {}
        with make_card(free_mb=room_for(slices, src) if slices else 4096) as fake:
            with acc.search("gpu", print, state):
                got = acc.gaussian_filter(src, sigma)
                assert state["blur"] == 1 and "reason" not in state, state
                assert (state["batches"] > 1) == bool(slices), state
                assert not fake or fake.peak <= fake.room - 512 * acc.MIB + 1024, (fake.peak, fake.room)
        assert np.array_equal(got, ndi.gaussian_filter(src, sigma)), sigma
    for slices, (nxy, nz) in ((None, (3, 2)), (None, (4, 0)), (None, (0, 3)), (None, (1, 40)),
                              (15, (3, 2)), (5, (5, 2)), (2, (6, 0))):
        state = {}
        with make_card(free_mb=room_for(slices, wide) if slices else 4096):
            with acc.search("gpu", print, state):
                got = acc.grow(wide, nxy, nz)
                assert state["grow"] == 1 and "reason" not in state, state
                assert (state["batches"] > 1) == bool(slices), state
        assert got.dtype == np.bool_ and np.array_equal(got, segment._grow_steps(wide, nxy, nz)), (nxy, nz)
    # through the search's own helpers, and what is not for the card stays with SciPy
    mask = src > 1240
    with make_card():
        state = {}
        with acc.search("gpu", print, state):
            assert np.array_equal(segment._grow(mask, 3.1, (1.5, 1, .8)), segment._grow_steps(mask, 4, 2))
            assert np.array_equal(segment.denoise(src, SPACING, 1, False),
                                  ndi.gaussian_filter(src, [1 / v for v in SPACING]))
            assert (state["blur"], state["grow"]) == (1, 1), state
            before = dict(state)
            for other, sigma in ((src.astype(np.float64), 1.0), (src[0], 1.0), (src, [40, 1, 1]), (src, [0.1, 0.1, 0.1])):
                assert np.array_equal(acc.gaussian_filter(other, sigma), ndi.gaussian_filter(other, sigma))
            assert acc.grow(mask.astype(np.uint8), 2, 1) is None and acc.grow(mask, 0, 0) is None
            assert acc.grow(mask, 200, 1) is None and acc.grow(mask[0], 1, 1) is None
            assert {k: state[k] for k in ("blur", "grow", "batches")} == {k: before[k] for k in ("blur", "grow", "batches")}


def test_filters_match_the_cpu():
    if not scipy_adds_like_the_kernels():
        print("SciPy on this computer rounds differently from the kernels: see test_check_turns_down_a_card_that_differs")
        return
    check_filters(card)


def test_check_turns_down_a_card_that_differs():
    """At the start of every search both kernels run on a small made-up volume and are
    compared with the CPU. One number off by the smallest possible step, in one voxel, and
    the card is not used: the search runs on the CPU and says why."""
    src = sample((20, 40, 44))
    mask = src > 300
    cases = ["blur", "grow"] if scipy_adds_like_the_kernels() else [None]     # there, an honest card differs too
    for wrong in cases:
        state, said = {}, []
        with card(wrong=wrong) as fake:
            with acc.search("gpu", said.append, state):
                assert state["reason"] == acc.WHY_CHECK and state["backend"] == "CPU", state
                launches = fake.count["cuLaunchKernel"]
                assert np.array_equal(acc.gaussian_filter(src, [1.1, 0.9, 0.65]), ndi.gaussian_filter(src, [1.1, 0.9, 0.65]))
                assert np.array_equal(segment._grow(mask, 3.1, (1.5, 1, .8)), segment._grow_steps(mask, 4, 2))
                assert fake.count["cuLaunchKernel"] == launches and fake.contexts == 0     # left alone from then on
        assert state["blur"] == state["grow"] == state["batches"] == 0, state
        assert len(said) == 1 and acc.WHY_CHECK in said[0] and "The result is the same." in said[0], said
    if cases != [None]:
        # a card that agrees passes, says so once, and the check is not counted as work of the search
        state, said = {}, []
        with card() as fake:
            with acc.search("auto", said.append, state):
                assert fake.count["cuLaunchKernel"] > 10 and state["blur"] == state["grow"] == state["batches"] == 0
        assert said == [READY], said
        assert state["device"] == FakeCuda.NAME and "reason" not in state and "free_mb" not in state, state


def test_any_failure_ends_on_the_cpu():
    """Whatever goes wrong with the card, at whatever point, the filter that was running is
    done again on the CPU from its untouched input, and so is the rest of the search."""
    if not scipy_adds_like_the_kernels():
        return
    src = sample((30, 60, 64))
    mask = src > 900
    want_blur, want_grow = ndi.gaussian_filter(src, [1.1, 0.9, 0.65]), segment._grow_steps(mask, 4, 2)
    with card() as fake:        # how many of each call a good start makes, to fail after it
        with acc.search("gpu", print, {}):
            start = dict(fake.count)
    for fail, why in (({"cuInit": (0, 3)}, acc.WHY_START),                       # the driver won't start
                      ({"cuDeviceGet": (0, 101)}, acc.WHY_START),
                      ({"cuCtxCreate_v2": (0, 304)}, acc.WHY_START),
                      ({"cuCtxCreate_v2": (0, 2)}, acc.WHY_MEMORY),              # 2: the driver's "out of memory"
                      ({"cuModuleLoadData": (0, 218)}, acc.WHY_START),           # the card can't read these kernels
                      ({"cuModuleGetFunction": (1, 500)}, acc.WHY_START),
                      ({"cuMemGetInfo_v2": (0, 999)}, acc.WHY_START),
                      ({"cuLaunchKernel": (3, 719)}, acc.WHY_START),             # fails during the check: not a wrong answer
                      ({"cuMemAlloc_v2": (1, 2)}, acc.WHY_MEMORY),               # no room, during the check
                      ({"cuLaunchKernel": (start["cuLaunchKernel"] + 2, 719)}, acc.WHY_FILTER),    # mid-filter
                      ({"cuMemcpyDtoH_v2": (start["cuMemcpyDtoH_v2"], 719)}, acc.WHY_FILTER),
                      ({"cuMemcpyHtoD_v2": (start["cuMemcpyHtoD_v2"], RuntimeError("C:\\Users\\Jane Doe\\x"))}, acc.WHY_FILTER),
                      ({"cuMemAlloc_v2": (start["cuMemAlloc_v2"] + 1, 2)}, acc.WHY_MEMORY)):
        state, said = {}, []
        with card(fail=fail) as fake:
            with acc.search("gpu", said.append, state):
                assert np.array_equal(acc.gaussian_filter(src, [1.1, 0.9, 0.65]), want_blur), fail
                assert np.array_equal(segment._grow(mask, 3.1, (1.5, 1, .8)), want_grow), fail
                assert state["reason"] == why and state["backend"] == "CPU", (fail, state)
                assert fake.contexts == 0 and "free_mb" not in state
        assert state["blur"] == state["grow"] == 0, (fail, state)
        # said once, in plain words, with the driver call and error number at most: never a path or a name
        assert said[:-1] == ([READY] if fake.count.get("cuLaunchKernel", 0) >= start["cuLaunchKernel"] else []), said
        assert why in said[-1] and "The result is the same." in said[-1], said
        assert not any("Jane" in line or "Users" in line for line in said), said
    # too little graphics memory free for even one batch: said as that, not as a fault
    for free_mb in (100, 512.01, room_for(4, mask)):          # the last: the check fits, the grow (2 each side) doesn't
        state, said = {}, []
        with card(free_mb=free_mb):
            with acc.search("gpu", said.append, state):
                assert np.array_equal(segment._grow(mask, 3.1, (1.5, 1, .8)), want_grow)
                assert np.array_equal(acc.gaussian_filter(src, [1.1, 0.9, 0.65]), want_blur)
        assert state["reason"] == acc.WHY_MEMORY and acc.WHY_MEMORY in said[-1], (state, said)
    # a filter fails after others worked: those stay counted, and the model is still right
    state, said = {}, []
    with card(fail={"cuLaunchKernel": (start["cuLaunchKernel"] + 4, 719)}):
        with acc.search("gpu", said.append, state):
            assert np.array_equal(acc.gaussian_filter(src, [1.1, 0.9, 0.65]), want_blur)      # 3 launches
            assert np.array_equal(segment._grow(mask, 3.1, (1.5, 1, .8)), want_grow)          # fails on its 2nd step
            assert np.array_equal(acc.gaussian_filter(src, [1.1, 0.9, 0.65]), want_blur)
    assert (state["blur"], state["grow"], state["reason"]) == (1, 0, acc.WHY_FILTER), state
    assert len(said) == 2 and said[0] == READY and "cuLaunchKernel (719)" in said[1], said


def test_small_steps_stay_on_the_cpu():
    """Sending a small volume to the card costs more than it saves. "Automatic" keeps steps
    under 1,048,576 voxels on the CPU; asked to prefer the card, the limit is 32,768."""
    if not scipy_adds_like_the_kernels():
        return
    for mode, shape, on_card in (("auto", (64, 128, 128), True), ("auto", (64, 128, 127), False),
                                 ("gpu", (32, 32, 32), True), ("gpu", (32, 32, 31), False)):
        src = sample(shape, seed=3)
        state = {}
        with card():
            with acc.search(mode, print, state):
                assert np.array_equal(acc.gaussian_filter(src, [1.0, 0.8, 0.8]), ndi.gaussian_filter(src, [1.0, 0.8, 0.8]))
                assert np.array_equal(segment._grow(src > 900, 2.0, (1.0, 1.0, 1.0)), segment._grow_steps(src > 900, 2, 2))
        assert (state["blur"], state["grow"]) == ((1, 1) if on_card else (0, 0)), (mode, shape, state)


def check_whole_search(make_card):
    vol = fake_chest()
    with acc.search("cpu", print, {}):
        before = segment.segment(vol, SPACING)
    for free_mb in (4096, room_for(23, vol.astype(np.float32))):      # in one go, and 23 slices at a time
        state, said = {}, []
        with make_card(free_mb=free_mb):
            with acc.search("gpu", said.append, state):
                after = segment.segment(vol, SPACING)
        assert "reason" not in state and state["blur"] > 0 and state["grow"] > 0, (state, said)
        for key in MASKS:
            assert np.array_equal(before[key], after[key]), key
        assert before["repairs"] == after["repairs"] and before.get("warnings") == after.get("warnings")
    return state


def test_whole_search_is_the_same():
    """A whole tissue search with the card doing its part gives the same model, voxel for
    voxel, with the same repairs and warnings, also when the card has little memory."""
    if not scipy_adds_like_the_kernels():
        return
    state = check_whole_search(card)
    print("Same model with the stand-in card:", {k: state[k] for k in ("blur", "grow", "batches")})


def test_app_says_what_the_search_ran_on():
    """In the app: the progress box and report.json name the card and count its steps, and
    the model is the one the CPU makes."""
    if not scipy_adds_like_the_kernels():
        return
    from ribprint.app.session import Session

    def run(mode, tmp, fake):
        s = Session()
        s.open(tmp)
        seen = []
        for step in ("open", "find"):
            if step == "find":
                s.find_tissues({"processing": mode})
            while s.job["busy"]:
                seen.append(s.status())
                time.sleep(0.05)
            assert not s.job["error"], s.job["log"]
        return s, seen, list(s.job["log"])
    with tempfile.TemporaryDirectory() as tmp:
        write_dicom(fake_chest(), tmp)
        cpu, _, cpu_log = run("cpu", tmp, None)
        assert cpu.compute == {"mode": "cpu", "backend": "CPU", "grow": 0, "blur": 0, "batches": 0}
        assert not any("GPU" in line or "NVIDIA" in line for line in cpu_log), cpu_log
        with card() as fake:
            gpu, seen, log = run("gpu", tmp, fake)
        assert np.array_equal(cpu.auto, gpu.auto) and np.array_equal(cpu.fixes, gpu.fixes)
        done = gpu.compute
        assert done["device"] == FakeCuda.NAME and done["blur"] > 0 and done["grow"] > 0 and "reason" not in done
        assert gpu.status()["compute"] == done
        # while it ran, the progress box had the running count and the app's memory use
        busy = [s for s in seen if s["task"] == "finding tissues"]
        assert busy and all(s["compute"].get("mode") == "gpu" for s in busy) and any(s.get("ram_mb") for s in busy)
        assert READY in log
        assert f"NVIDIA card used for {done['blur']} smoothing and {done['grow']} growing steps of this search." in log
        gpu.export(tmp)
        while gpu.job["busy"]:
            time.sleep(0.05)
        assert gpu.last_report["processing"] == done


def test_on_this_computers_card():
    """With --require-gpu: the same comparisons on the real card, through the compiled kernels."""
    class real:
        def __init__(self, free_mb=4096):
            self.free_mb = free_mb

        def __enter__(self):
            # a real card's free memory can't be set, so small batches are forced another way
            room = int(self.free_mb * acc.MIB)
            self.patch = None if self.free_mb >= 4096 else patch.object(acc.Driver, "memory", return_value=room)
            if self.patch:
                self.patch.start()
            return None

        def __exit__(self, *a):
            if self.patch:
                self.patch.stop()
    state = {}
    with acc.search("gpu", print, state):
        pass
    if not state.get("device") or state.get("reason"):
        assert "--require-gpu" not in sys.argv, f"no usable NVIDIA card here: {state}"
        print("No NVIDIA card here: the checks on a real card were skipped.")
        return
    check_filters(real)
    print("Same model on", state["device"], check_whole_search(real))
    if "--timing" in sys.argv:          # how much the card saves on a scan-sized volume (takes a minute)
        big = np.random.default_rng(8).standard_normal((455, 512, 512), dtype=np.float32)
        for name, step in (("smoothing", lambda: segment.denoise(big, (.8, .7, .7), 1.1, False)),
                           ("growing by 6 mm", lambda: segment._grow(big > 3.8, 6, (.8, .7, .7)))):
            took, out = {}, {}
            for mode in ("cpu", "auto"):
                t = time.perf_counter()
                with acc.search(mode, lambda line: None, {}):
                    start = time.perf_counter()         # without the card's start-up and its check
                    out[mode] = step()
                    took[mode] = time.perf_counter() - start
                took[mode + " with start-up"] = time.perf_counter() - t
            assert np.array_equal(out["cpu"], out["auto"]), name
            print(f"{name}, 455 x 512 x 512: CPU {took['cpu']:.2f} s, card {took['auto']:.2f} s "
                  f"({took['auto with start-up']:.2f} s with its start-up and check); same result")


if __name__ == "__main__":
    t = time.time()
    test_kernels_are_the_ones_on_record()
    test_no_nvidia_card_is_the_ordinary_case()
    test_filters_match_the_cpu()
    test_check_turns_down_a_card_that_differs()
    test_any_failure_ends_on_the_cpu()
    test_small_steps_stay_on_the_cpu()
    test_whole_search_is_the_same()
    test_app_says_what_the_search_ran_on()
    test_on_this_computers_card()
    print(f"Acceleration test passed ({time.time() - t:.0f}s)")
