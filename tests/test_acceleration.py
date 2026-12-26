"""The NVIDIA path of the tissue search, checked on any computer (no NVIDIA card needed).
Run:  python tests/test_acceleration.py
      python tests/test_acceleration.py --require-gpu    also on this computer's own NVIDIA
                                                         card; fails if it has none
      python tests/test_acceleration.py --require-gpu --timing    and time it against the CPU

An NVIDIA card may only ever make the search faster: the model has to come out the same,
voxel for voxel. FakeCuda below stands in for NVIDIA's driver library and runs ribprint's
two kernels in NumPy, written out from ribprint/filters.cu line for line. So everything
around the kernels is tested here: cutting a volume into batches that overlap and each
step into short launches, the memory budget, the check against the CPU at the start of
every search, and going back to the CPU when anything at all goes wrong. PtxCard runs the
compiled kernels themselves (ribprint/filters.ptx), instruction by instruction
(tests/ptx_interpreter.py). What no test here can show is a real card and driver running
them, which is what --require-gpu is for, and what the app's own check does at the start
of every search.
"""
import ctypes as c
import hashlib
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import rules_only  # noqa: E402, F401
from ribprint import accelerate as acc, segment, stopping  # noqa: E402
import ptx_interpreter  # noqa: E402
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

    def __init__(self, free_mb=4096.0, fail=None, wrong=None, speed=float("inf"), stalls=None):
        self.room, self.total = int(free_mb * acc.MIB), 6144 * acc.MIB
        self.fail = dict(fail or {})    # {"cuInit": (0, 100)}: after 0 good calls, answer error 100
        self.wrong = wrong              # "blur" or "grow": a card that gets one number wrong
        self.buffers, self.contexts, self.peak = {}, 0, 0
        self.count, self.problems, self.left_behind = {}, [], 0
        # Its clock is made up too (the search reads it through accelerate.clock): a launch
        # takes its taps divided by `speed`, plus what `stalls` adds to that launch.
        self.speed, self.stalls, self.now = speed, dict(stalls or {}), 0.0
        self.launches = []              # (taps, seconds) of every launch, in order
        self.waiting = False            # a launch was sent and not yet waited for
        self.partly = {}                # buffer -> (voxels, how many of them the launches so far have done)
        self.kept = None                # the step being launched, so that its launches share one answer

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
        self.waiting = False                # whatever was still running ends with the context

    def _cuCtxSynchronize(self):
        self.waiting = False

    def whole(self, address):
        """A buffer is about to be read: every voxel of the step that wrote it must have had a thread."""
        for start in [k for k in self.partly if k <= address < k + len(self.buffers.get(k, ()))]:
            voxels, done = self.partly.pop(start)
            if done < voxels:
                self.problems.append(f"read after only {done} of {voxels} voxels were given a thread")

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
        self.partly.pop(buffer.value, None)
        if self.buffers.pop(buffer.value, None) is None:
            self.problems.append("freed a buffer that isn't there")

    def _cuMemcpyHtoD_v2(self, to, source, size):
        self.block(to.value, size.value)[:] = np.frombuffer(c.string_at(source.value, size.value), np.uint8)

    def _cuMemcpyDtoH_v2(self, to, source, size):
        if self.waiting:
            self.problems.append("a result was fetched before its launch was waited for")
        self.whole(source.value)
        c.memmove(to.value, self.block(source.value, size.value).ctypes.data, size.value)

    def _cuLaunchKernel(self, function, grid, gy, gz, threads, ty, tz, shared, stream, params, extra):
        """One launch: a thread for each voxel from `first` on, `grid` blocks of `threads`."""
        def arg(i, kind):
            return kind.from_address(params[i]).value
        blur = function.value == 12
        if len(params) != (9 if blur else 8) or (gy, gz, ty, tz) != (1, 1, 1, 1):
            self.problems.append("a launch the kernels aren't written for")
        if self.waiting:
            self.problems.append("a launch was sent before the one before it was waited for")
        self.waiting = True
        source, to = arg(0, c.c_void_p), arg(1, c.c_void_p)
        nx, ny, nz, how, radius, first = (arg(i, c.c_int) for i in range(2, 8))
        n = nx * ny * nz
        last = min(n, first + grid * threads)
        size = 4 if blur else 1
        self.whole(source)
        if first == 0:
            # A new step. Its output is spoiled first, so that a voxel no launch of the step
            # reaches shows up as a wrong answer (a real card would quietly keep an old value).
            self.block(to, size * n)[:] = 0xA5
            self.partly[to] = (n, 0)
            self.kept = None
        done = self.partly.get(to, (n, 0))[1]
        if first > done:
            self.problems.append(f"voxels {done} to {first} were skipped between two launches")
        self.partly[to] = (n, max(done, last))
        self.kernel("blur" if blur else "grow", (params, grid, threads),
                    (source, to, (nz, ny, nx), how, radius, first, last, arg(8, c.c_void_p) if blur else None))
        taps = (last - first) * (2 * radius + 1)
        took = (taps / self.speed if taps else 0.0) + self.stalls.get(len(self.launches), 0.0)
        self.launches.append((taps, took))
        self.now += took

    def kernel(self, name, launch, args):
        """The kernel's answer for voxels `first` to `last`, worked out in NumPy."""
        source, to, shape, how, radius, first, last, weights = args
        n = shape[0] * shape[1] * shape[2]
        key = (name, source, to, shape, how, radius)
        if self.kept is None or self.kept[0] != key:        # worked out once for all launches of a step
            if name == "blur":
                weight = self.block(weights, 8 * (radius + 1)).view(np.float64)
                out = blur_kernel(self.block(source, 4 * n).view(np.float32).reshape(shape), how, radius, weight)
                if self.wrong == "blur":        # off by the smallest step a float32 can take
                    out.flat[n // 2] = np.nextafter(out.flat[n // 2], np.float32(np.inf))
            else:
                out = grow_kernel(self.block(source, n).reshape(shape) != 0, how, radius)
                if self.wrong == "grow":
                    out.flat[n // 2] ^= True
            self.kept = (key, out.ravel())
        out = self.kept[1]
        if name == "blur":
            self.block(to, 4 * n).view(np.float32)[first:last] = out[first:last]
        else:
            self.block(to, n)[first:last] = out[first:last]


class PtxCard(FakeCuda):
    """FakeCuda, but its launches run the shipped kernels themselves (ribprint/filters.ptx),
    instruction by instruction, in tests/ptx_interpreter.py."""
    KERNELS = ptx_interpreter.parse((ROOT / "ribprint" / "filters.ptx").read_text(encoding="ascii"))

    def kernel(self, name, launch, args):
        params, grid, threads = launch
        ptx_interpreter.Launch(self.KERNELS[name], params, grid, threads, self.buffers, self.problems).run()


class card:
    """`with card(...) as fake:` the search finds this stand-in instead of a real driver.
    On leaving, nothing may be left behind and nothing may have been used out of bounds.
    `card(ptx=True)` runs the compiled kernels themselves (PtxCard)."""
    def __init__(self, ptx=False, **kw):
        self.fake = (PtxCard if ptx else FakeCuda)(**kw)

    def __enter__(self):
        self.patch = patch.multiple(acc, _load=lambda: self.fake, clock=lambda: self.fake.now)
        self.patch.start()
        return self.fake

    def __exit__(self, kind, error, trace):
        self.patch.stop()
        if kind is None:
            f = self.fake
            assert not f.problems, f.problems
            assert not f.waiting, "the last launch was never waited for"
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
        assert state["mode"] == used and acc.DEFAULT_MODE == "auto"      # a card that passes the check is used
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


def test_compiled_kernels_give_the_same_numbers():
    """The kernels a card is given are the compiled file, filters.ptx, not filters.cu. Run
    instruction by instruction (tests/ptx_interpreter.py), every instruction in it, they
    must give the CPU's numbers: in the check at the start of every search, and at the
    edges (a blur wider than the volume, a slice or a row of one voxel, launches that end
    part-way through a block of threads)."""
    if not scipy_adds_like_the_kernels():
        return
    for k in PtxCard.KERNELS.values():
        k.ran.clear()
    state, said = {}, []
    with card(ptx=True) as fake:
        with acc.search("gpu", said.append, state):
            pass
    assert said == [READY] and "reason" not in state and fake.count["cuLaunchKernel"] > 100, (said, state)
    with card(ptx=True):
        driver = acc.Driver(dict(grow=0, blur=0, batches=0))
        driver.open()
        try:
            for shape, sigma in (((2, 3, 140), (1.6, 1.6, 0.4)), ((13, 1, 70), (2.2, 0.9, 3.1)),
                                 ((1, 33, 29), (0.6, 4.0, 1.0))):
                src = sample(shape, seed=sum(shape))
                steps, halo = acc._blur_steps(sigma)
                assert np.array_equal(driver.run(src, "blur", steps, halo, most_voxels=256),
                                      ndi.gaussian_filter(src, sigma)), (shape, sigma)
            src = sample((3, 9, 31), seed=1)            # a blur of radius 0: the center times its weight
            assert np.array_equal(driver.run(src, "blur", [(1, 0, np.array([0.5]))], 0, most_voxels=256), src * 0.5)
            # Mirrored at both ends, again and again: blurs of every radius class wider than the volume.
            # The compiled loop handles taps in fours, each with its own copy of the mirroring.
            for axis in range(3):
                for n in range(1, 6):
                    for radius in range(8, 12):
                        sigma = [0.0, 0.0, 0.0]
                        sigma[axis] = radius / 4
                        shape = [2, 3, 2]
                        shape[axis] = n
                        src = sample(tuple(shape), seed=n + radius)
                        steps, halo = acc._blur_steps(sigma)
                        assert steps[0][1] == radius
                        assert np.array_equal(driver.run(src, "blur", steps, halo), ndi.gaussian_filter(src, sigma)), (axis, n, radius)
            for shape, (nxy, nz), above in (((3, 14, 25), (2, 4), 900), ((21, 1, 1), (1, 3), 350), ((1, 19, 41), (3, 0), 850),
                                            ((6, 20, 30), (2, 9), 1000)):
                mask = sample(shape, seed=4) > above
                want = segment._grow_steps(mask, nxy, nz)
                assert 0.3 < want.mean() < 0.7, (shape, want.mean())      # wrong either way would show
                assert np.array_equal(driver.run(mask, "grow", acc._grow_steps(nxy, nz), nz, most_voxels=512), want), (shape, nxy, nz)
        finally:
            driver.close()
    for name, k in PtxCard.KERNELS.items():
        idle = sorted(set(range(len(k.code))) - k.ran)
        assert not idle, f"{name}: instructions no test reached, add a case that does: {[k.code[i] for i in idle]}"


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
                      ({"cuCtxSynchronize": (2, 702)}, acc.WHY_START),           # 702: ran too long, during the check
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
                      ({"cuCtxSynchronize": (start["cuCtxSynchronize"] + 1, 702)}, acc.WHY_FILTER),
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


def test_stop_is_not_a_failure_of_the_card():
    """Stop pressed during a step on the card: it ends between two launches (the last one is
    waited for), the card is let go (both checked on leaving `with card()`), and the search
    ends there. It must not be taken for a failing card and carry on with the CPU."""
    src = sample((80, 128, 128))
    pressed = threading.Event()
    for when in ("in a step", "in the check"):
        pressed.clear()
        state, said, after = {}, [], []
        with card() as fake:
            launch = fake.kernel
            count = [0]

            def kernel(*a):
                count[0] += 1
                if when == "in the check" or said:
                    pressed.set()                   # while the card is busy with this launch
                return launch(*a)
            fake.kernel = kernel
            try:
                with stopping.watch(pressed), acc.search("gpu", said.append, state):
                    acc.gaussian_filter(src, [1.1, 0.9, 0.65])
                    after.append("carried on")
                raise AssertionError("Stop was swallowed")
            except stopping.Stopped:
                pass
        assert not after and "reason" not in state, (when, state)
        assert said == ([READY] if when == "in a step" else []), said


def test_launch_sizes_follow_the_time_they_take():
    """How the size of the next launch is chosen, for each kernel and direction on its own:
    double after a quick launch of the full size (up to PACE_MOST), halve after a long one
    (down to PACE), and leave the card alone after STRIKES slow launches of the smallest
    size in a row, of whatever kind."""
    with card():
        d = acc.Driver({})
    x, z, grow = ("blur", 2), ("blur", 0), ("grow", 1)
    pace = lambda key: d.pace.get(key, acc.PACE)        # noqa: E731
    quick, fair = acc.BRISK / 2, (acc.BRISK + acc.LONG) / 2
    long, slow = (acc.LONG + acc.SLOW) / 2, acc.SLOW * 2
    d.keep_pace(x, quick, False)            # the end of a step, shorter than the rest: says nothing
    assert pace(x) == acc.PACE
    for _ in range(40):
        d.keep_pace(x, quick, True)
    assert (pace(x), pace(z), pace(grow)) == (acc.PACE_MOST, acc.PACE, acc.PACE)
    d.keep_pace(x, fair, True)
    assert pace(x) == acc.PACE_MOST
    d.keep_pace(x, slow, True)
    assert pace(x) == acc.PACE_MOST // 2 and d.strikes == 0
    for _ in range(40):
        d.keep_pace(x, long, True)
    assert pace(x) == acc.PACE and d.strikes == 0                    # long, not slow: kept at the smallest
    for _ in range(acc.STRIKES - 1):
        d.keep_pace(x, slow, True)
    d.keep_pace(x, quick, False)            # a short end of a step proves nothing either way
    assert d.strikes == acc.STRIKES - 1
    d.keep_pace(grow, fair, True)           # a full launch in time, of any kind: the count starts again
    assert d.strikes == 0
    for _ in range(acc.STRIKES - 1):
        d.keep_pace(z, slow, True)
    try:
        d.keep_pace(grow, slow, False)      # slow is slow, whichever kernel or direction
        raise AssertionError("a card this slow should be left alone")
    except acc.Slow as error:
        assert acc._why(error, acc.WHY_FILTER) == acc.WHY_SLOW and str(error).startswith("grow launches took")


def test_slow_cards_get_short_launches():
    """A card is busy until a launch is over, and Windows resets a card that stays busy for
    about two seconds. So a step goes to the card in launches whose size follows the time
    they take (on the stand-in's made-up clock here). A step is done whole whatever the
    sizes, a hiccup doesn't lose the card, and a card too slow even for the smallest
    launches is left alone, the CPU doing the rest, with the same result."""
    if not scipy_adds_like_the_kernels():
        return
    src = sample((40, 128, 128), seed=5)
    sigma = [1.1, 0.9, 0.65]
    want = ndi.gaussian_filter(src, sigma)
    with card() as fake:
        with acc.search("gpu", print, {}):
            checked = len(fake.launches)                # launches of the check at the start
    for speed, stalls, slow in ((1e12, {}, False), (1e9, {}, False), (2e8, {}, False),
                                (1e9, {checked: 0.4, checked + 1: 0.4}, False),     # two hiccups: still in use
                                (4e7, {}, True)):
        state, said = {}, []
        with card(speed=speed, stalls=stalls) as fake:
            with acc.search("gpu", said.append, state):
                assert len(fake.launches) == checked
                assert np.array_equal(acc.gaussian_filter(src, sigma), want), speed
                middle = len(fake.launches)
                assert np.array_equal(acc.gaussian_filter(src, sigma), want), speed
        first, second = fake.launches[checked:middle], fake.launches[middle:]
        work = first + second
        assert all(taps <= acc.PACE_MOST * 1.01 for taps, _ in work)
        if slow:
            assert state["reason"] == acc.WHY_SLOW and state["blur"] == 0 and not second, state
            assert sum(took > acc.SLOW for _, took in work) == acc.STRIKES, work
            assert len(said) == 2 and acc.WHY_SLOW in said[1] and "The result is the same." in said[1], said
            assert all(taps <= acc.PACE * 1.01 for taps, _ in work)        # it never got more than the smallest
        else:
            assert "reason" not in state and state["blur"] == 2, (speed, state)
            assert max(took for _, took in work) <= acc.SLOW + max(stalls.values(), default=0), work
        if speed == 2e8:            # about 20 ms a launch: they stay the smallest, two to a step
            assert len(first) == len(second) == 6 and all(taps <= acc.PACE for taps, _ in work), work
        if speed == 1e12:           # quick: they grow, so the next time each step needs a single launch
            assert len(first) == 6 and len(second) == 3, work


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
        assert np.array_equal(cpu.auto, gpu.auto) and np.array_equal(cpu.auto_fixed, gpu.auto_fixed)
        assert np.array_equal(cpu.fixes, gpu.fixes)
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
    test_compiled_kernels_give_the_same_numbers()
    test_any_failure_ends_on_the_cpu()
    test_stop_is_not_a_failure_of_the_card()
    test_launch_sizes_follow_the_time_they_take()
    test_slow_cards_get_short_launches()
    test_small_steps_stay_on_the_cpu()
    test_whole_search_is_the_same()
    test_app_says_what_the_search_ran_on()
    test_on_this_computers_card()
    print(f"Acceleration test passed ({time.time() - t:.0f}s)")
