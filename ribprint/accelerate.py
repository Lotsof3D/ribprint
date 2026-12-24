"""Optional NVIDIA (CUDA) help for two slow steps of the tissue search: float32
Gaussian smoothing and growing a mask outward.

It must never change the model. The two kernels (filters.cu, shipped compiled as
filters.ptx) do the same sums as SciPy on the CPU, in the same order, in double
precision, with no fused multiply-add, rounded to float32 after each axis, so the
numbers come out the same bit for bit. That is not taken on trust: at the start of
every search both kernels are run on a small made-up volume and compared with the
CPU (Driver.verify). A card, driver or SciPy build that answers differently is not
used, and the search runs on the CPU as it always did.

No CUDA package or graphics card is needed to import this module. The search worker
owns its CUDA context. The CPU always has the original input if a batch fails.

The kernels are compiled for the oldest cards and drivers that can run them (see
packaging/compile_filters.py), and a step is run as many short launches (Driver.launch),
so that a slow card is never busy for long at a time.
"""
import ctypes as c
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import sys
import time

import numpy as np

from .stopping import check, ndi

_active = ContextVar("ribprint_gpu", default=None)
MIB = 1 << 20
ptr = c.c_void_p
ref = c.byref

# Plain words for the page and the report: why a search that could have used the card didn't.
WHY_START = "this NVIDIA card or its driver can't run ribprint's GPU filters"
WHY_CHECK = "the GPU check did not give the same numbers as the CPU"
WHY_MEMORY = "not enough free graphics memory"
WHY_FILTER = "a GPU filter failed part-way"
WHY_SLOW = "the graphics card was too slow to help"

# How much of a step one launch does. A card is busy until a launch is over, and an older
# card can't be interrupted: the screen can't be redrawn meanwhile, and Windows resets the
# driver of a card that stays busy for about two seconds (the screen goes black for a
# moment and the search loses the card). So a step is cut into launches of a few
# milliseconds each. Their size is counted in taps (voxels times the neighbors each one
# reads). A search starts with the smallest launches, and the size then follows the time
# they are seen to take, for each kernel and direction on its own (a blur up and down the
# slices reads memory more slowly than one along a row).
PACE, PACE_MOST = 1 << 22, 1 << 28              # taps a launch: the first and smallest, and the most
BRISK, LONG = 0.004, 0.016                      # seconds: under BRISK the launches grow, over LONG they shrink
SLOW, STRIKES = 0.05, 3                         # this many launches of the smallest size, each slower than SLOW:
                                                # the card would be slower than the CPU, and is left alone
clock = time.perf_counter                       # under a name of its own, so that a test can put in a made-up clock

# The Processing choice of a search when none was made (the page selects the same one,
# and a test holds the two together). "auto": a card is used when it passes the check.
DEFAULT_MODE = "auto"
MODES = ("auto", "gpu", "cpu")


class GpuError(RuntimeError):
    """Raised by this module only, so its text (a driver call and an error number) is safe to log."""


class Differs(GpuError):
    """The card ran a kernel and answered, but not with the CPU's numbers."""


class Slow(GpuError):
    """The card works, but its launches stay long however small they are made."""


def _load():
    """NVIDIA's driver library. OSError when this computer has none."""
    if sys.platform == "win32":
        return c.WinDLL("nvcuda.dll", winmode=0x800)      # from System32 only
    return c.CDLL("libcuda.so.1")


class Driver:
    def __init__(self, state):
        self.state = state
        self.ctx = ptr()
        self.module = ptr()
        self.pace, self.strikes = {}, 0        # launch sizes by (kernel, axis or mode); slow launches in a row
        self.lib = _load()

    def call(self, fn, *args):
        error = getattr(self.lib, fn)(*args)
        if error:
            raise GpuError(f"{fn} ({error})")

    def open(self):
        self.call("cuInit", 0)
        device = c.c_int()
        self.call("cuDeviceGet", ref(device), 0)
        name = c.create_string_buffer(128)
        self.call("cuDeviceGetName", name, len(name), device)
        self.call("cuCtxCreate_v2", ref(self.ctx), 0, device)
        code = Path(__file__).with_name("filters.ptx").read_bytes()
        self.call("cuModuleLoadData", ref(self.module), code)
        self.functions = {}
        for key in ("grow", "blur"):
            fn = ptr()
            self.call("cuModuleGetFunction", ref(fn), self.module, key.encode())
            self.functions[key] = fn
        self.state.update(device=name.value.decode(errors="replace"), backend="CPU + NVIDIA card")
        self.memory()

    def memory(self):
        free, total = c.c_size_t(), c.c_size_t()
        self.call("cuMemGetInfo_v2", ref(free), ref(total))
        self.state.update(free_mb=free.value // MIB, total_mb=total.value // MIB)
        return free.value

    def close(self):
        if self.ctx:
            self.lib.cuCtxDestroy_v2(self.ctx)
            self.ctx = ptr()

    @contextmanager
    def buffer(self, size):
        buf = ptr()
        self.call("cuMemAlloc_v2", ref(buf), c.c_size_t(size))
        try:
            yield buf
        finally:
            self.lib.cuMemFree_v2(buf)

    def upload(self, dest, array):
        self.call("cuMemcpyHtoD_v2", dest, ptr(array.ctypes.data), c.c_size_t(array.nbytes))

    def launch(self, key, params, left, taps, most=None):
        """One launch, waited for: the next voxels of a step, of which `left` remain, each
        reading `taps` neighbors. `key` is (kernel, axis or mode). Returns how many voxels
        it did. `most` fixes the size (the check uses it); otherwise it follows the pace."""
        wanted = most or max(256, self.pace.get(key, PACE) // taps // 256 * 256)
        count = min(left, wanted)
        began = clock()
        self.call("cuLaunchKernel", self.functions[key[0]], (count + 255) // 256, 1, 1, 256, 1, 1, 0, None, params, None)
        self.call("cuCtxSynchronize")
        if not most:                            # a size the check asked for says nothing about the pace
            self.keep_pace(key, clock() - began, count == wanted)
        return count

    def keep_pace(self, key, took, full):
        """The size of the next launches like the last one, from the time it took. Only a
        launch of the full size shows there is time to spare (the last one of a step is
        often shorter); a slow one shows it either way."""
        pace = self.pace.get(key, PACE)
        if took > LONG and pace > PACE:
            self.pace[key] = pace // 2
        elif took > SLOW:                       # as small as launches get, and still slow
            self.strikes += 1
            if self.strikes >= STRIKES:
                raise Slow(f"{key[0]} launches took {took * 1000:.0f} ms")
        elif full:
            self.strikes = 0
            if took < BRISK and pace < PACE_MOST:
                self.pace[key] = pace * 2

    def run(self, src, name, steps, halo, most_slices=None, most_voxels=None):
        """`steps` over `src`, a batch of slices at a time. Each batch takes `halo` extra
        slices on both sides, so that every slice kept sees its true neighbors. A step
        over a batch is one launch or several, each starting where the last one ended."""
        # Two buffers, never more than 384 MiB total, keep 512 MiB free for display.
        budget = min(384 * MIB, (self.memory() - 512 * MIB) // 2)
        plane = src.shape[1] * src.shape[2] * src.itemsize
        depth = min(src.shape[0], budget // (2 * plane))
        if most_slices:
            depth = min(depth, most_slices)
        if depth <= 2 * halo and depth < len(src):
            raise GpuError("low VRAM")
        stride = depth if depth == src.shape[0] else depth - 2 * halo
        result = np.empty(src.shape, src.dtype)
        size = depth * plane
        with self.buffer(size) as a, self.buffer(size) as b, self.buffer(1024) as weights:
            self.memory()
            for start in range(0, len(src), stride):
                end = min(len(src), start + stride)
                left, right = max(0, start - halo), min(len(src), end + halo)
                part = np.ascontiguousarray(src[left:right])
                self.upload(a, part)
                for axis, radius, coeff in steps:
                    first = c.c_int(0)
                    args = [a, b, *(c.c_int(n) for n in (*part.shape[::-1], axis, radius)), first]
                    if coeff is not None:
                        self.upload(weights, coeff)
                        args.append(weights)
                    params = (ptr * len(args))(*(c.addressof(v) for v in args))
                    # neighbors read per voxel: a blur reads along a line, a growth in a plus
                    # shape or a square in the slice (modes 0 and 1), or along a line (mode 2)
                    taps = 2 * radius + 1 if name == "blur" or axis == 2 else (5, 9)[axis]
                    while first.value < part.size:      # the driver reads `first` anew at every launch
                        check()     # Stop is noticed between launches: each one is waited for
                        first.value += self.launch((name, axis), params, part.size - first.value, taps, most_voxels)
                    a, b = b, a
                self.call("cuMemcpyDtoH_v2", ptr(result[start:].ctypes.data),
                          ptr(a.value + (start - left) * plane), c.c_size_t((end - start) * plane))
                self.state["batches"] += 1
        self.memory()
        self.state[name] += 1
        return result

    def verify(self):
        """Both kernels on a small made-up volume, cut into several batches and each
        batch into several launches, against the CPU. Any difference at all raises:
        this card is then left alone for the search."""
        from . import segment      # here, not at the top: segment imports this module
        rng = np.random.default_rng(20261219)
        vol = (rng.standard_normal((28, 30, 34)) * 300).astype(np.float32)
        counts = {k: self.state[k] for k in ("blur", "grow", "batches")}
        try:
            # radii 5, 3, 10 and 4, 3: every way the compiled blur splits up its loop
            for sigma in ((1.2, 0.8, 2.5), (0.0, 1.1, 0.7)):
                steps, halo = _blur_steps(sigma)
                if not np.array_equal(self.run(vol, "blur", steps, halo, most_slices=2 * halo + 5, most_voxels=4096),
                                      ndi.gaussian_filter(vol, sigma)):
                    raise Differs("smoothing check")
            mask = vol > 800             # about half of it is grown over: a wrong voxel either way shows
            if not np.array_equal(self.run(mask, "grow", _grow_steps(3, 2), 2, most_slices=9, most_voxels=2560),
                                  segment._grow_steps(mask, 3, 2)):
                raise Differs("growth check")
        finally:
            self.state.update(counts)      # the check is not part of the search's own count


class Search:
    def __init__(self, mode, log):
        self.mode, self.log = mode, log
        self.driver = None
        self.state = dict(mode=mode, backend="CPU", grow=0, blur=0, batches=0)

    def fallback(self, error, why):
        if self.driver:
            self.driver.close()
            self.driver = None
        # only this module's own errors are worded safely; others may name a file or folder
        detail = str(error) if isinstance(error, GpuError) else type(error).__name__
        self.state.update(backend="CPU", reason=why)
        self.state.pop("free_mb", None)
        self.log(f"Using the CPU for the rest of this search: {why} ({detail}). The result is the same.")

    def apply(self, src, name, steps, halo):
        if not self.driver or src.size < (1048576 if self.mode == "auto" else 32768):
            return None
        try:
            return self.driver.run(src, name, steps, halo)
        except Exception as error:
            self.fallback(error, _why(error, WHY_FILTER))
            return None


def _why(error, otherwise):
    if isinstance(error, Slow):
        return WHY_SLOW
    # 2 is the driver's "out of memory", whichever call it comes from
    memory = isinstance(error, MemoryError) or (isinstance(error, GpuError)
                                                and (str(error) == "low VRAM" or str(error).endswith(" (2)")))
    return WHY_MEMORY if memory else otherwise


@contextmanager
def search(mode, log, state):
    """Run a tissue search inside this: its smoothing and growing go to the NVIDIA card
    when there is one that passes the check, and `state` says what was used."""
    job = Search(mode if mode in MODES else DEFAULT_MODE, log)
    state.clear()
    state.update(job.state)
    job.state = state
    token = _active.set(job)

    def no_card():      # the ordinary case on most computers, not a failure: said only if a card was asked for
        state["no_gpu"] = True
        if job.mode == "gpu":
            log("No NVIDIA graphics card found, so this search runs on the CPU.")
    try:
        if job.mode != "cpu":
            try:
                driver = Driver(state)
            except OSError:
                no_card()                       # no NVIDIA driver on this computer
            except Exception as error:
                job.fallback(error, WHY_START)
            else:
                job.driver = driver
                try:
                    driver.open()
                except Exception as error:
                    if isinstance(error, GpuError) and str(error) == "cuInit (100)":
                        job.driver = None       # a driver, but no card for it (100: "no device")
                        no_card()
                    else:
                        job.fallback(error, _why(error, WHY_START))
                else:
                    try:
                        driver.verify()
                        log(f"Graphics card ready: {state['device']} gave the same numbers as the CPU in a check just now.")
                    except Exception as error:
                        # "not the same numbers" only for a wrong answer; a call that failed is the card or its driver
                        job.fallback(error, _why(error, WHY_CHECK if isinstance(error, Differs) else WHY_START))
        yield
    finally:
        _active.reset(token)
        if job.driver:
            job.driver.close()
        state.pop("free_mb", None)


def _grow_steps(nxy, nz):
    # kernel modes: 0 grows by a plus shape in the slice, 1 by a square, 2 up and down
    steps = [(i % 2, 1, None) for i in range(nxy)]
    if nz:
        steps.append((2, nz, None))
    return steps


def grow(mask, nxy, nz):
    """segment._grow on the card, or None to have the caller do it on the CPU."""
    job = _active.get()
    if not job or not job.driver or mask.dtype != np.bool_ or mask.ndim != 3:
        return None
    if nxy + nz <= 0 or min(nxy, nz) < 0 or max(nxy, nz) > 128:
        return None
    return job.apply(mask, "grow", _grow_steps(nxy, nz), nz)


def _blur_steps(sigma):
    """(steps, halo) for scipy.ndimage.gaussian_filter(src, sigma), or None when a blur
    is too wide for the kernel's weight table."""
    steps, halo = [], 0
    for axis, s in enumerate(sigma):
        radius = int(4 * s + 0.5)
        if radius > 127:
            return None
        if radius > 0:
            # Get the installed SciPy version's exact symmetric coefficients.
            impulse = np.zeros(2 * radius + 1, np.float64)
            impulse[radius] = 1
            weights = ndi.gaussian_filter1d(impulse, s, mode="constant")[radius:]
            steps.append((axis, radius, weights))
            if axis == 0:
                halo = radius
    return steps, halo


def gaussian_filter(src, sigma):
    """scipy.ndimage.gaussian_filter(src, sigma), on the card when one is in use."""
    job = _active.get()
    if job and job.driver and src.dtype == np.float32 and src.ndim == 3:
        if np.ndim(sigma) == 0:
            sigma = [sigma] * 3
        plan = _blur_steps(sigma) if len(sigma) == 3 else None      # anything else: SciPy's to judge
        if plan and plan[0]:
            result = job.apply(src, "blur", *plan)
            if result is not None:
                return result
    return ndi.gaussian_filter(src, sigma)
