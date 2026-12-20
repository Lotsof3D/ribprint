"""Runs the PTX of ribprint/filters.ptx in NumPy, for tests/test_acceleration.py.

ribprint ships its two NVIDIA kernels compiled (filters.ptx), and a compiled file can hide
what its source doesn't show: sums done in another order, a multiply and an add fused into
one rounding, a read past the end of an array. This runs the shipped file itself, one
instruction at a time, as a card would: every thread of a launch at once, each with its
own place in the program (the threads at the earliest place take the next step together).
It knows only the instructions these kernels use, in the forms the pinned compiler writes
them, and stops at anything else rather than guess what it means.

What it shares with a card is the meaning of each instruction, from NVIDIA's PTX manual.
What it can't show is a card or driver that gets those wrong. That is what the app's own
check against the CPU, at the start of every search, is for.
"""
import ctypes as c
import re
import struct

import numpy as np

STEPS_MOST = 1_000_000          # instructions a launch may take before it is called stuck


def _wrap(x, bits):
    """Two's complement wrap-around of integers kept as int64 (which wrap at 64 bits themselves)."""
    if bits == 64:
        return np.asarray(x, np.int64)
    half = 1 << (bits - 1)
    return ((x + half) & ((1 << bits) - 1)) - half


def _operand(text):
    text = text.strip()
    if text.startswith("["):                                    # memory: [%rd1+-8], [blur_param_0]
        m = re.fullmatch(r"\[([%\w.]+)(?:\+(-?\d+))?\]", text)
        return ("mem", m.group(1), int(m.group(2) or 0))
    if text in ("%tid.x", "%ntid.x", "%ctaid.x", "%nctaid.x"):
        return ("special", text)
    if text.startswith("%"):
        return ("reg", text)
    if re.fullmatch(r"0d[0-9A-Fa-f]{16}", text):
        return ("imm", struct.unpack(">d", bytes.fromhex(text[2:]))[0])
    if re.fullmatch(r"0f[0-9A-Fa-f]{8}", text):
        return ("imm", np.float32(struct.unpack(">f", bytes.fromhex(text[2:]))[0]))
    if re.fullmatch(r"-?\d+", text):
        return ("imm", int(text))
    if re.fullmatch(r"\w+", text):
        return ("label", text)
    raise ValueError(f"an operand this interpreter doesn't know: {text}")


class Kernel:
    def __init__(self, name, params, body):
        self.name = name
        self.params = [re.fullmatch(r"\s*\.param\s+\.(u64|u32|s32)\s+(\w+)\s*", p).groups() for p in params.split(",")]
        self.code, self.labels = [], {}
        for line in body.splitlines():
            line = line.split("//")[0].strip()
            if not line or line.startswith(".reg"):
                continue
            if re.fullmatch(r"\w+:", line):
                self.labels[line[:-1]] = len(self.code)
                continue
            m = re.fullmatch(r"(?:@(!?)(%p\d+)\s+)?([a-z][\w.]*)\s*(.*?);", line)
            if not m:
                raise ValueError(f"a line this interpreter doesn't know: {line}")
            negate, guard, op, rest = m.groups()
            if op not in OPS and op not in ("bra", "bra.uni", "ret"):
                raise ValueError(f"an instruction this interpreter doesn't know: {op}")
            args = [_operand(a) for a in rest.split(",")] if rest else []
            self.code.append((op, args, (guard, negate == "!") if guard else None))
        self.ran = set()                # instructions that some thread has carried out


def parse(text):
    """The kernels of a PTX file, by name."""
    found = re.findall(r"\.visible \.entry (\w+)\(\s*(.*?)\)\s*\{(.*?)\n\}", text, re.S)
    if not found or ".version" not in text:
        raise ValueError("not a PTX file this interpreter can read")
    return {name: Kernel(name, params, body) for name, params, body in found}


class Launch:
    """One launch of a kernel: `grid` blocks of `block` threads, its parameters read from
    `params` as cuLaunchKernel would, its global memory the buffers of `memory` (a dict
    {address: uint8 array}). Anything done outside those buffers goes into `problems`."""

    def __init__(self, kernel, params, grid, block, memory, problems):
        self.k, self.memory, self.problems = kernel, memory, problems
        n = grid * block
        lane = np.arange(n, dtype=np.int64)
        self.special = {"%tid.x": lane % block, "%ntid.x": np.full(n, block, np.int64),
                        "%ctaid.x": lane // block, "%nctaid.x": np.full(n, grid, np.int64)}
        kinds = {"u64": c.c_uint64, "u32": c.c_int32, "s32": c.c_int32}
        self.param = {name: kinds[kind].from_address(params[i]).value for i, (kind, name) in enumerate(kernel.params)}
        self.n, self.regs, self.written = n, {}, {}

    # ----- registers and memory -----

    def get(self, arg, lanes):
        kind, what = arg[0], arg[1]
        if kind == "imm":
            return what
        if kind == "special":
            return self.special[what][lanes]
        if kind != "reg" or what not in self.regs or not self.written[what][lanes].all():
            raise ValueError(f"{self.k.name}: {what} read before it was written")
        return self.regs[what][lanes]

    def put(self, arg, lanes, value):
        name = arg[1]
        if name not in self.regs:
            kind = (bool if name.startswith("%p") else np.float64 if name.startswith("%fd")
                    else np.float32 if name.startswith("%f") else np.int64)
            self.regs[name], self.written[name] = np.zeros(self.n, kind), np.zeros(self.n, bool)
        self.regs[name][lanes] = value
        self.written[name][lanes] = True

    def where(self, arg, lanes, size):
        """The byte address of a memory operand, for each of `lanes`."""
        _, base, offset = arg
        address = np.asarray(self.get(("reg", base), lanes), np.int64) + offset
        if np.any(address % size):
            self.problems.append(f"{self.k.name}: a {size}-byte value at an address that isn't a multiple of {size}")
        return address

    def blocks(self, address, size):
        """(lanes of `address` that fall in a buffer, that buffer, their offsets in it), per buffer."""
        hit = np.zeros(len(address), bool)
        for start, held in self.memory.items():
            inside = (address >= start) & (address + size <= start + len(held))
            if inside.any():
                hit |= inside
                yield inside, held, address[inside] - start
        if not hit.all():
            self.problems.append(f"{self.k.name}: {np.count_nonzero(~hit)} accesses outside the buffers")

    def load(self, arg, lanes, kind):
        size = np.dtype(kind).itemsize
        out = np.zeros(len(lanes), kind)
        for inside, held, offset in self.blocks(self.where(arg, lanes, size), size):
            out[inside] = held[offset[:, None] + np.arange(size)].view(kind).ravel()
        return out

    def store(self, arg, lanes, kind, value):
        size = np.dtype(kind).itemsize
        value = np.broadcast_to(np.asarray(value), len(lanes))
        raw = (value & 0xFF).astype(np.uint8) if kind == np.uint8 else value.astype(kind)
        for inside, held, offset in self.blocks(self.where(arg, lanes, size), size):
            held[offset[:, None] + np.arange(size)] = raw[inside].view(np.uint8).reshape(-1, size)

    # ----- running -----

    def run(self):
        code, labels, end = self.k.code, self.k.labels, len(self.k.code)
        pc = np.zeros(self.n, np.int64)
        for _ in range(STEPS_MOST):
            now = int(pc.min())
            if now == end:
                return
            lanes = np.flatnonzero(pc == now)
            op, args, guard = code[now]
            go = lanes
            if guard:
                yes = self.get(("reg", guard[0]), lanes) != guard[1]
                go = lanes[yes]
            pc[lanes] = now + 1
            if len(go):
                self.k.ran.add(now)
            if op in ("bra", "bra.uni"):
                pc[go] = labels[args[0][1]]
            elif op == "ret":
                pc[go] = end
            elif len(go):
                OPS[op](self, args, go)
        raise RuntimeError(f"{self.k.name}: still running after {STEPS_MOST} steps")


# ----- the instructions, as NVIDIA's PTX manual defines them -----

def _arith(fn, bits):
    def op(m, a, lanes):
        m.put(a[0], lanes, _wrap(fn(*(np.asarray(m.get(x, lanes), np.int64) for x in a[1:])), bits))
    return op


def _divide(keep_rest):
    def op(m, a, lanes):
        x, y = (np.asarray(m.get(v, lanes), np.int64) for v in a[1:])
        if np.any(y == 0):
            raise ZeroDivisionError(f"{m.k.name}: a division by zero")
        q = np.abs(x) // np.abs(y) * np.where((x < 0) != (y < 0), -1, 1)       # rounded toward zero, as in C
        m.put(a[0], lanes, _wrap(x - y * q if keep_rest else q, 32))
    return op


def _compare(how, kind):
    test = {"eq": np.equal, "ne": np.not_equal, "lt": np.less, "le": np.less_equal,
            "gt": np.greater, "ge": np.greater_equal}[how]
    bits, signed = int(kind[1:]), kind[0] == "s"

    def op(m, a, lanes):
        x, y = (np.asarray(m.get(v, lanes), np.int64) for v in a[1:])
        x, y = (_wrap(v, bits) if signed else v & ((1 << bits) - 1) for v in (x, y))
        m.put(a[0], lanes, test(x, y))
    return op


def _move(m, a, lanes):
    value = m.get(a[1], lanes)
    if a[0][1].startswith("%p") and a[1][0] == "imm":
        value = value != 0                  # -1 is true, 0 is false
    m.put(a[0], lanes, value)


def _select(bits):
    def op(m, a, lanes):
        x, y, p = (m.get(v, lanes) for v in a[1:])
        m.put(a[0], lanes, _wrap(np.where(p, x, y), bits))
    return op


def _logic(fn):
    def op(m, a, lanes):
        m.put(a[0], lanes, fn(*(np.asarray(m.get(x, lanes), bool) for x in a[1:])))
    return op


def _param(m, a, lanes):
    m.put(a[0], lanes, m.param[a[1][1]])


def _float(fn):
    def op(m, a, lanes):
        x, y = (np.asarray(m.get(v, lanes), np.float64) for v in a[1:])
        m.put(a[0], lanes, fn(x, y))            # NumPy rounds each to nearest, as .rn says
    return op


OPS = {
    "ld.param.u64": _param, "ld.param.u32": _param,
    "mov.u32": _move, "mov.u64": _move, "mov.f64": _move, "mov.pred": _move,
    "add.s32": _arith(lambda x, y: x + y, 32), "sub.s32": _arith(lambda x, y: x - y, 32),
    "mul.lo.s32": _arith(lambda x, y: x * y, 32), "mad.lo.s32": _arith(lambda x, y, z: x * y + z, 32),
    "max.s32": _arith(np.maximum, 32), "min.s32": _arith(np.minimum, 32),
    "and.b32": _arith(lambda x, y: x & y, 32), "or.b32": _arith(lambda x, y: x | y, 32),
    "shl.b32": _arith(lambda x, y: x << y, 32), "shr.s32": _arith(lambda x, y: x >> y, 32),
    "add.s64": _arith(lambda x, y: x + y, 64),
    "mul.wide.s32": _arith(lambda x, y: _wrap(x, 32) * _wrap(y, 32), 64),
    "div.s32": _divide(False), "rem.s32": _divide(True),
    "selp.b32": _select(32), "selp.u16": _select(16),
    "and.pred": _logic(np.logical_and), "or.pred": _logic(np.logical_or), "not.pred": _logic(np.logical_not),
    "cvta.to.global.u64": lambda m, a, lanes: m.put(a[0], lanes, m.get(a[1], lanes)),
    "cvt.s64.s32": lambda m, a, lanes: m.put(a[0], lanes, _wrap(np.asarray(m.get(a[1], lanes), np.int64), 32)),
    "cvt.f64.f32": lambda m, a, lanes: m.put(a[0], lanes, np.asarray(m.get(a[1], lanes), np.float32).astype(np.float64)),
    "cvt.rn.f32.f64": lambda m, a, lanes: m.put(a[0], lanes, np.asarray(m.get(a[1], lanes), np.float64).astype(np.float32)),
    "add.rn.f64": _float(np.add), "mul.rn.f64": _float(np.multiply),
    "ld.global.f32": lambda m, a, lanes: m.put(a[0], lanes, m.load(a[1], lanes, np.float32)),
    "ld.global.f64": lambda m, a, lanes: m.put(a[0], lanes, m.load(a[1], lanes, np.float64)),
    "ld.global.u8": lambda m, a, lanes: m.put(a[0], lanes, m.load(a[1], lanes, np.uint8).astype(np.int64)),
    "st.global.f32": lambda m, a, lanes: m.store(a[0], lanes, np.float32, m.get(a[1], lanes)),
    "st.global.u8": lambda m, a, lanes: m.store(a[0], lanes, np.uint8, np.asarray(m.get(a[1], lanes), np.int64)),
}
for _how in ("eq", "ne", "lt", "le", "gt", "ge"):
    for _kind in ("s32", "u32", "s16", "u16"):
        OPS[f"setp.{_how}.{_kind}"] = _compare(_how, _kind)
