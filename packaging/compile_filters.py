"""Rebuild ribprint/filters.ptx from ribprint/filters.cu, or check that the two still match.

ribprint ships its two NVIDIA kernels already compiled (filters.ptx), so nobody needs an
NVIDIA toolkit to build or run the app. This script is for changing the kernels, and for
proving that the shipped file is exactly what the source compiles to. It needs NVIDIA's
runtime compiler, which runs on Windows and Linux (x86-64) without a graphics card:

    pip install -r packaging/nvrtc.txt
    python packaging/compile_filters.py            rebuild filters.ptx and packaging/filters.sha256
    python packaging/compile_filters.py --check    rebuild in memory and compare; changes nothing

--fmad=false matters. A fused multiply-add rounds once where the CPU rounds twice, and the
kernels have to give the same numbers as the CPU, bit for bit (see ribprint/accelerate.py).
"""
import ctypes as c
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE, PTX = ROOT / "ribprint" / "filters.cu", ROOT / "ribprint" / "filters.ptx"
RECORD = ROOT / "packaging" / "filters.sha256"
OPTIONS = (b"--gpu-architecture=compute_75", b"--fmad=false")
NVRTC = (12, 9)      # another version of the compiler can write the same kernels differently


def record(source: bytes, ptx: bytes) -> str:
    """Both files' SHA-256, in sha256sum's format, for tests/test_acceleration.py."""
    return "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                   for data, name in ((source, "ribprint/filters.cu"), (ptx, "ribprint/filters.ptx")))


def compiler():
    windows = sys.platform == "win32"
    names = ("bin", "nvrtc64_120_0.dll", "nvrtc-builtins64_129.dll") if windows else \
        ("lib", "libnvrtc.so.12", "libnvrtc-builtins.so.12.9")
    for base in sys.path:
        folder = Path(base or ".") / "nvidia" / "cuda_nvrtc" / names[0]
        if (folder / names[1]).is_file():
            load = c.WinDLL if windows else (lambda path: c.CDLL(path, mode=c.RTLD_GLOBAL))
            load(str(folder / names[2]))        # the compiler looks for its helper by name
            return load(str(folder / names[1]))
    raise SystemExit("NVIDIA's runtime compiler isn't installed here: pip install -r packaging/nvrtc.txt")


def compile_ptx(nvrtc, source: bytes) -> bytes:
    def check(code, what):
        if code:
            raise SystemExit(f"NVRTC error {code} ({what})")
    major, minor = c.c_int(), c.c_int()
    check(nvrtc.nvrtcVersion(c.byref(major), c.byref(minor)), "version")
    if (major.value, minor.value) != NVRTC:
        raise SystemExit(f"This is NVRTC {major.value}.{minor.value}; the kernels are built with "
                         f"{NVRTC[0]}.{NVRTC[1]} (pip install -r packaging/nvrtc.txt)")
    program = c.c_void_p()
    check(nvrtc.nvrtcCreateProgram(c.byref(program), source, b"filters.cu", 0, None, None), "create")
    try:
        options = (c.c_char_p * len(OPTIONS))(*OPTIONS)
        result = nvrtc.nvrtcCompileProgram(program, len(OPTIONS), options)
        size = c.c_size_t()
        check(nvrtc.nvrtcGetProgramLogSize(program, c.byref(size)), "log size")
        log = c.create_string_buffer(size.value)
        check(nvrtc.nvrtcGetProgramLog(program, log), "log")
        if log.value.strip():
            print(log.value.decode(errors="replace"))
        check(result, "compile")
        check(nvrtc.nvrtcGetPTXSize(program, c.byref(size)), "PTX size")
        code = c.create_string_buffer(size.value)
        check(nvrtc.nvrtcGetPTX(program, code), "PTX")
        return code.value
    finally:
        nvrtc.nvrtcDestroyProgram(c.byref(program))


def main():
    source = SOURCE.read_bytes().replace(b"\r\n", b"\n")
    built = compile_ptx(compiler(), source)
    if "--check" in sys.argv:
        wrong = []
        if built != PTX.read_bytes():
            wrong.append("ribprint/filters.ptx is not what ribprint/filters.cu compiles to")
        if RECORD.read_text(encoding="ascii") != record(source, built):
            wrong.append("packaging/filters.sha256 is out of date")
        if wrong:
            raise SystemExit("; ".join(wrong) + ". Run packaging/compile_filters.py and commit what it writes.")
        print(f"filters.ptx is what filters.cu compiles to ({len(built):,} bytes, NVRTC {NVRTC[0]}.{NVRTC[1]}).")
        return
    PTX.write_bytes(built)
    RECORD.write_text(record(source, built), encoding="ascii", newline="\n")
    print(f"Wrote {PTX.name} ({len(built):,} bytes) and {RECORD.name}.")


if __name__ == "__main__":
    main()
