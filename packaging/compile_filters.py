"""Rebuild ribprint/filters.ptx from ribprint/filters.cu, or check that the two still match.

ribprint ships its two NVIDIA kernels already compiled (filters.ptx), so nobody needs an
NVIDIA toolkit to build or run the app. This script is for changing the kernels, and for
proving that the shipped file is exactly what the source compiles to.

The compiler is an old one on purpose: NVIDIA's runtime compiler from CUDA 9.0 (2017).
A driver only loads kernels written in a PTX version it knows, and a card only runs
kernels built for its own generation or an older one. A compiler can't write an older
PTX version than its own, so the oldest compiler that does the job gives the kernels
that load in the most places: PTX 6.0 for "sm_30", which is every NVIDIA card from the
GTX 600 series (2012) on, with a driver from late 2017 on. Newer drivers keep reading
old PTX and newer cards keep running kernels built for older ones (NVIDIA's own rule
for PTX), so nothing is given up at the new end.

That compiler runs on Linux (x86-64) and needs no graphics card. It isn't on PyPI, so
--fetch takes its two files out of Anaconda's package of NVIDIA's CUDA 9.0 toolkit.
They are NVIDIA's software under NVIDIA's license, kept out of the repository and out
of the app, and used only if their SHA-256 is the one written below.

    python packaging/compile_filters.py --fetch    get the compiler (about 45 MB are read)
    python packaging/compile_filters.py            rebuild filters.ptx and packaging/filters.sha256
    python packaging/compile_filters.py --check    rebuild in memory and compare; changes nothing

--fmad=false matters. A fused multiply-add rounds once where the CPU rounds twice, and the
kernels have to give the same numbers as the CPU, bit for bit (see ribprint/accelerate.py).
"""
import ctypes as c
import hashlib
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE, PTX = ROOT / "ribprint" / "filters.cu", ROOT / "ribprint" / "filters.ptx"
RECORD = ROOT / "packaging" / "filters.sha256"
OPTIONS = (b"--gpu-architecture=compute_30", b"--fmad=false")
NVRTC = (9, 0)       # another version of the compiler writes another PTX version, for fewer drivers

FOLDER = ROOT / "packaging" / "nvrtc"       # where --fetch puts the compiler (not committed)
PACKAGE = "cudatoolkit-9.0-h13b8566_0.tar.bz2"
PLACES = ("https://repo.anaconda.com/pkgs/main/linux-64/" + PACKAGE,
          "https://conda.anaconda.org/numba/linux-64/" + PACKAGE)
# name in the package: (the name it is loaded by, its SHA-256)
FILES = {
    "lib/libnvrtc-builtins.so.9.0.176":
        ("libnvrtc-builtins.so", "87b613b8f051c8909b78f238e7af87dcd55f8851569c0eae1ae8773bd3177d4a"),
    "lib/libnvrtc.so.9.0.176":
        ("libnvrtc.so.9.0", "1c19041f6e0af236a1db41c1687b5d0edea1602c0083ab6d2b7a6bb747d1aee5"),
}


def record(source: bytes, ptx: bytes) -> str:
    """Both files' SHA-256, in sha256sum's format, for tests/test_acceleration.py."""
    return "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                   for data, name in ((source, "ribprint/filters.cu"), (ptx, "ribprint/filters.ptx")))


def linux_only():
    if sys.platform != "linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise SystemExit("The CUDA 9.0 compiler runs on Linux (x86-64) only. On Windows, use WSL.")


def fetch():
    """The compiler's two files, read out of the package as it downloads. Both sit near
    its start, so the download stops there. Nothing is kept that isn't the file on record."""
    import tarfile
    import urllib.request
    linux_only()
    for place in PLACES:
        found = {}
        try:
            with urllib.request.urlopen(place, timeout=120) as response, \
                    tarfile.open(fileobj=response, mode="r|bz2") as package:
                for member in package:
                    if member.name in FILES and member.isfile():
                        found[member.name] = package.extractfile(member).read()
                        if len(found) == len(FILES):
                            break
        except (OSError, EOFError, tarfile.TarError) as error:
            print(f"{place}: {error}")
            continue
        for name, (_, digest) in FILES.items():
            if hashlib.sha256(found.get(name, b"")).hexdigest() != digest:
                raise SystemExit(f"{name} from {place} is not the file on record. Nothing was kept.")
        FOLDER.mkdir(exist_ok=True)
        for name, (load_as, _) in FILES.items():
            (FOLDER / load_as).write_bytes(found[name])
        print(f"NVIDIA's CUDA 9.0 runtime compiler is in {FOLDER.relative_to(ROOT)}.")
        return
    raise SystemExit("The compiler could not be downloaded.")


def compiler():
    linux_only()
    for load_as, digest in FILES.values():
        path = FOLDER / load_as
        if not path.is_file():
            raise SystemExit("NVIDIA's CUDA 9.0 runtime compiler isn't here yet: "
                             "python packaging/compile_filters.py --fetch")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{path} is not the file on record: python packaging/compile_filters.py --fetch")
    helper, main = (str(FOLDER / load_as) for load_as, _ in FILES.values())
    c.CDLL(helper, mode=c.RTLD_GLOBAL)          # the compiler looks for its helper by name
    return c.CDLL(main, mode=c.RTLD_GLOBAL)


def compile_ptx(nvrtc, source: bytes) -> bytes:
    def check(code, what):
        if code:
            raise SystemExit(f"NVRTC error {code} ({what})")
    major, minor = c.c_int(), c.c_int()
    check(nvrtc.nvrtcVersion(c.byref(major), c.byref(minor)), "version")
    if (major.value, minor.value) != NVRTC:
        raise SystemExit(f"This is NVRTC {major.value}.{minor.value}; the kernels are built with "
                         f"{NVRTC[0]}.{NVRTC[1]} (python packaging/compile_filters.py --fetch)")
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
    if "--fetch" in sys.argv:
        return fetch()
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
