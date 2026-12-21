"""The troubleshooting log: what the app did, how long each step took, how much
memory it used, what went wrong, so a problem can be shared and fixed.

Where it is kept (the same folder as before):
  Windows: %LOCALAPPDATA%\\ribprint\\ribprint-log.txt
  Mac:     ~/Library/Logs/ribprint/ribprint-log.txt
  Linux:   ~/.cache/ribprint/ribprint-log.txt
RIBPRINT_LOG_DIR chooses another folder (the tests use it).

It is kept across restarts and capped: three files of 2 MB at most, the oldest
dropped first. Crashes outside Python (in the window or a library) are written by
faulthandler to ribprint-crash.txt, and copied into the log at the next start.

PRIVACY. People post these logs on public GitHub issues, so every line goes
through scrub() as it is written, and again when a report is put together:
  - the scan's folder and file name become <scan>, chosen output folders <folder>,
    with every folder and file name below them left out
  - the home folder becomes ~, other full paths <path> (Python file names kept)
  - the computer's user name and network name, e-mail addresses and DICOM UIDs
    are blanked
The app never hands this log patient names, IDs, dates, DICOM header values or
pixels in the first place: scan kinds go through scan_io.safe_series_name.
Only the standard library is used here, so the launcher can load it first."""
from __future__ import annotations

import faulthandler
import getpass
import json
import logging
import logging.handlers
import os
import platform
import re
import socket
import sys
import threading
import time
import traceback

LOG_NAME = "ribprint-log.txt"
CRASH_NAME = "ribprint-crash.txt"
RUNNING_NAME = "ribprint-running.txt"
MAX_BYTES = 2_000_000
BACKUPS = 2                 # ribprint-log.txt plus .1 and .2: about 6 MB at most
REPORT_LOG_LINES = 600      # lines of the log put in a troubleshooting report
PASTE_LIMIT = 60_000        # GitHub refuses issue text longer than 65,536 characters

logger = logging.getLogger("ribprint")
_state = {"folder": None, "crash_fh": None, "unclean": None, "started": None, "setup": False}
_lock = threading.Lock()
_private: dict[str, str] = {}      # text to blank -> what to put instead

# Folder or file names too common to blank on their own (blanking them would only
# make the log harder to read; the full path is still blanked).
_COMMON = {"dicom", "dcm", "ct", "cts", "scan", "scans", "images", "image", "series", "data",
           "download", "downloads", "desktop", "documents", "document", "export", "exports",
           "output", "outputs", "files", "file", "new folder", "users", "home", "tmp", "temp",
           "ribprint", "a", "an", "the", "chest", "study", "studies", "cd", "dvd", "disc", "disk"}


def log_folder():
    if os.environ.get("RIBPRINT_LOG_DIR"):
        return os.environ["RIBPRINT_LOG_DIR"]
    if sys.platform == "win32":
        return os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "ribprint")
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Logs/ribprint")
    return os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "ribprint")


# ---------------------------------------------------------------- privacy
def private(value, kind="scan"):
    """Blank this path (and its last name, if that name is unusual) in everything
    logged from now on. kind: "scan" for the scan, "folder" for other folders."""
    if not value or not isinstance(value, str):
        return
    tag = "<scan>" if kind == "scan" else "<folder>"
    from_ = value
    if value.startswith("file:"):           # scan_io.FILE_PREFIX series ids carry the path
        value = value[5:]
    with _lock:
        n = os.path.normpath(value)
        for v in {from_, value, n, value.replace("\\", "/"), n.replace("\\", "/"),
                  value.replace("\\", "\\\\"), n.replace("\\", "\\\\")}:   # also as written in JSON
            if len(v) >= 3:
                _private.setdefault(v, tag)
        base = os.path.basename(os.path.normpath(value))
        names = {base}
        for ext in (".nii.gz", ".nrrd", ".nhdr", ".nii", ".mha", ".mhd", ".dcm", ".zip"):
            if base.lower().endswith(ext):
                names.add(base[: -len(ext)])
        for n in names:
            if len(n) >= 4 and n.strip().lower() not in _COMMON and not n.isdigit():
                _private.setdefault(n, tag)


def _who():
    words = set()
    for get in (getpass.getuser, socket.gethostname, platform.node):
        try:
            w = (get() or "").strip()
        except Exception:
            continue
        if len(w) >= 3:
            words.add(w)
            words.add(w.split(".")[0])
    for k in ("USERNAME", "USER", "LOGNAME", "COMPUTERNAME", "USERDOMAIN"):
        w = os.environ.get(k, "").strip()
        if len(w) >= 3:
            words.add(w)
    return {w for w in words if len(w) >= 3}


_HOME_RE = re.compile(r"(?i)(?:[a-z]:[\\/]+(?:users|documents and settings)[\\/]+[^\\/\"'\n\r]+"
                      r"|/(?:Users|home)/[^/\"'\s]+|/var/root|/root(?=/|\b))")
# The rest of a path. A comma, semicolon or apostrophe belongs to it ("DOE, JANE", "O'Brien")
# when more of a path or a file's ending comes after it.
_REST = r"""(?:[^"'\n\r<>|*?,;]|[,;'](?=[^"'\n\r<>|*?:]*(?:[\\/]|\.[A-Za-z]\w{1,4}\b)))*"""
_PATH_RE = re.compile(r"(?i)(?:\b[a-z]:[\\/]|\\\\[^\\\s]+\\|(?<![\w.~])/(?:Volumes|media|mnt|run|opt|srv|"
                      r"private|tmp|var|data|net|nfs|cdrom)/)" + _REST)
# what is left of a path once its start was blanked: folders below it can be named after the
# patient too. Also "<scan> 2/...", a folder whose name only starts like the one blanked.
_BELOW_RE = re.compile(r"(<scan>|<folder>|~)(?=[^\"'\n\r<>|*?:\\/]*[\\/])(" + _REST + ")")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_UID_RE = re.compile(r"\b\d+(?:\.\d+){5,}\b")


def _short_path(m):
    """A full path outside the home folder: keep only a Python file's own name, so
    tracebacks still say where an error happened."""
    p = m.group(0).rstrip(" .")
    parts = [x for x in re.split(r"[\\/]+", p) if x]
    if parts and parts[-1].endswith((".py", ".pyc", ".pyd", ".dll", ".so", ".dylib", ".js")):
        return "<path>/" + "/".join(parts[-2:] if len(parts) > 2 else parts[-1:])
    return "<path>"


def _short_below(m):
    """The same for a path whose start is already blanked."""
    return m.group(1) + _short_path(re.match("(?s)(.*)", m.group(2)))[len("<path>"):]


def scrub(text):
    """Text with paths, names and other identifying details blanked. Safe to call on
    text that was scrubbed before."""
    text = str(text)
    with _lock:
        items = sorted(_private.items(), key=lambda kv: -len(kv[0]))
    for v, tag in items:
        text = re.sub(re.escape(v), tag, text, flags=re.IGNORECASE)
    home = os.path.expanduser("~")
    if len(home) > 3:
        for h in {home, home.replace("\\", "/"), home.replace("\\", "\\\\")}:
            text = re.sub(re.escape(h), "~", text, flags=re.IGNORECASE)
    text = _HOME_RE.sub("~", text)
    text = _BELOW_RE.sub(_short_below, text)
    text = _PATH_RE.sub(_short_path, text)
    for w in sorted(_who(), key=len, reverse=True):
        text = re.sub(r"(?<![A-Za-z0-9])" + re.escape(w) + r"(?![A-Za-z0-9])", "<user>", text,
                      flags=re.IGNORECASE)
    text = _EMAIL_RE.sub("<email>", text)
    return _UID_RE.sub("<uid>", text)


class _ScrubFormatter(logging.Formatter):
    def format(self, record):
        mem = memory()
        record.mem = f"{mem['in_use_mb'] / 1024:.2f} GB" if mem.get("in_use_mb") else "-"
        return scrub(super().format(record))


# ---------------------------------------------------------------- the computer
def memory():
    """This app's memory use now and at its peak (MB), where the system tells."""
    out = {}
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            c = PMC()
            c.cb = ctypes.sizeof(PMC)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            fn = ctypes.windll.psapi.GetProcessMemoryInfo
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            if fn(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
                out = {"in_use_mb": c.WorkingSetSize / 2**20, "peak_mb": c.PeakWorkingSetSize / 2**20}
        else:
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            out["peak_mb"] = peak / 2**20 if sys.platform == "darwin" else peak / 1024
            if os.path.exists("/proc/self/statm"):
                with open("/proc/self/statm") as f:
                    out["in_use_mb"] = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except Exception:
        pass
    return {k: round(v) for k, v in out.items()}


def _ram():
    """(total, free) memory of the computer in GB, where the system tells."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullTotalPhys / 2**30, m.ullAvailPhys / 2**30
        if os.path.exists("/proc/meminfo"):
            info = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    k, v = line.split(":", 1)
                    info[k] = int(v.split()[0]) / 2**20
            return info.get("MemTotal"), info.get("MemAvailable")
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, None
    except Exception:
        return None, None


def _cpu_name():
    try:
        if sys.platform == "darwin":
            import subprocess
            r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                               text=True, timeout=5)
            if r.stdout.strip():
                return r.stdout.strip()
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def _versions():
    import importlib.metadata as md
    out = {}
    for name in ("numpy", "scipy", "scikit-image", "SimpleITK", "pydicom", "trimesh", "pywebview"):
        try:
            out[name] = md.version(name)
        except Exception:
            mod = sys.modules.get(name.lower().replace("-", "_"))
            out[name] = getattr(mod, "__version__", "not found") if mod else "not found"
    return out


def system_info():
    """Plain facts about the app and computer, for the top of the log and reports.
    No computer name, user name or paths."""
    try:
        from . import __version__
    except Exception:
        __version__ = "?"
    total, free = _ram()
    sysname = platform.system()
    rel = platform.release()
    if sys.platform == "darwin":
        rel = platform.mac_ver()[0] or rel
    elif sys.platform == "win32":
        rel = f"{platform.release()} (build {platform.version()})"
    info = {
        "ribprint": __version__,
        "packaged": bool(getattr(sys, "frozen", False)),
        "system": f"{sysname} {rel}".strip(),
        "machine": platform.machine(),
        "cpu": _cpu_name(),
        "cpu_cores": os.cpu_count(),
        "memory_gb": round(total, 1) if total else None,
        "memory_free_gb": round(free, 1) if free else None,
        "python": platform.python_version(),
        "libraries": _versions(),
    }
    try:
        info["disk_free_gb"] = round(__import__("shutil").disk_usage(log_folder()).free / 2**30, 1)
    except Exception:
        pass
    return info


# ---------------------------------------------------------------- setting up
class _StreamToLog:
    """Stands in for stdout/stderr in the packaged app (it has no console), so
    print() output and stray errors land in the log, scrubbed and time stamped."""

    def __init__(self, level):
        self.level, self.buf = level, ""

    def write(self, s):
        self.buf += str(s)
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.strip():
                logger.log(self.level, line.rstrip())
        return len(s)

    def flush(self):
        if self.buf.strip():
            logger.log(self.level, self.buf.rstrip())
        self.buf = ""

    def isatty(self):
        return False


def setup(console=False, capture_std=False, folder=None, track_run=True):
    """Start the troubleshooting log. console: also print it (running from a
    terminal). capture_std: send print() output and stray errors to it (the
    packaged app). track_run: note whether this run closes normally and record
    crashes outside Python (the app; not the command line, which may run while the
    app is open). Returns the log file's path, or None if it can't be written.
    Calling it again does nothing."""
    if _state["setup"]:
        return _state.get("path")
    _state["setup"] = True
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    fmt = _ScrubFormatter("%(asctime)s %(levelname)-7s [%(mem)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    path = None
    try:
        folder = folder or log_folder()
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, LOG_NAME)
        fh = logging.handlers.RotatingFileHandler(path, maxBytes=MAX_BYTES, backupCount=BACKUPS,
                                                  encoding="utf-8", delay=False)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        _state["folder"] = folder
    except OSError:
        path = None
    if console:
        sh = logging.StreamHandler(sys.__stderr__ or sys.stderr)
        sh.setLevel(logging.WARNING)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    _state["path"] = path
    _state["started"] = time.time()
    if capture_std:
        logging.raiseExceptions = False     # a failing log write must never loop back into the log
        sys.stdout = _StreamToLog(logging.INFO)
        sys.stderr = _StreamToLog(logging.ERROR)
    if path and track_run:
        _state["tracking"] = True
        _check_last_run(folder)
        _start_crash_recorder(folder)
    sys.excepthook = _excepthook
    threading.excepthook = _thread_excepthook
    logger.info("=" * 20 + " ribprint started " + "=" * 20)
    logger.info("Computer: " + json.dumps(system_info()))
    if _state["unclean"]:
        logger.warning("ribprint did not close normally last time (it may have crashed, or the computer "
                       "was shut down while it was open)")
    return path


def _check_last_run(folder):
    # Only the flag says whether the last run ended badly. On Windows faulthandler can
    # also write about errors a library caught and got past, so the crash file alone
    # isn't taken as a crash; it is only read when the run didn't close normally.
    flag = os.path.join(folder, RUNNING_NAME)
    unclean = os.path.exists(flag)
    crash = os.path.join(folder, CRASH_NAME)
    text = ""
    try:
        if unclean and os.path.exists(crash) and os.path.getsize(crash) > 0:
            with open(crash, encoding="utf-8", errors="replace") as f:
                text = f.read()[-20_000:]
    except OSError:
        pass
    _state["unclean"] = {"crash_text": scrub(text)} if unclean else None
    if text:
        logger.error("Crash recorded at the end of the last run (outside Python):\n" + text)
    try:
        with open(flag, "w") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S"))
    except OSError:
        pass


def _start_crash_recorder(folder):
    try:
        fh = open(os.path.join(folder, CRASH_NAME), "w", encoding="utf-8")
        faulthandler.enable(fh, all_threads=True)
        _state["crash_fh"] = fh
    except (OSError, RuntimeError, ValueError):
        pass


def last_run_unclean():
    """Set when the last run didn't close normally: {"crash_text": ...}, else None."""
    return _state["unclean"]


def forget_last_run():
    _state["unclean"] = None


def closed_normally():
    """Call when the app closes on purpose (also run at exit)."""
    if not _state["setup"]:
        return
    if _state["started"] and (_state.get("tracking") or _state["crash_fh"]):
        logger.info(f"ribprint closed normally after {time.time() - _state['started']:.0f} s")
    if _state["crash_fh"]:
        try:
            faulthandler.disable()
            _state["crash_fh"].close()
            _state["crash_fh"] = None
            os.remove(os.path.join(_state["folder"], CRASH_NAME))
        except OSError:
            pass
    if _state["folder"] and _state.get("tracking"):
        _state["tracking"] = False
        try:
            os.remove(os.path.join(_state["folder"], RUNNING_NAME))
        except OSError:
            pass
    for h in logger.handlers:
        h.flush()


def _excepthook(kind, value, tb):
    logger.critical("Unexpected error:\n" + "".join(traceback.format_exception(kind, value, tb)))
    sys.__excepthook__(kind, value, tb)


def _thread_excepthook(args):
    if args.exc_type is SystemExit:
        return
    logger.error(f"Unexpected error in a background task ({getattr(args.thread, 'name', '?')}):\n"
                 + "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)))


# ---------------------------------------------------------------- steps
class step:
    """with tlog.step("finding tissues"): ...  logs the start, then how long it
    took and the memory used, or that it failed and why."""

    def __init__(self, name, **facts):
        self.name, self.facts = name, facts

    def __enter__(self):
        self.t = time.time()
        extra = (" " + json.dumps(self.facts, default=str)) if self.facts else ""
        logger.info(f"Step started: {self.name}{extra}")
        return self

    def __exit__(self, kind, value, tb):
        secs = time.time() - self.t
        mem = memory()
        m = f"memory now {mem.get('in_use_mb', '?')} MB, peak {mem.get('peak_mb', '?')} MB"
        if kind is None:
            logger.info(f"Step finished: {self.name} in {secs:.1f} s ({m})")
        elif kind.__name__ == "Stopped":
            logger.info(f"Step stopped by the user: {self.name} after {secs:.1f} s ({m})")
        else:
            logger.error(f"Step failed: {self.name} after {secs:.1f} s ({m}):\n"
                         + "".join(traceback.format_exception(kind, value, tb)))
        return False


# ---------------------------------------------------------------- reports
def _log_tail(n_lines):
    folder = _state["folder"]
    if not folder:
        return []
    lines = []
    for name in [f"{LOG_NAME}.{i}" for i in range(BACKUPS, 0, -1)] + [LOG_NAME]:
        p = os.path.join(folder, name)
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                lines.extend(f.read().splitlines())
        except OSError:
            continue
    return lines[-n_lines:]


def report_text(session_text="", export_report=None, unclean=None):
    """Everything to share when asking for help, as one text: the computer, what was
    done this time, the last export's report.json and the recent log. Scrubbed again
    as a whole, so nothing that slipped into a line earlier gets through."""
    for h in logger.handlers:
        h.flush()
    parts = ["ribprint troubleshooting report",
             "No scan, picture or patient details are in this report. Folder and file names are "
             "replaced with <scan>, <folder>, ~ and <path>. Read it before you share it.",
             "", "== Computer ==", json.dumps(system_info(), indent=1)]
    if unclean:
        parts += ["", "== Last time ribprint did not close normally =="]
        crash = unclean.get("crash_text") or ""
        parts.append(crash.strip() or "(no crash details were recorded)")
    if session_text:
        parts += ["", "== This session ==", session_text.rstrip()]
    if export_report:
        parts += ["", "== report.json of the last export ==",
                  json.dumps(export_report, indent=1, default=float)]
    parts += ["", f"== Recent log (last {REPORT_LOG_LINES} lines) =="]
    parts += _log_tail(REPORT_LOG_LINES) or ["(the log file could not be read)"]
    return scrub("\n".join(parts) + "\n")


def save_report(folder, text):
    """Save a report (the text the user was shown) in folder. Returns the path."""
    path = os.path.join(folder, f"ribprint troubleshooting report {time.strftime('%Y-%m-%d %H-%M-%S')}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(scrub(text))
    logger.info("Saved a troubleshooting report")
    return path
