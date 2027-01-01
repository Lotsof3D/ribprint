"""Everything the desktop app does to one open scan: load, find tissues, show
slices, hand edits (paint, erase, delete a blob, undo), 3D preview and export.

Labels: 0 nothing, 1 bone, 2 cartilage, 3 spinal disc, 4 calcium, 5 metal, 7 spinal canal, filled in
(6 is only for show, see FAINT_SHOWN).
Hand edits live in their own layer (255 = no edit), so re-running the automatic
step with new settings keeps everything painted by hand.

One search gives two models: as found, or with the automatic fixes (filled bone, sealed rib
ends, bone joined across gaps). Every scan starts as found, so nobody takes a guess for what
their scan shows; the fixes are a choice (see set_model). As found, found bone and thin walls are
followed on the scan, and the marrow space inside them is colored in by the program, with what the
fixes guess taken back out. Hand edits go on top of either. In the model with the fixes, each kind of fix can be turned down a piece at a time, biggest first (see
set_fix_keep), with the same search.

Long steps run on a thread of their own, one at a time (see _run). Stop frees the app at
once: the step can't store anything any more (see _commit), and its thread ends by itself
soon after (see ../stopping.py).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import traceback
import weakref
from contextlib import contextmanager
from dataclasses import asdict, fields
from functools import partial

import numpy as np

from .. import mesh as meshlib
from .. import accelerate
from .. import pieces as pieceslib, scan_io, segment as seg, stand as standlib, stopping, threemf, tlog, viewer
from ..stopping import Stopped, ndi

CANAL = 7        # the space inside the spine's bone, filled in so no supports go up it: never where there is tissue
NAMES = {0: "nothing", 1: "bone", 2: "cartilage", 3: "disc", 4: "calcium", 5: "metal", CANAL: "spinal canal"}
VIEW_NAMES = {"z": "top-down", "y": "front", "x": "side"}
NO_EDIT = 255
THREEMF_NAME = "print_model.3mf"   # one file, each kind of tissue (viewer.PART_STYLE) as a separate colored part
# the two models one search gives (see set_model)
MODELS = {"fixed": "with the automatic fixes", "found": "as found, before the automatic fixes"}
# the kinds of automatic step, as named in seg.FIX_NAMES. Those in SLIDERS are guesses and can each be
# turned down (see set_fix_keep). Thin walls (followed on the scan) and the marrow space inside found bone
# (colored in by the program) are in both models
FIX_WORDS = {"filled": "filled bone insides and pinholes", "bridged": "bone joined across gaps",
             "sealed": "sealed rib ends", "wall": "thin bone walls", "pad": "fitted disc pads",
             "marrow": "vertebral marrow", "inside": "marrow space inside found bone, colored in by the program"}
SLIDERS = [name for code, name in seg.FIX_NAMES.items() if code not in seg.FIX_SEEN]
TURNED_DOWN_NOTE = ("Some automatic fixes were turned down by hand ({}). Hollow bones, open rib ends and gaps they "
                    "would have closed can come from the scan itself (faint bone or cartilage, noise), not from an injury.")
AS_FOUND_NOTE = ("This model is as found: found bone and thin bone walls are followed on the scan, and the marrow space "
                 "inside them is colored in by the program. What the automatic fixes guess is left out. Hollow bones, open rib ends, gaps and loose parts in it "
                 "can print badly. They can come from the scan itself (faint bone or cartilage, noise), not from an injury.")
# found on the skin, never part of the model: shown in 3D, printed only when chosen at export
SKIN_PARTS = ("skin_metal", "skin_markers")
SKIN_METAL_NOTE = ("The metal at the skin is in this print, as chosen: skin markers, ECG leads or pads, cables or "
                   "jewelry, where they lay when the scan was taken. A marker shows where it was put on the skin, not "
                   "what is under it, and the skin shifts with breathing and posture. Pieces that don't touch the model need "
                   "supports in the slicer.")
# what the slice views draw for a voxel an automatic fix added, when asked to show them:
# FIX_SHOWN + the fix's seg.FIX_* code, in place of its tissue label
FIX_SHOWN = 10
CUT_SHOWN, UNSURE_SHOWN = 18, 19    # cartilage left out at a dark spot, and dark spots left as found
DARK_WORDS = {CUT_SHOWN: "the program left out cartilage at this dark spot. It may be sound cartilage",
              UNSURE_SHOWN: "a dark spot. The scan doesn't settle whether it is a gap, so the cartilage was left as found"}
FAINT_SHOWN = 6  # slice display only, never a paint label
WINDOWS = {"soft": (50.0, 450.0), "bone": (400.0, 1800.0)}   # (level, width) in HU
UNDO_LIMIT = 40
HISTORY_LIMIT = 2000
# asking "delete all of it?" first for pieces bigger than this (ml)
BIG_PIECE_ML = {"spine": 0.0, "vertebra": 60.0, "bone": 60.0, "cartilage": 40.0, "disc": 40.0, "calcium": 40.0,
                "metal": 40.0, "spinal canal": 10.0}
# How long a step usually takes, in seconds per million voxels (fast computer, slow
# computer). Timed on real scans: the bone search runs at about 2.5 s per million
# voxels on a 4-core computer (a 512 x 512 scan of 455 slices took about 4.5 minutes)
# and grows in step with the scan's size. It runs on one core at a time, so more
# cores don't speed it up; older or busy laptops take up to about twice as long. An
# NVIDIA card can take over two of its steps (accelerate.py); these times don't count
# on one. Shown in the app so a long step isn't mistaken for a frozen one.
SECONDS_PER_MVOX = {"finding tissues": (2.0, 5.5), "building the 3D preview": (0.15, 0.6),
                    "exporting": (0.6, 2.4)}    # with the one-color all_parts.stl made as its own surface


class Busy(Exception):
    pass


class ExportFailed(Exception):
    """An export that broke off, with what became of its folder."""


class _Job:
    """One long step: what the page is told about it (record) and whether it was stopped.
    Each has its own, so a stopped step still ending can't touch the one after it."""

    def __init__(self, record, can_stop):
        self.record, self.can_stop = record, can_stop
        self.stop = threading.Event()
        self.stored = False       # it has begun to store its result: too late to stop it
        self.put_back = None      # called if it is stopped (see when_stopped)
        self.thread = None


BIG_WORK = 5_000_000      # voxels: sums over more than this don't start beside a stopped step (_room_for_big_work)
WAITING = ("Waiting for the step you stopped to finish up, so two big steps never fill the computer's memory "
           "at once. This one starts by itself right after.")


class Session:
    def __init__(self):
        self.compute = {}         # what the search behind the model ran on (CPU, or an NVIDIA card's filters)
        self._compute_live = None    # the same for a search still running, for the progress box only
        self.lock = threading.RLock()
        self.scan = None
        self.folder = ""
        self.source_file = ""     # set when the scan came from one .nrrd/.nii.gz/.mha file
        self.auto = None          # uint8 labels from the automatic step, for the model chosen (set_model)
        self.auto_fixed = None    # ...the same with the automatic fixes, whichever model is chosen
        self.fixes = None         # uint8 seg.FIX_* codes: where each automatic fix added tissue, 0 elsewhere
        self.model = "found"      # which model is shown, previewed and exported: a key of MODELS
        self.fix_keep = {}        # kind of fix -> how many of its pieces the model with the fixes keeps
                                  #    (smallest first); a kind not listed keeps them all (see set_fix_keep)
        self._fix_pieces = None   # seg.fix_pieces of self.fixes, worked out when first needed
        self.edits = None         # uint8 hand edits, NO_EDIT where untouched
        self.undo_stack = []
        self.settings = seg.Settings()
        self.z_range = None       # (lo, hi) slice indices kept for preview/export
        self.range_by_hand = False  # True once the user has moved the height sliders
        self.extra = {}           # results of the automatic step (repairs, loose pieces...)
        # where cartilage was left out of both models, or found but in doubt: ((N, 3) z/y/x voxels, code shown on the slices)
        self.dark_places = ()
        self._dark_said = None    # the last answer of _dark_report, and what it was worked out from
        # metal at the skin or outside the body (skin markers, ECG leads), (N, 3) z/y/x voxels:
        # never part of the model or its edits. Shown in the 3D preview, printed only if chosen.
        self.skin_metal = None
        # possible skin markers that aren't metal (oil capsules, plastic markers), the same way
        self.skin_markers = None
        self.pieces = None        # pieceslib.Pieces: the model split into separate bones
        self.pieces_gen = 0       # goes up whenever the split has to be worked out again
        self.preview_info = {}    # piece names and sizes for the 3D preview's clicks
        self.model_version = 0    # goes up whenever the model changes: a 3D preview built before is out of date
        self._kept_previews = {}  # model -> its up-to-date 3D preview, kept when switching away (see set_model)
        # bones deleted with a click on the up-to-date 3D preview, which hides them: that
        # preview still shows the model as it now is (see preview_current)
        self._preview_hides = None   # {"version": model_version it holds for, "pieces": [ids]}
        self.chest = None         # (first, last+1) slice of the rib cage, from the automatic step
        self.last_undone_piece = 0
        self.history = []         # what was done to the model, in order (see note())
        self.last_report = None   # report.json of the last export, for a troubleshooting report
        self.last_export_dir = None   # folder of the last export of this scan ("Reveal export folder")
        self.last_export_of = None    # ...and the model it holds (see _model_now)
        self.live = None          # while finding tissues: what's been found so far, {label: weakref to mask}
        self.job = self._new_job("", False)     # what the page is told about the current step
        self.job["busy"] = False
        self._current = _Job(self.job, False)
        self._jobs = []           # the steps whose thread may still be running: the current one and stopped ones
        self._mine = threading.local()    # .job: the step this thread is working on

    # ---------- background jobs ----------
    @staticmethod
    def _new_job(task, can_stop):
        # progress: [share done 0..1 or None, what is happening now]
        return {"busy": True, "task": task, "log": [], "error": "", "started": time.time(),
                "done_at": 0.0, "progress": [None, ""], "can_stop": can_stop,
                "waiting": False, "stopped": False, "live": 0}     # waiting: for a stopped step to end (see _wait_for)

    def _run(self, task, fn, can_stop=False):
        """Do fn on a thread of its own. Only one step is ever at work: after a Stop the
        app is free at once, but the stopped step's thread can take a moment to end and
        still holds its memory, so this one waits for it first (and can be stopped while
        it waits, whatever it is, as it hasn't done anything yet)."""
        with self.lock:
            if self.job["busy"]:
                raise Busy("Still working on: " + self.job["task"])
            before = self._jobs = [j for j in self._jobs if j.thread.is_alive()]
            job = _Job(self._new_job(task, can_stop or any(j.stop.is_set() for j in before)), can_stop)
            job.record["usual"] = self.usual_seconds(task)
            facts = {}
            if self.scan is not None and task != "opening the scan":
                facts["voxels"] = int(self.scan.hu.size)
                if task != "finding tissues" and self.z_range:
                    facts["slices_kept"] = f"{self.z_range[0]}-{self.z_range[1]}"
            if job.record["usual"]:
                facts["usual_seconds"] = job.record["usual"]

            def work():
                self._mine.job = job
                error, stopped = None, False
                try:
                    with stopping.watch(job.stop):
                        self._wait_for(before)
                        with tlog.step(task, **facts):
                            fn()
                except Stopped:
                    stopped = True
                except Exception as e:  # report to the app instead of crashing
                    error = (f"{type(e).__name__}: {e}", traceback.format_exc())
                finally:
                    self._ended(job, error, stopped)
            # A normal interpreter exit must let file writers finish.
            job.thread = threading.Thread(target=work, daemon=can_stop)
            job.thread.start()
            self._jobs = [*before, job]
            self.job, self._current = job.record, job

    def _wait_for(self, before):
        """On a new step's thread: wait until the threads of the steps before it have ended."""
        job, said = self._mine.job, False
        for old in before:
            old.thread.join(0.3)
            while old.thread.is_alive():
                if not said:
                    with self.lock:      # both in one step, and never after a Stop
                        self._own().update(waiting=True, progress=[None, WAITING])
                    said = True
                stopping.check()
                old.thread.join(0.1)
        with self.lock:
            stopping.check()
            job.record["can_stop"] = job.can_stop
            if said:
                # the usual time counts from here
                job.record.update(waiting=False, progress=[None, ""], started=time.time())

    def _ended(self, job, error, stopped):
        """A step's thread is done. If it was stopped, stop() has already said so."""
        with self.lock:
            job.put_back = None
            if job.stop.is_set():
                return
            if stopped:
                job.record["stopped"] = True
                job.record["log"].append("Stopped.")
            if error:
                job.record["error"] = error[0]
                job.record["log"].append(error[1])
            job.record.update(done_at=time.time(), busy=False)

    def _own(self):
        """The record of the step this thread is working on. A stopped step ends here."""
        job = getattr(self._mine, "job", None)
        if job is None:
            return self.job
        if job.stop.is_set():
            raise Stopped()
        return job.record

    @contextmanager
    def _commit(self):
        """The only place where a step that can be stopped stores what it made. Stop comes
        wholly before this (Stopped is raised and nothing is stored) or wholly after (Stop
        does nothing and the step finishes), so there is never half a result. Work it all
        out before: everything else waits while this is held."""
        with self.lock:
            record = self._own()
            job = getattr(self._mine, "job", None)
            if job is not None:
                job.stored = True
                record["can_stop"] = False
            yield

    def when_stopped(self, put_back):
        """Call put_back if the step just started is stopped, before the app says so."""
        with self.lock:
            self._current.put_back = put_back

    def usual_seconds(self, task):
        """[shortest, longest] seconds the step usually takes on this scan, or None
        when it can't be told (no scan open yet). The bone search looks at the whole
        scan; the 3D model and print files only at the height kept."""
        rate = SECONDS_PER_MVOX.get(task)
        if rate is None or self.scan is None:
            return None
        nz, ny, nx = self.scan.hu.shape
        if task != "finding tissues":
            nz = max(1, self.z_range[1] - self.z_range[0])
        mvox = nz * ny * nx / 1e6
        return [round(rate[0] * mvox), round(rate[1] * mvox)]

    def log(self, msg):
        with self.lock:
            self._own()["log"].append(str(msg))
        if str(msg).startswith("Warning"):
            tlog.logger.warning(str(msg))
        else:
            tlog.logger.info(str(msg))

    def note(self, action, **info):
        """Add a step to the history of what was done to the model (opening, finding,
        every paint, erase, delete and undo), so a model that looks wrong can be
        traced back, and a log can be shared when something goes wrong. Only
        counts, sizes and slice numbers: never names, paths or other details."""
        ml = float(np.prod(self.scan.spacing)) / 1000.0 if self.scan is not None else 0.0
        if "voxels" in info and "ml" not in info:
            info["ml"] = round(int(info["voxels"]) * ml, 2)
        self.history.append({"time": time.strftime("%H:%M:%S"), "action": action, **info})
        del self.history[:-HISTORY_LIMIT]
        rest = ", ".join(f"{k} {v}" for k, v in info.items())
        tlog.logger.info(f"Model: {action}" + (f" ({rest})" if rest else ""))

    def _effective(self, idx):
        """Labels at flat voxel indices idx as shown (hand edits over found tissue)."""
        e = self.edits.reshape(-1)[idx]
        return np.where(e != NO_EDIT, e, self.auto.reshape(-1)[idx])

    def _change(self, idx, before):
        """What an edit did to each tissue, in ml, e.g. "bone -1.20 ml, cartilage +0.35 ml",
        from the labels at idx before it and now. Only the touched voxels are counted."""
        after = self._effective(idx)
        vox_ml = float(np.prod(self.scan.spacing)) / 1000.0
        b = np.bincount(before, minlength=256)
        a = np.bincount(after, minlength=256)
        out = [f"{NAMES[k]} {(int(a[k]) - int(b[k])) * vox_ml:+.2f} ml" for k in sorted(NAMES)
               if k and a[k] != b[k]]
        return ", ".join(out) or "no change"

    def log_text(self):
        """The shareable log: app version, computer type, scan size and settings, and
        the history of edits. Nothing that could name the patient or the folder."""
        import platform
        from .. import __version__
        lines = [f"ribprint {__version__} log, saved {time.strftime('%Y-%m-%d %H:%M')}",
                 f"Computer: {platform.system()} {platform.release()}, Python {platform.python_version()}"]
        s = self.scan
        if s is not None:
            lines.append("Scan: {} slices of {} x {}, voxels {:.2f} x {:.2f} x {:.2f} mm".format(
                *s.hu.shape, *s.spacing))
        if self.auto is not None:
            lines.append("Settings: " + json.dumps(asdict(self.settings)))
            lines.append(f"Height kept: slices {self.z_range[0]}-{self.z_range[1]}")
        lines.append("")
        lines.append("What was done, in order:")
        for h in self.history:
            rest = ", ".join(f"{k} {v}" for k, v in h.items() if k not in ("time", "action"))
            lines.append(f"{h['time']}  {h['action']}" + (f"  ({rest})" if rest else ""))
        if not self.history:
            lines.append("(nothing yet)")
        return "\n".join(lines) + "\n"

    def save_log(self, folder):
        tlog.private(folder, "folder")
        path = os.path.join(folder, f"ribprint log {time.strftime('%Y-%m-%d %H-%M-%S')}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.log_text())
        return path

    def progress(self, done, text=None):
        """Report how far the current job is (done: 0..1, or None if unknown). Stops
        the job here if the user pressed Stop."""
        with self.lock:      # with Stop wholly before this or wholly after
            job = self._own()
            job["progress"] = [None if done is None else float(done),
                               job["progress"][1] if text is None else str(text)]

    def stop(self, leaving=False):
        """Stop the running step. The app is free at once, with everything as it was before
        the step; its thread ends by itself soon after. Returns False if there is nothing
        that can be stopped, or the step has already begun to store its result.
        leaving: the app is closing, so an export still waiting for its turn is kept."""
        with self.lock:
            job, now = self._current, self.job
            if not (now["busy"] and now["can_stop"]) or job.stored or (leaving and not job.can_stop):
                return False
            job.stop.set()
            now["log"].append("Stopped.")
            now.update(busy=False, stopped=True, waiting=False, can_stop=False, progress=[None, ""],
                       done_at=time.time())
            self.live = self._compute_live = None    # the slices go back to the last real result
            if job.put_back:
                job.put_back()
                job.put_back = None
        tlog.logger.info(f"Stop pressed: {now['task']}")
        return True

    def close(self, patience=15.0):
        """The app is closing: stop what can be stopped and let an export finish writing.
        Returns False if a stopped step is still inside one long sum after `patience`
        seconds: then the program must end without waiting for it (see __main__.main)."""
        self.stop(leaving=True)
        while self.job["busy"]:
            time.sleep(0.05)
        until = time.time() + patience
        for job in list(self._jobs):
            job.thread.join(max(0.0, until - time.time()))
        return not any(job.thread.is_alive() for job in self._jobs)

    def status(self):
        j = dict(self.job)
        live = self._compute_live
        j["compute"] = dict(self.compute if live is None else live)
        if j["busy"]:
            j["ram_mb"] = tlog.memory().get("in_use_mb")
        j["log"] = j["log"][-30:]
        j["elapsed"] = round((time.time() if j["busy"] else j["done_at"]) - j["started"], 1)
        j["has_scan"] = self.scan is not None
        j["has_labels"] = self.auto is not None
        return j

    # ---------- opening ----------
    def list_series(self, folder):
        return scan_io.list_series(folder)

    def open(self, folder, series_uid=None):
        def work():
            self.log("Reading scan…")
            self.progress(0.0, "Reading the scan files")
            scan = scan_io.load_scan(folder, series_uid, progress=lambda f: self.progress(0.9 * f))
            self.progress(0.95, "Getting the slices ready")
            edits = np.full(scan.hu.shape, NO_EDIT, np.uint8)
            with self._commit():
                self.scan, self.folder = scan, folder
                if series_uid and series_uid.startswith(scan_io.FILE_PREFIX):
                    self.source_file = series_uid[len(scan_io.FILE_PREFIX):]
                else:
                    self.source_file = folder if scan_io.is_volume_file(folder) else ""
                self.auto = self.auto_fixed = self.fixes = None
                self.dark_places = ()
                self.skin_metal = self.skin_markers = None    # the last scan's markers are no part of this one
                self.compute = {}         # the last search was of another scan
                self.model = "found"      # each scan starts as found, whatever was chosen for the last one
                self.fix_keep, self._fix_pieces = {}, None
                self.preview_info = {}
                self._kept_previews = {}
                self._preview_hides = None
                self.edits = edits
                self.undo_stack = []
                self._pieces_changed()
                self.z_range = (0, scan.hu.shape[0])
                self.range_by_hand = False
                self.extra = {}
                self.history = []
                self.last_report = None   # the last export was of another scan
                self.last_export_dir = None
                self.note("opened a scan", slices=int(scan.hu.shape[0]))
            tlog.logger.info("Scan: " + json.dumps(scan_facts(scan, folder, series_uid)))
            for w in scan.warnings:
                self.log("Warning: " + w)
            self.log(f"Loaded {scan.modality} scan: {scan.hu.shape[0]} slices, "
                     f"{scan.shape_mm[2]:.0f} x {scan.shape_mm[1]:.0f} x {scan.shape_mm[0]:.0f} mm")
            if scan.phi_found:
                self.log(f"Patient details found ({len(scan.phi_found)} fields). They stay out of every file this app writes.")
        self._run("opening the scan", work, can_stop=True)

    def _model_now(self):
        """Tells one state of the model from another: its height, edits, fixes and which of the two it is."""
        with self.lock:
            return self.model_version, self.model, None if self.model == "found" else tuple(sorted(self.fix_keep.items()))

    def info(self):
        s = self.scan
        if s is None:
            return {"open": False}
        return {"open": True, "shape": list(s.hu.shape), "spacing": list(s.spacing), "modality": s.modality,
                "scan_warnings": s.warnings + scan_io.sharpness_note(float(s.spacing[0])), "phi_fields": len(s.phi_found),
                "z_range": list(self.z_range), "settings": asdict(self.settings), "model": self.model,
                "fix_sliders": self.fix_state() if self.auto_fixed is not None else None,
                "extra": {**self.extra, **self._dark_report(self.z_range)},
                # the last export's files are of the model as it now is
                "export_current": self.last_export_dir is not None and self.last_export_of == self._model_now()}

    # ---------- automatic step ----------
    def find_tissues(self, settings: dict):
        if self.scan is None:
            raise ValueError("Open a scan first")
        known = {f.name for f in fields(seg.Settings)}
        # Older pages may still send the retired sliders. Keep the engine defaults.
        known -= {"bridge_cart_mm", "bridge_cart_hu", "cart_break_mm", "cart_faint_min_hu", "cage_inset_mm"}
        # (join_cart_gaps, the retired checkbox, is no longer a setting at all)
        st = seg.Settings(**{k: v for k, v in settings.items() if k in known})

        def peek(**masks):
            # For show only: what's been found so far, drawn on the slices while the
            # search goes on. Weak references, so a mask the search has finished with
            # is freed at once instead of being kept for the view.
            found = {k: weakref.ref(masks[n]) for k, n in
                     ((1, "bone"), (2, "cartilage"), (3, "discs"), (4, "calcium"), (5, "metal"), (CANAL, "canal"))
                     if n in masks}
            with self.lock:
                job = self._own()
                self.live = found
                job["live"] += 1

        def work():
            scan = self.scan
            tlog.logger.info("Settings: " + json.dumps(asdict(st), default=str))
            lo, hi = self._own().get("usual") or (60, 180)
            self.log(f"Finding bone, cartilage, discs, calcium and metal… (usually {_minutes(lo, hi)} for this scan, "
                     "longer on older or busy computers)")
            with self.lock:
                self._own()
                self.live = {}
            try:
                with accelerate.search(compute["mode"], self.log, compute):
                    self._find(scan, st, peek)
                # kept only now that the model is this search's: a stopped or failed search
                # leaves the record of the search the model on screen really came from
                with self._commit():
                    self.compute = dict(compute)
                if compute["blur"] or compute["grow"]:
                    self.log(f"NVIDIA card used for {compute['blur']} smoothing and {compute['grow']} growing "
                             "steps of this search.")
            finally:
                with self.lock:
                    if not self._mine.job.stop.is_set():    # else stop() did this: what is there now is the next step's
                        self._compute_live = None
                        self.live = None    # failed: the slices go back to the last real result
        mode = settings.get("processing")
        compute = {"mode": mode if mode in accelerate.MODES else accelerate.DEFAULT_MODE}
        with self.lock:
            self._run("finding tissues", work, can_stop=True)
            self._compute_live = compute        # from the start: never the last search's record next to this one

    def _find(self, scan, st, peek):
        m = seg.segment(scan.hu, scan.spacing, st, log=self.log, progress=self.progress,
                        description=scan.description, peek=peek)
        self.progress(0.99, "Putting the results together")
        lab = np.zeros(scan.hu.shape, np.uint8)
        for k, name in enumerate(("bone", "cartilage", "discs", "calcium", "metal"), 1):
            stopping.check()
            lab[m[name]] = k
        if m.get("canal") is not None:      # in both models, and only where nothing was found
            lab[m["canal"] & (lab == 0)] = CANAL
        fixes = m["fixes"]
        pieces = seg.fix_pieces(fixes, scan.spacing)     # for the fix sliders
        stopping.check()
        # a new search of the same scan keeps the model chosen, with every fix as set automatically.
        # The model can't be switched meanwhile (set_model)
        auto = _labels_without(lab, fixes, np.flatnonzero(seg.guessed(fixes))) if self.model == "found" else lab
        stopping.check()
        found = {"bone_ml": _ml(auto == 1, scan.spacing), "cartilage_ml": _ml(auto == 2, scan.spacing)}
        stopping.check()
        extra = {
            "discs": int(ndi.label(m["discs"], np.ones((3, 3, 3), bool))[1]),
            "calcium_spots": int(ndi.label(m["calcium"])[1]),
            # metal found (screws, plates, wires...) and metal left out (at the skin, dye, shoulders)
            "metal": m["metal_info"],
            # possible skin markers that aren't metal (oil capsules, plastic markers): shown in 3D
            "skin_markers": m.get("markers_info") or {"pieces": 0},
            "gaps_repaired": {"bone": len(m["repairs"]["bone"])},
            # short gaps in the cartilage, all left open, and where bone was joined across a gap:
            # counted in the summary after a search, and listed in report.json
            "cartilage_gaps_open": m.get("cartilage_gaps_open", []),
            "bone_joins": m["repairs"]["bone"],
            # where one vertebra meets the next, and places on the spine worth a look
            "spine_joints": m.get("spine_joints", []),
            "spine_notes": [n["text"] for n in m.get("spine_notes", [])],
            # the space the spinal cord runs through, filled in, and stretches of it left open
            "canal": {**(m.get("canal_info") or {"found": False, "looked": False}),
                      "words": viewer.canal_words(m.get("canal_info"))},
            # how much each automatic fix added (ml), whichever model is chosen
            "fixes_ml": seg.fixes_ml(fixes, scan.spacing), "as_found": m.get("as_found", {}),
            "bone_bridge_over_cartilage_voxels": int(np.count_nonzero(
                fixes == (seg.FIX_BRIDGED | seg.FIX_WAS_CARTILAGE))),
            "loose_cartilage": m["loose_cartilage"][:20],
            "loose_cartilage_count": len(m["loose_cartilage"]),
            "grain_hu": m.get("grain_hu"),
            "cartilage_search": m.get("cartilage_search"),
            "left_out": m["left_out"],
            "warnings": [*scan.warnings, *m["warnings"]],
        }
        with self._commit():
            self.auto_fixed, self.fixes, self.settings = lab, fixes, st
            self.dark_places = tuple((m[name], code) for name, code in (("cut_voxels", CUT_SHOWN), ("unsure_voxels", UNSURE_SHOWN))
                                     if len(m.get(name, ())))
            for name in SKIN_PARTS:
                sk = m.get(name)
                setattr(self, name, sk if sk is not None and len(sk) else None)
            self.fix_keep, self._fix_pieces = {}, pieces
            self.auto = auto
            self.live = None    # the finished result takes over from the preview in one step
            self._pieces_changed()
            self._kept_previews = {}     # previews of the last search's models are gone for good
            self.extra = extra
            # a whole-body scan starts as just the chest (the height sliders can take in more)
            n = scan.hu.shape[0]
            lo, hi = m["chest_range"]
            self.chest = (int(lo), int(hi))
            if not self.range_by_hand and (lo, hi) != (0, n) and hi - lo >= 2:
                self.z_range = (int(lo), int(hi))
                self.extra["chest_only"] = True
                sz = scan.spacing[0]
                self.log(f"Keeping the chest: {lo * sz:.0f}-{hi * sz:.0f} mm of the scan's {n * sz:.0f} mm. "
                         "Drag 'Keep this height' to take in more.")
            self.note("found bone and cartilage", **found)
        lists = ("cartilage_gaps_open", "bone_joins", "cartilage_cuts", "cartilage_dark_not_cut", "spine_joints", "spine_notes")
        said = {**extra, **self._dark_report(self.z_range)}
        ex = {k: v for k, v in said.items() if k not in lists and k != "cartilage_cuts_note"}
        for k in lists:
            ex[k] = len(said.get(k) or [])
        tlog.logger.info("Found: " + json.dumps(ex, default=str))
        for w in extra.get("warnings") or []:
            tlog.logger.warning("Shown to the user: " + str(w))
        self.log("Done. Check the slices, touch up anything that's off, then preview in 3D.")

    def _dark_report(self, z_range):
        """Where cartilage was left out at a dark spot and where one was left as found, in the slices kept and not edited by
        hand since: the summary and report.json must not list or count what isn't so in the model (see seg.cut_report)."""
        with self.lock:      # a snapshot: the edits are changed in place
            if self.auto is None:
                return {}
            dark, said, spacing = self.dark_places, self._dark_said, self.scan.spacing
            here = [(vox[:, 0] >= z_range[0]) & (vox[:, 0] < z_range[1]) & (self.edits[tuple(vox.T)] == NO_EDIT) for vox, _ in dark]
        of = [h.tobytes() for h in here]
        if said is None or said[0] is not dark or said[1] != of:
            lists = {CUT_SHOWN: [], UNSURE_SHOWN: []}
            for (vox, code), h in zip(dark, here):
                lists[code] = seg.dark_places(vox[h], spacing)
            said = self._dark_said = (dark, of, seg.cut_report(lists[CUT_SHOWN], lists[UNSURE_SHOWN]))
        return said[2]

    def dark_spots(self):
        return self._dark_report(self.z_range)

    def labels(self):
        if self.auto is None:
            return None
        return np.where(self.edits != NO_EDIT, self.edits, self.auto)

    def _model_labels(self, model=None):
        """The automatic labels of the chosen model: with the automatic fixes (less any
        pieces turned down with set_fix_keep), or as found, with every voxel a fix guessed
        (see seg.guessed) taken back out. Cartilage a bone bridge was drawn through is given back where
        the bridge is taken out. Never changes auto_fixed, and always a new array (or
        auto_fixed itself), never one changed in place, so a reader never sees half a change."""
        if self.fixes is None:
            return self.auto_fixed
        off = self._fixes_off(model=model)
        return self.auto_fixed if off.size == 0 else _labels_without(self.auto_fixed, self.fixes, off)

    def fix_pieces(self):
        """Each kind of automatic fix split into its pieces (see seg.fix_pieces), worked
        out once per search."""
        if self._fix_pieces is None and self.fixes is not None:
            self._fix_pieces = seg.fix_pieces(self.fixes, self.scan.spacing)
        return self._fix_pieces

    def _fixes_off(self, keep=None, *, model=None):
        """Flat indices of the voxels the automatic fixes added that the chosen model
        leaves out: all the guesses in the model as found, the pieces turned down in the
        model with the fixes. A proposed model or slider setting can be tried before storing it."""
        model = self.model if model is None else model
        keep = self.fix_keep if keep is None else keep
        if self.fixes is None:
            return np.zeros(0, np.int64)
        if model == "found":
            return np.flatnonzero(seg.guessed(self.fixes))
        if not keep:
            return np.zeros(0, np.int64)
        fp = self.fix_pieces()
        off = [fp[k]["idx"][fp[k]["starts"][n]:] for k, n in keep.items() if k in fp]
        return np.sort(np.concatenate(off)) if off else np.zeros(0, np.int64)

    def _hidden_fixes(self, box):
        """In a box of the scan (a tuple of slices): the voxels a fix added that the
        chosen model leaves out and that weren't edited by hand. They are hidden, not
        gone: switching models or turning a fix back up brings them back."""
        if self.fixes is None:
            return None
        if self.model == "found":
            hidden = seg.guessed(self.fixes[box])
        else:
            off = self._fixes_off()
            if off.size == 0:
                return None
            shape = self.scan.hu.shape
            zyx = np.unravel_index(off, shape)
            inside = np.ones(off.size, bool)
            for c, b in zip(zyx, box):
                inside &= (c >= b.start) & (c < b.stop)
            hidden = np.zeros(tuple(b.stop - b.start for b in box), bool)
            hidden[tuple(c[inside] - b.start for c, b in zip(zyx, box))] = True
        hidden &= self.edits[box] == NO_EDIT
        return hidden if hidden.any() else None

    def fix_state(self):
        """For the fix sliders: per kind of fix, how many pieces it made, how many the
        model with the fixes keeps (smallest first), and each piece's length and size,
        shortest first."""
        fp = self.fix_pieces()
        if fp is None:
            return None
        kinds = {}
        for name in SLIDERS:
            d, words = fp[name], FIX_WORDS[name]
            n = len(d["length_mm"])
            kinds[name] = {"words": words, "total": n, "kept": int(self.fix_keep.get(name, n)),
                           "length_mm": [round(float(v), 1) for v in d["length_mm"]],
                           "ml": [round(float(v), 3) for v in d["ml"]]}
        return {"kinds": kinds, "auto": not self.fix_keep, "bone_joins_open": len(self.joins_off()["bone_joins"])}

    def joins_off(self):
        """Which joins (as listed in extra) the model with the fixes leaves open because
        their piece was turned down: {"bone_joins": [i, ...]}. For report.json."""
        out = {"bone_joins": []}
        fp = self.fix_pieces()
        if fp is None or "bridged" not in self.fix_keep:
            return out
        kept = self.fix_keep["bridged"]
        for i, g in enumerate(self.extra.get("bone_joins") or []):
            mid = np.round((np.asarray(g["from_voxel"], float) + np.asarray(g["to_voxel"], float)) / 2)
            r = seg.fix_piece_at(fp["bridged"], mid, self.scan.hu.shape)
            if r < 0 or r >= kept:
                # no piece there: what the join added was taken by a later step, so it
                # counts as open once this kind is turned down at all
                out["bone_joins"].append(i)
        return out

    def set_fix_keep(self, keep):
        """Turn each kind of automatic fix down or back up: keep = {kind: how many of its
        pieces to keep, smallest first}, for the kinds in SLIDERS; a kind left out
        is unchanged, and None (or {}) puts every kind back to all of its pieces, as set
        automatically. Only the model with the fixes uses this; hand edits stay on top.
        The same search: nothing is looked for again. Allowed while a 3D preview is being
        built (that preview is then shown as out of date), never during other steps. The new
        labels are worked out first and everything is stored together: if that fails, or
        there is no room for it yet, the setting and the model both stay as they were."""
        with self.lock:
            if self.job["busy"] and self.job["task"] != "building the 3D preview":
                raise Busy("Wait for the current step to finish")
            if self.auto_fixed is None or self.fixes is None:
                raise ValueError("Find bone and cartilage first")
            fp = self.fix_pieces()
            new = {} if not keep else dict(self.fix_keep)
            for name, n in (keep or {}).items():
                if name not in SLIDERS:
                    raise ValueError("Unknown kind of fix: " + str(name))
                total = len(fp[name]["length_mm"])
                n = max(0, min(total, int(n)))
                if n == total:
                    new.pop(name, None)
                else:
                    new[name] = n
            if new == self.fix_keep:
                return self.fix_state()
            auto = self.auto
            if self.model != "found":
                if new:  # at least one piece left out: sorting indices and copying labels both need room
                    self._room_for_big_work()
                off = self._fixes_off(new)
                auto = _labels_without(self.auto_fixed, self.fixes, off) if off.size else self.auto_fixed
            # the whole setting each time, so the one history step kept while dragging says it all
            info = {name: f"{n} of {len(fp[name]['length_mm'])} pieces" for name, n in new.items()}
            action = "set the automatic fixes" if new else "put the automatic fixes back as set automatically"
            self.fix_keep, self.auto = new, auto
            if self.model != "found":
                self._pieces_changed()
            else:
                # the model as found doesn't change, but a 3D preview kept of the model with
                # the fixes no longer shows it
                self._kept_previews.pop("fixed", None)
            if self.history and self.history[-1]["action"] == action and new:
                self.history.pop()          # a slider dragged: one step in the history, not one per move
            self.note(action, **(info if new else {}))
            return self.fix_state()

    def fix_summary(self):
        """For report.json: how much of each kind of fix the model with the fixes keeps."""
        fp = self.fix_pieces()
        if fp is None:
            return {}
        out = {}
        for name in SLIDERS:
            d = fp[name]
            total = len(d["length_mm"])
            n = int(self.fix_keep.get(name, total))
            out[name] = {"pieces_kept": n, "pieces_found": total,
                         "longest_kept_mm": round(float(d["length_mm"][n - 1]), 1) if n else 0.0,
                         "ml_kept": round(float(d["ml"][:n].sum()), 2),
                         "ml_left_out": round(float(d["ml"][n:].sum()), 2),
                         "set": "automatically" if name not in self.fix_keep else "by hand"}
        return out

    def turned_down(self):
        """The kinds of fix turned down in the model with the fixes, in plain words
        (empty in the model as found, which has none of them)."""
        if self.model == "found":
            return []
        return [FIX_WORDS[k] for k in FIX_WORDS if k in self.fix_keep]

    def set_model(self, model, shown=None):
        """Show, preview and export the model with the automatic fixes ("fixed") or as
        found before them ("found"). Both come from the same search, so switching is
        quick, and hand edits stay on top of either.

        shown: the 3D preview's parts, as the page has them. If that preview is up to
        date, it is kept, so coming back to this model shows it again at once, but only
        while nothing has changed since: any edit, height change or new search moves
        model_version on, and a preview from before that is never shown again.
        Returns {"changed": bool, "parts": the kept preview of the new model, or None
        when it has to be built}."""
        if model not in MODELS:
            raise ValueError("Unknown model: " + str(model))
        with self.lock:
            if self.job["busy"]:
                raise Busy("Wait for the current step to finish")
            if self.auto_fixed is None:
                raise ValueError("Find bone and cartilage first")
            if model == self.model:
                return {"changed": False, "parts": None}
            self._room_for_big_work()
            auto = self._model_labels(model)
            if shown and self.preview_current() and self.preview_info.get("model") == self.model:
                hides = self._hides()
                # after click deletes, the split they were numbered by is kept too: worked out
                # again now, without those bones, its numbers could differ from the preview's
                self._kept_previews[self.model] = {"version": self.model_version, "parts": shown,
                                                   "info": dict(self.preview_info),
                                                   "hides": hides, "pieces": self.pieces if hides is not None else None}
            self._preview_hides = None   # they were on the preview of the model left behind
            self.model, self.auto = model, auto
            # the split into bones is the new model's (worked out again when needed), and
            # the preview shown so far is the other model's
            self.pieces = None
            self.pieces_gen += 1
            self._drop_size()
            kept = self._kept_previews.get(model)
            parts = None
            if kept is not None and kept["version"] == self.model_version:
                # nothing has changed since this model's preview was built: show it again.
                # The split comes out the same as then, so its bone numbers still hold.
                self.preview_info = dict(kept["info"], gen=self.pieces_gen)
                parts = kept["parts"]
                if kept["hides"] is not None:
                    # bones were deleted on it with a click: it is shown again with them
                    # hidden, numbered by the split it was built with. Its size was from
                    # before those deletes, so it is left out (the export gives it).
                    self._drop_size()
                    self.pieces = kept["pieces"]
                    self._preview_hides = {"version": self.model_version, "pieces": list(kept["hides"])}
            self._kept_previews = {m: k for m, k in self._kept_previews.items()
                                   if k["version"] == self.model_version}
            self.note("chose the model " + MODELS[model] + (" (3D model kept from before)" if parts else ""))
            return {"changed": True, "parts": parts}

    # ---------- slices ----------
    def inspect_voxel(self, z, y, x):
        """Read the original value and labels at the crosshairs without editing.
        Enclosure is tested on the selected automatic bone mask before paint."""
        with self.lock:
            if self.job["busy"] or self.auto is None:
                raise Busy("Wait for the search to finish")
            pos = (z, y, x)
            if any(i < 0 or i >= n for i, n in zip(pos, self.auto.shape)):
                raise ValueError("Choose a point inside the scan")
            value = float(self.scan.hu[pos])
            edit = int(self.edits[pos])
            code = int(self.fixes[pos]) & seg.FIX_KIND if self.fixes is not None else 0
            result = {"value": round(value, 1) if np.isfinite(value) else None,
                      "unit": "HU" if self.scan.modality == "CT" else "intensity",
                      "automatic": NAMES[int(self.auto[pos])],
                      "edit": NAMES[edit] if edit != NO_EDIT else None,
                      "fix": FIX_WORDS[seg.FIX_NAMES[code]] if code else None,
                      # cartilage left out here, or in doubt (both models), unless edited by hand since
                      "dark": next((DARK_WORDS[code] for vox, code in self.dark_places if (vox == pos).all(1).any()), None)
                      if edit == NO_EDIT else None,
                      # a guess, so not in the model as found
                      "fix_left_out": bool(code and self.model == "found" and seg.guessed(self.fixes[pos])),
                      "enclosed": []}
            if self.auto[pos] == 0:
                for axis, i in enumerate(pos):
                    plane = np.take(self.auto, i, axis=axis) == 1
                    if ndi.binary_fill_holes(plane)[pos[:axis] + pos[axis + 1:]]:
                        result["enclosed"].append(VIEW_NAMES["zyx"[axis]])
            return result

    def slice_bytes(self, axis: str, i: int, window: str = "soft", fixes: bool = False,
                    faint: bool = False) -> bytes:
        """Header: uint16 width, uint16 height, float32 mm per row, float32 mm per
        column, then gray pixels, then label pixels (one byte each).

        fixes=True draws each voxel an automatic fix added as FIX_SHOWN + its fix code
        instead of its tissue (unless edited by hand), in either model, and the places where
        the scan looks dark in the cartilage as CUT_SHOWN or UNSURE_SHOWN. For show
        only: it changes nothing in the model or the print files."""
        s = self.scan
        if s is None:
            raise ValueError("No scan open")
        img, row_mm, col_mm = _cut(s.hu, axis, i, s.spacing)
        live, auto, fx, dark, k = self.live, self.auto, self.fixes, self.dark_places, "zyx".index(axis)
        if live is not None:
            # still searching: what's been found so far, with hand edits on top as in labels()
            lb = np.zeros(img.shape, np.uint8)
            for k, ref in sorted(live.items()):
                m = ref()
                if m is not None:        # None: the search has just replaced it
                    lb[_cut(m, axis, i, s.spacing)[0]] = k
        elif auto is not None:
            lb = _cut(auto, axis, i, s.spacing)[0]
        else:
            lb = None
        if lb is not None and self.edits is not None:
            # only this slice: labels() would copy the whole scan for every slice shown
            e = _cut(self.edits, axis, i, s.spacing)[0]
            lb = np.where(e != NO_EDIT, e, lb)
            if faint and live is None and s.modality == "CT":
                # Compare the original CT value to the applied clear threshold.
                # Hand paint is not detected tissue.
                weak = (lb == 2) & (e == NO_EDIT) & (img < self.settings.cart_lo_hu)
                lb[weak] = FAINT_SHOWN
            if fixes and live is None and fx is not None:
                f = _cut(fx, axis, i, s.spacing)[0] & seg.FIX_KIND
                lb = np.where((f != 0) & (e == NO_EDIT), FIX_SHOWN + f, lb)
                for vox, code in dark:
                    mark = np.zeros(auto.shape[:k] + auto.shape[k + 1:], bool)
                    mark[tuple(np.delete(vox[vox[:, k] == int(i)], k, axis=1).T)] = True
                    lb[(mark[::-1] if k else mark) & (e == NO_EDIT)] = code
        lvl, wid = WINDOWS.get(window, WINDOWS["soft"])
        g = np.clip((img - (lvl - wid / 2)) / wid * 255, 0, 255).astype(np.uint8)
        if lb is None:
            lb = np.zeros_like(g)
        h, w = g.shape
        head = np.array([w, h], np.uint16).tobytes() + np.array([row_mm, col_mm], np.float32).tobytes()
        return head + g.tobytes() + lb.astype(np.uint8).tobytes()

    # ---------- hand edits ----------
    def paint(self, axis, i, points, radius_mm, label, depth=1):
        """points: [[col, row], ...] in the displayed slice. label 0 erases."""
        s = self.scan
        if s is None or self.auto is None:
            raise ValueError("Find tissues first")
        idx = _brush_indices(s.hu.shape, s.spacing, axis, int(i), points, float(radius_mm), int(depth))
        if idx.size == 0:
            return 0
        with self.lock:
            flat = self.edits.reshape(-1)
            # painting adds pieces of its own, and erasing can cut a piece in two,
            # so the split into separate pieces is worked out again either way (an
            # old split would make a later delete take both halves of a cut piece)
            before = self._effective(idx)
            self.undo_stack.append((idx, flat[idx].copy(), {"resplit": True}))
            del self.undo_stack[:-UNDO_LIMIT]
            flat[idx] = int(label)
            self._pieces_changed()
            self.note("erased" if int(label) == 0 else f"painted {NAMES.get(int(label), label)}",
                      view=VIEW_NAMES.get(axis, axis), slice=int(i), brush_mm=float(radius_mm),
                      depth=int(depth), voxels=int(idx.size), change=self._change(idx, before))
        return int(idx.size)

    def preview_current(self):
        """The 3D preview shows the model as it now is: nothing has changed since it was
        built, or only bones deleted with a click on it, which it hides."""
        return "size_mm" in self.preview_info or self._hides() is not None

    def _hides(self):
        h = self._preview_hides
        ok = (h is not None and h["version"] == self.model_version
              and self.preview_info.get("gen") == self.pieces_gen and self.preview_info.get("model") == self.model)
        return list(h["pieces"]) if ok else None

    def preview_hidden(self):
        """Pieces deleted with a click on the up-to-date 3D preview: the page hides them."""
        return self._hides() or []

    def _pieces_changed(self):
        self.pieces = None
        self.pieces_gen += 1
        self._preview_outdated()

    def _preview_outdated(self):
        """The model has changed since the 3D preview was built: its size no longer
        holds, and the page shows that preview only as out of date. A preview being
        built right now is out of date too (see preview), and so is the size of an
        export being saved (see export)."""
        with self.lock:
            self.model_version += 1
            self._drop_size()

    def _drop_size(self):
        """The 3D preview's print size no longer holds (with or without the metal at the skin)."""
        self.preview_info.pop("size_mm", None)
        self.preview_info.pop("size_with_skin_metal_mm", None)

    def _room_for_big_work(self):
        """Before work on the whole scan that a click starts. Such work needs a lot of memory,
        and so does a stopped step until its thread has ended: never both at once."""
        if any(j.stop.is_set() and j.thread.is_alive() for j in self._jobs):
            raise Busy("The step you stopped is still finishing up. Try again in a moment.")

    def ensure_pieces(self):
        """The model split into separate bones (spine, each rib, breastbone...) and the
        connected pieces of cartilage, discs, calcium and the spinal canal. Tissue painted in by
        hand makes pieces of its own, so deleting a painted bit never takes the
        found tissue it touches, and a stroke across a gap never ties two found
        pieces together for a delete. Worked out once and kept until the tissue
        is edited or found again."""
        with self.lock:
            if self.pieces is None:
                self._room_for_big_work()
                self.pieces = self._split()()
            return self.pieces

    def _split(self, progress=None):
        """The split of the model as it is now (see ensure_pieces), as a function (to call once)
        that works it out without touching this session, so it needs no lock. Only the hand
        edits are copied here, as they are changed in place (self.auto never is): Stop waits
        while the lock is held."""
        with self.lock:
            if self.auto is None:
                raise ValueError("Find tissues first")
            auto, edits = self.auto, self.edits.copy()
            split = partial(pieceslib.split_all, spacing=self.scan.spacing, progress=progress, chest=self.chest,
                            joints=self.extra.get("spine_joints"))

        def work():
            nonlocal auto, edits
            hand = edits != NO_EDIT
            stopping.check()
            lab = np.where(hand, edits, auto)
            stopping.check()
            hand &= edits != auto
            del auto, edits           # not needed for the split, which takes a lot of memory
            return split(lab, hand=hand)
        return work

    def delete_blob(self, axis, i, col, row, force=False):
        """Delete the bone (or piece of cartilage, disc or calcium) under a click
        on a slice: one rib, the breastbone, the spine... not everything joined to it."""
        s = self.scan
        if self.auto is None:
            raise ValueError("Find tissues first")
        z, y, x = _to_voxel(s.hu.shape, axis, int(i), int(col), int(row))
        if not self._effective(np.ravel_multi_index(([z], [y], [x]), s.hu.shape)).any():
            return {"deleted": 0, "message": "Nothing there to delete"}
        pc = self.ensure_pieces()
        pid = pc.at(z, y, x) if pc is not None else 0
        if pid == 0:
            return {"deleted": 0, "message": "Nothing there to delete"}
        return self.delete_piece(pid, self.pieces_gen, force,
                                 via=f"a click on the {VIEW_NAMES.get(axis, axis)} slice {int(i)}")

    def _with_hidden_fixes(self, idx):
        """In the model as found, or with fixes turned down, what the automatic fixes add
        to a deleted piece (its filled inside, a sealed end, a join from it) is hidden, not
        gone: delete it with the piece, or switching models or turning the fix back up
        brings it back as loose bits. Those are the hidden fix voxels, not edited by hand,
        touching the piece. (Not for the spinal canal: the fixes round it are the vertebrae's.)"""
        if self.fixes is None or idx.size == 0 or (self.model != "found" and not self.fix_keep):
            return idx
        shape = self.scan.hu.shape
        zyx = np.unravel_index(idx, shape)
        pad = 12                       # joins and sealed ends reach a few mm past the piece
        box = tuple(slice(max(0, int(c.min()) - pad), min(n, int(c.max()) + pad + 1)) for c, n in zip(zyx, shape))
        if np.prod([b.stop - b.start for b in box]) > BIG_WORK:      # the spine, say
            self._room_for_big_work()
        hidden = self._hidden_fixes(box)
        if hidden is None:
            return idx
        piece = np.zeros(hidden.shape, bool)
        piece[tuple(c - b.start for c, b in zip(zyx, box))] = True
        comp, _ = ndi.label(hidden)
        touch = np.unique(comp[ndi.binary_dilation(piece) & hidden])
        add = np.isin(comp, touch[touch > 0]) & ~piece
        if not add.any():
            return idx
        z, y, x = np.nonzero(add)
        more = np.ravel_multi_index((z + box[0].start, y + box[1].start, x + box[2].start), shape)
        return np.union1d(idx, more)

    def delete_piece(self, pid, gen=None, force=False, via="a click on the 3D model"):
        """Delete piece number pid (as given out with the 3D preview or by a click
        on a slice). gen must match, or the numbers are out of date."""
        with self.lock:
            if self.auto is None:
                raise ValueError("Find tissues first")
            if (gen is not None and int(gen) != self.pieces_gen) or (gen is None and self.pieces is None):
                return {"deleted": 0, "stale": True,
                        "message": "The 3D model is out of date. Press “Update 3D preview”, then click again."}
            # the split may have been let go while its numbers still hold, as when switching
            # back to a model whose 3D preview was kept: the same labels split the same way
            pc = self.ensure_pieces()
            if pc is None:
                return {"deleted": 0, "message": "Nothing there to delete"}
            if pc.ids.size > BIG_WORK:           # the piece is looked for in the whole box holding tissue
                self._room_for_big_work()
            pid = int(pid)
            if not 0 < pid < len(pc.names):
                return {"deleted": 0, "message": "Nothing there to delete"}
            name, ml = pc.names[pid], float(pc.ml[pid])
            if ml > BIG_PIECE_ML.get(name, 25.0) and not force:
                return {"needs_confirm": True, "ml": round(ml, 1), "label": name, "piece": pid,
                        "gen": self.pieces_gen}
            idx = pc.voxels(pid, self.scan.hu.shape)
            idx = idx[self._effective(idx) != 0]
            if idx.size == 0:
                return {"deleted": 0, "message": "That piece is already deleted"}
            if name != NAMES[CANAL]:
                idx = self._with_hidden_fixes(idx)
            flat = self.edits.reshape(-1)
            before = self._effective(idx)
            self.undo_stack.append((idx, flat[idx].copy(), {"piece": pid}))
            # on an up-to-date preview numbered by this split, the page just hides the piece,
            # and that preview still shows the model (so switching models can keep it)
            hides = (self._hides() or []) if self.preview_current() and \
                self.preview_info.get("gen") == self.pieces_gen else None
            self._preview_outdated()
            self._preview_hides = None if hides is None else \
                {"version": self.model_version, "pieces": hides + [pid]}
            del self.undo_stack[:-UNDO_LIMIT]
            flat[idx] = 0
            self.note({"spine": "deleted the spine", "vertebra": "deleted a vertebra",
                       "spinal canal": "deleted a piece of the spinal canal"}.get(name, f"deleted a piece of {name}"),
                      by=via, voxels=int(idx.size), change=self._change(idx, before))
        return {"deleted": int(idx.size), "ml": round(ml, 2), "label": name, "piece": pid,
                "gen": self.pieces_gen}

    def undo(self):
        with self.lock:
            self.last_undone_piece = 0
            if not self.undo_stack:
                return False
            idx, prev, meta = self.undo_stack.pop()
            before = self._effective(idx) if self.auto is not None else None
            self.edits.reshape(-1)[idx] = prev
            hides = self._hides()
            self._preview_outdated()
            if hides is not None and int(meta.get("piece", 0)) in hides and not meta.get("resplit"):
                # a bone deleted on the preview comes back: the page shows it again
                hides.remove(int(meta["piece"]))
                self._preview_hides = {"version": self.model_version, "pieces": hides}
            if meta.get("resplit"):
                self._pieces_changed()
            self.last_undone_piece = int(meta.get("piece", 0))
            self.note("undo", voxels=int(idx.size),
                      **({"change": self._change(idx, before)} if before is not None else {}))
        return True

    def clear_edits(self):
        with self.lock:
            if self.edits is not None:
                self.edits[:] = NO_EDIT
            self.undo_stack = []
            self._pieces_changed()
            self.note("cleared all hand edits")

    def set_range(self, lo, hi):
        with self.lock:      # all in one step: a search storing its automatic height comes wholly before or after
            n = self.scan.hu.shape[0]
            lo, hi = max(0, int(lo)), min(n, int(hi))
            if hi - lo < 2:
                raise ValueError("Keep at least two slices")
            self.z_range = (lo, hi)
            self.range_by_hand = True
            self._preview_outdated()
            self.note("kept a height band", slices=f"{lo}-{hi}")

    # ---------- meshes ----------
    def _masks(self, coarse=False, z_range=None):
        if self.auto is None:
            raise ValueError("Find tissues first")
        lo, hi = z_range or self.z_range
        auto, edits = self.auto[lo:hi], self.edits[lo:hi]
        factor = 2 if coarse and auto.size > 25_000_000 else 1
        return _material_masks(auto, edits, factor), tuple(factor * v for v in self.scan.spacing)

    def preview(self, done):
        def work():
            self.log("Building the 3D preview…")
            version = self.model_version     # before anything is read: a change from here on is caught
            # The height range is read once. The surfaces and the map from a click on them to the
            # slices must be of the same slices, also when the height sliders move while this is
            # being built (the page then shows this preview as out of date, and a click on it
            # must still land on the spot that was clicked).
            kept = self.z_range
            self.progress(0.0, "Making the bone and cartilage surfaces")
            masks, spacing = self._masks(coarse=True, z_range=kept)
            if not any(m.any() for m in masks.values()):
                self._no_preview(done)
            raw = meshlib.tissue_meshes(masks, spacing, progress=lambda t: self.progress(0.76, t))
            del masks
            placed = meshlib.place_for_printing(raw)
            if not placed:                      # only crumbs too small to draw were left
                self._no_preview(done)
            self.progress(0.82, "Telling the separate bones apart")
            with self.lock:       # only to look: the split itself is slow, and Stop must not wait for it
                pc, gen = self.pieces, self.pieces_gen
                split = self._split(lambda t: self.progress(0.82, t)) if pc is None else None
            if split:
                pc = split()
            del split
            self.progress(0.9, "Simplifying the model for the screen")
            face_ids = self._face_pieces(raw, placed, pc, kept)
            parts, _ = viewer.parts_payload(placed, {"bone": 110_000, "spine": 60_000, "cartilage": 60_000,
                                                     "discs": 30_000, "spinal_canal": 30_000, "calcium": None, "metal": None},
                                            face_ids=face_ids)
            info = {"gen": gen, "names": pc.names if pc else [],
                    "ml": [round(float(v), 2) for v in pc.ml] if pc else [], "model": self.model,
                    "left_out": meshlib.left_out_note(placed)}
            screen = self._screen_map(raw, placed, kept)
            if screen is not None:
                # where the preview draws the voxels, so a click on the model can show its slices
                off, shift = screen
                info["slice_map"] = {"offset_zyx": off.tolist(), "shift_xyz": shift.tolist()}
            skin = {name: self._skin_metal_mesh(kept, screen, name=name) for name in SKIN_PARTS}
            skin = {name: m for name, m in skin.items() if m is not None}
            if skin:
                # for show too: in the print files only when chosen at export
                parts += viewer.parts_payload(skin, {})[0]
            # life size (100%), for the print size and printer fit check, without and with the
            # metal at the skin (the same when there is none in the height kept)
            sizes = {"size_mm": meshlib.assembly_size(placed)}
            if skin:
                sizes["size_with_skin_metal_mm"] = meshlib.assembly_size({**placed, **skin})
            with self._commit():
                # Both sizes go up together, and only if the model hasn't changed since this
                # was started (say the height sliders moved): then the page shows this preview
                # as out of date, never as the model. A change takes the lock too
                # (_preview_outdated), so it comes wholly before this or wholly after.
                if self.model_version == version:
                    info.update(sizes)
                self.preview_info = info
                self._preview_hides = None       # this preview is built without the deleted bones
                if self.pieces is None and self.pieces_gen == gen:
                    self.pieces = pc             # still the split of the model as it is
                done(parts)
                self.note("built the 3D preview")
            self.log("3D preview ready.")
            if info["left_out"]:
                self.log("Warning: " + info["left_out"])
        self._run("building the 3D preview", work, can_stop=True)

    def _skin_metal_voxels(self, z_range, name="skin_metal"):
        """What was found on the skin, in the slices z_range: (N, 3) z/y/x voxels of the
        whole scan, or None. name: "skin_metal", metal at the skin or outside the body
        (skin markers, ECG leads and pads), or "skin_markers", possible skin markers that
        aren't metal (seg.possible_markers)."""
        v = getattr(self, name)
        if v is None:
            return None
        lo, hi = z_range
        v = v[(v[:, 0] >= lo) & (v[:, 0] < hi)]
        return v if len(v) else None

    def _skin_metal_mesh(self, z_range, screen=None, voxels=None, name="skin_metal"):
        """The metal at the skin in the slices z_range (or just the given voxels of it)
        as one surface, or None. With screen (see _screen_map) it is placed where the 3D
        preview draws that spot; without, in the millimeters of the print files'
        surfaces before they are placed."""
        v = self._skin_metal_voxels(z_range, name) if voxels is None else voxels
        if v is None or not len(v):
            return None
        lo = z_range[0]
        corner = v.min(0)
        box = np.zeros(tuple(v.max(0) - corner + 1), bool)
        box[tuple((v - corner).T)] = True
        sp = np.asarray(self.scan.spacing, float)
        if screen is not None:
            off, shift = screen
            origin = ((corner - off) * sp)[::-1] + shift
        else:
            origin = ((corner - (lo, 0, 0)) * sp)[::-1]
        # light smoothing only, as for metal in the model, so a small marker keeps its shape
        return meshlib.mask_to_mesh(box, sp, 5, min_piece_ml=0.0, origin_mm=origin)

    def _no_preview(self, done):
        """Nothing is left to draw: clear any old model and say so plainly, rather
        than show an empty view as if it were a finished model."""
        with self._commit():
            self.preview_info = {}
            done([])
        raise ValueError("Nothing left to show in 3D: no bone or cartilage is left in the chosen height "
                         "range. Undo the last delete, widen the height range, or open the scan again.")

    def _face_pieces(self, raw, placed, pc, z_range):
        """A function giving the piece number under each triangle of a preview
        part, so a click on the 3D model can say which bone it hit."""
        if pc is None:
            return None
        some = next((k for k in placed if len(placed[k].vertices)), None)
        if some is None:
            return None
        lab = self.labels()
        lo = z_range[0]
        cut = lab[lo:z_range[1]]
        f = 2 if cut.size > 25_000_000 else 1          # the quick preview halves big scans (see _masks)
        sp = np.array(self.scan.spacing, float) * f
        shift = placed[some].vertices[0] - raw[some].vertices[0]
        allowed = {"bone": (1,), "spine": (1,), "cartilage": (2,), "discs": (3,), "calcium": (4,), "metal": (5,),
                   "spinal_canal": (CANAL,)}

        def ids(name, mesh):
            c = np.asarray(mesh.triangles_center) - shift            # mm, x/y/z
            v = c[:, ::-1] / sp                                     # voxels of the preview, z/y/x
            full = v * f + (0.5 if f == 2 else 0.0)
            full[:, 0] += lo
            return pc.lookup(full, lab, allowed.get(name, tuple(k for k in NAMES if k)), reach=2 + f)
        return ids

    def _screen_map(self, raw, placed, z_range):
        """How to put a voxel where the 3D preview draws it: (offset, shift) so that
        the preview's mm (x, y, z) = ((z, y, x) voxel - offset) * spacing, reversed, + shift.
        Same mapping as _face_pieces, the other way round."""
        some = next((k for k in placed if len(placed[k].vertices)), None)
        if some is None:
            return None
        lo, hi = z_range
        f = 2 if self.auto[lo:hi].size > 25_000_000 else 1
        off = np.array([lo, 0.0, 0.0]) + (0.5 if f == 2 else 0.0)
        shift = np.asarray(placed[some].vertices[0] - raw[some].vertices[0], float)
        return off, shift

    def remove_specks(self, max_ml=1.0, apply=False):
        """Delete the small loose bits of cartilage: pieces under max_ml that touch no
        bone (on grainy scans noise leaves hundreds of them). Real costal cartilage runs
        from a rib, so it is left alone. One step to undo."""
        with self.lock:
            self._room_for_big_work()
            lab = self.labels()
            if lab is None:
                raise ValueError("Find tissues first")
            sp = self.scan.spacing
            cart = lab == 2
            pieces, n = ndi.label(cart, structure=np.ones((3, 3, 3), bool))
            if n == 0:
                return {"pieces": 0, "ml": 0.0, "deleted": 0}
            ml = np.bincount(pieces.ravel(), minlength=n + 1) * (np.prod(sp) / 1000.0)
            near = ndi.binary_dilation(lab == 1, structure=np.ones((3, 3, 3), bool), iterations=2)
            touch = np.zeros(n + 1, bool)
            touch[np.unique(pieces[near & cart])] = True
            drop = (ml < float(max_ml)) & ~touch
            drop[0] = False
            idx = np.flatnonzero(drop[pieces])
            out = {"pieces": int(drop.sum()), "ml": round(float(ml[drop].sum()), 2), "deleted": 0}
            if not apply or idx.size == 0:
                return out
            flat = self.edits.reshape(-1)
            before = self._effective(idx)
            self.undo_stack.append((idx, flat[idx].copy(), {"resplit": True}))
            del self.undo_stack[:-UNDO_LIMIT]
            flat[idx] = 0
            self._pieces_changed()
            self.note("removed loose cartilage specks", pieces=out["pieces"], voxels=int(idx.size),
                      change=self._change(idx, before))
        out["deleted"] = int(idx.size)
        return out

    def _skin_metal_to_print(self, masks, z_range, name="skin_metal"):
        """The metal at the skin to print with the model, given the export's masks
        (slices z_range): (its voxels, z/y/x of the whole scan, and for each whether its
        piece touches the model), or None when there is none in the height. Where
        it shares a voxel with the model, the model keeps that voxel. A piece that
        touches the model joins it in the one-color file (voxel by voxel, so no wall is
        left inside); the rest stand apart from it."""
        v = self._skin_metal_voxels(z_range, name)
        if v is None:
            return None
        lo = z_range[0]
        model = np.zeros(masks["bone"].shape, bool)
        for m in masks.values():
            model |= m
        local = v - (lo, 0, 0)
        v = v[~model[tuple(local.T)]]
        if not len(v):
            return None
        local = v - (lo, 0, 0)
        # each voxel's 26 neighbours: does any belong to the model?
        near = np.zeros(len(v), bool)
        top = np.array(model.shape) - 1
        for d in np.ndindex(3, 3, 3):
            near |= model[tuple(np.clip(local + np.array(d) - 1, 0, top).T)]
        del model
        corner = v.min(0)
        box = np.zeros(tuple(v.max(0) - corner + 1), bool)
        box[tuple((v - corner).T)] = True
        lab, _ = ndi.label(box, np.ones((3, 3, 3), bool))
        ids = lab[tuple((v - corner).T)]
        return v, np.isin(ids, np.unique(ids[near]))

    def export(self, where, title="3D model from CT scan", scale=1.0, fill_hollows=False, skin_metal=False, stand=None):
        """Save the print files into a new folder of their own inside `where`, named
        after the title and the date and time, so exports never mix or overwrite.
        fill_hollows (off unless chosen by hand) takes the sealed hollows out of the
        one-color file only: see mesh.fill_one_color. skin_metal (off unless chosen by
        hand) adds the metal at the skin (skin markers, ECG leads) as a part of its own.
        stand (None unless chosen by hand) also saves a display stand made to measure for
        this print, with these words on its base: see stand.py. The model's files are the
        same with or without it.
        If saving fails, the new folder is taken away again: see discard_unfinished."""
        if stand is not None:
            standlib.check_words(stand)       # said now, not after minutes of work
        unfinished = []           # this export's own new folder, until everything is in it

        def work():
            try:
                save()
            except Exception as e:
                if not unfinished:
                    raise
                raise ExportFailed(f"{e}. {discard_unfinished(unfinished[0])}") from e

        def save():
            tlog.private(where, "folder")
            self.last_export_dir = None   # until this export is saved in full
            self.log("Building full-detail print files…")
            self.progress(0.0, "Making the bone and cartilage surfaces")
            export_of = self._model_now()
            version = export_of[0]           # before anything is read: a change from here on is caught
            kept = self.z_range      # read once: the files and report.json must name the same slices
            has_skin = any(self._skin_metal_voxels(kept, name) is not None for name in SKIN_PARTS)
            masks, spacing = self._masks(z_range=kept)
            extra = None
            if skin_metal and has_skin:
                # the metal at the skin and the possible skin markers, each a part of its own
                parts, apart, union = {}, [], []
                for name in SKIN_PARTS:
                    found = self._skin_metal_to_print(masks, kept, name)
                    if found is None:
                        continue
                    every, touching = found
                    parts[name] = self._skin_metal_mesh(kept, voxels=every)
                    apart.append(self._skin_metal_mesh(kept, voxels=every[~touching]))
                    union.append(every[touching] - (kept[0], 0, 0))
                apart = [m for m in apart if m is not None]
                if parts:
                    import trimesh
                    extra = {"extra": parts,
                             "extra_apart": trimesh.util.concatenate(apart) if apart else None,
                             "extra_union": np.concatenate(union)}
            # all the surfaces first: if this fails, no empty export folder is left behind
            placed, single = meshlib.print_meshes(masks, spacing, scale=float(scale),
                                                  progress=lambda t: self.progress(0.5, t), **(extra or {}))
            canal = viewer.canal_report(self.extra.get("canal"), masks["canal"], spacing, kept[0])    # (as printed)
            del masks
            filled = None
            if fill_hollows:
                self.progress(0.78, "Filling the sealed hollows in the one-color model")
                single, filled = meshlib.fill_one_color(placed, single)
            out_dir = new_export_folder(where, title)
            unfinished.append(out_dir)
            tlog.private(out_dir, "folder")
            try:
                tlog.logger.info(f"Space free where the files go: "
                                 f"{shutil.disk_usage(out_dir).free / 2**30:.1f} GB")
            except OSError:
                pass
            self.progress(0.8, "Saving the print files")
            down = self.turned_down()
            repair_info = seg.export_fixes(self.fixes, kept, self.auto, self.edits, NO_EDIT, self.model == "found")
            report = {**repair_info, "made_with": "ribprint desktop app", "processing": self.compute.copy(), "scale": float(scale),
                      "model": MODELS[self.model],
                      **({"model_note": AS_FOUND_NOTE + " The joins listed in bone_joins are in the "
                          "model with the fixes only: in this one they are open gaps."}
                         if self.model == "found" else {}),
                      **({"model_note": TURNED_DOWN_NOTE.format(", ".join(down)) + " The joins listed in "
                          "fix_joins_left_open are open gaps in this model."} if down else {}),
                      # how much of each kind of fix this model keeps (all of them unless turned down by hand)
                      **({"fix_sliders": self.fix_summary(), "fix_joins_left_open": self.joins_off()}
                         if self.model != "found" and self.fixes is not None else {}),
                      "slices_kept": list(kept), "settings": asdict(self.settings),
                      "hand_edited_voxels": int((self.edits != NO_EDIT).sum()),
                      **self.extra, "canal": canal, **self._dark_report(kept), "edit_history": list(self.history), "parts": {}}
            meshlib.save_stls(placed, single, out_dir, report, self.log)
            if filled is not None:
                # chosen by hand for this export, and said in the report: what was filled, and that
                # only the one-color file changed
                report["hollows_filled"] = filled
                self.log(filled["note"])
            if threemf.usable(placed):
                self.progress(0.85, "Saving the 3MF file (separate colored parts)")
                report["print_3mf"] = {"file": THREEMF_NAME,
                                       "parts": threemf.save_3mf(placed, os.path.join(out_dir, THREEMF_NAME),
                                                                          title, note=report["repair_note"])}
                self.log(f"Saved {THREEMF_NAME} ({', '.join(report['print_3mf']['parts'])} as separate parts "
                         "for your slicer)")
            note = viewer.colors_note(self.extra.get('discs', 0), self.extra.get('calcium_spots', 0),
                                       "metal" in placed, "spinal_canal" in placed)
            if "spinal_canal" in placed:
                report["canal_note"] = viewer.CANAL_NOTE
            if viewer.canal_left_open(canal):
                note += " " + viewer.canal_left_open(canal)
            if "metal" in placed:
                report["metal_note"] = seg.METAL_NOTE
            if "skin_metal" in placed:
                # chosen by hand for this export
                report["skin_metal_note"] = SKIN_METAL_NOTE
                note += " " + SKIN_METAL_NOTE
                self.log("Saved the metal at the skin (skin markers, ECG leads) as a part of its own, as chosen.")
            if "skin_markers" in placed:
                report["skin_markers_note"] = seg.MARKER_NOTE
                note += " " + seg.MARKER_NOTE
                self.log("Saved the possible skin markers as a part of their own, as chosen.")
            if self.extra.get("spine_notes"):
                note += " On the spine, worth a look: " + " ".join(self.extra["spine_notes"])
            if report["hand_edited_voxels"]:
                note += " This model includes hand edits (listed in report.json)."
            note += meshlib.filled_viewer_note(filled)
            if meshlib.left_out_note(placed):
                note += " " + meshlib.left_out_note(placed)
            # viewer.html is often passed on by itself, so it carries the search's warnings too
            warned = self.extra.get("warnings", self.scan.warnings)
            if warned:
                note = " ".join(warned) + " " + note
            if self.model == "found":
                note = AS_FOUND_NOTE + " " + note
                self.log("Warning: " + AS_FOUND_NOTE)
            elif down:
                note = TURNED_DOWN_NOTE.format(", ".join(down)) + " " + note
                self.log("Warning: " + TURNED_DOWN_NOTE.format(", ".join(down)))
            viewer.build_viewer(placed, os.path.join(out_dir, "viewer.html"), title=title, note=note,
                                single=single, repair_info=repair_info)
            with open(os.path.join(out_dir, "report.json"), "w") as f:
                json.dump(report, f, indent=2, default=float)
            unfinished.clear()       # all of it is saved
            if stand is not None:    # last, so that nothing about it can cost anyone their model
                self.progress(0.93, "Making the display stand")
                standlib.save(placed, single, float(scale), stand, out_dir, report, self.log)
            self.last_report = report
            self.last_export_dir, self.last_export_of = out_dir, export_of
            tlog.logger.info("Print files: " + json.dumps(
                {"files": sorted(os.listdir(out_dir)), "parts": report["parts"]}, default=float))
            self.note("exported the print files", scale=float(scale), model=self.model,
                      **({"fixes_turned_down": len(down)} if down else {}))
            self.log(f"Exported to {out_dir}")
            with self.lock:
                # the size is the model's only if nothing has changed since this was started
                # (say the height sliders moved): else the page doesn't show it as the model's
                current = self.model_version == version
            self._own()["result"] = {"folder": out_dir, "files": sorted(os.listdir(out_dir)), "model": self.model,
                                  "hollows_filled": report.get("hollows_filled"), "turned_down": down,
                                  "stand": report.get("stand"),
                                  "skin_metal": any(n in placed for n in SKIN_PARTS), "current": current,
                                  # which print the size is of: with no metal at the skin in the
                                  # height kept, it is the same with or without it
                                  "size_covers": ("both" if not has_skin else
                                                  "with_skin_metal" if any(n in placed for n in SKIN_PARTS)
                                                  else "without"),
                                  "size_mm": report["assembly_size_mm"], "scale": report["scale"],
                                  "print_warnings": report["print_warnings"]}
        self._run("exporting", work)

    def save_scan(self, out_dir, report=None):
        tlog.private(out_dir, "folder")
        task = "saving the scan" if report is None else "saving the private report"

        def work():
            if self.scan is None:
                raise ValueError("Open a scan first.")
            self.progress(None, "Compressing the scan" if report is None else "Saving the report and scan")
            try:
                if report is None:
                    path, note = scan_io.save_nrrd(self.scan, out_dir), ""
                else:
                    path, note = scan_io.save_private_report(self.scan, out_dir, tlog.scrub(report))
            except Exception as e:
                self.note(task + " failed", reason=tlog.scrub(str(e)))
                raise
            self.note(task + " finished")
            msg = " ".join(filter(None, (f"Saved {os.path.basename(path)}.", note, scan_io.nrrd_notice(self.scan))))
            self.log(msg)
            self._own()["result"] = {"folder": out_dir, "message": msg}

        self._run(task, work)

    def anonymize(self, out_dir):
        tlog.private(out_dir, "folder")

        def work():
            if self.source_file:
                f = scan_io.anonymize_volume_file(self.source_file, out_dir)
                self.log(f"Wrote {os.path.basename(f)} without any extra header details to {out_dir}")
                return
            self.progress(None, "Copying the scan without patient details")
            summary = {}
            n = scan_io.anonymize_dicom_folder(self.folder, out_dir, summary)
            if n == 0:
                raise ValueError("No scan slices could be copied, so nothing was written. "
                                 + _skipped_words(summary))
            msg = f"Wrote {n} scan slices without patient details to {out_dir}. " + _skipped_words(summary)
            self.log(msg)
            self._own()["result"] = {"folder": out_dir, "message": msg.strip(),
                                  "skipped": _skipped_words(summary)}
        self._run("making an anonymous copy", work)


# ---------- helpers ----------
def _labels_without(lab, fixes, off):
    """A copy of the labels with the fixes at flat indices off taken back out. Tissue a fix
    was drawn over is given back."""
    out = lab.copy()
    flat, flags = out.reshape(-1), fixes.reshape(-1)[off]
    flat[off] = 0
    for flag, label in ((seg.FIX_WAS_BONE, 1), (seg.FIX_WAS_CARTILAGE, 2), (seg.FIX_WAS_DISC, 3)):
        flat[off[(flags & flag) != 0]] = label
    return out


def scan_facts(scan, folder="", series_uid=None):
    """What the troubleshooting log may say about a scan: its size and spacing and
    the kind of series (known scan words only). Never names, dates, IDs or tags."""
    nz, ny, nx = scan.hu.shape
    one_file = (series_uid or "").startswith(scan_io.FILE_PREFIX) or scan_io.is_volume_file(folder or "")
    if one_file:
        name = ((series_uid or "")[len(scan_io.FILE_PREFIX):] or folder or "").lower()
        ext = next((e for e in sorted(scan_io.VOLUME_EXTS, key=len, reverse=True) if name.endswith(e)), "?")
        kind = f"{ext} file, named with: {scan_io.safe_series_name(os.path.splitext(scan.description)[0])}"
    else:
        kind = "DICOM series: " + scan_io.safe_series_name(scan.description)
    sample = scan.hu[::max(1, nz // 20), ::4, ::4]
    modality = scan.modality if scan.modality in ("CT", "MR", "PT", "NM", "CR", "DX", "OT") else "other"
    return {"kind": kind, "modality": modality,
            "slices": nz, "rows": ny, "columns": nx,
            "spacing_mm": [round(float(v), 3) for v in scan.spacing],
            "size_mm": [float(v) for v in scan.shape_mm], "million_voxels": round(scan.hu.size / 1e6, 1),
            "values": [round(float(sample.min())), round(float(sample.max()))],
            "patient_detail_fields_found": len(scan.phi_found)}


def _ml(mask, spacing):
    return round(float(np.count_nonzero(mask)) * float(np.prod(spacing)) / 1000.0, 1)


_SKIP_WORDS = {
    "screenshot": "picture(s) of a screen or with text burned into the image (these can show the patient's name)",
    "index": "the CD's index file (it lists the patient's name)",
    "uncleanable": "file(s) that could not be cleaned safely",
    "no_image": "report(s) and other files without an image",
}


def _skipped_words(summary):
    """Plain words for what anonymize_dicom_folder left out, so nobody thinks every
    file was copied."""
    parts = [f"{n} {_SKIP_WORDS.get(k, k)}" for k, n in sorted((summary.get("skipped") or {}).items())]
    if summary.get("other_files"):
        parts.append(f"{summary['other_files']} file(s) that aren't scan files (e.g. a CD's viewer program)")
    return ("Left out on purpose: " + "; ".join(parts) + ".") if parts else ""


def new_export_folder(where, title, now=None):
    """Make and return a new, empty folder inside `where` for one export, e.g.
    "3D model from CT scan 2026-12-13 19-30". Named from the title the user typed
    and the time only, never from the scan's file or folder name, which can hold
    the patient's name. A second export in the same minute gets " (2)", and so on."""
    stamp = time.strftime("%Y-%m-%d %H-%M", time.localtime(now))
    name = re.sub(r'[\x00-\x1f<>:"/\\|?*]+', " ", str(title or "")).strip(" .")
    name = re.sub(r"\s+", " ", name)[:60].strip(" .") or "3D model"
    base = os.path.join(where, f"{name} {stamp}")
    os.makedirs(where, exist_ok=True)
    for n in range(1, 1000):
        path = base if n == 1 else f"{base} ({n})"
        try:
            os.mkdir(path)
            return path
        except FileExistsError:
            continue
    raise FileExistsError(f"Too many exports named {base!r}")


def discard_unfinished(folder):
    """Take away the folder of an export that failed, so a few of its files can't pass for a
    finished model. Only for a folder new_export_folder has just made. Says what was done."""
    try:
        shutil.rmtree(folder)
        return "The unfinished export folder was removed."
    except OSError:
        pass
    try:
        os.rename(folder, folder + " INCOMPLETE")
        return "The unfinished files couldn't be removed. Their folder's name now ends in INCOMPLETE: don't print them."
    except OSError:
        return "The unfinished files couldn't be removed: don't print anything from that new export folder."


def _cut(hu, axis, i, spacing):
    """Slice in display orientation. Axial: front at top, patient's left on the
    right. Front (coronal) and side (sagittal): head at top."""
    sz, sy, sx = spacing
    if axis == "z":
        i = int(np.clip(i, 0, hu.shape[0] - 1))
        return hu[i], sy, sx
    if axis == "y":
        i = int(np.clip(i, 0, hu.shape[1] - 1))
        return hu[::-1, i, :], sz, sx
    i = int(np.clip(i, 0, hu.shape[2] - 1))
    return hu[::-1, :, i], sz, sy


def _minutes(lo, hi):
    """'about 2 to 5 minutes' for a range of seconds."""
    if hi <= 60:
        return "under a minute"
    a, b = max(1, round(lo / 60)), max(2, -(-hi // 60))
    return f"about {a} to {b} minutes" if a < b else f"about {b} minutes"


def _to_voxel(shape, axis, i, col, row):
    nz, ny, nx = shape
    if axis == "z":
        return i, int(np.clip(row, 0, ny - 1)), int(np.clip(col, 0, nx - 1))
    if axis == "y":
        return int(np.clip(nz - 1 - row, 0, nz - 1)), i, int(np.clip(col, 0, nx - 1))
    return int(np.clip(nz - 1 - row, 0, nz - 1)), int(np.clip(col, 0, ny - 1)), i


def _brush_indices(shape, spacing, axis, i, points, radius_mm, depth):
    """Flat volume indices covered by a round brush dragged through `points`
    (display pixels) on slice i, `depth` slices thick."""
    nz, ny, nx = shape
    sz, sy, sx = spacing
    if axis == "z":
        h, w, rmm, cmm, n_ax = ny, nx, sy, sx, nz
    elif axis == "y":
        h, w, rmm, cmm, n_ax = nz, nx, sz, sx, ny
    else:
        h, w, rmm, cmm, n_ax = nz, ny, sz, sy, nx
    mask = np.zeros((h, w), bool)
    rr, rc = radius_mm / rmm, radius_mm / cmm
    pts = np.asarray(points, float).reshape(-1, 2)
    # fill in between points so fast strokes stay continuous
    dense = [pts[0]] if len(pts) else []
    for a, b in zip(pts[:-1], pts[1:]):
        n = int(np.ceil(np.hypot((b[0] - a[0]) / max(rc, 0.5), (b[1] - a[1]) / max(rr, 0.5)) * 2)) + 1
        dense.extend(a + (b - a) * t for t in np.linspace(0, 1, n)[1:])
    for c, r in dense:
        r0, r1 = int(max(0, np.floor(r - rr))), int(min(h, np.ceil(r + rr) + 1))
        c0, c1 = int(max(0, np.floor(c - rc))), int(min(w, np.ceil(c + rc) + 1))
        if r0 >= r1 or c0 >= c1:
            continue
        R, C = np.ogrid[r0:r1, c0:c1]
        mask[r0:r1, c0:c1] |= ((R - r) / max(rr, 0.5)) ** 2 + ((C - c) / max(rc, 0.5)) ** 2 <= 1
    rows, cols = np.nonzero(mask)
    half = max(0, depth - 1) // 2
    out = []
    for k in range(i - half, i - half + max(1, depth)):
        if not 0 <= k < n_ax:
            continue
        if axis == "z":
            out.append(np.ravel_multi_index((np.full_like(rows, k), rows, cols), shape))
        elif axis == "y":
            out.append(np.ravel_multi_index((nz - 1 - rows, np.full_like(rows, k), cols), shape))
        else:
            out.append(np.ravel_multi_index((nz - 1 - rows, cols, np.full_like(rows, k)), shape))
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)


def _material_masks(auto, edits, factor):
    """Merge edits in small slabs, retaining only the output masks, one for each kind of tissue."""
    shape = tuple(n // factor for n in auto.shape)
    kinds = {"bone": 1, "cartilage": 2, "discs": 3, "canal": CANAL, "calcium": 4, "metal": 5}
    masks = {key: np.empty(shape, bool) for key in kinds}
    # Keep roughly four million input voxels per slab. The opening in _halve
    # reads two neighbours on each side (erosion then dilation). Include those
    # slices, aligned to voxel pairs, and discard their output at each seam.
    step = max(1, 4_194_304 // (factor * auto.shape[1] * auto.shape[2]))
    halo = 1 if factor == 2 else 0
    for start in range(0, shape[0], step):
        stop = min(start + step, shape[0])
        left, right = max(0, start - halo), min(shape[0], stop + halo)
        src = slice(left * factor, right * factor)
        lab = np.where(edits[src] != NO_EDIT, edits[src], auto[src])
        if factor == 2:
            lab = _halve(lab)[start - left:stop - left]
        dst = slice(start, stop)
        for key, k in kinds.items():
            np.equal(lab, k, out=masks[key][dst])
        del lab
    return masks


def _eighths(m):
    """The 8 fine voxels of each coarse voxel, as 8 strided views."""
    return [m[i::2, j::2, k::2] for i in (0, 1) for j in (0, 1) for k in (0, 1)]


def _halve(lab):
    """Half-resolution label volume for the quick 3D preview.

    A coarse voxel is filled when most of its 8 fine voxels are (any tissue), and
    takes the tissue most of them have. Filling it when ANY of the 8 was set
    instead puts the surface about 0.6 mm outside the real edge all round, which
    made ribs look fatter and rounder than they are (and than the exported files).
    Parts too thin to fill half a coarse voxel (walls, thin cartilage, small
    calcium, wires and screws) would vanish that way, so for those any one fine voxel
    still counts, and there the thinner, rarer tissue wins (metal > calcium > disc >
    cartilage > bone). The spinal canal only takes what is left empty then, so it never
    changes a tissue. Against its walls, tissue and canal count together: no slit between them."""
    z, y, x = (d - d % 2 for d in lab.shape)
    lab = lab[:z, :y, :x]
    counts = [sum((v == L).view(np.uint8) for v in _eighths(lab)) for L in (1, 2, 3)]
    out = np.zeros((z // 2, y // 2, x // 2), np.uint8)
    full = (counts[0] + counts[1] + counts[2]) >= 4
    best = np.argmax(np.stack(counts[::-1]), axis=0)      # ties go to the rarer tissue
    out[full] = (3 - best)[full]
    del counts, best, full

    def any_of(m):
        hit = np.zeros(out.shape, bool)
        for v in _eighths(m):
            hit |= v
        return hit
    for L in (1, 2, 3):
        m = lab == L
        box = seg._bbox(m, 2, m.shape)
        if box is None:
            continue
        sub = m[box]
        # the parts of this tissue less than about 3 fine voxels across: what's
        # left after an opening (shrink by one voxel, grow back) takes them away
        thin = sub & ~ndi.binary_dilation(ndi.binary_erosion(sub))
        if not thin.any():
            continue
        m[:] = False
        m[box] = thin
        out[any_of(m) & (out < L)] = L
    out[any_of(lab == 4)] = 4
    out[any_of(lab == 5)] = 5
    canal = lab == CANAL
    if canal.any():
        filled = sum((v != 0).view(np.uint8) for v in _eighths(lab))
        out[any_of(canal) & (filled >= 4) & (out == 0)] = CANAL
    return out
