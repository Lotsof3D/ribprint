"""Tiny local web server behind the desktop app. It only listens on this computer
(127.0.0.1) and every request must carry a random key made at start-up, so web
pages and other programs can't reach the scan."""
from __future__ import annotations

import json
import mimetypes
import os
import re
import secrets
import socketserver
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .. import links, tlog
from ..stand import NoStand
from . import update_check
from .session import Busy, Session

WEB = Path(__file__).resolve().parent.parent / "web"
# set file types by hand: on some Windows PCs the registry gives .js/.css odd types,
# and the window then refuses the page's style sheet
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".png": "image/png", ".svg": "image/svg+xml",
         ".json": "application/json"}


def settings_path() -> Path:
    """Where small app preferences (like light or dark look) are kept between runs.
    Kept by the app, not the window, because the window's own storage is wiped
    each run and the address changes every start."""
    if os.environ.get("RIBPRINT_SETTINGS"):
        return Path(os.environ["RIBPRINT_SETTINGS"])
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "ribprint" / "settings.json"


def _bed_size(v):
    """A printer's build space as the app saves it, width x depth x height in mm, e.g. "256x256x256"."""
    m = re.fullmatch(r"(\d{1,4}(?:\.\d)?)x(\d{1,4}(?:\.\d)?)x(\d{1,4}(?:\.\d)?)", v)
    return m if m and all(float(g) > 0 for g in m.groups()) else None


SETTINGS_ALLOWED = {"processing": {"auto", "gpu", "cpu"},
                    "theme": {"auto", "light", "dark"},
                    "update_check": {"on", "off"},       # look for a newer version at start-up
                    "skip_version": update_check.parse_version,   # "don't remind me about 0.3.21"
                    "printer_bed": _bed_size,            # for the "fits my printer" check
                    "fit_auto": {"on", "off"}}           # shrink the print to that size by itself


def _ok_setting(k, v) -> bool:
    rule = SETTINGS_ALLOWED.get(k)
    if rule is None:
        return False
    if callable(rule):
        return isinstance(v, str) and rule(v) is not None
    return v in rule


def load_settings() -> dict:
    try:
        d = json.loads(settings_path().read_text(encoding="utf-8"))
        return {k: v for k, v in d.items() if _ok_setting(k, v)}
    except Exception:
        return {}


def save_settings(new: dict) -> dict:
    d = load_settings()
    d.update({k: v for k, v in new.items() if _ok_setting(k, v)})
    try:
        f = settings_path()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(d), encoding="utf-8")
    except OSError:
        pass   # can't save (read-only home?): the choice still lasts until the app closes
    return d


class App:
    def __init__(self):
        self.session = Session()
        self.quitting = threading.Event()
        self.token = secrets.token_urlsafe(24)
        self.preview_parts = None
        self.window = None          # pywebview window, when running as a desktop window
        self._update = None         # newer-version check, done at most once per run
        self._update_lock = threading.Lock()

    def replace_preview(self, start_job, rebuilding=False):
        """Start a step that makes the 3D model out of date: its geometry and metadata go
        together, before the step can store anything (that needs the lock held here). If the
        step is stopped, they come back as they were, so stopping changes nothing. If it
        fails, they stay gone."""
        session = self.session
        with session.lock:
            if session.job["busy"]:
                raise Busy("Wait for the current step to finish")
            old = (self.preview_parts, session.preview_info, session._kept_previews)
            version = session.model_version

            def put_back():
                self.preview_parts, session.preview_info, session._kept_previews = old
                if session.model_version != version:
                    session._drop_size()      # edited meanwhile: shown as out of date, as after any edit
            start_job()
            session.when_stopped(put_back)
            self.preview_parts = None
            session.preview_info = {}
            if not rebuilding:
                session._kept_previews = {}

    def update_info(self) -> dict:
        """Is a newer ribprint out? Asks GitHub once per run, only if the user
        hasn't turned it off; runs in its own request thread, so a slow or missing
        network never holds up a scan. A version the user chose to skip isn't shown."""
        prefs = load_settings()
        if prefs.get("update_check") == "off":
            return {"newer": False}
        with self._update_lock:
            if self._update is None:
                self._update = update_check.check()
                tlog.logger.info("Newer-version check: " + (f"version {self._update.get('version')} is out"
                                 if self._update.get("newer") else "nothing newer, or no answer"))
            res = dict(self._update)
        if res.get("newer") and prefs.get("skip_version") == res.get("version"):
            res["newer"] = False
        return res

    def open_release_page(self) -> bool:
        """Open the newer version's release page in the web browser. Only a page
        this app built itself (see update_check), never a link from elsewhere."""
        u = (self._update or {}).get("url") or ""
        if not u.startswith(update_check.PAGE_URL):
            return False
        import webbrowser
        return bool(webbrowser.open(u))

    def open_print_service(self) -> bool:
        """Open the optional print service's page (links.PRINT_SERVICE_URL) in the web
        browser, exactly as written there: nothing is added to it and nothing is sent
        by ribprint itself. The user chooses on that page whether to attach any files."""
        u = links.print_service_url()
        if not u:
            return False
        tlog.logger.info("Opened the print service page in the web browser")
        import webbrowser
        return bool(webbrowser.open(u))

    def reveal_export(self) -> bool:
        """Show the last export's folder in the computer's file manager (Explorer,
        Finder or the Linux file manager), with print_model.3mf picked where it can be.
        Only the folder this app saved to, never a path sent by the page."""
        folder = self.session.last_export_dir
        if not folder or not os.path.isdir(folder):
            return False
        model = os.path.join(folder, "print_model.3mf")
        env = dict(os.environ)
        if getattr(sys, "frozen", False) and sys.platform.startswith("linux"):
            # the packaged Linux app points LD_LIBRARY_PATH at its own libraries, which
            # can break the file manager: give it the computer's own
            orig = env.pop("LD_LIBRARY_PATH_ORIG", None)
            if orig is not None:
                env["LD_LIBRARY_PATH"] = orig
            else:
                env.pop("LD_LIBRARY_PATH", None)
        try:
            if sys.platform == "win32":
                if os.path.isfile(model):
                    subprocess.Popen(["explorer", "/select,", os.path.normpath(model)])
                else:
                    os.startfile(folder)  # noqa: S606 (only our own export folder)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", "-R", model] if os.path.isfile(model) else ["open", folder], env=env)
            else:
                subprocess.Popen(["xdg-open", folder], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            tlog.logger.warning("Couldn't open the export folder in the file manager", exc_info=True)
            return False
        tlog.logger.info("Showed the export folder in the file manager")
        return True

    # folder or file picker: native dialog in the app window, else a helper process with tkinter
    def pick_folder(self, title="Choose a folder", files=False):
        if self.window is not None:
            try:
                import webview
                fd_ = getattr(webview, "FileDialog", None)
                if files:
                    kind = getattr(fd_, "OPEN", None) or webview.OPEN_DIALOG
                    res = self.window.create_file_dialog(kind, file_types=(
                        "Scan files (*.nrrd;*.nhdr;*.nii;*.nii.gz;*.mha;*.mhd)", "All files (*.*)"))
                else:
                    kind = getattr(fd_, "FOLDER", None) or webview.FOLDER_DIALOG
                    res = self.window.create_file_dialog(kind)
                if isinstance(res, str):
                    return res
                return res[0] if res else ""
            except Exception:
                pass
        import tempfile
        fd, answer = tempfile.mkstemp(prefix="ribprint_pick_", suffix=".txt")
        os.close(fd)
        flag = "--pick-file" if files else "--pick-folder"
        if getattr(sys, "frozen", False):          # packaged app: ask our own exe for a dialog
            cmd = [sys.executable, flag, title, answer]
        else:
            cmd = [sys.executable, "-m", "ribprint.app", flag, title, answer]
        try:
            out = subprocess.run(cmd, capture_output=True, timeout=600)
            if out.returncode != 0:
                return None
            with open(answer, encoding="utf-8") as fh:
                return fh.read().strip()
        except Exception:
            return None   # no dialog available: the page asks for a typed path
        finally:
            try:
                os.remove(answer)
            except OSError:
                pass


def make_handler(app: App):
    S = app.session

    class Handler(BaseHTTPRequestHandler):
        server_version = "ribprint"

        def log_message(self, *a):   # keep the console quiet
            pass

        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, default=float).encode())

        def _authed(self):
            return secrets.compare_digest(self.headers.get("X-Ribprint-Key", ""), app.token)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path in ("/", "/index.html"):
                return self._send(200, (WEB / "app.html").read_bytes(), "text/html; charset=utf-8")
            if u.path.startswith("/web/"):
                f = (WEB / u.path[5:]).resolve()
                if WEB.resolve() in f.parents and f.is_file():
                    ctype = TYPES.get(f.suffix.lower()) or mimetypes.guess_type(f.name)[0] or "application/octet-stream"
                    return self._send(200, f.read_bytes(), ctype)
                return self._send(404, b"not found", "text/plain")
            if not u.path.startswith("/api/"):
                return self._send(404, b"not found", "text/plain")
            if not self._authed():
                return self._json({"error": "bad key"}, 403)
            try:
                if u.path == "/api/settings":
                    return self._json(load_settings())
                if u.path == "/api/update":
                    return self._json(app.update_info())
                if u.path == "/api/print_service":
                    # the page shows the "Get this printed" link only when an address is set
                    return self._json({"available": bool(links.print_service_url()),
                                       "name": links.PRINT_SERVICE_NAME})
                if u.path == "/api/status":
                    return self._json(S.status())
                if u.path == "/api/info":
                    return self._json(S.info())
                if u.path == "/api/dark_spots":      # what of it changes with the height and hand edits
                    return self._json(S.dark_spots())
                if u.path == "/api/slice":
                    body = S.slice_bytes(q["axis"][0], int(q["i"][0]), q.get("window", ["soft"])[0],
                                         fixes=q.get("fixes", ["0"])[0] == "1",
                                         faint=q.get("faint", ["0"])[0] == "1")
                    return self._send(200, body, "application/octet-stream")
                if u.path == "/api/preview":
                    # current: nothing has changed since it was built but click deletes it hides,
                    # so the page can show it as the model. Otherwise it shows it as out of date.
                    # hidden: bones deleted with a click on it since, which the page hides
                    with S.lock:
                        parts = app.preview_parts or []
                        current = bool(parts) and S.preview_current()
                        result = {"parts": parts, **(S.preview_info if parts else {}),
                                  "current": current, "hidden": S.preview_hidden() if parts else []}
                    return self._json(result)
                if u.path == "/api/last_run":
                    return self._json({"unclean": bool(tlog.last_run_unclean())})
                if u.path == "/api/report":
                    text = troubleshooting_report(S)
                    return self._json({"text": text, "too_long_to_paste": len(text) > tlog.PASTE_LIMIT})
                return self._json({"error": "unknown"}, 404)
            except Exception as e:
                tlog.logger.exception(f"Request {u.path} failed")
                return self._json({"error": f"{type(e).__name__}: {e}"}, 400)

        def do_POST(self):
            u = urlparse(self.path)
            if not self._authed():
                return self._json({"error": "bad key"}, 403)
            n = int(self.headers.get("Content-Length", "0") or 0)
            try:
                data = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._json({"error": "bad request"}, 400)
            p = u.path
            if isinstance(data, dict):
                # paths in a request are blanked from the log before anything can log them
                for k, kind in (("folder", "scan" if p in ("/api/open", "/api/list_series") else "folder"),
                                ("series_uid", "scan")):
                    if isinstance(data.get(k), str) and data[k]:
                        tlog.private(data[k], kind)
            try:
                if p == "/api/settings":
                    return self._json(save_settings(data if isinstance(data, dict) else {}))
                if p == "/api/open_release":
                    return self._json({"opened": app.open_release_page()})
                if p == "/api/open_print_service":
                    return self._json({"opened": app.open_print_service()})
                if p == "/api/reveal_export":
                    return self._json({"opened": app.reveal_export()})
                if p == "/api/pick_folder":
                    res = app.pick_folder(data.get("title", "Choose a folder"), files=bool(data.get("files")))
                    return self._json({"folder": res, "available": res is not None})
                if p == "/api/list_series":
                    return self._json({"series": S.list_series(data["folder"])})
                if p == "/api/open":
                    app.replace_preview(lambda: S.open(data["folder"], data.get("series_uid")))
                    return self._json({"ok": True})
                if p == "/api/stop":
                    return self._json({"stopping": S.stop()})
                if p == "/api/find":
                    app.replace_preview(lambda: S.find_tissues(data.get("settings", {})))
                    return self._json({"ok": True})
                if p == "/api/model":
                    with S.lock:
                        r = S.set_model(data["model"], shown=app.preview_parts)
                        if r["changed"]:
                            app.preview_parts = r["parts"]
                            if app.preview_parts is None:
                                S.preview_info = {}
                    return self._json({"changed": r["changed"], "model": S.model, "kept": r["parts"] is not None})
                if p == "/api/fix_keep":
                    # how many pieces of each kind of automatic fix to keep; {} = all, as set automatically.
                    # The slices show the change at once; the 3D preview is out of date until rebuilt.
                    keep = data.get("keep") if isinstance(data, dict) else None
                    return self._json({"fix_sliders": S.set_fix_keep(keep if isinstance(keep, dict) else None),
                                       "model": S.model})
                if p == "/api/inspect":
                    return self._json(S.inspect_voxel(int(data["z"]), int(data["y"]), int(data["x"])))
                if p == "/api/paint":
                    n = S.paint(data["axis"], data["i"], data["points"], data["radius_mm"],
                                data["label"], data.get("depth", 1))
                    return self._json({"changed": n})
                if p == "/api/delete_blob":
                    return self._json(S.delete_blob(data["axis"], data["i"], data["col"], data["row"],
                                                    data.get("force", False)))
                if p == "/api/delete_piece":
                    return self._json(S.delete_piece(data["piece"], data.get("gen"), data.get("force", False)))
                if p == "/api/remove_specks":
                    return self._json(S.remove_specks(float(data.get("max_ml", 1.0)), bool(data.get("apply"))))
                if p == "/api/undo":
                    ok = S.undo()
                    return self._json({"undone": ok, "piece": S.last_undone_piece, "gen": S.pieces_gen})
                if p == "/api/clear_edits":
                    S.clear_edits()
                    return self._json({"ok": True})
                if p == "/api/range":
                    S.set_range(data["lo"], data["hi"])
                    return self._json({"z_range": list(S.z_range)})
                if p == "/api/preview":
                    def display(parts):
                        with S.lock:
                            app.preview_parts = parts
                    app.replace_preview(lambda: S.preview(display), rebuilding=True)
                    return self._json({"ok": True})
                if p == "/api/export":
                    S.export(data["folder"], data.get("title") or "3D model from CT scan", data.get("scale", 1.0),
                             fill_hollows=data.get("fill_hollows") is True,
                             skin_metal=data.get("skin_metal") is True,
                             stand=str(data.get("stand_words") or "") if data.get("stand") is True else None)
                    return self._json({"ok": True})
                if p == "/api/quit":
                    self._json({"ok": True})
                    S.stop(leaving=True)
                    app.quitting.set()
                    if app.window is not None:
                        app.window.destroy()
                    return
                if p == "/api/save_report":
                    return self._json({"file": tlog.save_report(data["folder"], str(data["text"]))})
                if p == "/api/forget_last_run":
                    tlog.forget_last_run()
                    return self._json({"ok": True})
                if p == "/api/client_error":
                    tlog.logger.error("Error in the app page: " + str(data.get("message", ""))[:4000])
                    return self._json({"ok": True})
                if p == "/api/client_info":
                    tlog.logger.info("App page: " + json.dumps({k: str(data.get(k, ""))[:300] for k in
                                                                ("browser", "screen", "scale", "webgl")}))
                    return self._json({"ok": True})
                if p == "/api/save_log":
                    return self._json({"file": S.save_log(data["folder"])})
                if p in ("/api/nrrd", "/api/private_report"):
                    S.save_scan(data["folder"], str(data["text"]) if p == "/api/private_report" else None)
                    return self._json({"ok": True})
                if p == "/api/anonymize":
                    S.anonymize(data["folder"])
                    return self._json({"ok": True})
                return self._json({"error": "unknown"}, 404)
            except Busy as e:
                tlog.logger.info(f"Request {p} refused while busy: {e}")
                return self._json({"error": str(e), "busy": True}, 409)
            except NoStand as e:       # the words for the base: what was typed is shown, never logged
                tlog.logger.info(f"Request {p} refused: {e}")
                return self._json({"error": f"No display stand can be made: {e.for_screen()}."}, 400)
            except KeyError as e:
                tlog.logger.warning(f"Request {p} missing {e}")
                return self._json({"error": f"missing {e}"}, 400)
            except Exception as e:
                tlog.logger.exception(f"Request {p} failed")
                return self._json({"error": f"{type(e).__name__}: {e}"}, 400)

    return Handler


def troubleshooting_report(S) -> str:
    """The report the app shows before it is copied or saved (see tlog.report_text)."""
    return tlog.report_text(S.log_text(), S.last_report, tlog.last_run_unclean())


class LocalServer(ThreadingHTTPServer):
    """The standard server looks up this computer's full network name when it
    starts, which can take half a minute on some Macs and networks. The app only
    talks to itself, so it skips that."""

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def start(app: App, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    httpd = LocalServer(("127.0.0.1", port), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/?k={app.token}"
    return httpd, url
