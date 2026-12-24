"""Start the desktop app:   python -m ribprint.app            (own window)
                           python -m ribprint.app --browser  (in your web browser)

The app window needs the 'pywebview' package (Windows uses the built-in Edge
WebView2; Mac uses Safari's engine; Linux needs GTK or Qt). Without it, or with
--browser, the app opens in your normal web browser instead. Everything runs on
this computer; nothing is uploaded."""
import argparse
import logging
from pathlib import Path
import os
import sys
import time
import traceback
import webbrowser

from .. import tlog
from .server import App, start


TITLE = "ribprint: CT scan to 3D print"
SCAN_FILE_TYPES = [("Scan files", "*.nrrd *.nhdr *.nii *.nii.gz *.mha *.mhd"), ("All files", "*.*")]


def pick_folder_dialog(title, answer_file, files=False):
    """Runs in a helper process: show the system folder (or file) picker and write
    the choice to answer_file (a file, because packaged apps may have no console)."""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    if files:
        choice = filedialog.askopenfilename(title=title, filetypes=SCAN_FILE_TYPES) or ""
    else:
        choice = filedialog.askdirectory(title=title) or ""
    with open(answer_file, "w", encoding="utf-8") as fh:
        fh.write(choice)


def open_browser(url):
    """Open the app in the normal web browser. A packaged Linux app points
    LD_LIBRARY_PATH at its own libraries, which can stop the browser starting,
    so the browser gets the computer's original setting back."""
    if getattr(sys, "frozen", False) and sys.platform.startswith("linux"):
        orig = os.environ.get("LD_LIBRARY_PATH_ORIG")
        if orig is not None:
            os.environ["LD_LIBRARY_PATH"] = orig
        else:
            os.environ.pop("LD_LIBRARY_PATH", None)
    webbrowser.open(url)


def window_icon():
    """The icon file to hand the window, or None. Only Linux (GTK or Qt) needs one.
    On Windows the window must not get one: pywebview loads it as a Windows .ico,
    and a .png there crashes the window as it opens (v0.3.7 to v0.3.10 did not open
    on Windows for this reason). Windows takes the icon built into ribprint.exe
    instead, and the Mac app has its own."""
    if not sys.platform.startswith("linux"):
        return None
    icon = Path(__file__).resolve().parent.parent / "web" / "icon.png"
    return str(icon) if icon.is_file() else None


def open_window(app, url, ready=None):
    """Show the app in its own window; returns when the window is closed. Raises if
    there is no window toolkit. ready(window), if given, runs in the background once
    the window has started (the window test uses it)."""
    import webview
    app.window = webview.create_window(TITLE, url, width=1400, height=900, min_size=(1000, 700))
    kw = {"func": ready, "args": (app.window,)} if ready else {}
    icon = window_icon()
    if icon:
        try:
            webview.start(icon=icon, **kw)
            return
        except TypeError:       # an older pywebview without icon=
            pass
    webview.start(**kw)


def window_test(report):
    """Open the real app window exactly as a normal start does, wait for the page to
    load and the app's script to run, then close it. Writes what happened to report.
    The builds run this on Windows and Mac, so an app whose window can't open fails
    the build instead of reaching anyone. (If the window crashes the whole app, no
    report is written at all, which the build also counts as a failure.)"""
    app = App()
    httpd, url = start(app, 0)
    seen = {"loaded": False, "app": None}

    def ready(win):
        try:
            seen["loaded"] = bool(win.events.loaded.wait(120))
            if seen["loaded"]:
                time.sleep(1)
                seen["app"] = win.evaluate_js("typeof st === 'object' && !!document.querySelector('#btnOpen')")
            time.sleep(2)       # still open a moment later: a crash just after loading fails too
        except Exception:
            seen["error"] = traceback.format_exc()
        finally:
            win.destroy()

    started = time.time()
    try:
        open_window(app, url, ready)
    except Exception:
        seen["error"] = traceback.format_exc()
    httpd.shutdown()
    ok = seen["loaded"] and seen["app"] is True and "error" not in seen
    lines = [f"window test on {sys.platform}, {time.time() - started:.0f} s",
             f"page loaded in the window: {seen['loaded']}", f"app script running: {seen['app']}"]
    if "error" in seen:
        lines.append(seen["error"])
    lines.append("RESULT: PASSED" if ok else "RESULT: FAILED")
    with open(report, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return 0 if ok else 1


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--window-test":
        sys.exit(window_test(sys.argv[2]))
    if len(sys.argv) >= 4 and sys.argv[1] in ("--pick-folder", "--pick-file"):
        pick_folder_dialog(sys.argv[2], sys.argv[3], files=sys.argv[1] == "--pick-file")
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "--self-test":
        from .selftest import run
        sys.exit(run(sys.argv[2] if len(sys.argv) > 2 else None))
    ap = argparse.ArgumentParser(prog="ribprint.app")
    ap.add_argument("--browser", action="store_true", help="open in the web browser instead of an app window")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--no-open", action="store_true", help="just print the address (for testing)")
    a = ap.parse_args()

    tlog.setup(console=True)
    app = App()
    httpd, url = start(app, a.port)
    try:
        serve(app, url, a)
    finally:
        httpd.shutdown()
        httpd.server_close()
        ended = app.session.close()       # an export finishes writing first
    tlog.closed_normally()
    if not ended:
        # A stopped step is still inside one long sum. It has nothing left to save, and closing
        # Python down around it could crash, so end the program here.
        logging.shutdown()
        sys.stdout and sys.stdout.flush()
        os._exit(0)


def serve(app, url, a):
    if not a.browser and not a.no_open:
        try:
            tlog.logger.info("Opening the app window (pywebview)")
            open_window(app, url)
            return
        except Exception as e:  # no window toolkit available: fall back to the browser
            app.window = None
            tlog.logger.warning(f"App window not available, using the browser instead: {e}")
            print(f"(App window not available: {e}. Opening in your browser instead.)")
    tlog.logger.info("Running in the web browser")
    print("ribprint is running at:", url, flush=True)
    print("Keep this window open while you use it. Press Ctrl+C to quit.", flush=True)
    if not a.no_open:
        open_browser(url)
    try:
        while not app.quitting.wait(0.5):  # periodic wakeup for Ctrl+C on Windows
            pass
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
