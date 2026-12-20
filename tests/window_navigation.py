"""A test to run by hand on a desktop: it opens the real app window, so it needs a screen
(it is not part of the automatic tests).   python tests/window_navigation.py

A fake chest goes through the app as a user would do it: choose the folder (the "looking
for the best scan" box keeps counting while a slow disk is read), find tissues, then paint
bone twice and, without rebuilding the 3D model in between, click the out-of-date model to
jump to the next spot on the slices. On a computer with an NVIDIA card it also checks that
the card did part of the search."""
import json
from pathlib import Path
import sys
import tempfile
import time
import traceback
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ribprint.app.__main__ import open_window
from ribprint.app.selftest import fake_chest, write_dicom
from ribprint.app.server import App, start

app = App()
app.update_info = lambda: {"off": True, "newer": False}
list_series = app.session.list_series
def slow(folder):
    time.sleep(3)
    return list_series(folder)
app.session.list_series = slow
outcome = []

def exercise(win):
    try:
        assert win.events.loaded.wait(60)
        time.sleep(1)
        js = win.evaluate_js
        js("document.querySelector('#processing').value='gpu'; openFolder(" + json.dumps(folder) + "); void 0")
        time.sleep(1.9)
        title = js("document.querySelector('#workTitle').textContent")
        elapsed = js("document.querySelector('#workTime').textContent")
        assert "Looking for the best scan" in title and not elapsed.startswith("0:00"), (title, elapsed)
        for _ in range(240):
            time.sleep(.5)
            if js("!st.busy"): break
        assert js("st.page==='view' && had3d"), js("document.querySelector('#workStep').textContent")
        assert js("seriesSummary.includes('48 slices')")
        used = app.session.compute
        assert used.get("no_gpu") or used.get("reason") or used["batches"] > 0, used    # a card, when there is one
        # Hit real triangles on opposite sides of the model, using the canvas events.
        js("""window.navHit = side => {
          const c=document.querySelector('#c3d'), r=c.getBoundingClientRect();
          for(let d=0.24; d>0.04; d-=0.02) for(let y=0.2; y<0.8; y+=0.035) {
            const pt={clientX:r.left+r.width*(0.5+side*d),clientY:r.top+r.height*y};
            const hit=viewer3d.pick(pt.clientX,pt.clientY);
            if(!hit || hit.part!=='bone') continue;
            for (const type of ['pointerdown','pointerup']) c.dispatchEvent(new PointerEvent(type,pt));
            return true;
          }
          return false;
        }; void 0""")
        time.sleep(.4)
        assert js("navHit(-1) && st.page==='scan'")
        first = js("st.pos.x")
        for side in [1, -1]:
            time.sleep(.6)
            old = len(app.session.undo_stack)
            js("""(() => {
              pickTool('paint'); st.label=1;
              const v=views.find(v=>v.axis==='z'), f=v.fit, r=v.canvas.getBoundingClientRect();
              const pt={clientX:r.left+(f.ox+(st.pos.x+0.5)*f.cx)/f.dpr,
                        clientY:r.top+(f.oy+(st.pos.y+0.5)*f.cy)/f.dpr};
              for (const type of ['pointerdown','pointerup']) v.canvas.dispatchEvent(new PointerEvent(type,pt));
            })()""")
            for _ in range(50):
                time.sleep(.1)
                if len(app.session.undo_stack) > old and js("st.stale3d"): break
            assert len(app.session.undo_stack) == old + 1 and js("st.stale3d")
            js("document.querySelector('#tabView').click()")
            time.sleep(.4)
            assert js(f"navHit({side}) && st.page==='scan' && st.stale3d")
            assert abs(js('st.pos.x') - first) > 5
            first = js("st.pos.x")
        assert not app.session.preview_current()
        assert len(app.session.undo_stack) == 2
        print("PASS two bone strokes and repeated navigation without rebuilding")
        outcome.append("PASS " + elapsed + " " + str(app.session.compute))
    except Exception:
        outcome.append(traceback.format_exc())
    finally:
        win.destroy()

with tempfile.TemporaryDirectory() as folder:
    write_dicom(fake_chest(), folder)
    server, url = start(app, 0)
    try:
        open_window(app, url, exercise)
    finally:
        server.shutdown()
print(outcome[0])
assert outcome[0].startswith("PASS")
