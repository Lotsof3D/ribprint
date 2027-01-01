"""A single, self-contained HTML file anyone can open to look at their model:
rotate, zoom, show/hide parts, and download STL files to 3D print.

No internet connection or installs needed to open it, and nothing is uploaded:
the model is packed inside the file. Works in current Chrome, Edge, Firefox and
Safari, on computers and phones.
"""
from __future__ import annotations

import base64
import gzip
import json
import math
import struct
from pathlib import Path

import numpy as np

from .stopping import check

PART_STYLE = {
    # name: (label, color, opacity, print note)
    "bone": ("Bone", "#EDE6D0", 1.0, "ivory"),
    "spine": ("Spine", "#EDE6D0", 1.0, "ivory"),
    "cartilage": ("Cartilage", "#F2C94C", 0.55, "translucent yellow"),
    # these two have a color of their own on screen, to tell them apart. They share the cartilage's filament
    # (see SLOTS) unless another one is picked in the slicer
    "discs": ("Spinal discs", "#F2994A", 0.55, "translucent yellow"),
    "spinal_canal": ("Spinal canal (filled in)", "#9BE7C0", 1.0, "translucent yellow"),
    "calcium": ("Calcium buildup", "#D62828", 1.0, "red"),
    "metal": ("Metal (screws, plates, wires)", "#7D8794", 1.0, "gray or silver"),
    # shown in the app's 3D preview; printed only when chosen at export
    "skin_metal": ("Markers and metal on the skin", "#A855F7", 1.0, "gray or silver, with the metal"),
    "skin_markers": ("Possible skin marker, not metal: check the slices", "#14B8A6", 1.0,
                     "gray or silver, with the metal"),
}
# filament / extruder number for each part in the .3mf files (always the same, so
# filament 3 is always the red one and 4 the gray one). Four in all, for a printer that holds four;
# every part is separate, so with more filaments each can be given its own in the slicer
SLOTS = {"bone": 1, "spine": 1, "cartilage": 2, "discs": 2, "spinal_canal": 2, "calcium": 3, "metal": 4,
         "skin_metal": 4, "skin_markers": 4}
MAX_FACES = {"bone": 220_000, "spine": 120_000, "cartilage": 120_000, "discs": 60_000, "spinal_canal": 60_000,
             "calcium": None, "metal": None, "skin_metal": None, "skin_markers": None}
SINGLE_MAX_FACES = 400_000    # the one-color surface the viewer can download (all_parts.stl)

# always shown in viewer.html: people may take the lowest ribs, apart in the model, for an injury. The first
# three sentences are the same in web/app.js (GAP_WHY), web/app.html and the README
GAP_NOTE = ("A CT can't tell the soft tissue that holds ribs together from muscle, so the model doesn't show it. "
            "The lowest front ribs often end free in the model. A gap in the model is not a sign of an injury by itself. "
            "A gap can also be real, so ask your doctor about it.")
# said wherever the spinal canal is in the model. From "A CT can't tell" on, web/app.html and the README say the same
CANAL_NOTE = ("The spinal canal is the space the spinal cord and nerves run through, filled in as one solid part. "
              "A CT can't tell the cord from the fluid and fat around it, so this isn't the shape of the cord. "
              "It can't show a bulging disc, or a pressed cord or nerve.")
CANAL_FAILED = ("The spinal canal isn't filled in, because looking for it went wrong. Your slicer can still build supports "
                "in it.")


def canal_words(info: dict | None) -> str:
    """What came of looking for the spinal canal, in plain words, or "" if it wasn't looked for.
    info: segment's "canal_info"."""
    if not info or not info.get("looked", True):
        return ""
    if info.get("failed"):
        return CANAL_FAILED
    left = canal_open_at(info.get("missing"), ", where ribprint couldn't follow its walls")
    if not info.get("found"):
        return "No spinal canal was filled in. " + left if left else (
            "No spinal canal was found, so none is filled in. If this model has a spine, your slicer can still build supports "
            "inside it.")
    undone = info.get("taken_from_bone_ml", 0)
    if undone >= .05:       # the one thing that is taken out of the bone: a broken vertebra could be in it
        low, high = info["taken_from_bone_mm"]
        undone = (f"An automatic fix had filled {undone:.1f} ml of it with bone by mistake, at {math.floor(low)}-{math.ceil(high)} mm, and "
                  "that was undone. If a vertebra is broken there, compare with the slices: bone pushed into the canal can look the same. ")
    else:
        undone = ""
    return (f"Filled in the spinal canal, {info['from_mm']:.0f}-{info['to_mm']:.0f} mm from the bottom of the scan "
            f"({info['ml']:.0f} ml), as a part of its own. {undone}{left}").strip()


def canal_open_at(stretches, why: str = "") -> str:
    """Where the spinal canal is left open, in plain words, or "" with no stretch.
    stretches: [{"from_mm", "to_mm"}], from the bottom of the scan. Rounded outward: never less than what is open."""
    left = [f"{math.floor(round(m['from_mm'], 1))}-{math.ceil(round(m['to_mm'], 1))}" for m in stretches or []]
    where = " and ".join([", ".join(left[:-1]), left[-1]] if len(left) > 1 else left)
    return (f"The spinal canal is left open at {where} mm from the bottom of the scan{why}, so your slicer can still build "
            "supports in it.") if left else ""


def canal_left_open(report: dict) -> str:
    """Where the saved files leave the spinal canal open, for viewer.html, or "". report: from canal_report."""
    if report["search"].get("failed") and not report["in_these_files"]["ml"]:
        return CANAL_FAILED
    return canal_open_at(report["in_these_files"].get("left_open"))


def canal_report(info: dict | None, canal, spacing, first: int = 0) -> dict:
    """The spinal canal in report.json: what the search found, and what these files hold, after hand edits
    and the height kept: where it is, and where they leave it open (as the search did, or erased since).
    canal: the mask they are made from, None or empty if it isn't in them, with slice `first` of the scan as
    its lowest."""
    info, dz = info or {"found": False}, float(spacing[0])
    filled = canal.any(axis=(1, 2)) if canal is not None else np.zeros(0, bool)
    ends = [m[k] for m in (info, *(info.get("missing") or [])) for k in ("from_mm", "to_mm") if m.get(k) is not None]
    middle = (np.arange(len(filled)) + first + 0.5) * dz
    left = ~filled & (middle > min(ends, default=0)) & (middle < max(ends, default=0))

    def stretches(there):
        at = np.flatnonzero(np.diff(there, prepend=False, append=False)).reshape(-1, 2) + first
        return [{"from_mm": round(float(a) * dz, 1), "to_mm": round(float(b) * dz, 1)} for a, b in at]
    here, there = {"ml": 0.0}, stretches(filled)
    if there:
        here = {"ml": round(float(np.count_nonzero(canal) * np.prod(spacing)) / 1000.0, 2),
                "from_mm": there[0]["from_mm"], "to_mm": there[-1]["to_mm"]}
    here["left_open"] = stretches(left)
    return {"search": {k: v for k, v in info.items() if k != "words"}, "in_these_files": here}


def colors_note(discs: int, calcium: int, metal: bool = False, canal: bool = False) -> str:
    """The line under the model in viewer.html: what was found and the suggested colors."""
    found = f"{discs} spinal discs and {calcium} possible calcium spot(s) found"
    if metal:
        found += ", and metal (screws, plates or wires; plastic implants don't show on CT)"
    return (found + ". Suggested print colors: bone and spine ivory, cartilage" + (", discs and the spinal canal" if canal
            else " and discs") + " translucent yellow, calcium red"
            + (", metal gray" if metal else "") + ". Each is a separate part, so with more filaments each can have its own "
            "color, such as light tan for the spine" + (", translucent orange for the discs and mint green for the spinal canal"
            if canal else " and translucent orange for the discs") + ". The colors are print materials: they can't show an injury "
            "or healing." + (" " + CANAL_NOTE if canal else ""))


def _pack(mesh) -> str:
    """Vertices quantised to 16 bits inside the part's box (about 0.005 mm steps
    on a 30 cm model), triangles as 32-bit indices, then gzip + base64."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.uint32)
    lo, hi = v.min(0), v.max(0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    q = np.round((v - lo) / span * 65535).astype(np.uint16)
    head = struct.pack("<II6f", len(v), len(f), *lo.astype(np.float32), *hi.astype(np.float32))
    raw = head + q.tobytes() + f.tobytes()
    return base64.b64encode(gzip.compress(raw, 9)).decode("ascii")


def split_creases(mesh, angle_deg: float = 55.0):
    """Give the faces on each side of a sharp edge their own copy of the vertices
    there. The viewer shades by averaging the faces around each vertex; without
    this, the hidden face where bone meets cartilage (or the flat cut at the top
    and bottom of the model) bleeds into the outside and draws a dark line along
    every join. The shape itself doesn't change."""
    import trimesh
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    f = np.asarray(mesh.faces, np.int64)
    if len(f) == 0 or len(mesh.face_adjacency) == 0:
        return mesh
    smooth = mesh.face_adjacency_angles < np.radians(angle_deg)
    if smooth.all():
        return mesh
    pairs, edges = mesh.face_adjacency[smooth], mesh.face_adjacency_edges[smooth]
    rows, cols = [], []
    for k in range(2):                       # both ends of every smooth edge
        v = edges[:, k]
        for side, out in ((0, rows), (1, cols)):
            fi = pairs[:, side]
            out.append(fi * 3 + np.argmax(f[fi] == v[:, None], axis=1))
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    n = 3 * len(f)
    graph = sparse.coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n, n))
    count, label = connected_components(graph, directed=False)
    verts = np.zeros((count, 3))
    verts[label] = np.asarray(mesh.vertices)[f.ravel()]
    return trimesh.Trimesh(verts, label.reshape(-1, 3), process=False)


def parts_payload(meshes: dict, max_faces: dict | None = None, face_ids=None) -> tuple[list, dict]:
    """Pack meshes for the viewer: [{name, label, color, opacity, printNote, data}].
    face_ids(name, mesh), if given, numbers each triangle by the piece (bone) it
    belongs to; the numbers go along as "ids" so the app can delete a clicked bone."""
    max_faces = MAX_FACES if max_faces is None else max_faces
    parts, summary = [], {}
    for name, m in meshes.items():
        if m is None or len(m.faces) == 0:
            continue
        limit = max_faces.get(name)
        if limit and len(m.faces) > limit:
            try:
                m = m.simplify_quadric_decimation(face_count=limit)
            except Exception:
                pass  # fast_simplification not installed: keep full detail
        check()
        ids = None if face_ids is None else face_ids(name, m)
        check()
        m = split_creases(m)          # keeps the triangles in the same order
        check()
        label, color, opacity, print_note = PART_STYLE.get(name, (name.title(), "#BBBBBB", 1.0, ""))
        parts.append({"name": name, "label": label, "color": color, "opacity": opacity,
                      "printNote": print_note, "slot": SLOTS.get(name, max(SLOTS.values()) + 1), "data": _pack(m)})
        if ids is not None:
            raw = np.asarray(ids, dtype=np.uint32).tobytes()
            parts[-1]["ids"] = base64.b64encode(gzip.compress(raw, 6)).decode("ascii")
        summary[name] = int(len(m.faces))
    return parts, summary


def build_viewer(meshes: dict, out_path: str, title: str = "3D model from CT scan",
                 note: str = "", single=None, repair_info=None) -> dict:
    """meshes: {'bone': trimesh, 'cartilage': trimesh, 'calcium': trimesh, 'metal': trimesh...} (the names in
    PART_STYLE), already placed for printing (mm). Writes out_path, returns a small summary."""
    parts, summary = parts_payload(meshes)
    if single is not None and len(single.faces) > SINGLE_MAX_FACES:
        try:                      # a slightly simplified copy, like the parts, so the page stays small
            single = single.simplify_quadric_decimation(face_count=SINGLE_MAX_FACES)
        except Exception:
            pass                  # fast_simplification not installed: keep full detail
    # Keep the one-color surface out of the scene. Decode it only on download.
    repairs = repair_info or {}
    payload = json.dumps({"repairNote": repairs.get("repair_note", ""),
                          "bridges": repairs.get("bridge_materials", []), "title": title, "note": note, "parts": parts,
                          "single": _pack(single) if single is not None and len(single.faces) else None})
    core = (Path(__file__).parent / "web" / "viewer_core.js").read_text(encoding="utf-8")
    html = (TEMPLATE.replace("__TITLE__", _esc(title)).replace("__GAP_NOTE__", _esc(GAP_NOTE))
            .replace("__VIEWER_CORE__", core)
            .replace("__MODEL_JSON__", payload.replace("</", "<\\/")))
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return summary


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
<title>__TITLE__</title>
<script>
  // light or dark panel: the reader's saved pick, else their device's setting
  (function () {
    var t = null; try { t = localStorage.getItem("ribprint-theme"); } catch (e) {}
    var dark = t ? t === "dark" : !!(window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches);
    if (dark) document.documentElement.setAttribute("data-theme", "dark");
  })();
</script>
<style>
  :root { color-scheme:light; --bg:#1d2027; --panel:#f7f5f0; --ink:#22252b; --muted:#666b73; --line:#dcd8cf; --btn:#fff; --btn-hover:#f0ede6; }
  :root[data-theme=dark] { color-scheme:dark; --bg:#121821; --panel:#1e2633; --ink:#e3e8f0; --muted:#94a0b3; --line:#334055; --btn:#283243; --btn-hover:#323e52; }
  * { box-sizing: border-box; }
  html, body { margin:0; height:100%; background:var(--bg); font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color:var(--ink); }
  #view { position:fixed; inset:0; width:100%; height:100%; touch-action:none; cursor:grab; display:block; }
  #view:active { cursor:grabbing; }
  #panel { position:fixed; top:12px; left:12px; width:min(300px, calc(100% - 24px)); background:var(--panel);
           border-radius:12px; padding:14px 16px; box-shadow:0 6px 24px rgba(0,0,0,.35); max-height:calc(100% - 24px); overflow:auto; }
  #panel h1 { font-size:16px; margin:0 0 2px; }
  #panel .sub { font-size:12px; color:var(--muted); margin:0 0 10px; }
  #gaps { font-size:13px; line-height:1.4; margin:0 0 10px; }
  .part { display:flex; align-items:center; gap:8px; margin:7px 0; font-size:14px; }
  .sw { width:16px; height:16px; border-radius:4px; border:1px solid rgba(0,0,0,.25); flex:none; }
  .part label { flex:1; cursor:pointer; }
  input[type=range] { width:100%; }
  .row { font-size:12px; color:var(--muted); margin:10px 0 4px; }
  .btns { display:flex; flex-wrap:wrap; gap:6px; margin-top:6px; }
  button { font:inherit; font-size:13px; border:1px solid var(--line); background:var(--btn); color:var(--ink); border-radius:8px; padding:6px 10px; cursor:pointer; }
  button:hover { background:var(--btn-hover); }
  #theme { float:right; font-size:12px; padding:3px 8px; margin:-2px 0 0 6px; }
  button.primary { background:#2f5d8a; color:#fff; border-color:#2f5d8a; }
  button.primary:hover { background:#274e74; }
  .fine { font-size:11px; color:var(--muted); margin-top:10px; line-height:1.4; }
  #toggle { display:none; }
  #msg { position:fixed; inset:0; display:flex; align-items:center; justify-content:center; color:#ddd; font-size:15px; pointer-events:none; }
  @media (max-width: 600px) {
    #panel { top:auto; bottom:12px; max-height:45%; }
    #panel.closed > :not(#toggle):not(h1) { display:none; }
    #toggle { display:inline-block; float:right; margin-top:-4px; }
  }
</style>
</head>
<body>
<canvas id="view"></canvas>
<span id="orientation" style="position:fixed;right:12px;bottom:12px;padding:5px 8px;background:#000b;color:#fff;pointer-events:none"></span>
<div id="msg">Loading model…</div>
<div id="panel">
  <button id="toggle" aria-label="Show or hide controls">☰</button>
  <button id="theme" title="Light or dark panel">Dark</button>
  <h1 id="title"></h1>
  <p id="repairs" role="note"></p>
  <p id="gaps" role="note">__GAP_NOTE__</p>
  <p class="sub">Drag to turn · scroll or pinch to zoom · right-drag or two fingers to move</p>
  <div id="parts"></div>
  <div class="row">Cartilage and disc see-through</div>
  <input id="alpha" type="range" min="0.15" max="1" step="0.05">
  <div class="btns">
    <button data-view="front">Front</button><button data-view="back">Back</button>
    <button data-view="left">Left side</button><button data-view="right">Right side</button>
    <button data-view="top">Top</button>
  </div>
  <div class="row">Preview downloads</div>
  <p>For printing, use the original <b>print_model.3mf</b> in the export folder.
  These downloads use simplified screen meshes with 16-bit coordinates.</p>
  <div class="btns" id="dl"></div>
  <p class="fine" id="note"></p>
  <p class="fine">Made from a CT scan with ribprint, free and open source. For understanding and
  education only, not for diagnosis. A CT scan is a still picture. A normal-looking model cannot rule
  out a problem that only appears when you move, breathe or twist. Everything stays on this device.
  Nothing is uploaded.</p>
</div>
<script id="model" type="application/json">__MODEL_JSON__</script>
<script>
__VIEWER_CORE__
</script>
<script>
"use strict";
(async () => {
  const MODEL = JSON.parse(document.getElementById("model").textContent);
  document.getElementById("title").textContent = MODEL.title;
  document.title = MODEL.title;
  document.getElementById("repairs").textContent = MODEL.repairNote;
  if (MODEL.note) document.getElementById("note").textContent = MODEL.note;
  const msg = document.getElementById("msg"), panel = document.getElementById("panel");
  document.getElementById("toggle").onclick = () => panel.classList.toggle("closed");
  const root = document.documentElement, themeBtn = document.getElementById("theme");
  const showTheme = () => { themeBtn.textContent = root.dataset.theme === "dark" ? "Light" : "Dark"; };
  themeBtn.onclick = () => {
    const t = root.dataset.theme === "dark" ? "light" : "dark";
    if (t === "dark") root.dataset.theme = "dark"; else delete root.dataset.theme;
    try { localStorage.setItem("ribprint-theme", t); } catch (e) { /* private window: just for now */ }
    showTheme();
  };
  showTheme();
  try {
    const viewer = RibViewer.create(document.getElementById("view"), { orientation: document.getElementById("orientation") });
    const parts = await viewer.setParts(MODEL.parts);
    const box = document.getElementById("parts"), dl = document.getElementById("dl");
    for (const p of parts) {
      const row = document.createElement("div"); row.className = "part";
      const cb = document.createElement("input"); cb.type = "checkbox"; cb.checked = true; cb.id = "cb_" + p.name;
      cb.onchange = () => { p.visible = cb.checked; viewer.draw(); };
      const sw = document.createElement("span"); sw.className = "sw"; sw.style.background = p.color;
      const lb = document.createElement("label"); lb.htmlFor = cb.id; lb.textContent = p.label;
      row.append(cb, sw, lb); box.append(row);
      const b = document.createElement("button");
      b.textContent = p.label + " (.stl)";
      b.title = p.printNote ? "Suggested color: " + p.printNote : "";
      b.onclick = () => RibViewer.download(RibViewer.stlBlob([p], MODEL.bridges), "preview_" + p.name + ".stl");
      dl.append(b);
    }
    if (MODEL.single) {
      const all = document.createElement("button"); all.textContent = "One color (.stl)";
      all.onclick = async () => {
        all.disabled = true; all.textContent = "Making the STL…";
        try {
          const mesh = await RibViewer.unpack(MODEL.single);
          RibViewer.download(RibViewer.stlBlob([{mesh}], MODEL.bridges), "preview_all_parts.stl");
          all.textContent = "One color (.stl)";
        } catch (err) { all.textContent = "STL failed. Try again"; console.error(err); }
        finally { all.disabled = false; }
      };
      dl.prepend(all);
    }
    const mf = document.createElement("button"); mf.className = "primary";
    mf.textContent = "All parts, one color each (.3mf)";
    mf.title = "One file for Bambu Studio, OrcaSlicer, PrusaSlicer or Cura: every part listed above, separate and lined up, so each can have its own filament. " +
      "Made from this viewer's copy of the model, which is slightly simplified; the ribprint app's own export has full detail.";
    mf.onclick = async () => {
      const was = mf.textContent; mf.disabled = true; mf.textContent = "Making the 3MF…";
      let after = was;
      try { RibViewer.download(await RibViewer.threemfBlob(parts, MODEL.title, MODEL.repairNote), "preview_model.3mf"); }
      catch (err) { console.error(err); after = "Couldn't make the 3MF: " + (err.message || err); }
      mf.disabled = false; mf.textContent = after;
      if (after !== was) setTimeout(() => { mf.textContent = was; }, 6000);
    };
    dl.prepend(mf);
    const soft = parts.filter(p => p.name === "cartilage" || p.name === "discs"), alpha = document.getElementById("alpha");
    if (soft.length) { alpha.value = soft[0].alpha; alpha.oninput = () => { for (const p of soft) p.alpha = parseFloat(alpha.value); viewer.draw(); }; }
    else { alpha.previousElementSibling.remove(); alpha.remove(); }
    document.querySelectorAll("[data-view]").forEach(b => b.onclick = () => viewer.setView(b.dataset.view));
    msg.remove();
  } catch (err) {
    msg.textContent = err.message || String(err);
    console.error(err);
  }
})();
</script>
</body>
</html>
"""
