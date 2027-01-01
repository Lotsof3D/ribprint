"""Checks the .3mf print file: one model made of separate, named, colored parts (bone,
cartilage and discs, calcium) that stay exactly where they are, with the hints that
Bambu Studio, OrcaSlicer and Cura read, and the same file from the viewer's download
button (when Node.js is installed).
Run:  python tests/test_threemf.py"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import trimesh
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from ribprint import mesh as meshlib, threemf, viewer  # noqa: E402

NS = {"m": threemf.CORE_NS}


def read_3mf(path):
    """What a slicer sees in the file: parts (name, color, vertices placed on the bed,
    triangles, Cura hints), the assembly, the build move and the Bambu/Orca settings."""
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        names = set(z.namelist())
        types = z.read("[Content_Types].xml").decode()
        rels = z.read("_rels/.rels").decode()
        root = ET.fromstring(z.read("3D/3dmodel.model"))
        cfg = ET.fromstring(z.read("Metadata/model_settings.config"))
    assert root.get("unit") == "millimeter"
    colors = [(b.get("name"), b.get("displaycolor")) for b in root.find("m:resources/m:basematerials", NS)]
    item = root.find("m:build/m:item", NS)
    t = [float(v) for v in item.get("transform").split()]
    assert t[:9] == [1, 0, 0, 0, 1, 0, 0, 0, 1]
    move = np.array(t[9:])
    parts, whole = {}, None
    for obj in root.find("m:resources", NS).findall("m:object", NS):
        comps = obj.find("m:components", NS)
        if comps is not None:
            whole = (obj.get("id"), obj.get("name"),
                     [(c.get("objectid"), c.get("transform")) for c in comps.findall("m:component", NS)])
            continue
        m = obj.find("m:mesh", NS)
        v = np.array([[float(x.get(a)) for a in "xyz"] for x in m.find("m:vertices", NS)])
        f = np.array([[int(x.get(a)) for a in ("v1", "v2", "v3")] for x in m.find("m:triangles", NS)])
        hints = {x.get("name"): x.text for x in obj.findall("m:metadatagroup/m:metadata", NS)}
        parts[obj.get("name")] = {"id": obj.get("id"), "color": colors[int(obj.get("pindex"))][1],
                                  "pid": obj.get("pid"), "v": v + move, "f": f, "hints": hints}
    settings = {}
    for o in cfg.findall("object"):
        assert o.get("id") == whole[0]
        for p in o.findall("part"):
            md = {x.get("key"): x.get("value") for x in p.findall("metadata")}
            settings[p.get("id")] = (md["name"], int(md["extruder"]))
    return {"files": names, "types": types, "rels": rels, "parts": parts, "whole": whole,
            "move": move, "settings": settings, "colors": colors}


def closed(f):
    """Every edge used by exactly two triangles, once each way: a closed, consistently
    facing surface, as slicers want."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    fwd = {tuple(x) for x in e.tolist()}
    return len(fwd) == len(e) and all((b, a) in fwd for a, b in fwd)


def sample_parts():
    bone = trimesh.creation.box((60, 20, 30))
    cart = trimesh.creation.icosphere(2, radius=8)
    cart.apply_translation((0, 0, 30))                # sits above the bone, off the bed
    calc = trimesh.creation.icosphere(1, radius=2)
    calc.apply_translation((0, 0, 30))                # inside the cartilage
    spine = trimesh.creation.box((20, 20, 40))
    spine.apply_translation((0, 30, 5))               # behind the bone: its own part, same filament
    canal = trimesh.creation.box((6, 6, 40))
    canal.apply_translation((0, 34, 5))               # the filled-in canal and a disc: parts of their own too,
    disc = trimesh.creation.box((18, 8, 4))           # on the cartilage's filament
    disc.apply_translation((0, 25, 5))
    return meshlib.place_for_printing({"bone": bone, "spine": spine, "cartilage": cart, "discs": disc,
                                       "spinal_canal": canal, "calcium": calc})


def check_file(got, placed, tol):
    want = {"Bone": ("bone", "#EDE6D0FF", 1), "Spine": ("spine", "#EDE6D0FF", 1),
            "Cartilage": ("cartilage", "#F2C94CFF", 2), "Spinal discs": ("discs", "#F2994AFF", 2),
            "Spinal canal (filled in)": ("spinal_canal", "#9BE7C0FF", 2),
            "Calcium buildup": ("calcium", "#D62828FF", 3)}
    assert set(got["parts"]) == set(want), got["parts"].keys()
    assert 'Extension="config"' in got["types"] and "/3D/3dmodel.model" in got["rels"]
    # one model made of all the parts, none of them moved inside it
    wid, wname, comps = got["whole"]
    assert sorted(c[0] for c in comps) == sorted(p["id"] for p in got["parts"].values())
    assert all(c[1] is None for c in comps)
    lo = np.vstack([p["v"] for p in got["parts"].values()]).min(0) - got["move"]
    hi = np.vstack([p["v"] for p in got["parts"].values()]).max(0) - got["move"]
    assert np.allclose((lo[:2] + hi[:2]) / 2 + got["move"][:2], threemf.BED_CENTER, atol=tol)
    assert abs(lo[2] + got["move"][2]) < tol                       # standing on the bed
    for label, (key, color, slot) in want.items():
        p = got["parts"][label]
        assert p["color"] == color and p["pid"] == "1"
        assert closed(p["f"]), f"{label} has holes or flipped triangles"
        # exactly where it was, apart from the one move of the whole model onto the bed
        src = np.asarray(placed[key].vertices)
        shift = got["move"] - np.r_[np.array(threemf.BED_CENTER) - (src_lo(placed)[:2] + src_hi(placed)[:2]) / 2,
                                     -src_lo(placed)[2]]
        assert np.allclose(shift, 0, atol=tol)
        # every corner in the file sits on a corner of the part, and the other way round
        there = p["v"] - got["move"]
        gap = max(cKDTree(src).query(there)[0].max(), cKDTree(there).query(src)[0].max())
        assert gap < tol, (label, gap)
        # Cura: extruder and "stay put if ungrouped"; Bambu/Orca: name and filament
        assert p["hints"] == {"cura:extruder_nr": str(slot - 1), "cura:drop_to_buildplate": "False"}
        assert got["settings"][p["id"]] == (label, slot)


def src_lo(placed):
    return np.vstack([m.vertices for m in placed.values()]).min(0)


def src_hi(placed):
    return np.vstack([m.vertices for m in placed.values()]).max(0)


def test_parts_named_colored_and_in_place():
    placed = sample_parts()
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, "print_model.3mf")
        assert threemf.save_3mf(placed, f, 'Jo\'s "chest" & ribs') == ["bone", "spine", "cartilage", "discs",
                                                                      "spinal_canal", "calcium"]
        got = read_3mf(f)
        check_file(got, placed, 1e-3)
        assert got["whole"][1] == 'Jo\'s "chest" & ribs'          # odd characters survive
        # same triangle and corner counts as the meshes: nothing dropped, nothing split
        for label, key in (("Bone", "bone"), ("Spine", "spine"), ("Cartilage", "cartilage"), ("Spinal discs", "discs"),
                           ("Spinal canal (filled in)", "spinal_canal"), ("Calcium buildup", "calcium")):
            assert len(got["parts"][label]["f"]) == len(placed[key].faces)
            assert len(got["parts"][label]["v"]) == len(placed[key].vertices)


def test_missing_parts_left_out():
    placed = sample_parts()
    placed["calcium"] = trimesh.Trimesh()                # no calcium found
    for name in ("bone", "spine", "discs", "spinal_canal"):         # (and say the ribs and spine were deleted)
        del placed[name]
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, "m.3mf")
        assert threemf.save_3mf(placed, f) == ["cartilage"]
        got = read_3mf(f)
        assert list(got["parts"]) == ["Cartilage"]
        assert got["colors"] == [("Cartilage", "#F2C94CFF")]
        # cartilage keeps filament 2 even alone, so filament 3 always means red
        assert got["settings"][got["parts"]["Cartilage"]["id"]][1] == 2
        try:
            threemf.save_3mf({"calcium": None}, f)
            raise AssertionError("an empty model should not be saved")
        except ValueError:
            pass


def test_touching_parts_stl():
    """The one-color print (all_parts.stl) is the outside of all the parts together:
    no doubled walls where they touch, and no calcium shell sealed inside."""
    bone = np.zeros((30, 30, 60), bool)
    bone[6:24, 6:24, 5:30] = True
    cart = np.flip(bone, axis=2).copy()
    calcium = np.zeros_like(bone)
    calcium[12:16, 12:16, 35:39] = True
    cart[calcium] = False
    masks = {"bone": bone, "cartilage": cart, "calcium": calcium}
    placed, single = meshlib.print_meshes(masks, (2, 1, 0.8), 0.5, smooth=0)
    assert set(placed) == set(masks)
    assert np.allclose(meshlib.assembly_size(placed), [20, 9, 18])
    with tempfile.TemporaryDirectory() as tmp:
        report = {"parts": {}}
        meshlib.save_stls(placed, single, tmp, report, lambda _: None)
        assert not report["print_warnings"]
        one = trimesh.load(os.path.join(tmp, "all_parts.stl"))
        assert one.is_volume and one.body_count == 1 and one.euler_number == 2
        assert np.allclose(one.bounds, [[-10, -4.5, 0], [10, 4.5, 18]])
    for invalid in (0, -1, float("inf"), float("nan")):
        with np.testing.assert_raises(ValueError):
            meshlib.print_meshes(masks, (1, 1, 1), invalid)
    masks["cartilage"] = masks["calcium"] = np.zeros_like(bone)
    placed, single = meshlib.print_meshes(masks, (1, 1, 1))
    assert single is None and list(placed) == ["bone"]


NODE_SCRIPT = r"""
const fs = require("fs"), vm = require("vm");
const ctx = { Blob, Response, TextEncoder, atob, console, Uint8Array, Map,
              CompressionStream: globalThis.CompressionStream, DecompressionStream: globalThis.DecompressionStream };
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8") + "\nthis.RibViewer = RibViewer;", ctx);
(async () => {
  const model = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
  const parts = [];
  for (const p of model.parts) parts.push({ ...p, mesh: await ctx.RibViewer.unpack(p.data) });
  const blob = await ctx.RibViewer.threemfBlob(parts, model.title, model.repairNote);
  fs.writeFileSync(process.argv[4], Buffer.from(await blob.arrayBuffer()));
  const one = await ctx.RibViewer.unpack(model.single);
  // Run the real camera, box culling and triangle math. Only WebGL calls are stubs.
  const assert = require("node:assert/strict");
  ctx.window = { addEventListener() {}, devicePixelRatio: 1 };
  ctx.requestAnimationFrame = fn => fn();
  const gl = new Proxy({}, {get: () => () => true});
  const canvas = { getContext: () => gl, addEventListener() {}, clientWidth: 400, clientHeight: 400,
    getBoundingClientRect: () => ({left:0, top:0, width:400, height:400}) };
  const orientation = {};
  const view = ctx.RibViewer.create(canvas, {orientation});
  const [box] = await view.setParts([{data:model.single, name:"box", color:"#FFFFFF", opacity:1}]);
  box.ids = new Uint32Array(box.mesh.nf).fill(7);
  for (const face of ["front", "back", "left", "right", "top"]) {
    view.setView(face);
    assert.equal(view.pick(200, 200).id, 7);
    assert.equal(view.pick(0, 0), null);
    assert.equal(orientation.textContent[0], ["back", "left"].includes(face) ? "L" : "R");
  }
  view.setHidden([7]);
  assert.equal(view.pick(200, 200), null);
  const stl = ctx.RibViewer.stlBlob([{mesh: one}], model.bridges);
  fs.writeFileSync(process.argv[4] + ".stl", Buffer.from(await stl.arrayBuffer()));
})().catch(e => { console.error(e); process.exit(1); });
"""


def test_viewer_download():
    """viewer.html's own '.3mf' button makes the same kind of file from its screen copy
    (whose corners are repeated along sharp edges; the file must join them up)."""
    node = shutil.which("node")
    if not node:
        print("  (Node.js not installed: viewer 3MF check skipped)")
        return
    placed = sample_parts()
    single = trimesh.creation.box((30, 20, 15))
    with tempfile.TemporaryDirectory() as tmp:
        js, model, out = (os.path.join(tmp, n) for n in ("run.js", "model.json", "v.3mf"))
        open(js, "w").write(NODE_SCRIPT)
        html = os.path.join(tmp, "viewer.html")
        repair = {"bridge_materials": ["bone"], "repair_note": "Artificial bone bridges may hide gaps."}
        viewer.build_viewer(placed, html, title="Viewer test", single=single, repair_info=repair)
        meshlib.save_stls(placed, single, tmp, {**repair, "parts": {}}, lambda _: None)
        with open(os.path.join(tmp, "cartilage.stl"), "rb") as f:
            assert b"Artificial bone bridges" in f.read(80)
        threemf.save_3mf(placed, out, note=repair["repair_note"])
        with zipfile.ZipFile(out) as z:
            assert b"Artificial bone bridges" in z.read("3D/3dmodel.model")
        with open(html, encoding="utf-8") as f:
            payload = f.read().split('<script id="model" type="application/json">')[1].split("</script>")[0]
        with open(model, "w", encoding="utf-8") as f:
            f.write(payload)
        core = os.path.join(ROOT, "ribprint", "web", "viewer_core.js")
        r = subprocess.run([node, js, core, model, out], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr
        got = read_3mf(out)
        with zipfile.ZipFile(out) as z:
            assert b"Artificial bone bridges" in z.read("3D/3dmodel.model")
        with open(out + ".stl", "rb") as f:
            assert b"Artificial bone bridges" in f.read(80)
        # the viewer's one-color download is the one-color surface, not the parts stacked
        downloaded = trimesh.load(out + ".stl")
        assert downloaded.is_volume and np.allclose(downloaded.extents, single.extents)
        # the screen copy stores corners to about 1/65535 of the part's size
        check_file(got, placed, 0.01)
        assert got["whole"][1] == "Viewer test"


if __name__ == "__main__":
    t = time.time()
    test_parts_named_colored_and_in_place()
    test_missing_parts_left_out()
    test_touching_parts_stl()
    test_viewer_download()
    print(f"3MF test passed ({time.time() - t:.1f}s)")
