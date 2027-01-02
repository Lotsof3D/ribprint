"""Checks the desktop app's engine (no window needed): open a fake scan, find
tissues (reporting progress, and stopping when asked), paint, delete a piece,
undo, keep a height band, preview and export.
Run:  python tests/test_app.py"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import weakref

import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import make_phantom_real as R  # noqa: E402
from ribprint import segment as seg  # noqa: E402
from ribprint.app.session import Session, _halve  # noqa: E402


def wait(s, seen=None, live=None):
    """Wait for the job; if seen is a list, collect the progress steps shown. If live
    is a list, collect the labels shown on a front slice while the search goes on."""
    while s.job["busy"]:
        if seen is not None:
            p = s.status()["progress"]
            if p[1] and (not seen or seen[-1] != p):
                seen.append(p)
        if live is not None and s.status()["live"] and s.live is not None:
            b = s.slice_bytes("y", s.scan.hu.shape[1] // 2)
            w, h = int.from_bytes(b[0:2], "little"), int.from_bytes(b[2:4], "little")
            live.append(set(np.unique(np.frombuffer(b, np.uint8, w * h, 12 + w * h)).tolist()))
        time.sleep(0.02 if seen is not None else 0.2)
    assert not s.job["error"], s.job["log"]


def check_slice_map_and_specks(s, parts):
    """The map from the 3D preview to the slices puts each voxel where the preview draws it.
    Loose cartilage specks go in one undo step, and cartilage touching bone stays."""
    import base64, gzip, struct
    lab0 = s.labels().copy()
    lo, hi = s.z_range
    # a click on the 3D model finds its slices with this map
    off, shift = (np.array(s.preview_info["slice_map"][k]) for k in ("offset_zyx", "shift_xyz"))

    def drawn_at(mask):          # where the preview draws these voxels, mm
        zyx = np.argwhere(mask).astype(float)
        return ((zyx - off) * np.asarray(s.scan.spacing))[:, ::-1] + shift
    # the mapping agrees with the preview's own cartilage surface
    raw = gzip.decompress(base64.b64decode(parts["cartilage"]["data"]))
    box = np.array(struct.unpack("<II6f", raw[:32])[2:]).reshape(2, 3)
    soft = lab0 == 2
    soft[:lo] = False
    soft[hi:] = False
    mm = drawn_at(soft)
    assert np.abs(mm.min(0) - box[0]).max() < 3 and np.abs(mm.max(0) - box[1]).max() < 3, (mm.min(0), box)
    # loose specks: a little blob of cartilage painted away from any bone goes; the rest stays
    n = s.paint("z", 70, [[40, 60]], 2.0, 2, depth=1)
    assert n > 0
    before = s.labels()
    dry = s.remove_specks(1.0)
    assert dry["pieces"] >= 1 and dry["deleted"] == 0
    r = s.remove_specks(1.0, apply=True)
    after = s.labels()
    assert after[70, 60, 40] == 0 and r["deleted"] > 0
    assert ((before == 2) & (after == 0)).sum() == r["deleted"]
    assert (after[before != 2] == before[before != 2]).all()
    assert s.undo() and s.undo() and (s.labels() == lab0).all()


def test_app_flow():
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "scan")
        R.write_dicom(R.build(noise_sd=25), src)
        s = Session()
        s.open(src); wait(s)
        assert s.info()["phi_fields"] >= 3
        seen, live = [], []
        s.find_tissues({"bone_hu": 200, "cart_lo_hu": 85}); wait(s, seen, live)
        # while it searched, the slices showed bone (then more) before it was done
        assert live and any(1 in x for x in live) and s.live is None, live[:3]
        assert s.model == "found" and s.set_model("fixed")["changed"]       # the rest is about the whole result
        lab = s.labels()
        # showing the search on the slices is for show only: the model is exactly what
        # the search finds with nothing watching
        m = seg.segment(s.scan.hu, s.scan.spacing, s.settings)
        plain = np.zeros_like(lab)
        for k, n in ((1, "bone"), (2, "cartilage"), (3, "discs"), (4, "calcium"), (7, "canal")):
            assert not plain[m[n]].any(), n          # no two tissues share a voxel
            plain[m[n]] = k
        assert (plain == lab).all(), int((plain != lab).sum())
        del m, plain
        assert all((lab == k).any() for k in (1, 2, 3, 4, 7)), np.unique(lab)
        assert s.info()["extra"]["canal"]["words"].startswith("Filled in the spinal canal"), s.info()["extra"]["canal"]
        extra = s.info()["extra"]
        assert extra["warnings"] == [] and set(extra["left_out"]) == {"shoulders_ml", "dye_ml", "contrast_ml"}
        assert extra["left_out"]["contrast_ml"] == 0
        # this fake scan is all chest, so the height kept is the whole scan
        assert s.z_range == (0, lab.shape[0]) and not extra.get("chest_only")
        # the app's progress box gets named steps, in order
        steps = [p[1] for p in seen]
        assert {"Finding bone", "Finding cartilage", "Finding spinal discs"} <= set(steps), steps
        shares = [p[0] for p in seen if p[0] is not None]
        assert shares == sorted(shares) and s.status()["elapsed"] > 0, seen
        # Stop: a second run stopped at once leaves the first result as it was
        assert not s.stop()                         # nothing running
        s.find_tissues({"cart_lo_hu": 60})
        assert s.stop()
        wait(s)
        assert s.job["stopped"] and (s.labels() == lab).all()
        # while searching again, the slices show only what this search has found so far,
        # plus anything painted by hand (never old results); a mask the search has
        # dropped is simply not drawn
        n = s.paint("z", 70, [[100, 50], [130, 55]], 4.0, 2, depth=1)
        bone_now = lab == 1

        def top(z):
            b = s.slice_bytes("z", z)
            w, h = int.from_bytes(b[0:2], "little"), int.from_bytes(b[2:4], "little")
            return np.frombuffer(b, np.uint8, w * h, 12 + w * h).reshape(h, w)
        s.live = {}
        assert set(np.unique(top(70)).tolist()) == {0, 2}          # the painted stroke only
        s.live = {1: weakref.ref(bone_now)}
        t = top(70)
        assert (t[s.edits[70] == 2] == 2).all() and (t[bone_now[70] & (s.edits[70] == 255)] == 1).all()
        s.live = {1: weakref.ref(np.ones_like(bone_now))}           # already gone
        assert set(np.unique(top(70)).tolist()) == {0, 2}
        s.live = None
        assert s.undo() and (s.edits != 255).sum() == 0
        del bone_now
        # slices come back in all three directions with the right size
        for axis in "zyx":
            b = s.slice_bytes(axis, 50)
            w, h = int.from_bytes(b[0:2], "little"), int.from_bytes(b[2:4], "little")
            assert len(b) == 12 + 2 * w * h
        # paint cartilage, then undo it
        n = s.paint("z", 70, [[100, 50], [130, 55]], 4.0, 2, depth=3)
        assert n > 0 and (s.edits != 255).sum() == n
        assert s.undo() and (s.edits != 255).sum() == 0
        # delete a piece of cartilage by clicking it (top-down slice)
        z, y, x = [int(v[0]) for v in (lab == 2).nonzero()]
        r = s.delete_blob("z", z, x, y, force=True)
        assert r["deleted"] > 0 and s.labels()[z, y, x] == 0
        assert s.undo() and s.labels()[z, y, x] == 2
        # clicking one rib deletes that rib only, not the spine and every rib joined to it
        bone = s.labels() == 1
        pc = s.ensure_pieces()
        # (the spine comes split into its vertebrae, at the joints found between them)
        assert pc.names.count("vertebra") >= 10 and pc.names.count("bone") >= 20, pc.names
        rib = max((i for i, n in enumerate(pc.names) if n == "bone"), key=lambda i: pc.ml[i] if pc.ml[i] < 30 else 0)
        rz, ry, rx = np.unravel_index(int(pc.voxels(rib, bone.shape)[0]), bone.shape)
        r = s.delete_blob("z", rz, rx, ry)
        assert r["deleted"] > 0 and r["label"] == "bone" and r["piece"] == rib, r
        gone = bone & (s.labels() == 0)
        assert gone.sum() == r["deleted"] and r["deleted"] < 0.05 * bone.sum()
        assert s.undo() and s.last_undone_piece == rib and (s.labels() == 1).sum() == bone.sum()
        # clicking a vertebra deletes that vertebra only
        spine_ml = sum(pc.ml[i] for i, n in enumerate(pc.names) if n == "vertebra")
        verts = [i for i, n in enumerate(pc.names) if n == "vertebra"]
        vert = verts[len(verts) // 2]
        r = s.delete_piece(vert, s.pieces_gen, force=True)
        assert r["deleted"] > 0 and r["label"] == "vertebra" and r["ml"] < 0.15 * spine_ml, (r, spine_ml)
        assert s.undo() and (s.labels() == 1).sum() == bone.sum()
        assert s.delete_piece(vert, s.pieces_gen - 1)["stale"]      # numbers from an older split
        # keep a height band (finding tissues again keeps a band set by hand), preview, export
        s.set_range(20, 120)
        assert s.range_by_hand
        got = {}
        s.preview(lambda parts: got.update(parts={p["name"]: p for p in parts})); wait(s)
        assert set(got["parts"]) == {"bone", "spine", "cartilage", "discs", "spinal_canal", "calcium"}, set(got["parts"])
        # every triangle of the 3D preview knows which bone it belongs to, so a click can delete it
        import base64, gzip
        names = s.preview_info["names"]
        for name, part in got["parts"].items():
            ids = np.frombuffer(gzip.decompress(base64.b64decode(part["ids"])), np.uint32)
            assert (ids > 0).mean() > 0.99, name
            kinds = {names[i] for i in set(ids.tolist()) if i}
            assert kinds <= ({"bone", "spine", "vertebra"} if name in ("bone", "spine")
                             else {"disc"} if name == "discs" else {name.replace("_", " ")}), (name, kinds)
            if name == "spine":         # the spine part is the vertebrae, as the click split has them
                assert (np.isin(ids, [i for i, n in enumerate(names) if n == "vertebra"])).mean() > 0.9
        some_rib = next(i for i, n in enumerate(names) if n == "bone")
        r = s.delete_piece(some_rib, s.preview_info["gen"])
        assert r["deleted"] > 0 and r["gen"] == s.preview_info["gen"]
        assert s.undo()
        check_slice_map_and_specks(s, got["parts"])
        where = os.path.join(tmp, "out")
        s.export(where, "Test", 1.0); wait(s)
        # each export goes into a new folder of its own, named from the title and time
        out = s.job["result"]["folder"]
        assert os.path.dirname(out) == where and os.path.basename(out).startswith("Test 20"), out
        for f in ("bone.stl", "spine.stl", "cartilage.stl", "discs.stl", "spinal_canal.stl", "calcium.stl", "all_parts.stl",
                  "viewer.html", "report.json"):
            assert os.path.getsize(os.path.join(out, f)) > 0, f
        for f in os.listdir(out):
            data = open(os.path.join(out, f), "rb").read()
            assert b"DOE^JANE" not in data and b"FAKE12345" not in data and b"Fake Hospital" not in data
        # the log lists every step taken, in order, with no patient details or folder names
        log = open(s.save_log(tmp), encoding="utf-8").read()
        steps = [h["action"] for h in s.history]
        assert steps[0] == "opened a scan" and "found bone and cartilage" in steps, steps
        assert {"painted cartilage", "deleted a piece of cartilage", "deleted a piece of bone", "undo",
                "built the 3D preview", "exported the print files"} <= set(steps), steps
        assert "by a click on the top-down slice" in log and "by a click on the 3D model" in log, log
        for bad in ("DOE", "JANE", "FAKE12345", "Fake Hospital", tmp, "scan"):
            assert bad not in log.replace("opened a scan", "").replace("Scan:", ""), bad
        assert json.load(open(os.path.join(out, "report.json")))["edit_history"][0]["action"] == "opened a scan"
        # the 3MF holds the six parts, named, and no patient details (its insides are zipped)
        import trimesh
        import zipfile
        from test_threemf import read_3mf
        f3 = os.path.join(out, "print_model.3mf")
        with zipfile.ZipFile(f3) as z:
            inside = b"".join(z.read(n) for n in z.namelist())
        assert b"DOE^JANE" not in inside and b"FAKE12345" not in inside and b"Fake Hospital" not in inside
        got = read_3mf(f3)
        assert set(got["parts"]) == {"Bone", "Spine", "Cartilage", "Spinal discs", "Spinal canal (filled in)", "Calcium buildup"}
        bone = got["parts"]["Bone"]
        before = trimesh.Trimesh(bone["v"], bone["f"]).volume
        # a rib deleted by clicking is left out of the 3MF as well
        lab = s.labels()
        pc = s.ensure_pieces()

        def in_band(i):
            z = np.unravel_index(pc.voxels(i, lab.shape), lab.shape)[0]
            return z.min() >= 20 and z.max() < 120
        rib2 = next(i for i, n in enumerate(pc.names) if n == "bone" and pc.ml[i] < 30 and in_band(i))
        r = s.delete_piece(rib2, s.pieces_gen, force=True)
        assert r["deleted"] > 0 and r["label"] == "bone", r
        s.export(where, "Test", 1.0); wait(s)
        out2 = s.job["result"]["folder"]
        assert out2 != out and sorted(os.listdir(where)) == sorted(map(os.path.basename, (out, out2)))
        assert os.path.isfile(os.path.join(out, "print_model.3mf"))   # the first export is untouched
        assert s.last_export_dir == out2      # "Reveal export folder" shows the newest export
        bone2 = read_3mf(os.path.join(out2, "print_model.3mf"))["parts"]["Bone"]
        after = trimesh.Trimesh(bone2["v"], bone2["f"]).volume
        assert len(bone2["f"]) < len(bone["f"])
        assert abs((before - after) / 1000 - r["ml"]) < 0.3 * r["ml"], (before, after, r["ml"])


def test_export_folder_names():
    """Export folders: title and time only, safe on every system, never reused."""
    from ribprint.app.session import new_export_folder
    with tempfile.TemporaryDirectory() as tmp:
        t = time.mktime((2026, 12, 13, 19, 30, 5, 0, 0, -1))
        a = new_export_folder(tmp, "My ribs", t)
        b = new_export_folder(tmp, "My ribs", t)
        c = new_export_folder(tmp, 'a/b\\c:d*?"<>| ..', t)
        d = new_export_folder(tmp, "   ", t)
        assert [os.path.basename(p) for p in (a, b, c, d)] == [
            "My ribs 2026-12-13 19-30", "My ribs 2026-12-13 19-30 (2)",
            "a b c d 2026-12-13 19-30", "3D model 2026-12-13 19-30"]
        assert all(os.path.isdir(p) and os.path.dirname(p) == tmp for p in (a, b, c, d))
        e = new_export_folder(os.path.join(tmp, "new", "place"), "x" * 200, t)   # parent made, name kept short
        assert os.path.isdir(e) and len(os.path.basename(e)) == 60 + 17


def test_open_nrrd_file():
    """One-file scans (.nrrd, as shared online or made by 3D Slicer) open like a folder,
    and the anonymous copy keeps the image but drops every other header field."""
    import numpy as np
    import SimpleITK as sitk
    vol = R.build(noise_sd=25)
    with tempfile.TemporaryDirectory() as tmp:
        img = sitk.GetImageFromArray(np.clip(vol, -1024, 3000).astype(np.int16))
        img.SetSpacing((R.SX, R.SY, R.SZ))
        img.SetMetaData("PatientName", "DOE^JANE")
        f = os.path.join(tmp, "chest scan.nrrd")
        sitk.WriteImage(img, f, useCompression=True)
        s = Session()
        series = s.list_series(f)                       # the file itself...
        assert len(series) == 1 and series[0]["slices"] == vol.shape[0]
        assert s.list_series(tmp)[0]["uid"] == series[0]["uid"]   # ...or the folder holding it
        s.open(f, series[0]["uid"]); wait(s)
        info = s.info()
        assert info["shape"] == list(vol.shape) and info["phi_fields"] == 1
        assert abs(info["spacing"][0] - R.SZ) < 1e-3
        s.find_tissues({}); wait(s)
        assert (s.labels() == 2).any()                  # cartilage found
        s.anonymize(os.path.join(tmp, "anon")); wait(s)
        anon = os.listdir(os.path.join(tmp, "anon"))
        assert anon == ["scan_anonymous CHEST.nrrd"]        # only known scan words kept from the name
        data = open(os.path.join(tmp, "anon", anon[0]), "rb").read()
        assert b"DOE^JANE" not in data and b"PatientName" not in data


def test_picks_soft_tissue_series():
    """A scan CD often holds a soft-tissue series and a sharpened lung series of the same
    slices; the lung one is grainy and its grain passes for cartilage, so the soft-tissue
    one opens first, whatever order they come in."""
    import pydicom
    from pydicom.uid import generate_uid
    from ribprint import scan_io
    from ribprint.app import selftest
    vol = selftest.fake_chest()
    with tempfile.TemporaryDirectory() as tmp:
        for sub, desc in (("1", "LUNG 1.0 B70f"), ("2", "CHEST 1.0 SOFT")):
            folder = os.path.join(tmp, sub)
            selftest.write_dicom(vol, folder)
            uid = generate_uid()
            for f in os.listdir(folder):
                ds = pydicom.dcmread(os.path.join(folder, f))
                ds.SeriesDescription, ds.SeriesInstanceUID = desc, uid
                ds.save_as(os.path.join(folder, f))
        series = scan_io.list_series(tmp)
        assert [x["description"] for x in series] == ["CHEST 1.0 SOFT", "LUNG 1.0 B70f"]
        assert scan_io.load_scan(tmp).description == "CHEST 1.0 SOFT"


def test_series_grain_recommendation():
    import SimpleITK as sitk
    from unittest.mock import patch
    from ribprint import scan_io
    from ribprint.app import selftest

    plain = selftest.fake_chest()
    noisy = plain + np.random.default_rng(19).normal(0, 65, plain.shape)
    with tempfile.TemporaryDirectory() as tmp:
        def write(name, data, thickness=1):
            image = sitk.GetImageFromArray(data.astype(np.int16))
            image.SetSpacing((1, 1, thickness))
            path = os.path.join(tmp, name + ".nrrd")
            sitk.WriteImage(image, path, useCompression=True)
            return path

        sharp = write("a", noisy)
        write("b", np.roll(plain, 40, axis=1))
        write("c", plain, 5)
        assert scan_io.list_series(tmp)[0]["file"] == sharp
        smooth = write("d", plain)
        series = scan_io.list_series(tmp)
        assert series[0]["file"] == smooth and "grain" in series[0]["recommendation"]
        assert sum("recommendation" in s for s in series) == 1
        assert scan_io.list_series(sharp)[0]["file"] == sharp
        with patch.object(scan_io, "_series_sample", side_effect=RuntimeError):
            assert scan_io.list_series(tmp)[0]["file"] == sharp


def test_theme_setting_is_remembered():
    """The light/dark pick is saved by the app (the window forgets its own storage),
    only known values are kept, and a fresh start reads it back."""
    import json
    import urllib.request
    from ribprint.app import server as srv
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["RIBPRINT_SETTINGS"] = os.path.join(tmp, "sub", "settings.json")
        try:
            app = srv.App()
            httpd, url = srv.start(app, 0)
            base = url.split("/?")[0]

            def call(body=None):
                req = urllib.request.Request(base + "/api/settings", headers={"X-Ribprint-Key": app.token,
                                             "Content-Type": "application/json"},
                                             data=None if body is None else json.dumps(body).encode())
                return json.loads(urllib.request.urlopen(req, timeout=10).read())
            assert call() == {}
            assert call({"theme": "dark", "evil": "x"}) == {"theme": "dark"}
            assert call({"theme": "purple"}) == {"theme": "dark"}
            assert call({"fit_auto": "on"})["fit_auto"] == "on" and call({"fit_auto": "maybe"})["fit_auto"] == "on"
            assert call({"fit_auto": "off"}) == {"theme": "dark", "fit_auto": "off"}
            httpd.shutdown()
            assert srv.load_settings() == {"theme": "dark", "fit_auto": "off"}
            page = (srv.WEB / "app.html").read_text(encoding="utf-8")
            assert 'id="btnTheme"' in page
        finally:
            del os.environ["RIBPRINT_SETTINGS"]


def test_update_check():
    """The newer-version note: picks the newest numbered release (never the latest-build test page),
    never treats drafts or odd tags as versions, links only to a page it builds,
    sends no request when turned off, and fails quietly when offline."""
    import json
    import urllib.request
    from ribprint.app import server as srv
    from ribprint.app import update_check as uc
    rel = [{"tag_name": "latest-build", "name": "Latest test build (0.3.25)", "prerelease": True},
           {"tag_name": "v0.3.22", "name": "ribprint 0.3.22", "prerelease": True},
           {"tag_name": "v9.9.9", "draft": True},
           {"tag_name": "v0.4.0-beta", "name": "odd"},
           {"tag_name": "evil", "name": "(99.0)", "html_url": "https://example.com/x"}]
    r = uc.compare(rel, "0.3.21")
    assert r["newer"] and r["version"] == "0.3.22" and r["url"] == uc.PAGE_URL + "v0.3.22", r
    assert not uc.compare(rel, "0.3.22")["newer"]        # a newer test build alone: no note
    assert not uc.compare(rel, "0.10.0")["newer"]          # 10 > 3, not text order
    assert uc.compare([{"tag_name": "v0.10.0"}], "0.9.9")["newer"]
    for junk in (None, {}, "x", [1, None, {"tag_name": 5}]):
        assert not uc.compare(junk, "0.3.21")["newer"]

    calls = []
    real_fetch = uc.fetch_releases
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["RIBPRINT_SETTINGS"] = os.path.join(tmp, "settings.json")
        try:
            def offline(*a, **k):
                calls.append(1)
                raise OSError("no network")
            uc.fetch_releases = offline
            assert uc.check()["newer"] is False and calls        # offline: quiet
            calls.clear()
            srv.save_settings({"update_check": "off"})
            app = srv.App()
            httpd, url = srv.start(app, 0)
            base = url.split("/?")[0]

            def get(path, body=None):
                req = urllib.request.Request(base + path, headers={"X-Ribprint-Key": app.token,
                                             "Content-Type": "application/json"},
                                             data=None if body is None else json.dumps(body).encode())
                return json.loads(urllib.request.urlopen(req, timeout=10).read())
            assert get("/api/update")["newer"] is False and not calls    # off: no request at all
            assert get("/api/open_release", {}) == {"opened": False}
            ahead = [{"tag_name": "v99.0.0", "prerelease": True}]   # newer than any real version
            uc.fetch_releases = lambda *a, **k: ahead
            get("/api/settings", {"update_check": "on", "skip_version": "not a version"})
            assert "skip_version" not in srv.load_settings()
            info = get("/api/update")
            assert info["newer"] and info["version"] == "99.0.0"
            get("/api/settings", {"skip_version": "99.0.0"})
            assert get("/api/update")["newer"] is False                  # skipped
            app._update = {"newer": True, "url": "https://example.com/bad"}
            assert app.open_release_page() is False                      # only our own pages
            httpd.shutdown()
        finally:
            uc.fetch_releases = real_fetch
            del os.environ["RIBPRINT_SETTINGS"]
    page = (srv.WEB / "app.html").read_text(encoding="utf-8")
    assert 'id="updateNote"' in page and 'id="c_updates"' in page


def _shells(mesh):
    """Each closed shell of a surface: (signed volume, its triangles in sorted order)."""
    out = []
    for part in mesh.split(only_watertight=False, repair=False):
        tri = np.asarray(part.triangles).reshape(-1, 9)
        out.append((float(part.volume), tri[np.lexsort(tri.T[::-1])]))
    return out


def _outside(mesh):
    """Every triangle that faces the outside of the model (the shells that aren't hollow walls)."""
    tri = np.concatenate([t for volume, t in _shells(mesh) if volume > 0])
    return tri[np.lexsort(tri.T[::-1])]


def test_fill_sealed_hollows_is_a_choice():
    """Sealed hollows are what the scan showed, so nothing fills them unless asked. Asked
    (a check box, off by default), only the one-color file changes, and only by losing
    its hollow walls: every triangle facing outside stays exactly where it was. A hollow
    holding a loose piece is left alone, the separate parts and the 3MF are untouched,
    and report.json, the page and viewer.html say what was filled."""
    import urllib.request
    import zipfile
    from pathlib import Path
    import trimesh
    from ribprint import mesh, scan_io
    from ribprint.app import server as srv
    from ribprint.app.session import NO_EDIT

    def session(a):
        s = Session()
        s.scan = scan_io.Scan(np.zeros(a.shape, np.float32), (1, 1, 1), (0, 0, 0))
        s.auto, s.edits = a.copy(), np.full_like(a, NO_EDIT)
        s.z_range, s.settings = (0, a.shape[0]), seg.Settings()
        return s

    def export(s, tmp, **kw):
        s.export(tmp, **kw)
        wait(s)
        return Path(s.last_export_dir), s.last_report

    def model_3mf(folder):
        with zipfile.ZipFile(folder / "print_model.3mf") as z:
            return {n: z.read(n) for n in z.namelist() if n.endswith(".model")}

    a = np.zeros((60, 60, 80), np.uint8)
    a[4:56, 4:56, 4:60] = 1
    a[10:20, 10:20, 10:20] = 0       # a sealed hollow
    a[28:50, 28:50, 28:54] = 0       # a second one ...
    a[35:43, 35:43, 36:46] = 1       # ... with a loose piece of bone inside it
    a[:, 14:24, 34:44] = 0           # a tunnel open to the outside: not a hollow
    a[8:52, 8:52, 60:68] = 2         # cartilage against the bone
    s = session(a)
    with tempfile.TemporaryDirectory() as tmp:
        plain_dir, plain = export(s, tmp)
        assert "hollows_filled" not in plain and "hollows_filled" not in json.dumps(plain)
        before = trimesh.load_mesh(plain_dir / "all_parts.stl")
        assert mesh.shell_counts(before) == (2, 2) and plain["single_colour"]["hollows"] == 2
        assert any("2 sealed hollow(s)" in w for w in plain["print_warnings"]), plain["print_warnings"]
        assert "sealed hollow" not in (plain_dir / "viewer.html").read_text(encoding="utf-8").split("</script>")[-2][-3000:]

        fill_dir, rep = export(s, tmp, fill_hollows=True)
        info = rep["hollows_filled"]
        assert (info["file"], info["filled"], info["left"]) == ("all_parts.stl", 1, 1), info
        assert "Filled 1 sealed hollow inside all_parts.stl" in info["note"] and "outside is unchanged" in info["note"]
        assert "1 more was left as found" in info["note"]
        assert s.job["result"]["hollows_filled"] == info and info["note"] in s.job["log"]
        after = trimesh.load_mesh(fill_dir / "all_parts.stl")
        assert mesh.shell_counts(after) == (2, 1) and rep["single_colour"]["hollows"] == 1
        assert after.is_volume and np.array_equal(before.bounds, after.bounds)
        # the outside is the same triangle for triangle, tunnel and loose piece included
        assert np.array_equal(_outside(before), _outside(after))
        gone = sorted(v for v, _ in _shells(before) if v < 0)[-1]         # the smaller hollow
        assert np.isclose(after.volume - before.volume, -gone, atol=0.01)
        assert np.isclose(info["added_ml"], -gone / 1000, atol=0.006)
        assert np.isclose(rep["single_colour"]["volume_ml"], after.volume / 1000, atol=0.06)
        # the warning now counts what is left, and nothing else in the export changed
        assert any("1 sealed hollow(s)" in w for w in rep["print_warnings"]), rep["print_warnings"]
        parts = sorted(f.name for f in plain_dir.glob("*.stl") if f.name != "all_parts.stl")
        assert {"bone.stl", "cartilage.stl"} <= set(parts), parts
        for name in parts:
            assert (fill_dir / name).read_bytes() == (plain_dir / name).read_bytes(), name
        assert sorted(f.name for f in fill_dir.iterdir()) == sorted(f.name for f in plain_dir.iterdir())
        assert model_3mf(fill_dir) == model_3mf(plain_dir)
        assert rep["parts"] == plain["parts"] and rep["assembly_size_mm"] == plain["assembly_size_mm"]
        assert "sealed hollow filled in, by choice" in (fill_dir / "viewer.html").read_text(encoding="utf-8")
        assert np.array_equal(a, s.auto) and (s.edits == NO_EDIT).all()   # the model itself is never touched

        # a model of one part has no one-color file: asked, a filled copy is saved as one, and the part stays as found
        b = np.zeros_like(a)
        b[4:56, 4:56, 4:60] = 2                                           # cartilage only
        b[10:20, 10:20, 10:20] = 0
        s1 = session(b)
        one_dir, one = export(s1, tmp)
        assert list(one["parts"]) == ["cartilage"] and "single_colour" not in one
        assert not (one_dir / "all_parts.stl").exists()
        both_dir, both = export(s1, tmp, fill_hollows=True)
        assert both["hollows_filled"]["file"] == "all_parts.stl" and both["hollows_filled"]["filled"] == 1
        assert (both_dir / "cartilage.stl").read_bytes() == (one_dir / "cartilage.stl").read_bytes()
        whole, part = trimesh.load_mesh(both_dir / "all_parts.stl"), trimesh.load_mesh(both_dir / "cartilage.stl")
        assert mesh.shell_counts(part) == (1, 1) and mesh.shell_counts(whole) == (1, 0)
        assert np.array_equal(_outside(part), _outside(whole))
        b[10:20, 10:20, 10:20] = 2                                        # nothing sealed inside it now
        none_dir, none = export(session(b), tmp, fill_hollows=True)
        assert not (none_dir / "all_parts.stl").exists()
        assert none["hollows_filled"]["note"] == "cartilage.stl has no sealed hollows to fill.", none["hollows_filled"]

        # from the page: only a real "checked" turns it on, and the check box starts unchecked
        app = srv.App()
        app.session = s
        httpd, url = srv.start(app, 0)
        try:
            def post(path, body):
                req = urllib.request.Request(url.split("/?")[0] + path, data=json.dumps(body).encode(),
                                             headers={"X-Ribprint-Key": app.token, "Content-Type": "application/json"})
                return json.loads(urllib.request.urlopen(req, timeout=30).read())
            for sent, want in (({}, False), ({"fill_hollows": "true"}, False), ({"fill_hollows": 1}, False),
                               ({"fill_hollows": False}, False), ({"fill_hollows": True}, True)):
                post("/api/export", {"folder": tmp, **sent})
                wait(s)
                assert ("hollows_filled" in s.last_report) is want, sent
        finally:
            httpd.shutdown()
    page = (srv.WEB / "app.html").read_text(encoding="utf-8")
    js = (srv.WEB / "app.js").read_text(encoding="utf-8")
    assert '<input type="checkbox" id="fillHollows">' in page          # no "checked"
    assert 'fill_hollows: $("#fillHollows").checked' in js and "res.hollows_filled.note" in js
    assert "fdm" not in (page + js).lower()

    # the test behind "sealed in solid": a wall is only a hollow's when solid is all round it
    box, hole = trimesh.creation.box((20, 20, 20)), trimesh.creation.box((4, 4, 4))
    hole.invert()
    both = trimesh.util.concatenate([box, hole])
    shell = trimesh.graph.connected_component_labels(both.face_adjacency, node_count=len(both.faces))
    v, f = np.asarray(both.vertices), np.asarray(both.faces)
    inner = int(shell[-1])
    count = mesh._wraps(np.array([[0.3, 0.7, 0.0], [0.3, 0.7, 5.0], [0.3, 0.7, 50.0], [0.0, 0.0, 0.0]]),
                        [inner, inner, inner, inner], v, f, shell)
    # in the hollow, in the solid above it, above the model, and under an edge (can't be counted)
    assert count.tolist() == [1, 1, 0, -99], count
    assert mesh._wraps(np.array([[0.3, 0.7, 0.0]]), [-1], v, f, shell).tolist() == [0]    # its own wall counted: open
    filled, info = mesh.fill_sealed_hollows(both)
    assert info["filled"] == 1 and len(filled.faces) == len(box.faces)
    # an inside-out shell out in the open is not a hollow, even inside a ring's box: left alone
    ring, ball = trimesh.creation.annulus(r_min=20, r_max=30, height=10), trimesh.creation.icosphere(radius=4)
    ball.invert()
    odd = trimesh.util.concatenate([ring, ball])
    same, info = mesh.fill_sealed_hollows(odd)
    assert same is odd and info["filled"] == 0 and info["left"] == 1, info
    # a surface that isn't cleanly closed is not touched at all
    torn = box.copy()
    torn.update_faces(np.arange(len(torn.faces)) > 0)
    same, info = mesh.fill_sealed_hollows(torn)
    assert same is torn and info["skipped"] and "left exactly as it is" in mesh.hollows_note(info)


def test_height_change_while_building_is_not_mixed_in():
    """The height sliders stay live while the 3D preview or the print files are built.
    What is being built is of the slices it started with, all through: a click on that
    preview (shown as out of date) must land on the slice that was clicked, and
    report.json must name the slices the files really hold."""
    import base64
    import gzip
    import struct
    from ribprint import mesh as meshlib, scan_io
    from ribprint.app.session import NO_EDIT
    s = Session()
    a = np.zeros((60, 40, 40), np.uint8)
    a[:, 10:30, 10:16] = 1                      # a bar of bone through every slice
    a[:, 10:30, 16:22] = 2                      # cartilage beside it
    s.scan = scan_io.Scan(np.zeros(a.shape, np.float32), (1.0, 1.0, 1.0), (0, 0, 0))
    s.auto, s.edits = a.copy(), np.full_like(a, NO_EDIT)
    s.z_range, s.settings = (20, 50), seg.Settings()
    real = meshlib.tissue_meshes

    def sliders_move(*args, **kw):              # while the surfaces are being made
        out = real(*args, **kw)
        s.set_range(30, 60)
        return out
    meshlib.tissue_meshes = sliders_move
    try:
        got = []
        s.preview(got.append)
        wait(s)
    finally:
        meshlib.tissue_meshes = real
    assert s.z_range == (30, 60) and not s.preview_current()        # shown as out of date
    off = s.preview_info["slice_map"]["offset_zyx"]
    shift = s.preview_info["slice_map"]["shift_xyz"]
    assert off[0] == 20, off                    # the map is of the slices the surfaces were cut from
    raw = gzip.decompress(base64.b64decode(next(p for p in got[0] if p["name"] == "bone")["data"]))
    top_mm = struct.unpack("<II6f", raw[:32])[7]                    # the top of the bone as drawn
    top_slice = off[0] + (top_mm - shift[2]) / 1.0                  # as the page works out a click
    assert abs(top_slice - 49.5) < 1.0, top_slice                   # slice 49, not 59

    real_print = meshlib.print_meshes

    def sliders_move_again(*args, **kw):
        out = real_print(*args, **kw)
        s.set_range(22, 40)
        return out
    meshlib.print_meshes = sliders_move_again
    try:
        with tempfile.TemporaryDirectory() as tmp:
            s.export(tmp)
            wait(s)
    finally:
        meshlib.print_meshes = real_print
    assert s.z_range == (22, 40)
    assert s.last_report["slices_kept"] == [30, 60], s.last_report["slices_kept"]
    assert abs(s.last_report["assembly_size_mm"][2] - 30) < 1.0     # 30 slices of 1 mm are in the files


def test_search_record_is_of_the_search_behind_the_model():
    """report.json and the page say what the tissue search ran on. That record is of the
    search the model came from: a later search that is stopped or fails must not replace
    it, and opening another scan clears it."""
    import re
    from pathlib import Path
    from ribprint import accelerate, scan_io
    from ribprint.app import selftest
    from ribprint.app.session import Stopped
    s = Session()
    s.scan = scan_io.Scan(np.zeros((8, 8, 8), np.float32), (1.0, 1.0, 1.0), (0, 0, 0))
    seen = []

    def search(outcome):
        def fake(scan, st, peek):               # stands in for the search itself
            seen.append(s.status()["compute"])
            if outcome:
                raise outcome
        s._find = fake
    assert s.status()["compute"] == {}
    search(None)
    s.find_tissues({"processing": "cpu"})
    wait(s)
    first = dict(s.compute)
    assert first["mode"] == "cpu" and first["backend"] == "CPU" and first["blur"] == first["grow"] == 0
    assert s.status()["compute"] == first and seen[-1]["mode"] == "cpu"
    for outcome in (Stopped(), RuntimeError("no")):
        search(outcome)
        s.find_tissues({"processing": "auto"})
        while s.job["busy"]:
            time.sleep(0.02)
        assert seen[-1]["mode"] == "auto"                           # the progress box followed the running search
        assert s.compute == first and s.status()["compute"] == first, s.compute
    search(None)
    s.find_tissues({"processing": "nonsense"})                      # an unknown choice is the one the page starts with
    wait(s)
    assert s.compute["mode"] == accelerate.DEFAULT_MODE
    search(None)
    s.find_tissues({})                                              # and so is no choice at all
    wait(s)
    assert s.compute["mode"] == accelerate.DEFAULT_MODE == "auto"   # a card that passes the check is used
    page = (Path(accelerate.__file__).parent / "web" / "app.html").read_text(encoding="utf-8")
    assert re.findall(r'<option value="(\w+)" selected>', page.split('id="processing"')[1].split("</select>")[0]) \
        == [accelerate.DEFAULT_MODE]                                # the page starts on that same choice
    del s._find
    with tempfile.TemporaryDirectory() as tmp:
        selftest.write_dicom(selftest.fake_chest(), tmp)
        s.open(tmp)
        wait(s)
    assert s.compute == {} and s.status()["compute"] == {}


class hold:
    """`with hold(module, name) as h:` the next call of that function, if any, sits still, as
    if inside one long sum, until h.release(). h.entered says it is there; h.calls counts."""
    def __init__(self, where, name):
        self.where, self.name, self.real = where, name, getattr(where, name)
        self.entered, self.go, self.calls = threading.Event(), threading.Event(), 0

    def __enter__(self):
        def held(*a, **k):
            self.calls += 1
            if self.calls == 1:
                self.entered.set()
                assert self.go.wait(60)
            return self.real(*a, **k)
        setattr(self.where, self.name, held)
        return self

    def release(self):
        self.go.set()

    def __exit__(self, *_):
        self.go.set()
        setattr(self.where, self.name, self.real)


def threads_ended(s):
    for j in s._jobs:
        j.thread.join(60)
        assert not j.thread.is_alive()


def test_stop_frees_the_app_at_once():
    """Stop, pressed while the step is deep inside one long call: the app is free at once and
    everything (the model, the 3D preview, the record of the search, the history) is as it was
    before the step, and stays so when the stopped thread comes back with its result. A step
    started meanwhile waits for it, can be stopped while it waits, and gives the right result
    with nothing of the stopped step in it."""
    from ribprint import scan_io
    from ribprint.app import selftest, session as mod
    from ribprint.app.server import App, start
    app = App()
    s = app.session
    httpd, url = start(app, 0)
    base, key = url.split("/?")[0], app.token
    names = ("scan", "folder", "source_file", "auto", "auto_fixed", "fixes", "edits", "settings", "z_range", "extra",
             "skin_metal", "skin_markers", "pieces", "pieces_gen", "preview_info", "compute", "live",
             "_compute_live", "model", "model_version", "fix_keep", "_fix_pieces", "_kept_previews", "_preview_hides",
             "chest", "last_report", "last_export_dir")

    def now():
        return {**{n: getattr(s, n) for n in names}, "parts": app.preview_parts, "steps": len(s.history),
                "labels": s.labels().tobytes(), "info": json.dumps(s.info(), default=str),
                "shown": json.dumps(s.preview_info, default=str)}

    def same(a, b):
        for k in a:
            assert a[k] is b[k] or (isinstance(a[k], (str, bytes, int, tuple, dict, list)) and a[k] == b[k]), k
    try:
        with tempfile.TemporaryDirectory() as tmp:
            first, second = os.path.join(tmp, "a"), os.path.join(tmp, "b")
            selftest.write_dicom(selftest.fake_chest(), first)
            selftest.write_dicom(selftest.fake_chest(seed=9)[:-4], second)
            # compared with the whole result of a search below, so with the fixes chosen
            for step, body in (("open", {"folder": first}), ("find", {"settings": {}}), ("model", {"model": "fixed"}), ("preview", {})):
                _api(base, key, step, body)
                _wait_http(base, key)
            before = now()
            assert _api(base, key, "preview")["current"] and len(before["parts"]) >= 2
            want = seg.segment(s.scan.hu, s.scan.spacing, seg.Settings(cart_lo_hu=100))
            for step, body, where, name in (("find", {"settings": {"cart_lo_hu": 60}}, seg, "estimate_noise"),
                                            ("preview", {}, mod.meshlib, "tissue_meshes"),
                                            ("open", {"folder": second}, scan_io, "load_scan")):
                with hold(where, name) as h:
                    _api(base, key, step, body)
                    assert h.entered.wait(60) and _api(base, key, "preview")["parts"] == []
                    old = s.job
                    t = time.time()
                    assert _api(base, key, "stop", {}) == {"stopping": True}
                    st = _api(base, key, "status")
                    assert time.time() - t < 1.0 and not st["busy"] and st["stopped"] and not st["error"], (step, st)
                    same(before, now())
                    shown = _api(base, key, "preview")
                    assert shown["current"] and shown["parts"] == before["parts"], step
                    assert _api(base, key, "stop", {}) == {"stopping": False}
                    # a new search waits for the stopped thread, says so, and can be stopped too
                    kept = json.dumps(old)
                    for go_on in (False, True):
                        _api(base, key, "find", {"settings": {"cart_lo_hu": 100}})
                        while s.job["progress"][1] != mod.WAITING:
                            assert s.job["busy"]
                            time.sleep(0.02)
                        st = _api(base, key, "status")
                        assert st["busy"] and st["waiting"] and st["can_stop"] and st["log"] == []
                        if not go_on:
                            assert _api(base, key, "stop", {}) == {"stopping": True}
                            same(before, now())
                    h.release()
                    assert not _wait_http(base, key)["waiting"]
                threads_ended(s)
                assert s.job is not old and json.dumps(old) == kept       # nothing more from the stopped step
                assert (s.job["log"][0].startswith("Finding bone") and s.job["log"][-1].startswith("Done.")
                        and not any("Stopped" in line or "Reading scan" in line or "3D preview" in line
                                    for line in s.job["log"])), s.job["log"]
                lab = s.labels()
                assert s.settings.cart_lo_hu == 100 and s.scan is before["scan"]
                for k, n in ((1, "bone"), (2, "cartilage"), (3, "discs"), (4, "calcium"), (5, "metal"), (7, "canal")):
                    assert np.array_equal(lab == k, want[n]), (step, n)
                assert np.array_equal(s.fixes, want["fixes"]) and app.preview_parts is None
                # the same starting point for the next kind of step
                for again, body in (("find", {"settings": {}}), ("preview", {})):
                    _api(base, key, again, body)
                    _wait_http(base, key)
                before = now()

            # hand edits made while the stopped step is still ending are safe, and the 3D model
            # that came back is then shown as out of date
            with hold(seg, "estimate_noise") as h:
                _api(base, key, "find", {"settings": {}})
                assert h.entered.wait(60)
                n = s.scan.hu.shape
                spot = {"axis": "z", "i": n[0] // 2, "points": [[n[2] // 2, n[1] // 2]], "radius_mm": 5, "label": 2}
                _api(base, key, "stop", {})
                assert _api(base, key, "paint", spot)["changed"] > 0
                painted = s.labels()
                r = _api(base, key, "preview")
                assert r["parts"] == before["parts"] and not r["current"] and "size_mm" not in r
                # telling the bones apart needs a lot of memory: not next to the stopped step
                z, y, x = (int(v[0]) for v in (painted == 1).nonzero())
                r = _api(base, key, "delete_blob", {"axis": "z", "i": z, "col": x, "row": y})
                assert r.get("busy") and "finishing up" in r["error"], r
                h.release()
                threads_ended(s)
                assert np.array_equal(s.labels(), painted)
                assert _api(base, key, "delete_blob", {"axis": "z", "i": z, "col": x, "row": y, "force": True})["deleted"]
            # painted while a search runs, then stopped: the 3D model that comes back is out of date too
            with hold(seg, "estimate_noise") as h:
                _api(base, key, "undo", {}), _api(base, key, "preview", {})
                _wait_http(base, key)
                assert _api(base, key, "preview")["current"]
                _api(base, key, "find", {"settings": {}})
                assert h.entered.wait(60) and _api(base, key, "paint", spot)["changed"] > 0
                _api(base, key, "stop", {})
                r = _api(base, key, "preview")
                assert r["parts"] and not r["current"] and "size_mm" not in r
            threads_ended(s)
    finally:
        httpd.shutdown()


def test_stop_and_store_never_mix():
    """Stop racing with a step that stores its result: either Stop comes first and nothing is
    stored, or the storing has begun, Stop says no and the step finishes. Never half."""
    from ribprint import scan_io
    s = Session()
    s.scan = scan_io.Scan(np.zeros((4, 4, 4), np.float32), (1.0, 1.0, 1.0), (0, 0, 0))

    def step(fn):
        s._find = lambda scan, st, peek: fn()
        s.find_tissues({"processing": "cpu"})
    # Stop first
    at, go = threading.Event(), threading.Event()

    def stopped_before():
        at.set()
        assert go.wait(20)
        with s._commit():
            s.extra = {"stored": True}
    step(stopped_before)
    assert at.wait(20) and s.stop() and not s.job["busy"]
    go.set()
    threads_ended(s)
    assert s.extra == {} and s.compute == {} and s.job["stopped"] and s.job["log"][-1] == "Stopped."
    # storing first
    at, go, said = threading.Event(), threading.Event(), []

    def storing():
        with s._commit():
            s.extra = {"a": 1}
            at.set()
            assert go.wait(20)
            s.extra["b"] = 2
    step(storing)
    assert at.wait(20)
    asker = threading.Thread(target=lambda: said.append(s.stop()))
    asker.start()
    time.sleep(0.1)
    assert not said and s.job["busy"]          # Stop has to wait until all of it is stored
    go.set()
    asker.join(20)
    wait(s)
    assert said == [False] and s.extra == {"a": 1, "b": 2} and not s.job["stopped"] and s.compute["mode"] == "cpu"
    # and many times over, wherever it falls
    rng, outcomes = np.random.default_rng(4), set()
    for i in range(150):
        def quick():
            time.sleep(0.002)
            with s._commit():
                s.extra = {"a": i}
                time.sleep(0.0005)
                s.extra["b"] = i
        old = s.extra
        step(quick)
        time.sleep(float(rng.uniform(0, 0.008)))
        stopped = s.stop()
        threads_ended(s)
        outcomes.add(stopped)
        assert not s.job["busy"] and s.job["stopped"] == stopped and not s.job["error"]
        assert s.extra == (old if stopped else {"a": i, "b": i}), (i, stopped, s.extra)
    assert outcomes == {True, False}, outcomes


def test_steps_wait_for_a_stopped_one():
    """Never two heavy steps at once, however often Stop is pressed: each new one waits for
    every thread before it. An export waits its turn too, isn't lost when the app closes, and
    can't be stopped once it has begun. Closing never hangs on a step that won't end."""
    from ribprint import scan_io
    from ribprint.app import session as mod
    s = Session()
    shape = (20, 40, 40)
    s.scan = scan_io.Scan(np.zeros(shape, np.float32), (1.0, 1.0, 1.0), (0, 0, 0))
    s.auto = s.auto_fixed = np.zeros(shape, np.uint8)
    s.auto[4:16, 8:20, 8:20] = 1
    s.fixes, s.edits, s.z_range = np.zeros(shape, np.uint8), np.full(shape, 255, np.uint8), (0, 20)
    at_work, most, go = [], [], threading.Event()

    def find(scan, st, peek):
        at_work.append(1)
        most.append(len(at_work))
        try:
            assert go.wait(30)
            peek(bone=np.ones(shape, bool))         # a stopped step gets no further than this
            raise AssertionError("a stopped step carried on")
        finally:
            at_work.pop()
    s._find = find
    for i in range(4):
        s.find_tissues({"processing": "cpu"})
        while i == 0 and not at_work:               # a busy computer can take a while to get there
            time.sleep(0.01)
        time.sleep(0.35)
        assert s.job["busy"] and s.stop() and not s.job["busy"] and s.live is None
    assert most == [1]                              # only the first ever began
    assert not s.close(patience=0.1)                # it is still inside its long sum
    with tempfile.TemporaryDirectory() as tmp, hold(mod.meshlib, "print_meshes") as h:
        s.export(tmp)
        while not s.job["waiting"]:
            time.sleep(0.01)
        assert s.job["progress"][1] == mod.WAITING and s.job["can_stop"] and os.listdir(tmp) == []
        assert not s.stop(leaving=True)             # closing the app keeps it...
        assert s.stop() and os.listdir(tmp) == []   # ...but Stop, before it has begun, does not
        s.export(tmp)
        go.set()
        assert h.entered.wait(30)
        assert not s.job["can_stop"] and not s.stop() and s.job["busy"]
        h.release()
        assert s.close() and not s.job["busy"] and not s.job["error"], s.job
        assert "report.json" in os.listdir(s.last_export_dir)
    assert most == [1] and s.live is None and s.compute == {}


def _slab_session():
    """A session with a made-up result, no search needed: two bones, a loose speck of cartilage and
    a bone join, with the split into bones and the 3D preview built."""
    from ribprint import scan_io
    s = Session()
    shape = (20, 40, 40)
    s.scan = scan_io.Scan(np.zeros(shape, np.float32), (1.0, 1.0, 1.0), (0, 0, 0))
    lab, fixes = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    lab[4:16, 5:12, 5:35] = 1
    lab[4:16, 25:35, 5:35] = 1
    lab[8:11, 17:20, 17:20] = 2
    fixes[4:16, 5:12, 18:22] = seg.FIX_BRIDGED
    s.auto = s.auto_fixed = lab
    s.model = "fixed"                       # these checks are about the fixes
    s.fixes, s.edits, s.z_range = fixes, np.full(shape, 255, np.uint8), (0, 20)
    s.extra = {"bone_joins": [{"gap_mm": 4.0, "to": "bone", "from_voxel": [10, 8, 17], "to_voxel": [10, 8, 22]}]}
    s.preview(lambda parts: None)
    wait(s)
    return s


def test_no_big_work_beside_a_stopped_step():
    """A stopped step's thread still holds its memory: until it has ended, work on the whole scan
    that a click starts (loose specks, the other model, a fix turned down, telling the
    bones apart, a delete in a big model) says to try again, and changes nothing. Small edits go
    on working."""
    from unittest.mock import patch
    from ribprint.app import session as mod
    from ribprint.app.session import Busy
    s = _slab_session()
    go, at = threading.Event(), threading.Event()

    def find(scan, st, peek):
        at.set()
        assert go.wait(30)
    s._find = find
    s.find_tissues({})
    assert at.wait(20) and s.stop()
    big = {"specks": lambda: s.remove_specks(), "specks, applied": lambda: s.remove_specks(apply=True),
           "model": lambda: s.set_model("found"), "fix": lambda: s.set_fix_keep({"bridged": 0}), "split": lambda: s.delete_blob("z", 10, 20, 30, force=True)}

    def small():
        return s.paint("z", 10, [[20, 22]], 2, 2), s.undo(), s.set_range(1, 19), s.set_fix_keep(None)
    r = s.delete_blob("z", 10, 10, 30, force=True)                  # the split is there already: just looking it up
    assert r["deleted"] and s.undo()
    limit, mod.BIG_WORK = mod.BIG_WORK, 1000            # ...unless the model is big
    try:
        s.delete_piece(r["piece"], r["gen"], force=True)
    except Busy:
        assert not s.undo_stack
    else:
        raise AssertionError("a delete in a big model ran beside a stopped step")
    finally:
        mod.BIG_WORK = limit
    assert small()[0] > 0 and s.pieces is None
    before = (s.labels().tobytes(), s.model, len(s.history), s.model_version, len(s.undo_stack))
    for name, fn in big.items():
        try:
            # Even sorting the left-out voxels can run out of memory before the refusal.
            with patch.object(s, "_fixes_off", side_effect=MemoryError("no room for indices")):
                fn()
        except Busy as e:
            assert "Try again in a moment" in str(e), name
        else:
            raise AssertionError(name + " ran beside a stopped step")
    assert before == (s.labels().tobytes(), s.model, len(s.history), s.model_version, len(s.undo_stack))
    go.set()
    threads_ended(s)
    assert big["specks"]()["pieces"] == 1 and big["specks, applied"]()["deleted"]
    assert big["fix"]()["kinds"]["bridged"]["kept"] == 0 and s.labels()[10, 8, 20] == 0
    assert big["model"]()["changed"] and big["split"]()["deleted"]


def test_failed_model_switch_keeps_the_preview():
    """If the new labels won't fit, keep the old model and its preview, including click deletes."""
    from unittest.mock import patch
    s = _slab_session()
    piece = s.delete_blob("z", 10, 10, 30, force=True)["piece"]
    shown = [{"name": "bone"}]
    assert s.preview_hidden() == [piece]
    with patch("ribprint.app.session._labels_without", side_effect=MemoryError):
        try:
            s.set_model("found", shown)
        except MemoryError:
            pass
        else:
            raise AssertionError("expected a failed switch")
    assert s.model == "fixed" and s.labels()[10, 8, 20] == 1
    assert s.preview_current() and s.preview_hidden() == [piece] and not s._kept_previews
    assert s.set_model("found", shown)["changed"] and s.labels()[10, 8, 20] == 0
    assert s.set_model("fixed")["parts"] == shown and s.preview_hidden() == [piece]


def test_fix_slider_all_or_nothing():
    """A fix turned down when there is no memory for the new labels: the setting, the labels, the
    preview and the history stay as they were (report.json must never tell of a join taken out
    that is still in the print), and trying again does it."""
    from ribprint.app import session as mod
    s = _slab_session()
    real = mod._labels_without

    def full(*a):
        raise MemoryError("no room")
    before = (s.labels().tobytes(), dict(s.fix_keep), s.fix_state(), s.fix_summary(), s.joins_off(), s.model_version,
              len(s.history), s.preview_current())
    mod._labels_without = full
    try:
        s.set_fix_keep({"bridged": 0})
    except MemoryError:
        pass
    else:
        raise AssertionError("no failure")
    finally:
        mod._labels_without = real
    assert before == (s.labels().tobytes(), dict(s.fix_keep), s.fix_state(), s.fix_summary(), s.joins_off(),
                      s.model_version, len(s.history), s.preview_current())
    assert s.set_fix_keep({"bridged": 0})["bone_joins_open"] == 1
    assert not (s.labels()[4:16, 5:12, 18:22]).any() and not s.preview_current()
    assert s.set_fix_keep(None)["bone_joins_open"] == 0 and s.labels()[10, 8, 20] == 1


def test_height_set_by_hand_beats_the_automatic_one():
    """The height sliders stay live during a search, which stores a starting height of its own (just
    the chest). Whichever comes first, the height the user set is the one that stays."""
    from ribprint import scan_io
    shape = (40, 10, 10)
    none = np.zeros(shape, bool)
    m = {**{k: none for k in ("bone", "cartilage", "discs", "calcium", "metal")}, "fixes": np.zeros(shape, np.uint8),
         "metal_info": {}, "repairs": {"bone": []}, "loose_cartilage": [], "left_out": {}, "warnings": [], "chest_range": (5, 35)}
    real, real_pieces = seg.segment, seg.fix_pieces
    seg.fix_pieces = lambda *a, **k: {}
    try:
        for first in ("search", "user", None):
            s = Session()
            s.scan = scan_io.Scan(np.zeros(shape, np.float32), (1.0, 1.0, 1.0), (0, 0, 0))
            s.edits, s.z_range = np.full(shape, 255, np.uint8), (0, 40)
            go = threading.Event()
            user = threading.Thread(target=lambda: s.set_range(12, 20))

            def segment(*a, **k):
                assert go.wait(20)
                return m
            seg.segment = segment
            s.find_tissues({"processing": "cpu"})
            if first == "search":           # the user's height arrives while the search is storing its result
                inner = s._pieces_changed

                def storing():
                    user.start()
                    user.join(0.3)
                    inner()
                s._pieces_changed = storing
                go.set()
            elif first == "user":           # the search wants to store its result while the user's height is being set
                inner_outdated = s._preview_outdated

                def setting():
                    if threading.current_thread() is user:
                        go.set()
                        s._jobs[-1].thread.join(0.3)
                    inner_outdated()
                s._preview_outdated = setting
                user.start()
            else:
                go.set()
            wait(s)
            if first:
                user.join(20)
            assert s.z_range == ((12, 20) if first else (5, 35)) and s.range_by_hand == bool(first), (first, s.z_range)
    finally:
        seg.segment, seg.fix_pieces = real, real_pieces


def test_last_export_is_of_the_model_shown():
    """The page only offers the last export's folder again after a Stop while its files are of the
    model as it now is: the same height, edits, fixes and choice of model."""
    s = _slab_session()
    current = lambda: s.info()["export_current"]  # noqa: E731
    changes = {"height": lambda: s.set_range(1, 19), "paint": lambda: s.paint("z", 10, [[20, 22]], 2, 2), "undo": s.undo,
               "fix": lambda: s.set_fix_keep({"bridged": 0}), "clear": s.clear_edits}
    assert not current()
    with tempfile.TemporaryDirectory() as tmp:
        s.export(tmp)
        wait(s)
        assert current()
        s.set_model("found")
        assert not current()
        s.set_model("fixed")
        assert current()
        for name, change in changes.items():
            change()
            assert not current(), name
            s.last_export_of = s._model_now()      # as if saved again
            assert current(), name


def test_stop_never_waits_for_whole_volume_work():
    """While the 3D preview puts the labels together to tell the bones apart, the lock that Stop
    needs is free. The split is of one moment: an edit made meanwhile is wholly out of it."""
    s = _slab_session()
    held = []

    class Watched(np.ndarray):          # notes each sum over the hand edits done with the lock held
        def __array_ufunc__(self, ufunc, method, *args, out=None, **kw):
            if self.size == s.scan.hu.size and s.lock._is_owned():
                held.append(ufunc.__name__)
            out = {} if out is None else {"out": tuple(np.asarray(v) for v in out)}
            return getattr(ufunc, method)(*(np.asarray(a) if isinstance(a, Watched) else a for a in args), **out, **kw)
    s.edits = s.edits.view(Watched)
    s._pieces_changed()
    s.preview(lambda parts: None)
    wait(s)
    assert s.pieces is not None and held == [], held
    # changed between the moment it is of and the split itself
    s._pieces_changed()
    split = s._split()
    s.edits[10, 8, 8] = 0
    assert split().at(10, 8, 8) and not s._split()().at(10, 8, 8)
    from ribprint.app import session as mod
    with hold(mod.pieceslib, "split_all") as h:
        s.preview(lambda parts: None)
        assert h.entered.wait(30)
        s.paint("z", 10, [[20, 22]], 2, 2)
        h.release()
        wait(s)
    assert s.pieces is None and "size_mm" not in s.preview_info       # not kept: it is of the model before


def test_stop_between_counting_discs_and_calcium():
    """The passes over the whole scan after the search itself notice Stop as well."""
    from ribprint import scan_io
    from scipy import ndimage
    shape = (12, 20, 20)
    s = Session()
    s.scan = scan_io.Scan(np.zeros(shape, np.float32), (1.0, 1.0, 1.0), (0, 0, 0))
    s.edits, s.z_range = np.full(shape, 255, np.uint8), (0, 12)
    none = np.zeros(shape, bool)
    m = {**{k: none for k in ("bone", "cartilage", "discs", "calcium", "metal")}, "fixes": np.zeros(shape, np.uint8),
         "metal_info": {}, "repairs": {"bone": []}, "loose_cartilage": [], "left_out": {}, "warnings": [], "chest_range": (0, 12)}
    real, s_real = seg.segment, seg.fix_pieces
    seg.segment, seg.fix_pieces = (lambda *a, **k: m), (lambda *a, **k: {})
    try:
        with hold(ndimage, "label") as h:
            s.find_tissues({"processing": "cpu"})
            assert h.entered.wait(20) and s.stop()
            h.release()
            threads_ended(s)
            assert h.calls == 1, h.calls            # the discs' count, and no further
        assert s.auto is None and s.extra == {}
    finally:
        seg.segment, seg.fix_pieces = real, s_real


def test_a_stopped_steps_record_is_closed():
    """Once Stop is pressed the step's record says nothing of work to come (no "waiting", no "this
    one starts by itself"), and progress reported at that very moment can't be written after it."""
    from ribprint.app import session as mod
    s = _slab_session()
    closed = {"busy": False, "stopped": True, "waiting": False, "can_stop": False, "progress": [None, ""]}

    def is_closed(record):
        assert {k: record[k] for k in closed} == closed, record
    said, own, pressers = [], s._own, []

    def find(scan, st, peek):
        def own_then_stop():
            s._own = own
            record = own()
            presser = threading.Thread(target=lambda: said.append(s.stop()))      # just as progress() is about to write
            pressers.append(presser)
            presser.start()
            presser.join(0.3)
            return record
        s._own = own_then_stop
        try:
            s.progress(0.5, "halfway")
        finally:
            s._own = own
            for presser in pressers:      # a step that has ended can't be stopped, so the press lands first
                presser.join(20)
    s._find = find
    s.find_tissues({})
    first = s.job
    threads_ended(s)
    assert said == [True]
    is_closed(first)
    # stopped while it waits for the one before
    go, at = threading.Event(), threading.Event()
    s._find = lambda scan, st, peek: (at.set(), go.wait(30))
    s.find_tissues({})
    assert at.wait(20) and s.stop()
    s.find_tissues({})
    while not s.job["waiting"]:
        time.sleep(0.01)
    assert s.job["progress"][1] == mod.WAITING and s.stop()
    is_closed(s.job)
    # ...and at the very moment it starts to say so
    class Told(dict):
        def press(self, now):
            if now:
                presser = threading.Thread(target=lambda: said.append(s.stop()))
                presser.start()
                presser.join(0.3)

        def __setitem__(self, k, v):
            self.press(k == "waiting" and v)
            super().__setitem__(k, v)

        def update(self, **kw):
            self.press(kw.get("waiting"))
            super().update(**kw)
    said.clear()
    s.find_tissues({})
    s.job = s._current.record = Told(s.job)
    while not said:
        time.sleep(0.01)
    time.sleep(0.2)
    assert said == [True]
    is_closed(s.job)
    go.set()
    threads_ended(s)
    is_closed(s.job)


def test_page_after_stop():
    """The page's own code after a Stop, run with Node.js against a stand-in for this server: it
    names the scan it shows, agrees with the app on height, fixes, size and what is out of date,
    and starts nothing by itself. See page_stop.js."""
    node = shutil.which("node")
    if not node:
        print("  (Node.js not installed: page checks after Stop skipped)")
        return
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run([node, os.path.join(here, "page_stop.js"), os.path.join(here, "..", "ribprint", "web", "app.js")],
                       capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert r.returncode == 0 and "page checks passed" in r.stdout, r.stdout + r.stderr
    print(" ", r.stdout.strip())


def test_gaps_and_marrow_are_told_the_same_everywhere():
    """People can take the lowest ribs, apart in the model, for an injury: the app, its 3D model page,
    viewer.html (every one, with nothing else to say too) and the README all say why they shouldn't. And
    all say the same about the model as found: walls are followed, the marrow space is colored in."""
    import re
    from pathlib import Path
    from ribprint import viewer
    from ribprint.app import session as mod
    root = Path(viewer.__file__).parent.parent
    text = {n: (root / n).read_text(encoding="utf-8") for n in
            ("README.md", "ribprint/web/app.js", "ribprint/web/app.html")}
    text["ribprint/web/app.js"] = re.sub(r'" \+\s*"', "", text["ribprint/web/app.js"])      # one text over many lines
    with tempfile.TemporaryDirectory() as tmp:
        viewer.build_viewer({}, os.path.join(tmp, "v.html"))
        text["viewer.html"] = Path(tmp, "v.html").read_text(encoding="utf-8")
    text = {n: " ".join(t.split()) for n, t in text.items()}
    why = viewer.GAP_NOTE.split(" A gap can also be real")[0]
    assert why.endswith("not a sign of an injury by itself.")
    for n, t in text.items():
        assert why in t, n
    for n, t in {**text, "session": mod.AS_FOUND_NOTE}.items():
        if n != "viewer.html":
            assert "followed on the scan, and the marrow space inside them is colored in by the program" in t, n
        assert "Seen on the scan, so in both" not in t and "the scan shows them, so" not in t, n
    # the filled-in spinal canal is never taken for the cord: the same words wherever it can be chosen or seen
    # (viewer.html and report.json: test_spinal_canal_is_its_own_part)
    not_the_cord = viewer.CANAL_NOTE[viewer.CANAL_NOTE.index("A CT can't tell"):]
    assert "isn't the shape of the cord" in not_the_cord and "can't show a bulging disc" in not_the_cord
    for n in ("README.md", "ribprint/web/app.html"):
        assert not_the_cord in text[n], n
    # what a search said about it stays under "Last search" (page_stop.js, which checks the words, has no real page)
    last_search = text["ribprint/web/app.html"].split('<div id="searchAdvice"')[1].split('id="gapWhy"')[0]
    assert '<p id="canalFacts" hidden>' in last_search


def test_page_enlarge():
    """The page's own code for "Enlarge" on a slice view, run with Node.js: the same spot is the
    same voxel in both sizes, and it is never left enlarged. Every color code is drawn on the
    slices, one the page doesn't know too. See page_enlarge.js."""
    node = shutil.which("node")
    if not node:
        print("  (Node.js not installed: enlarge checks skipped)")
        return
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run([node, os.path.join(here, "page_enlarge.js"), os.path.join(here, "..", "ribprint", "web", "app.js")],
                       capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert r.returncode == 0 and "enlarge checks passed" in r.stdout, r.stdout + r.stderr
    print(" ", r.stdout.strip())


def test_stop_while_reading_files():
    """Stop is noticed inside the file reader and between the slices whose headers are
    checked, and "except Exception" (carry on without this) never swallows it. The search's
    stand-in for scipy.ndimage changes nothing but notices Stop before each call."""
    import SimpleITK as sitk
    from ribprint import scan_io, stopping
    assert not issubclass(stopping.Stopped, Exception)

    class AfterChecks:          # a stop flag that goes up at its n-th look
        def __init__(self, n):
            self.left = n

        def is_set(self):
            self.left -= 1
            return self.left < 0

    def stops(flag, fn):
        try:
            with stopping.watch(flag):
                fn()
        except stopping.Stopped:
            stopping.check()            # outside the step nothing is stopped
            return True
        return False
    with tempfile.TemporaryDirectory() as tmp:
        _tiny_series(tmp, list(range(0, 40, 2)), "1.2.3.4")
        many = AfterChecks(10 ** 9)
        assert not stops(many, lambda: scan_io.load_scan(tmp))
        looks = 10 ** 9 - many.left
        assert looks > 20                           # at every slice's header
        for n in range(looks):
            assert stops(AfterChecks(n), lambda: scan_io.load_scan(tmp)), n
        f = os.path.join(tmp, "a.nrrd")
        sitk.WriteImage(sitk.GetImageFromArray(np.zeros((40, 64, 64), np.int16)), f, useCompression=True)

        def pressed(done):
            raise stopping.Stopped()
        assert stops(threading.Event(), lambda: scan_io.load_scan(f, progress=pressed))
    vol = np.random.default_rng(3).normal(0, 100, (12, 14, 16)).astype(np.float32)
    up = threading.Event()
    up.set()
    for name, args in (("gaussian_filter", (vol, 1.2)), ("label", (vol > 90,)), ("binary_erosion", (vol < 90,)),
                       ("distance_transform_edt", (vol < 90,)), ("find_objects", (ndi.label(vol > 90)[0],))):
        a, b = getattr(ndi, name)(*args), getattr(stopping.ndi, name)(*args)
        for p, q in zip(*((v if isinstance(v, (tuple, list)) else (v,)) for v in (a, b))):
            assert np.array_equal(p, q) and type(p) is type(q), name
        assert stops(up, lambda: getattr(stopping.ndi, name)(*args)), name


def test_slab_masks_match_whole_volume():
    from ribprint.app.session import _material_masks, NO_EDIT
    from ribprint.mesh import _padded_float
    # Odd axes and multiple slabs, including a cropped start and thin features.
    auto = np.zeros((39, 513, 515), np.uint8)
    auto[:, 40:90, 40:100] = 1
    auto[16:19, 30:60, 90:190] = 2
    auto[:, 220, 5:310] = 3
    auto[17, 12, 35] = 4
    auto[5:30, 90:101, 41:77] = 7                      # the spinal canal, against the bone
    edits = np.full_like(auto, NO_EDIT)
    edits[16:20, 50, 50] = 0
    edits[33, 90, 101] = 5
    auto, edits = auto[1:-1], edits[1:-1]
    merged = np.where(edits != NO_EDIT, edits, auto)
    for factor in (1, 2):
        lab = merged if factor == 1 else _halve(merged)
        masks = _material_masks(auto, edits, factor)
        assert np.array_equal(masks["bone"], lab == 1)
        assert np.array_equal(masks["cartilage"], lab == 2) and np.array_equal(masks["discs"], lab == 3)
        assert np.array_equal(masks["calcium"], lab == 4)
        assert np.array_equal(masks["metal"], lab == 5)
        assert masks["canal"].any() and np.array_equal(masks["canal"], lab == 7)
        # filling the canal in changes no tissue
        without = _material_masks(np.where(auto == 7, 0, auto).astype(np.uint8), edits, factor)
        assert not without["canal"].any()
        assert all(np.array_equal(masks[k], without[k]) for k in masks if k != "canal")
        sub = masks["bone"][:, ::2, 1::2]
        assert np.array_equal(_padded_float(sub), np.pad(sub.astype(np.float32), 1))


def test_preview_keeps_true_thickness():
    """The quick preview halves big scans. Ribs must keep their real thickness there
    (filling a coarse voxel when any fine voxel was bone made them ~1.3 mm fatter),
    while walls and cartilage too thin for the coarse grid must still show."""
    z, y, x = np.mgrid[:48, :48, :48]
    d = 0.6 * y + 0.8 * x - 0.15 * z - 30.3        # across a slab tilted like a rib (not on the grid)
    lab = np.zeros((48, 48, 48), np.uint8)
    lab[(abs(d) <= 2.5) & (z > 3) & (z < 44)] = 1       # bone 5 voxels thick
    lab[(abs(d - 10) <= 0.5) & (z > 3) & (z < 44)] = 1  # a tilted wall one voxel thick
    lab[(abs(d + 10) <= 0.5) & (z > 3) & (z < 44)] = 2  # thin cartilage
    lab[24, 30, 5] = 4                                   # one voxel of calcium
    h = _halve(lab)
    slab = (abs(d) <= 6)[::2, ::2, ::2]
    ratio = (h[slab] == 1).sum() * 8 / (lab[abs(d) <= 6] == 1).sum()
    assert 0.95 < ratio < 1.1, ratio                   # was 1.31 when any voxel counted
    for part, at in ((1, 10), (2, -10)):              # thin parts still show, without holes
        near = (abs(d - at) <= 1.5)[::2, ::2, ::2]
        rows = (h == part) & near
        assert rows.any(axis=(1, 2))[3:21].all()
        n = ndi.label(rows, np.ones((3, 3, 3)))[1]
        assert n == 1, n
    assert (h == 4).sum() == 1


def test_list_series_skips_unreadable_header():
    """One series whose header can't be read (a damaged file on the CD) must not
    stop the other scans from being listed."""
    from unittest.mock import patch
    import pydicom
    from pydicom.errors import InvalidDicomError
    from ribprint import scan_io
    from ribprint.app import selftest
    vol = selftest.fake_chest()
    with tempfile.TemporaryDirectory() as tmp:
        good, bad = os.path.join(tmp, "good"), os.path.join(tmp, "bad")
        selftest.write_dicom(vol, good)
        selftest.write_dicom(vol, bad)
        real = pydicom.dcmread

        def flaky(fp, *a, **k):
            if os.path.normpath(bad) in os.path.normpath(str(fp)):
                raise InvalidDicomError("damaged header")
            return real(fp, *a, **k)
        with patch("pydicom.dcmread", side_effect=flaky):
            series = scan_io.list_series(tmp)
        assert len(series) == 1 and os.path.normpath(series[0]["folder"]) == os.path.normpath(good)


def test_empty_preview_says_so():
    """With nothing left to draw (everything deleted or outside the height range), the
    preview must fail with a plain message and hand over no model, never an empty
    view that looks finished. The face lookup copes with no parts too."""
    from ribprint import scan_io
    from ribprint.app.session import NO_EDIT
    s = Session()
    s.scan = scan_io.Scan(hu=np.zeros((20, 20, 20), np.float32), spacing=(1.0, 1.0, 1.0), origin=(0, 0, 0))
    s.auto = np.zeros((20, 20, 20), np.uint8)
    s.auto[2, 10, 10] = 1                    # bone only below the chosen height range
    s.edits = np.full(s.auto.shape, NO_EDIT, np.uint8)
    s.z_range = (5, 20)
    s.preview_info = {"gen": 5, "names": ["old"], "ml": [1.0]}
    got = []
    s.preview(got.append)
    while s.job["busy"]:
        time.sleep(0.05)
    assert "Nothing left to show in 3D" in (s.job["error"] or ""), s.job
    assert got == [[]] and s.preview_info == {}
    assert s._face_pieces({}, {}, object(), s.z_range) is None
    # exporting nothing fails plainly, before any folder is made
    with tempfile.TemporaryDirectory() as tmp:
        s.export(tmp)
        while s.job["busy"]:
            time.sleep(0.05)
        assert "Nothing left to export" in s.job["error"] and "result" not in s.job
        assert not os.listdir(tmp)


def test_slice_shows_edits_without_copying_the_scan():
    """Showing a slice merges the hand edits of that slice only: building the labels
    of the whole scan for every slice shown can take hundreds of MB per view."""
    from ribprint import scan_io
    from ribprint.app.session import NO_EDIT
    s = Session()
    shape = (8, 10, 12)
    s.scan = scan_io.Scan(np.zeros(shape, np.float32), (2, 1, 0.7), (0, 0, 0))
    s.auto = np.ones(shape, np.uint8)
    s.edits = np.full(shape, NO_EDIT, np.uint8)
    s.edits[2, 3, 4] = 0
    s.edits[2:5, 3:6, 5:8] = 2
    expected = s.labels()

    def whole_scan():
        raise AssertionError("a slice built the labels of the whole scan")
    s.labels = whole_scan
    for axis, i, view in (("z", 2, expected[2]), ("y", 3, expected[::-1, 3, :]), ("x", 4, expected[::-1, :, 4])):
        assert s.slice_bytes(axis, i)[12 + view.size:] == view.tobytes()


def test_faint_overlay_is_display_only():
    from ribprint import scan_io
    from ribprint.app.session import NO_EDIT, FAINT_SHOWN, FIX_SHOWN
    s = Session()
    hu = np.array([[[70, 75, 80, 50, 60, 40]]], np.float32)
    s.scan = scan_io.Scan(hu, (1, 1, 1), (0, 0, 0))
    s.settings = seg.Settings(cart_lo_hu=75)
    s.auto = np.array([[[2, 2, 2, 2, 1, 1]]], np.uint8)
    s.edits = np.full(hu.shape, NO_EDIT, np.uint8)
    s.edits[0, 0, 3] = 2
    s.fixes = np.zeros_like(s.auto)
    s.fixes[0, 0, 5] = seg.FIX_BRIDGED
    before = s.slice_bytes("z", 0)
    assert list(s.slice_bytes("z", 0, faint=True)[-6:]) == [FAINT_SHOWN, 2, 2, 2, 1, 1]
    assert s.slice_bytes("z", 0, faint=True, fixes=True)[-1] == FIX_SHOWN + seg.FIX_BRIDGED
    assert s.slice_bytes("z", 0) == before and s.labels().tobytes() == before[-6:]


def test_cut_cartilage_is_said_and_shown():
    """Where the search left cartilage out at a dark spot, and where it was not sure: listed with place and size, only in the slices kept, counted in the log without places, told at the crosshairs, colored on the slices when asked, and in report.json.
    None of it is in the model or the print files."""
    from ribprint import scan_io
    from ribprint.app.session import NO_EDIT, CUT_SHOWN, UNSURE_SHOWN
    shape = (20, 24, 40)
    hu = np.full(shape, 50, np.float32)
    bone, cart = np.zeros((2, *shape), bool)
    bone[5:15, 8:18, 2:10], cart[5:15, 8:18, 10:36] = True, True
    cut, unsure = np.zeros((2, *shape), bool)
    cut[5:15, 8:18, 20:22], unsure[5:15, 8:12, 30] = True, True
    cart &= ~cut
    cut_vox, unsure_vox = np.argwhere(cut), np.argwhere(unsure)
    none = np.zeros(shape, bool)
    found = {"bone": bone, "cartilage": cart, "discs": none, "calcium": none, "metal": none, "fixes": np.zeros(shape, np.uint8),
             "metal_info": {}, "loose_cartilage": [], "left_out": {}, "warnings": [], "chest_range": (0, 20),
             "repairs": {"bone": [], "cartilage_cut": seg.dark_places(cut_vox, (1, 1, 1))}, "cut_voxels": cut_vox,
             "unsure_voxels": unsure_vox, "cartilage_dark_not_cut": seg.dark_places(unsure_vox, (1, 1, 1))}
    got = {}
    real = seg.segment
    for said in (True, False):
        s = Session()
        s.scan = scan_io.Scan(hu, (1, 1, 1), (0, 0, 0))
        s.edits = np.full(shape, NO_EDIT, np.uint8)
        s.z_range = (0, 20)
        seg.segment = lambda *a, **k: {k: v for k, v in found.items() if said or k not in ("cut_voxels", "unsure_voxels")}
        try:
            s.find_tissues({}); wait(s)
        finally:
            seg.segment = real
        plain, shown = (np.frombuffer(s.slice_bytes(a, i, fixes=f), np.uint8)[12:] for f in (False, True) for a, i in (("y", 10),)) if said else (None, None)
        if said:
            told = s.info()["extra"]
            place = told["cartilage_cuts"]
            assert len(place) == 1 and place[0]["ml"] == 0.2 and cut[tuple(place[0]["at_voxel"])] and 14 < place[0]["size_mm"] < 15, place
            assert len(told["cartilage_dark_not_cut"]) == 1 and "Some may be sound cartilage" in told["cartilage_cuts_note"]
            assert s.extra["gaps_repaired"] == {"bone": 0}
            n = 20 * 40
            assert (plain[:n] == shown[:n]).all()                      # the gray picture is the same
            a, b = plain[n:].reshape(20, 40), shown[n:].reshape(20, 40)
            want = np.where(cut[::-1, 10], CUT_SHOWN, np.where(unsure[::-1, 10], UNSURE_SHOWN, a))
            assert (b == want).all() and (a[::-1] == s.labels()[:, 10]).all() and not (a == CUT_SHOWN).any()
            for axis, i, view in (("z", 7, cut[7]), ("x", 20, cut[::-1, :, 20])):
                b = np.frombuffer(s.slice_bytes(axis, i, fixes=True), np.uint8)[12 + view.size:].reshape(view.shape)
                assert ((b == CUT_SHOWN) == view).all(), axis
            assert "left out cartilage" in s.inspect_voxel(7, 10, 20)["dark"] and "as found" in s.inspect_voxel(7, 10, 30)["dark"]
            assert s.inspect_voxel(7, 10, 25)["dark"] is None
            s.paint("y", 10, [[20, 10]], 1.0, 2)                       # painted by hand: shown as painted
            b = np.frombuffer(s.slice_bytes("y", 10, fixes=True), np.uint8)[12 + n:].reshape(20, 40)
            assert b[10, 20] == 2
            s.undo()
            # edited by hand since: no longer listed, at the crosshairs or in the files. Undone: listed again
            first = s.info()["extra"]
            for z in range(5, 15):
                s.paint("z", z, [[20.5, 12.5]], 9.0, 2)
            s.paint("z", 9, [[30, 9]], 0.4, 0)
            told = s.info()["extra"]
            assert s.dark_spots() == {k: told[k] for k in s.dark_spots()} and len(s.dark_spots()) == 3
            assert told["cartilage_cuts"] == [] and [p["ml"] for p in told["cartilage_dark_not_cut"]] != [0.04], told
            assert s.inspect_voxel(9, 10, 20)["dark"] is None and s.inspect_voxel(9, 9, 30)["dark"] is None
            with tempfile.TemporaryDirectory() as tmp:
                s.export(tmp, "edited", scale=0.5)
                wait(s)
                rep = json.load(open(os.path.join(s.job["result"]["folder"], "report.json")))
                assert all(rep[k] == told[k] for k in told if k.startswith("cartilage_")), rep
            for _ in range(11):
                s.undo()
            again = s.info()["extra"]
            assert again == first and again["cartilage_cuts"] == place and "left out" in s.inspect_voxel(9, 10, 20)["dark"]
            s.paint("z", 9, [[30, 9]], 0.4, 0)
            assert s.info()["extra"] != first
            s.clear_edits()
            assert s.info()["extra"] == first
        with tempfile.TemporaryDirectory() as tmp:
            s.export(tmp, "cut test", scale=0.5)
            wait(s)
            out = s.job["result"]["folder"]
            rep = json.load(open(os.path.join(out, "report.json")))
            # (the note is there with nothing to list too: gaps can be hidden where nothing is marked)
            assert rep["cartilage_cuts"] == (place if said else []) and rep["cartilage_cuts_note"] == seg.CUT_NOTE
            if said:
                # another height: only what is in the slices kept is listed, with its size in them, in the summary and in the files
                for (lo, hi), ml, doubt in (((11, 15), 0.08, 0.016), ((15, 20), None, None), ((0, 20), 0.2, 0.04)):
                    s.set_range(lo, hi)
                    told = s.info()["extra"]
                    for what, size in (("cartilage_cuts", ml), ("cartilage_dark_not_cut", doubt)):
                        assert [p["ml"] for p in told[what]] == ([size] if size else []), (lo, hi, what, told[what])
                        assert all(lo <= p["at_voxel"][0] < hi for p in told[what]), told[what]
                    if lo == 11:
                        s.export(tmp, "kept", scale=0.5)
                        wait(s)
                        kept = json.load(open(os.path.join(s.job["result"]["folder"], "report.json")))
                        assert kept["slices_kept"] == [11, 15] and all(kept[k] == told[k] for k in told if k.startswith("cartilage_"))
            got[said] = {f: open(os.path.join(out, f), "rb").read() for f in os.listdir(out) if f.endswith(".stl")}
    assert got[True] and got[True] == got[False]                       # showing it changes no print file


def test_find_tissues_ignores_removed_controls():
    """An old page can still send zeroes that would switch off faint cartilage recovery."""
    from ribprint import scan_io

    s = Session()
    s.scan = scan_io.Scan(np.zeros((8, 8, 8), np.float32), (1.0, 1.0, 1.0), (0, 0, 0))
    seen = []
    s._find = lambda scan, st, peek: seen.append(st)
    s.find_tissues({"bridge_cart_mm": 0, "bridge_cart_hu": 40, "cart_break_mm": 0,
                    "cart_faint_min_hu": 0, "cage_inset_mm": 0, "detail_cartilage": True, "join_cart_gaps": True,
                    "cart_lo_hu": 90, "auto_cart_noise": False, "processing": "cpu"})
    wait(s)
    assert seen == [seg.Settings(cart_lo_hu=90, auto_cart_noise=False)]


def test_cartilage_noise_controls():
    from unittest.mock import patch
    from ribprint.app import selftest
    from ribprint import scan_io

    s = Session()
    raw = selftest.fake_chest()
    s.scan = scan_io.Scan(raw.copy(), selftest.SPACING, (0, 0, 0))
    s.edits = np.full(raw.shape, 255, np.uint8)
    s.z_range = (0, len(raw))
    # Force the decision at the measurement boundary on a small scan.
    with patch.object(seg, "estimate_noise", return_value=seg.GRAINY_HU + 1):
        for auto in (True, False):
            s.find_tissues({"auto_cart_noise": auto, "cart_lo_hu": 90, "processing": "cpu"})
            wait(s)
            info = s.info()
            assert info["settings"]["cart_lo_hu"] == 90
            assert info["settings"]["auto_cart_noise"] == auto
            x = info["extra"]
            assert x["grain_hu"] == seg.GRAINY_HU + 1 and x["cartilage_search"]["grainy"]
            assert x["cartilage_search"]["noise_compensated"] == auto
            assert (x["cartilage_search"]["noise_smoothing_mm"] > 0) == auto
            assert any("compensation" in w for w in x["warnings"]) == auto
            assert np.array_equal(raw, s.scan.hu)
    with patch.object(seg, "estimate_noise", return_value=float("nan")):
        m = seg.segment(raw, selftest.SPACING, seg.Settings(find_discs=False))
        assert m["grain_hu"] is None and not m["cartilage_search"]["noise_compensated"]


def test_old_model_not_served_after_opening_another_scan():
    """After opening a new scan (or finding tissues again), reloading the page must not
    bring back the last scan's 3D model."""
    import json
    import urllib.request
    from ribprint.app import selftest
    from ribprint.app.server import App, start
    app = App()
    httpd, url = start(app, 0)
    base = url.split("/?")[0]

    def call(path, body=None):
        req = urllib.request.Request(base + path, headers={"X-Ribprint-Key": app.token},
                                     data=None if body is None else json.dumps(body).encode())
        return json.loads(urllib.request.urlopen(req, timeout=30).read())
    try:
        with tempfile.TemporaryDirectory() as tmp:
            selftest.write_dicom(selftest.fake_chest(), tmp)
            app.preview_parts = [{"name": "bone", "data": "old scan"}]
            app.session.preview_info = {"gen": 3, "names": ["old"], "ml": [9.0]}
            call("/api/open", {"folder": tmp})
            wait(app.session)
            r = call("/api/preview")
            assert r["parts"] == [] and "names" not in r and r["current"] is False, r
            app.preview_parts = [{"name": "bone", "data": "old model"}]
            call("/api/find", {"settings": {}})
            assert call("/api/preview")["parts"] == []
            wait(app.session)
            assert call("/api/quit", {})["ok"] and app.quitting.wait(2)
    finally:
        httpd.shutdown()


def test_gaps_are_listed_and_never_drawn():
    """Gaps are never drawn into the 3D preview or the print files, in either model, but
    no repair is silent: report.json lists every gap left open and every bone join. The
    preview's print size is the export's, and it knows when the model has changed."""
    import json
    import zipfile
    from ribprint import scan_io
    from ribprint.app.session import NO_EDIT
    s = Session()
    s.scan = scan_io.Scan(hu=np.zeros((40, 40, 60), np.float32), spacing=(1.0, 1.0, 1.0), origin=(0, 0, 0))
    s.auto = np.zeros((40, 40, 60), np.uint8)
    s.auto[10:30, 10:30, 5:20] = 1                     # a block of bone
    s.auto[15:25, 15:25, 26:50] = 2                    # cartilage, 6 voxels away
    s.edits = np.full(s.auto.shape, NO_EDIT, np.uint8)
    s.z_range, s.settings = (0, 40), seg.Settings()
    gap = {"gap_mm": 6.0, "to": "bone", "from_voxel": [20, 20, 26], "to_voxel": [20, 20, 20]}
    bone_join = {"gap_mm": 4.0, "to": "bone", "from_voxel": [20, 20, 5], "to_voxel": [20, 26, 5]}
    s.extra = {"cartilage_gaps_open": [gap], "bone_joins": [bone_join]}
    for s.model in ("found", "fixed"):
        got = []
        s.preview(got.append)
        wait(s)
        assert {p["name"] for p in got[0]} == {"bone", "cartilage"}
    with tempfile.TemporaryDirectory() as tmp:
        s.export(tmp, "gaps test", scale=0.5)
        wait(s)
        out = s.job["result"]["folder"]
        files = os.listdir(out)
        assert not any("join" in f or "gap" in f for f in files), files
        with zipfile.ZipFile(os.path.join(out, "print_model.3mf")) as z:
            model = b"".join(z.read(n) for n in z.namelist())
        assert b"check here" not in model and b"joined across" not in model.lower()
        rep = json.load(open(os.path.join(out, "report.json")))
        assert rep["cartilage_gaps_open"] == [gap] and rep["bone_joins"] == [bone_join]
        # the print size, at the scale chosen, as the preview showed it at life size
        size = np.array(rep["assembly_size_mm"])
        assert np.allclose(size * 2, s.preview_info["size_mm"])
        assert np.allclose(size, [22.5, 10, 10], atol=0.6), size
        assert s.job["result"]["size_mm"] == rep["assembly_size_mm"]
        # the one-color file is the outside of the model: no doubled walls inside it, and
        # the real gap between the bone and the cartilage stays open
        import trimesh
        one = trimesh.load(os.path.join(out, "all_parts.stl"))
        assert one.is_watertight and one.body_count == 2
        assert "2 separate pieces" in s.job["result"]["print_warnings"][0], s.job["result"]["print_warnings"]
    # the preview knows when the model has changed since it was built, so the page shows it
    # as out of date (and drops its print size) instead of showing it as the model
    assert "size_mm" in s.preview_info
    s.set_range(0, 40)
    assert "size_mm" not in s.preview_info
    s.preview(got.append)
    wait(s)
    assert "size_mm" in s.preview_info
    # ...also when the change comes while the preview is being built (say the height sliders moved)
    from ribprint.app import session as session_module
    real = session_module.meshlib.tissue_meshes

    def changed_midway(*a, **k):
        s.set_range(0, 39)
        return real(*a, **k)
    session_module.meshlib.tissue_meshes = changed_midway
    try:
        s.preview(got.append)
        wait(s)
    finally:
        session_module.meshlib.tissue_meshes = real
    assert not s.job["error"] and "names" in s.preview_info and "size_mm" not in s.preview_info


def test_metal_is_its_own_part():
    """Metal (label 5) is its own part everywhere: the 3D preview (where the Metal button
    only hides it from view), a click deletes one metal piece and nothing else, and the
    export saves metal.stl and a 4th, gray part in the 3MF. The quick preview keeps a
    wire one voxel thin."""
    import zipfile
    from ribprint import scan_io
    from ribprint.app.session import NO_EDIT
    s = Session()
    s.scan = scan_io.Scan(hu=np.zeros((40, 40, 60), np.float32), spacing=(1.0, 1.0, 1.0), origin=(0, 0, 0))
    s.auto = np.zeros((40, 40, 60), np.uint8)
    s.auto[10:30, 10:30, 5:25] = 1                     # a block of bone (a vertebra)...
    s.auto[18:22, 18:22, 2:20] = 5                     # ...with a screw in it, its head sticking out
    s.auto[15:25, 15:25, 32:50] = 2                    # cartilage
    s.edits = np.full(s.auto.shape, NO_EDIT, np.uint8)
    s.z_range, s.settings = (0, 40), seg.Settings()
    s.extra = {"metal": {"pieces": 1, "ml": 0.29}}
    got = []
    s.preview(got.append)
    wait(s)
    parts = {p["name"]: p for p in got[0]}
    assert set(parts) == {"bone", "cartilage", "metal"} and "ids" in parts["metal"], set(parts)
    assert parts["metal"]["slot"] == 4 and parts["metal"]["color"] == "#7D8794"
    with tempfile.TemporaryDirectory() as tmp:
        s.export(tmp, "metal test")
        wait(s)
        out = s.job["result"]["folder"]
        rep = json.load(open(os.path.join(out, "report.json")))
        assert "metal.stl" in os.listdir(out) and rep["parts"]["metal"]["watertight"]
        assert rep["print_3mf"]["parts"] == ["bone", "cartilage", "metal"]
        assert abs(rep["parts"]["metal"]["volume_ml"] - 0.288) < 0.05
        assert "PEEK" in rep["metal_note"]
        with zipfile.ZipFile(os.path.join(out, "print_model.3mf")) as z:
            cfg = z.read("Metadata/model_settings.config").decode()
        assert 'value="Metal (screws, plates, wires)"' in cfg and 'key="extruder" value="4"' in cfg
        html = open(os.path.join(out, "viewer.html"), encoding="utf-8").read()
        assert "metal gray" in html and "plastic implants" in html
    # a click on the screw deletes the screw only, and says what it was
    pc = s.ensure_pieces()
    r = s.delete_piece(pc.at(20, 20, 3), s.pieces_gen, force=True)
    assert r["deleted"] == 4 * 4 * 18 and r["label"] == "metal", r
    lab = s.labels()
    assert not (lab == 5).any() and (lab == 1).sum() == 20 * 20 * 20 - 4 * 4 * 15
    # the quick preview keeps a one-voxel wire, as metal, even through bone
    big = np.zeros((20, 20, 20), np.uint8)
    big[4:16, 4:16, 4:16] = 1
    big[:, 9, 9] = 5
    h = _halve(big)
    assert (h == 5).any(axis=(1, 2)).all()


def spine_with_canal():
    """Labels of a made-up spine with ribs. Its canal runs all the way up, filled in (7), with a disc (3) in
    front of it and a nerve opening beside it that stays open. Voxels of 2.5 x 2 x 2 mm."""
    lab = np.zeros((40, 70, 60), np.uint8)
    lab[2:38, 26:52, 20:40] = 1
    lab[2:38, 38:46, 26:34] = 7
    lab[18:21, 26:38, 20:40] = 3
    lab[18:21, 40:44, 34:40] = 0
    for z in (5, 13, 24, 32):
        lab[z:z + 3, 40:44, 2:20] = lab[z:z + 3, 40:44, 40:58] = 1
    return lab, (2.5, 2.0, 2.0)


def test_spinal_canal_is_its_own_part():
    """The spinal canal, filled in (label 7), and the discs are parts of their own, on the cartilage's filament.
    The canal is flush with the bone and discs round it: no open way up is left for a slicer to build supports
    in. It changes no other part, says what it can't show, and goes and comes back with a click, by itself."""
    import trimesh
    import zipfile
    from ribprint import mesh as meshlib, scan_io, viewer
    from ribprint.app.session import NO_EDIT
    lab, spacing = spine_with_canal()
    canal = lab == 7
    s = Session()
    s.scan = scan_io.Scan(hu=np.zeros(lab.shape, np.float32), spacing=spacing, origin=(0, 0, 0))
    s.auto = lab.copy()
    s.edits = np.full(lab.shape, NO_EDIT, np.uint8)
    s.z_range, s.settings = (0, 40), seg.Settings()
    s.extra = {"canal": {"found": True, "ml": 23.0, "from_mm": 5.0, "to_mm": 95.0, "words": "for the page",
                         "missing": [{"from_mm": 95.0, "to_mm": 100.0, "text": "not seen"}]}}
    # the surfaces: not one point of another part moves for the canal, and where it touches the spine or a disc
    # they are the same points
    masks, _ = s._masks()
    raw, without = meshlib.tissue_meshes(masks, spacing), meshlib.tissue_meshes({**masks, "canal": None}, spacing)
    assert {k for k, m in raw.items() if m is not None} == {"bone", "spine", "discs", "spinal_canal"}
    assert "spinal_canal" not in without and all(
        (raw[k].vertices == without[k].vertices).all() and (raw[k].faces == without[k].faces).all() for k in ("bone", "spine", "discs"))
    points = {k: set(map(tuple, m.vertices.tolist())) for k, m in raw.items() if m is not None}
    mm = raw["spinal_canal"].vertices
    side = (mm[:, 2] > 8) & (mm[:, 2] < 90) & ((mm[:, 0] < 64) | (abs(mm[:, 2] - 47.5) > 8))    # not at the ends or the opening
    assert side.sum() > 900 and all(tuple(v) in points["spine"] | points["discs"] for v in mm[side].tolist())
    assert raw["spinal_canal"].is_watertight and abs(raw["spinal_canal"].volume / 1000 - canal.sum() * 0.01) < 2
    # with no back wall (as after surgery) it runs straight on over the gap: not drawn in, no bulge
    lab2 = lab.copy()
    lab2[8:30, 46:, 26:34][lab2[8:30, 46:, 26:34] == 1] = 0
    wide = meshlib.tissue_meshes({**masks, "bone": lab2 == 1}, spacing)["spinal_canal"]
    back = wide.vertices[(abs(wide.vertices[:, 0] - 59) < 4) & (abs(wide.vertices[:, 2] - 47.5) < 20)][:, 1].max()
    assert wide.is_watertight and abs(back - 91) < 0.5, back
    assert abs(wide.volume / raw["spinal_canal"].volume - 1) < 0.03, (wide.volume, raw["spinal_canal"].volume)

    got = []
    s.preview(got.append)
    wait(s)
    parts = {p["name"]: p for p in got[0]}
    assert set(parts) == {"bone", "spine", "discs", "spinal_canal"} and "ids" in parts["spinal_canal"], set(parts)
    assert parts["spinal_canal"]["slot"] == parts["discs"]["slot"] == viewer.SLOTS["cartilage"] == 2
    assert len({viewer.PART_STYLE[k][1] for k in ("bone", "cartilage", "discs", "spinal_canal", "calcium", "metal")}) == 6

    def saved(tmp):
        s.export(tmp, "canal test")
        wait(s)
        out = s.job["result"]["folder"]
        # up the middle of the canal, in the print's own millimeters: solid, or an open way up?
        one = trimesh.load(os.path.join(out, "all_parts.stl"))
        solid = [meshlib._inside(np.array([0.0, 6.0, z]), one.triangles) for z in range(4, 90, 5)]
        return out, json.load(open(os.path.join(out, "report.json"))), solid
    with tempfile.TemporaryDirectory() as tmp:
        out, rep, solid = saved(tmp)
        assert all(solid) and rep["single_colour"]["pieces"] == 1, solid
        assert rep["print_3mf"]["parts"] == list(rep["parts"]) == ["bone", "spine", "discs", "spinal_canal"]
        assert {"spinal_canal.stl", "discs.stl"} <= set(os.listdir(out))
        assert all(rep["parts"][k]["watertight"] for k in ("discs", "spinal_canal"))
        assert rep["canal_note"] == viewer.CANAL_NOTE and "isn't the shape of the cord" in viewer.CANAL_NOTE
        page = open(os.path.join(out, "viewer.html"), encoding="utf-8").read()
        assert viewer.CANAL_NOTE in page and "discs and the spinal canal translucent yellow" in page
        # the report tells what was found from what is in these files. Where they leave the canal open is said in both:
        # not of a height that isn't in them, no more once it is painted in by hand, and also where it was erased.
        # A loose bit of it isn't printed, isn't counted, and is said
        assert rep["canal"]["search"]["missing"] and "words" not in rep["canal"]["search"]

        def holds(ml, a, b, *left_open, note=""):
            out, rep, _ = saved(tmp)
            here, page = rep["canal"]["in_these_files"], open(os.path.join(out, "viewer.html"), encoding="utf-8").read()
            assert here == {"ml": ml, "from_mm": a, "to_mm": b, "left_open": [{"from_mm": x, "to_mm": y} for x, y in left_open]}, here
            said = " and ".join(f"{math.floor(x)}-{math.ceil(y)}" for x, y in left_open)
            assert (f"The spinal canal is left open at {said} mm from the bottom of the scan, so" in page) if said else "left open at" not in page
            assert ("Very small loose pieces" in page) == bool(note) and note in page
        holds(23.04, 5.0, 95.0, (95.0, 100.0))
        s.z_range = (10, 30)
        holds(12.8, 25.0, 75.0)
        s.z_range = (0, 40)
        assert s.paint("z", 38, [[30, 42]], 6, 7, depth=3)
        painted = np.count_nonzero(s.labels() == 7) * 0.01
        holds(round(painted, 2), 5.0, 100.0)
        assert s.undo()
        s.edits[20:23][lab[20:23] == 7] = 0
        holds(round(23.04 - 3 * 0.64, 2), 5.0, 95.0, (50.0, 57.5), (95.0, 100.0))
        s.edits[:] = NO_EDIT
        s.edits[0:2, 60:62, 10:12] = 7
        holds(23.04, 5.0, 95.0, (95.0, 100.0), note="1 of spinal canal (the largest 0.08 ml)")
        s.edits[:] = NO_EDIT
        s._pieces_changed()
        with zipfile.ZipFile(os.path.join(out, "print_model.3mf")) as z:
            cfg = z.read("Metadata/model_settings.config").decode()
        assert re.search(r'value="Spinal canal \(filled in\)"/>\s*<metadata key="extruder" value="2"', cfg), cfg
        # a click takes the canal and nothing else, after asking; Undo brings it back
        r = s.delete_blob("z", 10, 30, 42)
        assert r.get("needs_confirm") and r["label"] == "spinal canal", r
        r = s.delete_blob("z", 10, 30, 42, force=True)
        assert r["deleted"] == canal.sum() and (s.labels() == np.where(canal, 0, lab)).all(), r
        out, rep2, solid = saved(tmp)
        assert not any(solid) and "canal_note" not in rep2 and "spinal_canal" not in rep2["parts"], solid
        assert rep2["canal"]["in_these_files"] == {"ml": 0.0, "left_open": [{"from_mm": 5.0, "to_mm": 100.0}]}, rep2["canal"]
        page = open(os.path.join(out, "viewer.html"), encoding="utf-8").read()
        assert rep2["canal"]["search"]["ml"] == 23.0 and viewer.CANAL_NOTE not in page and "left open at 5-100 mm" in page
        for k in ("bone", "spine", "discs"):       # the same parts with the canal and without
            a, b = rep["parts"][k], rep2["parts"][k]
            assert {x: a[x] for x in a if x != "file_kb"} == {x: b[x] for x in b if x != "file_kb"}, (k, a, b)
    assert s.undo() and (s.labels() == lab).all()
    assert s.paint("z", 19, [[37, 42]], 2, 7) and s.labels()[19, 42, 37] == 7
    assert s.history[-1]["action"] == "painted spinal canal" and s.undo()
    # as found, the fixes in the bone round the canal are hidden: they aren't deleted with it
    s.auto_fixed, s.fixes = lab, np.zeros(lab.shape, np.uint8)
    s.fixes[4:36, 34:38, 24:36] = seg.FIX_FILLED
    s.fixes[lab != 1] = 0
    s.auto = s._model_labels()
    s._pieces_changed()
    assert s.model == "found" and (s.labels() == 1).sum() < (lab == 1).sum()
    assert s.delete_blob("z", 10, 30, 42, force=True)["deleted"] == canal.sum()
    s.set_model("fixed")
    assert (s.labels() == np.where(canal, 0, lab)).all()
    # the quick preview halves big scans: every tissue stays as it is, with no slit round the canal
    for shift in ((0, 0, 0), (1, 1, 1), (0, 1, 0), (1, 0, 1)):
        odd = np.roll(lab, shift, (0, 1, 2))
        h, h0 = _halve(odd), _halve(np.where(odd == 7, 0, odd).astype(np.uint8))
        assert (h[h != 7] == h0[h != 7]).all() and not h0[h == 7].any() and (h == 7).any()
        assert all((ndi.binary_fill_holes(row > 0) == (row > 0)).all() for row in h[2:8]), shift


def test_canal_never_covers_or_loses_anything():
    """What the canal goes round keeps its place, however small; a thin strip of it, left by an edit or by a bone
    deleted beside it, isn't smoothed away; and a loose bit is in both prints, or in neither and said."""
    from ribprint import mesh as meshlib
    none = np.zeros((60, 40, 40), bool)

    def made(canal, **others):
        masks = {**dict.fromkeys(("bone", "cartilage", "discs", "calcium", "metal"), none), **others, "canal": canal}
        return meshlib.print_meshes(masks, (1.0, 1.0, 1.0))
    canal = none.copy()
    canal[5:55, 10:22, 10:22] = True
    for kind in ("calcium", "metal", "bone", "cartilage"):        # 0.064 ml, in the middle of it
        spot = none.copy()
        spot[30:34, 14:18, 14:18] = True
        parts, one = made(canal & ~spot, **{kind: spot})
        own = parts["spinal_canal"]
        shift = own.bounds.mean(0) - (15.5, 15.5, 29.5)             # voxels to the print's millimeters
        assert not meshlib._inside(np.array([15.5, 15.5, 31.5]) + shift, own.triangles), kind
        assert meshlib._inside(np.array([12.0, 12.0, 31.5]) + shift, own.triangles) and own.is_watertight, kind
        assert meshlib.shell_counts(own) == (1, 1) and meshlib.shell_counts(one) == (1, 0), kind
    for wide in (2, 3, 4):
        strip = none.copy()
        strip[5:55, 10:10 + wide, 10:10 + wide] = True
        beside = none.copy()
        beside[3:57, 10:10 + wide, 4:10] = True
        for name, others in (("free", {}), ("on one bone", {"bone": beside})):
            parts, _ = made(strip, **others)
            assert parts["spinal_canal"].volume > 0.8 * strip.sum(), (wide, name, parts["spinal_canal"].volume)
    bone = none.copy()
    bone[28:36, 28:36, 34:38] = True

    def cube(at, size):
        m = none.copy()
        m[tuple(slice(k, k + size) for k in at)] = True
        return m

    def same_in_both(canal, pieces, hollows, one_pieces, said="", **others):
        parts, one = made(canal, bone=bone, **others)
        own = parts.get("spinal_canal")
        assert (meshlib.shell_counts(own) if own is not None else (0, 0)) == (pieces, hollows), meshlib.shell_counts(own)
        assert meshlib.shell_counts(one) == (one_pieces, hollows) and one.is_watertight, meshlib.shell_counts(one)
        assert (said in meshlib.left_out_note(parts)) if said else "canal" not in meshlib.left_out_note(parts), said
        assert own is None or own.is_watertight and own.volume > 0
    # loose: a crumb with all it touches, or not. One that touches the bone stays
    same_in_both(canal | cube((30, 30, 25), 4), 1, 0, 2, "1 of spinal canal (the largest 0.06 ml)")
    same_in_both(canal | cube((30, 30, 25), 5), 2, 0, 3)
    same_in_both(canal | cube((30, 30, 32), 2), 2, 0, 2)
    same_in_both(canal | cube((30, 30, 25), 3) & ~cube((31, 31, 26), 1), 1, 0, 2, "1 of spinal canal")      # its hollow goes with it
    same_in_both(canal | cube((58, 2, 2), 2) | cube((2, 36, 2), 3), 1, 0, 2, "2 of spinal canal (the largest 0.03 ml)")
    same_in_both(cube((30, 30, 25), 3), 0, 0, 2, "1 of spinal canal", cartilage=cube((50, 5, 30), 6))     # nothing else of it
    # a sealed gap in it: a very small one is filled in, a bigger one stays, in both alike
    same_in_both(canal & ~cube((30, 14, 14), 3), 1, 0, 2)
    same_in_both(canal & ~cube((30, 13, 13), 6), 1, 1, 2)
    same_in_both(canal & ~cube((30, 14, 21), 1), 1, 0, 2)                          # open to the side: it stays open
    # a sealed slit between it and the bone on its side: no other part takes part in filling it
    wall = none.copy()
    wall[3:57, 8:24, 22:26] = True
    (slit, one), (whole, _) = made(canal & ~cube((30, 14, 20), 2), cartilage=wall), made(canal, cartilage=wall)
    assert meshlib.shell_counts(one) == (1, 0) and all((slit[k].vertices == whole[k].vertices).all() for k in ("cartilage", "spinal_canal"))


def test_canal_is_in_both_models_and_never_over_tissue():
    """One search, two models: the filled-in canal is in both, as it was found, and where the search named
    a voxel twice the tissue wins. The page gets plain words for it, or none when it wasn't looked for."""
    from ribprint import scan_io, viewer
    from ribprint.app.session import NO_EDIT
    lab, spacing = spine_with_canal()
    canal, none = lab == 7, np.zeros(lab.shape, bool)
    fixes = np.where((lab == 1) & (np.indices(lab.shape)[1] == 37), seg.FIX_FILLED, 0).astype(np.uint8)
    also = canal.copy()
    also[10, 37, 26:34] = also[19, 37, 26:34] = True             # on bone, and on the disc
    m = {"bone": lab == 1, "cartilage": none, "discs": lab == 3, "calcium": none, "metal": none, "canal": also, "fixes": fixes,
         "canal_info": {"found": True, "ml": 22.8, "from_mm": 5.0, "to_mm": 95.0, "open_share": 0.1, "note": "",
                        "missing": [{"from_mm": 95.0, "to_mm": 100.0, "text": "Not seen from 95 to 100 mm."}]},
         "metal_info": {}, "repairs": {"bone": []}, "loose_cartilage": [], "left_out": {}, "warnings": [], "chest_range": (0, 40)}
    s = Session()
    s.scan = scan_io.Scan(hu=np.zeros(lab.shape, np.float32), spacing=spacing, origin=(0, 0, 0))
    s.edits, s.z_range = np.full(lab.shape, NO_EDIT, np.uint8), (0, 40)
    real, seg.segment = seg.segment, lambda *a, **k: m
    try:
        s.find_tissues({})
        wait(s)
        assert s.model == "found" and ((s.labels() == 7) == canal).all() and (s.labels() == 1).sum() < (lab == 1).sum()
        assert s.set_model("fixed")["changed"] and (s.labels() == lab).all()
        said = s.info()["extra"]["canal"]
        assert said["found"] and said["words"] == (
            "Filled in the spinal canal, 5-95 mm from the bottom of the scan (23 ml), as a part of its own. The spinal canal is left "
            "open at 95-100 mm from the bottom of the scan, where ribprint couldn't follow its walls, so your slicer can still "
            "build supports in it."), said
        # bone that a fix had put in the canal and the search took out again is no silent repair, and says where to look
        undone = ("as a part of its own. An automatic fix had filled 8.9 ml of it with bone by mistake, at 31-52 mm, and that was undone. "
                  "If a vertebra is broken there, compare with the slices: bone pushed into the canal can look the same. The spinal")
        assert undone in viewer.canal_words({**m["canal_info"], "taken_from_bone_ml": 8.94, "taken_from_bone_mm": [31.5, 51.2]})
        assert viewer.canal_words({**m["canal_info"], "taken_from_bone_ml": 0.04}) == said["words"]      # a few voxels
        # with nothing filled in: what the page says after the search, and what viewer.html says (it is often passed on by itself)
        left = "The spinal canal is left open at 5-98 mm from the bottom of the scan{}, so your slicer can still build supports in it."
        for info, words, in_viewer in (
                ({"found": False, "looked": False}, "", ""), (None, "", ""),
                ({"found": False, "missing": []}, "No spinal canal was found, so none is filled in. If this model has a spine, your "
                 "slicer can still build supports inside it.", ""),
                ({"found": False, "failed": True, "missing": []}, viewer.CANAL_FAILED, viewer.CANAL_FAILED),
                ({"found": False, "from_mm": None, "to_mm": None, "missing": [{"from_mm": 5.0, "to_mm": 97.5, "text": ""}]},
                 "No spinal canal was filled in. " + left.format(", where ribprint couldn't follow its walls"), left.format(""))):
            m.update(canal=none, canal_info=info)
            s.find_tissues({})
            wait(s)
            assert not (s.labels() == 7).any() and s.info()["extra"]["canal"]["words"] == words, info
            assert viewer.canal_left_open(viewer.canal_report(info, none, spacing)) == in_viewer, info
        assert "at 0-13, 40-41 and 77-100 mm from" in viewer.canal_open_at(
            [{"from_mm": a, "to_mm": b} for a, b in ((0.0, 12.4), (40.0, 41.0), (77.5, 100.0))])
    finally:
        seg.segment = real


def test_skin_metal_shows_and_prints_only_if_chosen():
    """Metal at the skin (skin markers, ECG leads) is no part of the model: the 3D preview
    shows it where it lay (no piece numbers, so a click can't delete it), and the print
    files are the same as without it unless it is chosen at export. Chosen, it is a part
    of its own, in the one-color file too, and the size the preview gave for it holds."""
    import trimesh
    import zipfile
    from ribprint import scan_io
    from ribprint.app.session import NO_EDIT, SKIN_METAL_NOTE
    s = Session()
    s.scan = scan_io.Scan(hu=np.zeros((40, 40, 60), np.float32), spacing=(1.0, 1.0, 1.0), origin=(0, 0, 0))
    s.auto = np.zeros((40, 40, 60), np.uint8)
    s.auto[10:30, 10:30, 5:20] = 1                     # a block of bone
    s.auto[15:25, 15:25, 26:50] = 2                    # cartilage
    s.edits = np.full(s.auto.shape, NO_EDIT, np.uint8)
    s.z_range, s.settings = (0, 40), seg.Settings()
    bead = np.zeros(s.auto.shape, bool)
    bead[18:22, 34:38, 54:58] = True                   # a marker bead, clear of the model
    s.skin_metal = np.argwhere(bead).astype(np.int32)
    s.extra = {"metal": {"pieces": 0, "skin_pieces": 1, "skin_ml": 0.06}}
    got = []
    s.preview(got.append)
    wait(s)
    parts = {p["name"]: p for p in got[0]}
    assert set(parts) == {"bone", "cartilage", "skin_metal"}, set(parts)
    assert "ids" not in parts["skin_metal"] and parts["skin_metal"]["color"] == "#A855F7"
    # drawn where it lay, with the map a click on the model uses
    off, shift = (np.array(s.preview_info["slice_map"][k]) for k in ("offset_zyx", "shift_xyz"))
    mesh = s._skin_metal_mesh(s.z_range, (off, shift))
    mid = ((np.array([19.5, 35.5, 55.5]) - off) * 1.0)[::-1] + shift
    assert np.abs(mesh.bounds.mean(0) - mid).max() < 0.5, (mesh.bounds.mean(0), mid)
    without, with_skin = np.array(s.preview_info["size_mm"]), np.array(s.preview_info["size_with_skin_metal_mm"])
    assert (with_skin >= without - 1e-9).all() and with_skin[0] > without[0] + 5
    # an edit drops both sizes
    s.set_range(0, 40)
    assert "size_mm" not in s.preview_info and "size_with_skin_metal_mm" not in s.preview_info
    s.preview(got.append)
    wait(s)

    def files(out):
        found = {n: open(os.path.join(out, n), "rb").read() for n in os.listdir(out) if n.endswith(".stl")}
        with zipfile.ZipFile(os.path.join(out, "print_model.3mf")) as z:
            found["3dmodel"] = z.read("3D/3dmodel.model")
        return found
    with tempfile.TemporaryDirectory() as tmp:
        s.export(tmp, "skin test")                      # not chosen: as if there were none
        wait(s)
        plain = files(s.job["result"]["folder"])
        assert not s.job["result"]["skin_metal"] and "skin_metal_note" not in s.last_report
        keep, s.skin_metal = s.skin_metal, None
        s.export(tmp, "skin test")
        wait(s)
        assert files(s.job["result"]["folder"]) == plain
        s.skin_metal = keep
        s.export(tmp, "skin test", skin_metal=True)     # chosen
        wait(s)
        out = s.job["result"]["folder"]
        rep = json.load(open(os.path.join(out, "report.json")))
        assert s.job["result"]["skin_metal"] and rep["skin_metal_note"] == SKIN_METAL_NOTE
        assert rep["print_3mf"]["parts"] == ["bone", "cartilage", "skin_metal"], rep["print_3mf"]["parts"]
        assert rep["parts"]["skin_metal"]["watertight"] and rep["parts"]["skin_metal"]["pieces"] == 1
        assert np.allclose(rep["parts"]["skin_metal"]["size_mm"], 4, atol=0.5)     # the 4 mm bead
        assert np.allclose(rep["assembly_size_mm"], with_skin, atol=0.05), (rep["assembly_size_mm"], with_skin)
        one = trimesh.load(os.path.join(out, "all_parts.stl"))
        assert one.body_count == 3                       # bone, cartilage and the bead
        assert np.allclose(one.extents, with_skin, atol=0.05)
        assert "Markers and metal on the skin" in open(os.path.join(out, "viewer.html"), encoding="utf-8").read()
    # out of the height kept: not shown, and its size is the model's
    s.set_range(0, 15)
    s.preview(got.append)
    wait(s)
    assert "skin_metal" not in {p["name"] for p in got[-1]}
    assert "size_with_skin_metal_mm" not in s.preview_info
    with tempfile.TemporaryDirectory() as tmp:
        s.export(tmp, "skin test", skin_metal=True)     # none in the height: the size is of both
        wait(s)
        assert not s.job["result"]["skin_metal"] and s.job["result"]["size_covers"] == "both"
        assert s.job["result"]["current"]
        # nothing of the model in the height, only the marker: nothing to export, as the preview says
        s.set_range(17, 23)
        s.auto[17:23] = 0
        s.export(tmp, "skin test", skin_metal=True)
        while s.job["busy"]:
            time.sleep(0.05)
        assert "Nothing left to export" in s.job["error"], s.job["error"]
    s.auto[10:30, 10:30, 5:20] = 1
    s.auto[15:25, 15:25, 26:50] = 2
    s.set_range(0, 40)
    from ribprint.app import session as session_module
    # a change while the preview's sizes are worked out: neither size is put up, and the
    # preview isn't taken as the model
    real_size = session_module.meshlib.assembly_size
    calls = []

    def size_changed_midway(*a, **k):
        calls.append(1)
        if len(calls) == 2:                # between the size without and the size with the marker
            s.set_range(0, 39)
        return real_size(*a, **k)
    session_module.meshlib.assembly_size = size_changed_midway
    try:
        s.preview(got.append)
        wait(s)
    finally:
        session_module.meshlib.assembly_size = real_size
    assert len(calls) == 2 and "size_mm" not in s.preview_info and "size_with_skin_metal_mm" not in s.preview_info
    assert not s.preview_current()
    # a change while an export is saved: its size is said not to be the model's
    real_print = session_module.meshlib.print_meshes

    def print_changed_midway(*a, **k):
        s.set_range(0, 40)
        return real_print(*a, **k)
    with tempfile.TemporaryDirectory() as tmp:
        session_module.meshlib.print_meshes = print_changed_midway
        try:
            s.export(tmp, "skin test")
            wait(s)
        finally:
            session_module.meshlib.print_meshes = real_print
        assert not s.job["result"]["current"] and s.job["result"]["size_covers"] == "without"
        # a marker touching the bone, sharing a voxel with it: the model keeps that voxel, and
        # the one-color file has the bone and marker as one surface, with no wall inside
        bead = np.zeros(s.auto.shape, bool)
        bead[18:22, 18:22, 19:23] = True                 # bone ends at x = 19 (inclusive)
        s.skin_metal = np.argwhere(bead).astype(np.int32)
        s.export(tmp, "touching", skin_metal=True)
        wait(s)
        out = s.job["result"]["folder"]
        rep = json.load(open(os.path.join(out, "report.json")))
        assert s.job["result"]["current"] and s.job["result"]["size_covers"] == "with_skin_metal"
        assert rep["parts"]["skin_metal"]["watertight"]
        assert np.allclose(rep["parts"]["skin_metal"]["size_mm"], [3, 4, 4], atol=0.5), rep["parts"]["skin_metal"]
        one = trimesh.load(os.path.join(out, "all_parts.stl"))
        from ribprint import mesh as meshlib
        assert meshlib.shell_counts(one) == (2, 0)       # bone with its marker, and the cartilage
        assert rep["single_colour"]["pieces"] == 2 and rep["single_colour"]["hollows"] == 0


def test_possible_skin_markers_show_and_print_only_if_chosen():
    """Possible skin markers that aren't metal show in the 3D preview as their own teal
    part, can't be clicked away, and are printed (skin_markers.stl, a part of the 3MF,
    with report.json saying how they were found) only when chosen, with the metal ones."""
    from ribprint import scan_io
    from ribprint.app.session import NO_EDIT
    s = Session()
    s.scan = scan_io.Scan(hu=np.zeros((40, 40, 60), np.float32), spacing=(1.0, 1.0, 1.0), origin=(0, 0, 0))
    s.auto = np.zeros((40, 40, 60), np.uint8)
    s.auto[10:30, 10:30, 5:20] = 1
    s.edits = np.full(s.auto.shape, NO_EDIT, np.uint8)
    s.z_range, s.settings = (0, 40), seg.Settings()
    capsule, bead = np.zeros(s.auto.shape, bool), np.zeros(s.auto.shape, bool)
    capsule[16:24, 34:38, 40:44] = True
    bead[18:21, 2:5, 50:53] = True
    s.skin_markers = np.argwhere(capsule).astype(np.int32)
    s.skin_metal = np.argwhere(bead).astype(np.int32)
    s.extra = {"metal": {"pieces": 0, "skin_pieces": 1}, "skin_markers": {"pieces": 1, "oil": 1, "dense": 0}}
    got = []
    s.preview(got.append)
    wait(s)
    parts = {p["name"]: p for p in got[0]}
    assert set(parts) == {"bone", "skin_metal", "skin_markers"}, set(parts)
    assert "ids" not in parts["skin_markers"] and parts["skin_markers"]["color"] == "#14B8A6"
    assert "check the slices" in parts["skin_markers"]["label"]
    with tempfile.TemporaryDirectory() as tmp:
        s.export(tmp, "markers")
        wait(s)
        out = s.job["result"]["folder"]
        assert not any(f.startswith("skin_") for f in os.listdir(out))
        s.export(tmp, "markers", skin_metal=True)
        wait(s)
        out = s.job["result"]["folder"]
        rep = json.load(open(os.path.join(out, "report.json")))
        assert {"skin_metal.stl", "skin_markers.stl"} <= set(os.listdir(out))
        assert rep["print_3mf"]["parts"] == ["bone", "skin_metal", "skin_markers"], rep["print_3mf"]["parts"]
        assert rep["skin_markers_note"] == seg.MARKER_NOTE and "skin_metal_note" in rep
        assert np.allclose(rep["assembly_size_mm"], s.preview_info["size_with_skin_metal_mm"], atol=0.05)


def test_switching_back_shows_the_kept_3d_model():
    """Switching to the other model and back shows the 3D preview kept from before at
    once, with the same bone numbers, but only while nothing has changed: after an edit
    or a height change it is built again, never shown out of date."""
    import json
    import urllib.request
    from ribprint import scan_io
    from ribprint.app.server import App, start
    from ribprint.app.session import NO_EDIT
    app = App()
    s = app.session
    shape = (40, 40, 60)
    s.scan = scan_io.Scan(hu=np.zeros(shape, np.float32), spacing=(1.0, 1.0, 1.0), origin=(0, 0, 0))
    lab = np.zeros(shape, np.uint8)
    lab[10:30, 10:30, 5:20] = 1                       # a block of bone
    lab[15:25, 15:25, 26:50] = 2                      # cartilage, 6 voxels away
    fixes = np.zeros(shape, np.uint8)
    fixes[14:26, 14:26, 9:16] = seg.FIX_FILLED        # its inside was filled by the fixes
    s.auto_fixed, s.fixes, s.model = lab, fixes, "fixed"
    s.auto = s._model_labels()
    s.edits = np.full(shape, NO_EDIT, np.uint8)
    s.z_range, s.settings, s.extra = (0, 40), seg.Settings(), {}
    httpd, url = start(app, 0)
    base = url.split("/?")[0]

    def call(path, body=None):
        req = urllib.request.Request(base + path, headers={"X-Ribprint-Key": app.token},
                                     data=None if body is None else json.dumps(body).encode())
        return json.loads(urllib.request.urlopen(req, timeout=30).read())

    def build():
        call("/api/preview", {})
        wait(s)
        assert not s.job["error"], s.job["error"]
        r = call("/api/preview")
        assert r["current"] and r["parts"], r.keys()
        return r
    try:
        fixed = build()
        assert fixed["model"] == "fixed"
        pc = s.ensure_pieces()
        ids, names = pc.ids.copy(), list(pc.names)
        r = call("/api/model", {"model": "found"})
        assert r == {"changed": True, "model": "found", "kept": False}, r     # not built yet
        r = call("/api/preview")
        assert r["parts"] == [] and not r["current"]
        found = build()
        assert found["model"] == "found" and found["parts"] != fixed["parts"]
        # back: the kept preview at once, as it was
        r = call("/api/model", {"model": "fixed"})
        assert r == {"changed": True, "model": "fixed", "kept": True}, r
        again = call("/api/preview")
        assert again["current"] and again["model"] == "fixed" and again["parts"] == fixed["parts"]
        assert again["gen"] == s.pieces_gen and again["size_mm"] == fixed["size_mm"]
        assert again["slice_map"] == fixed["slice_map"]
        # and forth: the one as found was kept too
        assert call("/api/model", {"model": "found"})["kept"]
        assert call("/api/preview")["parts"] == found["parts"]
        # "Click to delete" works on a kept preview straight away, and takes the bone it was
        # drawn with: the split into bones, worked out again, numbers them as before
        assert call("/api/model", {"model": "fixed"})["kept"]
        again = call("/api/preview")
        rib = max(range(1, len(names)), key=lambda i: (ids == i).sum())       # the block of bone
        r = call("/api/delete_piece", {"piece": rib, "gen": again["gen"], "force": True})
        assert r.get("deleted") == int((ids == rib).sum()) > 0 and r["gen"] == again["gen"], r
        pc = s.ensure_pieces()
        assert (pc.ids == ids).all() and pc.names == names
        assert call("/api/undo", {})["undone"]
        # a bone deleted (and brought back) with a click is only hidden on the preview, so
        # it still shows the model: switching away and back keeps it, with that bone hidden
        assert call("/api/preview")["current"]
        before = s.labels().copy()
        cart = next(i for i in range(1, len(names)) if names[i] == "cartilage")
        assert call("/api/delete_piece", {"piece": rib, "gen": again["gen"], "force": True})["deleted"]
        r = call("/api/preview")
        assert r["current"] and r["hidden"] == [rib] and "size_mm" not in r
        assert not call("/api/model", {"model": "found"})["kept"]       # changed since it was built
        build()
        r = call("/api/model", {"model": "fixed"})
        assert r["kept"], r
        again = call("/api/preview")
        assert again["current"] and again["hidden"] == [rib] and again["parts"] == fixed["parts"]
        assert "size_mm" not in again           # from before the delete: the export gives it
        # the next click still takes the piece it points at, by the numbers it was drawn with
        r = call("/api/delete_piece", {"piece": cart, "gen": again["gen"], "force": True})
        assert r.get("deleted") == int((ids == cart).sum()) > 0, r
        assert call("/api/preview")["hidden"] == [rib, cart]
        assert call("/api/undo", {})["undone"] and call("/api/preview")["hidden"] == [rib]
        assert call("/api/undo", {})["undone"]
        r = call("/api/preview")
        assert r["current"] and r["hidden"] == [] and (s.labels() == before).all()
        # any other edit: out of date
        call("/api/paint", {"axis": "z", "i": 20, "points": [[22, 20]], "radius_mm": 2.0, "label": 2, "depth": 1})
        assert not call("/api/preview")["current"]
        assert call("/api/undo", {})["undone"] and not call("/api/preview")["current"]
        # after an edit or a height change, no kept preview is shown: it is built again
        for change in (lambda: call("/api/paint", {"axis": "z", "i": 20, "points": [[22, 20]], "radius_mm": 2.0,
                                                    "label": 2, "depth": 1}),
                       lambda: call("/api/range", {"lo": 0, "hi": 39})):
            # from the one as found, up to date, to the one with the fixes, up to date
            if not call("/api/model", {"model": "fixed"})["kept"]:
                build()
            assert call("/api/preview")["current"]
            change()
            r = call("/api/model", {"model": "found"})
            assert r == {"changed": True, "model": "found", "kept": False}, r
            r = call("/api/preview")
            assert r["parts"] == [] and not r["current"]
            assert not s._kept_previews              # nothing from before the change is left
            build()
    finally:
        httpd.shutdown()


def test_every_scan_starts_as_found():
    """A new scan starts with the model as found, for everyone, and so does the next scan opened
    after switching to the automatic fixes. Every export says which of the two it is, and
    the one as found warns that it can print badly."""
    import re
    from pathlib import Path
    from ribprint.app import selftest, server as srv
    from ribprint.app.session import AS_FOUND_NOTE, MODELS
    s = Session()
    assert s.model == "found"
    # the page lists it first and starts on it, and says what each one is
    page = (srv.WEB / "app.html").read_text(encoding="utf-8")
    radios = re.findall(r'<input type="radio" name="model" value="(\w+)"([^>]*)>', page)
    assert [(v, "checked" in more) for v, more in radios] == [("found", True), ("fixed", False)], radios

    def segment(hu, *a, **k):               # stands in for the search: a bone with a guess in it
        none = np.zeros(hu.shape, bool)
        bone, fixes = none.copy(), np.zeros(hu.shape, np.uint8)
        bone[4:16, 10:30, 10:30] = True
        fixes[4:16, 15:25, 15:25] = seg.FIX_FILLED
        fixes[4:16, 10:12, 10:12] = seg.FIX_WALL
        return {**dict.fromkeys(("cartilage", "discs", "calcium", "metal"), none), "bone": bone, "fixes": fixes,
                "metal_info": {}, "repairs": {"bone": []}, "loose_cartilage": [], "left_out": {}, "warnings": [],
                "chest_range": (0, hu.shape[0])}
    real, seg.segment = seg.segment, segment
    try:
        with tempfile.TemporaryDirectory() as tmp:
            scans = [os.path.join(tmp, n) for n in ("one", "two")]
            for folder in scans:
                selftest.write_dicom(selftest.fake_chest(), folder)
            for folder in scans:                # the second one after the fixes were chosen for the first
                s.open(folder); wait(s)
                assert s.model == "found" and s.info()["model"] == "found"
                s.find_tissues({}); wait(s)
                assert s.model == "found" and s.info()["model"] == "found"
                lab = s.labels()
                assert lab[10, 20, 20] == 0 and lab[10, 10, 10] == 1 and lab[10, 28, 28] == 1
                got = {}
                for model in ("found", "fixed"):
                    if model == "fixed":
                        assert s.set_model("fixed")["changed"] and s.labels()[10, 20, 20] == 1
                    s.export(os.path.join(tmp, "out"), "Test"); wait(s)
                    out = Path(s.job["result"]["folder"])
                    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
                    assert s.job["result"]["model"] == model and rep["model"] == MODELS[model], rep["model"]
                    warned = any(AS_FOUND_NOTE in line for line in s.job["log"])
                    page = (out / "viewer.html").read_text(encoding="utf-8")
                    assert warned == ("can print badly" in page) == ("model_note" in rep) == (model == "found"), model
                    got[model] = sum(p["volume_ml"] for p in rep["parts"].values())
                assert got["found"] < got["fixed"], got
                # a new search of this scan keeps the choice made for it
                s.find_tissues({}); wait(s)
                assert s.model == "fixed" and s.labels()[10, 20, 20] == 1
    finally:
        seg.segment = real


def test_delete_in_the_model_as_found_takes_its_hidden_fixes():
    """A bone deleted in the model as found stays deleted in the model with the
    fixes: its filled inside, hidden in the model as found, goes with it instead of coming
    back as loose bits. Other bones keep their fixes."""
    from ribprint import scan_io
    from ribprint.app.session import NO_EDIT
    s = Session()
    shape = (40, 40, 60)
    s.scan = scan_io.Scan(hu=np.zeros(shape, np.float32), spacing=(1.0, 1.0, 1.0), origin=(0, 0, 0))
    lab = np.zeros(shape, np.uint8)
    lab[10:30, 10:30, 5:20] = 1                       # a bone...
    lab[10:30, 10:30, 35:50] = 1                      # ...and another one
    fixes = np.zeros(shape, np.uint8)
    fixes[13:27, 13:27, 8:17] = seg.FIX_FILLED        # both have a filled inside
    fixes[13:27, 13:27, 38:47] = seg.FIX_FILLED
    s.auto_fixed, s.fixes, s.model = lab, fixes, "fixed"
    s.auto = s._model_labels()
    s.edits = np.full(shape, NO_EDIT, np.uint8)
    s.z_range, s.settings, s.extra = (0, 40), seg.Settings(), {}
    assert s.set_model("found")["changed"]
    pc = s.ensure_pieces()
    first = pc.at(10, 10, 5)
    r = s.delete_piece(first, s.pieces_gen, force=True)
    assert r["deleted"] == 20 * 20 * 15, r            # the shell and its hidden inside
    assert s.set_model("fixed")["changed"]
    now = s.labels()
    assert not now[:, :, :25].any()                   # nothing comes back in the model with the fixes
    assert (now[:, :, 30:] == lab[:, :, 30:]).all()   # the other bone keeps its filled inside
    assert s.undo() and (s.labels() == lab).all()


def test_one_search_two_models():
    """One search gives both models: as found (what every scan starts with), with everything a
    fix added taken back out, and with the automatic fixes. Switching needs
    no new search, keeps hand edits on top, and comes back to exactly the same model.
    Showing the fixes on the slices is for show only, and the print files and report
    say plainly which model they are."""
    import trimesh
    from ribprint import scan_io
    from ribprint.app.session import NO_EDIT, FIX_SHOWN, CUT_SHOWN, UNSURE_SHOWN, MODELS, Busy
    vol = R.build(seed=1, noise_sd=18, shoulders=True, fatty_marrow=True)     # has several kinds of fix
    s = Session()
    s.scan = scan_io.Scan(hu=vol, spacing=(R.SZ, R.SY, R.SX), origin=(0, 0, 0))
    s.edits = np.full(vol.shape, NO_EDIT, np.uint8)
    s.z_range = (0, vol.shape[0])
    s.find_tissues({}); wait(s)
    # as found first: nothing a fix guessed is in it
    assert s.model == "found" and s.info()["model"] == "found"
    first = s.labels().copy()
    assert not (first == 1)[seg.guessed(s.fixes) & (s.fixes & seg.FIX_WAS_BONE == 0)].any()
    assert s.set_model("fixed")["changed"] and s.auto is s.auto_fixed and s.info()["model"] == "fixed"
    fixed = s.labels().copy()
    assert (fixed == 1).sum() > (first == 1).sum()
    kind = s.fixes & seg.FIX_KIND
    was_cart = (s.fixes & seg.FIX_WAS_CARTILAGE) != 0
    # every mark sits on the tissue its fix added, in the model with the fixes
    assert (fixed[np.isin(kind, (seg.FIX_FILLED, seg.FIX_BRIDGED, seg.FIX_SEALED))] == 1).all()
    assert (kind[was_cart] == seg.FIX_BRIDGED).all()
    ml = s.extra["fixes_ml"]
    assert ml["filled"] > 1 and ml["filled"] + ml["inside"] > 5 and ml["sealed"] > 1 and ml["bridged"] > 0 and "joined" not in ml, ml
    assert len(s.extra["bone_joins"]) == s.extra["gaps_repaired"]["bone"] > 0

    # paint cartilage by hand where a fix filled bone: it stays on top of either model
    z, y, x = (int(v) for v in np.argwhere(kind == seg.FIX_FILLED)[len(np.argwhere(kind == seg.FIX_FILLED)) // 2])
    assert s.paint("z", z, [[x, y]], 2.0, 2) > 0
    edited = s.edits != NO_EDIT
    with_edit = s.labels().copy()
    before = s.auto_fixed.copy()

    s.job["busy"] = True                          # never switched in the middle of a step
    try:
        s.set_model("found")
        raise AssertionError("switched while busy")
    except Busy:
        pass
    s.job["busy"] = False
    assert s.set_model("found")["changed"] and s.model == "found" and not s.set_model("found")["changed"]
    assert s.history[-1]["action"] == "chose the model " + MODELS["found"]
    found = s.labels().copy()
    assert (s.auto_fixed == before).all()        # the model with the fixes is kept as it was
    gone = seg.guessed(s.fixes) & ~edited
    # what the scan shows is in both models: traced thin walls, and marrow behind seen bone
    seen = (kind != 0) & ~seg.guessed(s.fixes)
    assert set(np.unique(kind[seen]).tolist()) <= {seg.FIX_WALL, seg.FIX_INSIDE} and ml["inside"] > 5
    assert (found[seen & ~edited] == 1).all()
    restored = np.zeros_like(found)
    for flag, label in ((seg.FIX_WAS_CARTILAGE, 2), (seg.FIX_WAS_BONE, 1), (seg.FIX_WAS_DISC, 3)):
        restored[(s.fixes & flag) != 0] = label
    assert np.array_equal(found[gone], restored[gone])
    assert (found[~gone] == with_edit[~gone]).all()     # everything else, hand edits too, is unchanged
    assert (found[edited] == 2).all()
    assert (found == 1).sum() < (with_edit == 1).sum()

    # "show automatic fixes" on the slices is for show only, in either model
    for axis, k in (("z", (1, 2)), ("y", (0, 2)), ("x", (0, 1))):
        i = int(np.argmax((kind != 0).sum(axis=k)))
        plain = s.slice_bytes(axis, i)
        shown = s.slice_bytes(axis, i, fixes=True)
        w, h = int.from_bytes(plain[0:2], "little"), int.from_bytes(plain[2:4], "little")
        assert plain[:12 + w * h] == shown[:12 + w * h]          # the same header and gray picture
        a = np.frombuffer(plain, np.uint8, w * h, 12 + w * h)
        b = np.frombuffer(shown, np.uint8, w * h, 12 + w * h)
        assert (b > FIX_SHOWN).any() and ((a == b) | (b > FIX_SHOWN)).all(), axis
        assert set(np.unique(b[b > FIX_SHOWN]).tolist()) <= {FIX_SHOWN + c for c in seg.FIX_NAMES} | {CUT_SHOWN, UNSURE_SHOWN}
    assert (s.labels() == found).all() and (s.auto_fixed == before).all()

    # back to the model with the fixes: exactly as it was
    assert s.set_model("fixed")["changed"]
    assert (s.labels() == with_edit).all()

    # the print files and the report say which model they are
    s.extra = {**s.extra, "warnings": [*s.extra["warnings"], "A made-up warning from the search."]}
    with tempfile.TemporaryDirectory() as tmp:
        s.export(tmp, "with fixes"); wait(s)
        a = s.job["result"]["folder"]
        # viewer.html is often passed on by itself, so it carries the search's warnings
        assert "A made-up warning from the search." in open(os.path.join(a, "viewer.html"), encoding="utf-8").read()
        assert s.set_model("found")["changed"]
        s.export(tmp, "as found"); wait(s)
        b = s.job["result"]["folder"]
        assert s.job["result"]["model"] == "found"
        ra, rb = (json.load(open(os.path.join(d, "report.json"))) for d in (a, b))
        assert ra["model"] == MODELS["fixed"] and "model_note" not in ra
        assert rb["model"] == MODELS["found"] and "not from an injury" in rb["model_note"]
        assert ra["fixes_ml"] == rb["fixes_ml"] == ml
        assert "not from an injury" in open(os.path.join(b, "viewer.html"), encoding="utf-8").read()
        assert "not from an injury" not in open(os.path.join(a, "viewer.html"), encoding="utf-8").read()
        def bone_ml(d):     # the ribs and other bone, plus the spine (its own part)
            return sum(trimesh.load(os.path.join(d, f)).volume for f in ("bone.stl", "spine.stl")
                       if os.path.exists(os.path.join(d, f)))
        va, vb = bone_ml(a), bone_ml(b)
        assert vb < va, (va, vb)


def test_time_estimate_grows_with_scan_size():
    """The 'usually takes' time follows the scan's size, and the 3D model and print
    files only count the height kept. Too short an estimate makes a working app
    look frozen."""
    from types import SimpleNamespace
    from ribprint.app.session import _minutes
    s = Session()
    assert s.usual_seconds("finding tissues") is None        # no scan open: nothing to go on
    s.scan = SimpleNamespace(hu=np.lib.stride_tricks.as_strided(np.zeros(1, np.int16), (455, 512, 512), (0, 0, 0)))
    s.z_range = (0, 455)
    lo, hi = s.usual_seconds("finding tissues")
    assert lo <= 4 * 60 <= hi and hi >= 2 * lo, (lo, hi)      # a thin 455-slice scan takes about 4 minutes
    s.z_range = (100, 300)
    assert s.usual_seconds("exporting")[1] < s.usual_seconds("finding tissues")[1]
    assert s.usual_seconds("finding tissues") == [lo, hi]   # the search looks at the whole scan
    assert s.usual_seconds("opening the scan") is None
    assert _minutes(10, 50) == "under a minute" and _minutes(240, 650) == "about 4 to 11 minutes"


def test_delete_never_takes_found_tissue_through_paint():
    """Painting cartilage across a gap (as when filling the joint next to the
    breastbone) must not tie found pieces together for a delete: deleting the
    painted bit takes only the paint, deleting a found piece takes only that piece,
    and a piece cut in two with Erase is deleted one half at a time."""
    from ribprint import scan_io
    from ribprint.app.session import NO_EDIT
    s = Session()
    s.scan = scan_io.Scan(hu=np.zeros((30, 30, 60), np.float32), spacing=(1.0, 1.0, 1.0), origin=(0, 0, 0))
    s.auto = np.zeros((30, 30, 60), np.uint8)
    s.auto[10:20, 10:20, 5:20] = 1                     # breastbone
    s.auto[12:18, 12:18, 24:34] = 2                    # rib cartilage, a gap from the bone
    s.auto[12:18, 12:18, 40:55] = 2                    # another found piece, past a second gap
    s.edits = np.full(s.auto.shape, NO_EDIT, np.uint8)
    s.z_range, s.chest, s.settings = (0, 30), (0, 30), seg.Settings()
    found = s.labels().copy()
    # one stroke fills both gaps (and runs a little into the bone and the cartilage)
    assert s.paint("z", 15, [[17, 15], [42, 15]], 2.0, 2, depth=3) > 0
    painted = s.labels().copy()
    added = (painted != 0) & (painted != found)
    assert added[:, :, 21:23].any() and added[:, :, 35:39].any()
    # deleting the painted bit leaves every found voxel that wasn't painted over
    r = s.delete_blob("z", 15, 37, 15)
    now = s.labels()
    assert 0 < r["deleted"] == (now != painted).sum() and (now[now != painted] == 0).all(), r
    assert ((now == found) | added).all() and (now[:, :, 35:39] == 0).all()
    assert s.undo() and (s.labels() == painted).all()
    # deleting one found cartilage piece leaves the paint and the other piece
    r = s.delete_blob("z", 15, 28, 15)
    now = s.labels()
    assert r["label"] == "cartilage" and (now[:, :, 40:55] == painted[:, :, 40:55]).all()
    assert (now[added] == painted[added]).all() and (now[:, :, 24:34][~added[:, :, 24:34]] == 0).all()
    assert s.undo() and (s.labels() == painted).all()
    # erase cuts the far piece in two: a delete then takes the clicked half only
    s.clear_edits()
    assert s.ensure_pieces() is not None                  # an old split is kept...
    s.paint("x", 47, [[15, 15]], 6.0, 0, depth=1)        # ...until this erase
    r = s.delete_blob("z", 15, 42, 15)
    now = s.labels()
    assert r["deleted"] == (found[:, :, 40:47] == 2).sum() and (now[12:18, 12:18, 48:55] == 2).all(), r


def _api(base, key, path, body=None):
    import urllib.request
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + "/api/" + path, data=data, method="GET" if body is None else "POST",
                                 headers={"X-Ribprint-Key": key, "Content-Type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=60).read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read())


def _wait_http(base, key):
    while True:
        st = _api(base, key, "status")
        if not st["busy"]:
            assert not st["error"], st
            return st
        time.sleep(0.2)


def test_troubleshooting_log_keeps_patient_details_out():
    """The troubleshooting log and report record each step (with timings and memory),
    every edit with what it did to each tissue, and errors, but never the patient's
    name, ID, birth date, the scan's UIDs, the home folder or folder and file names.
    A fake patient is planted everywhere it could leak from: the DICOM header, the
    series name, the scan folder's name, the home folder and the export folder."""
    import pydicom
    from ribprint import tlog
    from ribprint.app.server import App, start
    with tempfile.TemporaryDirectory() as tmp:
        home = os.path.join(tmp, "Users", "Jane Testpatient")
        old_env = {k: os.environ.get(k) for k in ("HOME", "USERPROFILE")}
        os.environ["HOME"] = os.environ["USERPROFILE"] = home
        try:
            logs = os.path.join(tmp, "logs")
            tlog.setup(folder=logs)
            src = os.path.join(home, "Downloads", "DOE JANE 19800101 MRN FAKE12345")
            R.write_dicom(R.build(noise_sd=25), src)
            uids = set()
            for f in os.listdir(src):
                ds = pydicom.dcmread(os.path.join(src, f))
                ds.SeriesDescription = "CHEST WO Dr Quackenbush DOE JANE"
                uids |= {str(ds.StudyInstanceUID), str(ds.SeriesInstanceUID), str(ds.SOPInstanceUID)}
                ds.save_as(os.path.join(src, f))
            out = os.path.join(home, "Jane Testpatient prints")
            os.makedirs(out)
            app = App()
            httpd, url = start(app, 0)
            base, key = url.split("/?")[0], app.token
            try:
                assert _api(base, key, "open", {"folder": src})["ok"]
                _wait_http(base, key)
                _api(base, key, "find", {"settings": {}})
                _wait_http(base, key)
                n = app.session.scan.hu.shape
                assert _api(base, key, "paint", {"axis": "z", "i": n[0] // 2, "points": [[n[2] // 2, n[1] // 2]],
                                                 "radius_mm": 4, "label": 2})["changed"] > 0
                assert _api(base, key, "paint", {"axis": "z", "i": n[0] // 2, "points": [[n[2] // 2, n[1] // 2]],
                                                 "radius_mm": 6, "label": 0})["changed"] > 0
                assert _api(base, key, "undo", {})["undone"]
                _api(base, key, "export", {"folder": out, "title": "Jane Testpatient model"})
                _wait_http(base, key)
                for action in ("nrrd", "private_report"):
                    assert _api(base, key, action, {"folder": out, "text": "edited"})["ok"]
                    _wait_http(base, key)
                assert _api(base, key, "nrrd", {"folder": out})["ok"]
                while _api(base, key, "status")["busy"]:
                    time.sleep(0.1)
                assert "already exists" in _api(base, key, "status")["error"]
                history = app.session.log_text()
                assert "saving the private report finished" in history and "saving the scan failed" in history
                assert "already exists" in history and out not in history
                # failures are logged with what went wrong, but not where
                bad = os.path.join(home, "Desktop", "DOE JANE missing scan")
                _api(base, key, "open", {"folder": bad})
                while _api(base, key, "status")["busy"]:
                    time.sleep(0.1)
                assert _api(base, key, "status")["error"]
                _api(base, key, "client_error", {"message": f"TypeError at file:///{home}/x.js and {src}"})
                rep = _api(base, key, "report")
                saved = _api(base, key, "save_report", {"folder": out, "text": rep["text"]})["file"]
            finally:
                httpd.shutdown()
            texts = {"report": rep["text"], "saved report": open(saved, encoding="utf-8").read()}
            for f in os.listdir(logs):
                texts[f] = open(os.path.join(logs, f), encoding="utf-8", errors="replace").read()
            banned = ["DOE", "JANE", "Testpatient", "FAKE12345", "19800101", "1980", "Quackenbush",
                      "Fake Hospital", home, tmp, tmp.replace("\\", "/"), *uids]
            import re
            for name, t in texts.items():
                for b in banned:      # as a whole word ("does" is fine, "DOE" is not)
                    m = re.search(r"(?<![A-Za-z0-9])" + re.escape(b) + r"(?![A-Za-z0-9])", t, re.IGNORECASE)
                    assert not m, (name, b, t[max(0, m.start() - 200):m.start() + 200])
            log = texts["report"]
            for want in ("Computer:", "Scan:", "spacing_mm", "DICOM series: CHEST WO", "Settings:",
                         "Step finished: finding tissues", "Step finished: exporting", "Model: painted cartilage",
                         "Model: erased", "Model: undo", "cartilage +", "memory now", "Print files:",
                         "Step finished: saving the scan", "Step finished: saving the private report",
                         "Step failed: saving the scan", "already exists",
                         "Step failed: opening the scan", "Error in the app page", "<scan>", "<folder>",
                         "== report.json of the last export =="):
                assert want in log, want
            assert not rep["too_long_to_paste"], len(rep["text"])
        finally:
            # Windows can't remove the temporary folder while a log file is open
            tlog.closed_normally()
            for handler in list(tlog.logger.handlers):
                if getattr(handler, "baseFilename", None) == os.path.join(logs, tlog.LOG_NAME):
                    tlog.logger.removeHandler(handler)
                    handler.close()
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def test_scrub_paths_and_ids():
    from ribprint import tlog
    cases = [r"C:\Users\Jane Doe\AppData\Local\Temp\_MEI1\ribprint\app\session.py",
             r"D:\Patients\Jane Doe 1970\IM0001", "/Volumes/USB STICK/Jane/scan.nrrd", "/media/jane/CD/DICOMDIR",
             r"\\fileserver\scans\Jane\x", "jane.doe@example.com", "1.2.840.113619.2.55.3.604688.1",
             "/Users/jane/Desktop/a.nrrd", "/home/jane/scans"]
    for c in cases:
        out = tlog.scrub(f'File "{c}", line 3')
        assert "jane" not in out.lower() and "1970" not in out and "113619" not in out, (c, out)
    assert "session.py" in tlog.scrub(f'File "{cases[0]}"')           # tracebacks still say which file
    assert tlog.scrub("ribprint 0.3.21, spacing 0.7 mm") == "ribprint 0.3.21, spacing 0.7 mm"


def test_log_is_capped_and_crashes_are_caught():
    """The log rotates (three files at most) and a crash outside Python is found at the
    next start, scrubbed, while a normal close is not reported as one."""
    import subprocess
    root = os.path.dirname(HERE)
    with tempfile.TemporaryDirectory() as tmp:
        def run(code):
            return subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, %r)\n" % root
                                   + "from ribprint import tlog\n" + code], capture_output=True, text=True,
                                  timeout=120)
        r = run(f"tlog.setup(folder={tmp!r})\ntlog.MAX_BYTES\n"
                "line = 'x' * 1000\nfor i in range(7000): tlog.logger.info(line)\ntlog.closed_normally()")
        assert r.returncode == 0, r.stderr
        files = sorted(f for f in os.listdir(tmp) if f.startswith(tlog_name()))
        sizes = [os.path.getsize(os.path.join(tmp, f)) for f in files]
        assert len(files) == 3 and max(sizes) <= 2_100_000, (files, sizes)
        r = run(f"tlog.setup(folder={tmp!r})\nprint(bool(tlog.last_run_unclean()))\ntlog.closed_normally()")
        assert r.stdout.strip() == "False", (r.stdout, r.stderr)
        r = run(f"tlog.setup(folder={tmp!r})\nimport faulthandler\nfaulthandler._sigsegv()")
        assert r.returncode != 0
        r = run(f"tlog.setup(folder={tmp!r})\nu = tlog.last_run_unclean()\n"
                "print(u is not None and 'Fatal Python error' in u['crash_text'])\n"
                "print('Crash recorded' in tlog.report_text('', None, u) or 'Fatal' in tlog.report_text('', None, u))")
        assert r.stdout.split() == ["True", "True"], (r.stdout, r.stderr)


def test_fix_pieces_shortest_first():
    """Each kind of fix is split into its separate pieces, shortest first, so turning a
    fix down takes its biggest pieces out first, and every voxel is in exactly one piece."""
    shape = (30, 30, 60)
    fixes = np.zeros(shape, np.uint8)
    fixes[5:8, 5:8, 5:25] = seg.FIX_BRIDGED          # a 20 voxel long bridge
    fixes[20, 20, 40:44] = seg.FIX_BRIDGED           # a 4 voxel one
    fixes[10, 10, 50] = seg.FIX_BRIDGED              # a single voxel...
    fixes[11, 11, 51] = seg.FIX_BRIDGED | seg.FIX_WAS_CARTILAGE    # ...touching another at a corner
    fixes[25, 25, 5:10] = seg.FIX_FILLED
    fp = seg.fix_pieces(fixes, (1.0, 1.0, 1.0))
    b = fp["bridged"]
    assert len(b["length_mm"]) == 3 and list(b["starts"]) == [0, 2, 6, 6 + 180], b["starts"]
    assert list(b["length_mm"]) == sorted(b["length_mm"]) and abs(b["length_mm"][-1] - 20) < 1e-6
    assert set(b["idx"][:2].tolist()) == {np.ravel_multi_index((10, 10, 50), shape),
                                          np.ravel_multi_index((11, 11, 51), shape)}
    assert sorted(b["idx"].tolist()) == np.flatnonzero((fixes & seg.FIX_KIND) == seg.FIX_BRIDGED).tolist()
    assert len(fp["filled"]["length_mm"]) == 1 and len(fp["sealed"]["length_mm"]) == 0
    assert seg.fix_piece_at(b, (6, 6, 10), shape) == 2 and seg.fix_piece_at(b, (20, 21, 41), shape) == 1
    assert seg.fix_piece_at(b, (0, 0, 0), shape) == -1


def test_fix_sliders():
    """One slider per kind of automatic fix. All the way up is the model with the fixes,
    exactly; all the way down is the model as found, exactly; in between, the biggest
    pieces go first. The same search, hand edits stay on top, a 3D preview from before
    is never shown as the model, and the print files and report say what was turned down."""
    import trimesh
    from ribprint import scan_io
    from ribprint.app.session import NO_EDIT, Busy, TURNED_DOWN_NOTE
    vol = R.build(seed=1, noise_sd=18, shoulders=True, fatty_marrow=True)     # has several kinds of fix
    s = Session()
    s.scan = scan_io.Scan(hu=vol, spacing=(R.SZ, R.SY, R.SX), origin=(0, 0, 0))
    s.edits = np.full(vol.shape, NO_EDIT, np.uint8)
    s.z_range = (0, vol.shape[0])
    s.find_tissues({}); wait(s)
    s.set_model("fixed")                    # the sliders are for the model with the fixes
    st = s.info()["fix_sliders"]
    assert st["auto"] and s.joins_off() == {"bone_joins": []}
    kinds = st["kinds"]
    # only guesses have a slider: thin walls and walled-in marrow are seen on the scan
    assert not {"wall", "inside"} & set(kinds) and s.extra["fixes_ml"]["inside"] > 0
    try:
        s.set_fix_keep({"wall": 0})
        raise AssertionError("a wall seen on the scan was turned down")
    except ValueError:
        pass
    assert all(kinds[n]["total"] > 0 for n in ("filled", "bridged", "sealed")) and "joined" not in kinds
    assert all(k["kept"] == k["total"] for k in kinds.values()), kinds
    for name, k in kinds.items():
        assert abs(sum(k["ml"]) - s.extra["fixes_ml"][name]) < 0.05 + 0.01 * s.extra["fixes_ml"][name]
    fixed = s.labels().copy()
    s.set_model("found")
    found = s.labels().copy()
    s.set_model("fixed")
    assert (s.labels() == fixed).all() and s.auto is s.auto_fixed

    # all the way down: exactly the model as found
    v0 = s.model_version
    s.set_fix_keep({k: 0 for k in kinds})
    assert (s.labels() == found).all() and s.model_version > v0
    assert len(s.joins_off()["bone_joins"]) == len(s.extra["bone_joins"])
    # back up: exactly the model with the fixes, and the history keeps one step for it
    s.set_fix_keep(None)
    assert (s.labels() == fixed).all() and s.auto is s.auto_fixed and s.info()["fix_sliders"]["auto"]
    assert s.history[-1]["action"] == "put the automatic fixes back as set automatically"

    # in between: filled bone turned down step by step takes the longest pieces out first
    fp = s.fix_pieces()["filled"]
    total = len(fp["length_mm"])
    counts = []
    for n in (total, (3 * total) // 4, total // 2, total // 4, 0):
        s.set_fix_keep({"filled": n})
        lab = s.labels()
        counts.append(int((lab == 1).sum()))
        gone = fp["idx"][fp["starts"][n]:]
        kept = fp["idx"][:fp["starts"][n]]
        assert (lab.reshape(-1)[gone] == 0).all() and (lab.reshape(-1)[kept] == 1).all()
        other = np.ones(lab.size, bool)
        other[gone] = False
        assert (lab.reshape(-1)[other] == fixed.reshape(-1)[other]).all()     # nothing else moves
        if 0 < n < total:
            assert fp["length_mm"][n - 1] <= fp["length_mm"][n]
    assert counts == sorted(counts, reverse=True) and counts[0] > counts[-1], counts
    # one history step while dragging, not one per move
    assert [h["action"] for h in s.history[-2:]] == ["put the automatic fixes back as set automatically",
                                                     "set the automatic fixes"]
    assert s.history[-1]["filled"] == f"0 of {total} pieces"

    # a 3D preview built before a slider moves is out of date, never shown as the model
    s.set_fix_keep(None)
    s.preview(lambda parts: None); wait(s)
    assert s.preview_current()
    s.set_fix_keep({"sealed": 1})
    assert not s.preview_current() and "size_mm" not in s.preview_info
    s.set_fix_keep(None)

    # allowed while the 3D preview is built (it then shows as out of date), never during other steps
    s.job.update(busy=True, task="exporting")
    try:
        s.set_fix_keep({"filled": 0})
        raise AssertionError("changed while exporting")
    except Busy:
        pass
    s.job.update(busy=True, task="building the 3D preview")
    s.set_fix_keep({"filled": 0})
    s.job.update(busy=False, task="")
    s.set_fix_keep(None)

    # a kept 3D preview of the model with the fixes isn't brought back after its sliders change
    s.preview(lambda parts: None); wait(s)
    assert s.set_model("found", shown=[{"name": "bone"}])["changed"]
    assert "fixed" in s._kept_previews
    s.set_fix_keep({"sealed": 0})
    assert (s.labels() == found).all()                 # the model as found doesn't change
    assert s.set_model("fixed")["parts"] is None       # the kept one no longer shows this model
    s.set_fix_keep(None)

    # hand edits stay on top
    z, y, x = (int(v) for v in np.argwhere(fixed == 1)[len(np.argwhere(fixed == 1)) // 2])
    assert s.paint("z", z, [[x, y]], 2.0, 2) > 0
    edited = s.edits != NO_EDIT
    s.set_fix_keep({k: 0 for k in kinds})
    assert (s.labels()[edited] == 2).all()
    s.set_fix_keep(None)
    assert s.undo()

    # print files and report say what was turned down; all the way up says "automatically"
    with tempfile.TemporaryDirectory() as tmp:
        s.export(tmp, "auto"); wait(s)
        a = s.job["result"]["folder"]
        assert s.job["result"]["turned_down"] == []
        s.set_fix_keep({"filled": 0, "bridged": 0})
        s.export(tmp, "down"); wait(s)
        b = s.job["result"]["folder"]
        assert s.job["result"]["turned_down"] == ["filled bone insides and pinholes", "bone joined across gaps"]
        ra, rb = (json.load(open(os.path.join(d, "report.json"))) for d in (a, b))
        assert "model_note" not in ra and all(v["set"] == "automatically" for v in ra["fix_sliders"].values())
        assert rb["fix_sliders"]["filled"] == {"pieces_kept": 0, "pieces_found": total, "longest_kept_mm": 0.0,
                                               "ml_kept": 0.0, "ml_left_out": rb["fix_sliders"]["filled"]["ml_left_out"],
                                               "set": "by hand"}
        assert rb["fix_sliders"]["sealed"]["set"] == "automatically"
        assert "not from an injury" in rb["model_note"] and "turned down by hand" in rb["model_note"]
        assert len(rb["fix_joins_left_open"]["bone_joins"]) == len(rb["bone_joins"])
        assert "turned down by hand" in open(os.path.join(b, "viewer.html"), encoding="utf-8").read()
        assert "turned down by hand" not in open(os.path.join(a, "viewer.html"), encoding="utf-8").read()
        assert TURNED_DOWN_NOTE.split("(")[0] in rb["model_note"]
        # the ribs and other bone, plus the spine (its own part)
        va, vb = (sum(trimesh.load(os.path.join(d, f)).volume for f in ("bone.stl", "spine.stl")
                      if os.path.exists(os.path.join(d, f))) for d in (a, b))
        assert vb < va, (va, vb)
    # a new search of the same scan keeps the model chosen, with every fix as set automatically
    s.find_tissues({}); wait(s)
    assert s.model == "fixed"
    assert s.fix_keep == {} and s.info()["fix_sliders"]["auto"] and s.auto is s.auto_fixed


def test_delete_with_a_fix_turned_down_takes_its_hidden_fixes():
    """A bone deleted while its filled inside is turned down stays deleted when that fix is
    turned back up: the hidden inside goes with it. Other bones keep theirs."""
    from ribprint import scan_io
    from ribprint.app.session import NO_EDIT
    s = Session()
    shape = (40, 40, 60)
    s.scan = scan_io.Scan(hu=np.zeros(shape, np.float32), spacing=(1.0, 1.0, 1.0), origin=(0, 0, 0))
    lab = np.zeros(shape, np.uint8)
    lab[10:30, 10:30, 5:20] = 1
    lab[10:30, 10:30, 35:50] = 1
    fixes = np.zeros(shape, np.uint8)
    fixes[13:27, 13:27, 8:17] = seg.FIX_FILLED
    fixes[13:27, 13:27, 38:47] = seg.FIX_FILLED
    s.auto_fixed, s.fixes, s.model = lab, fixes, "fixed"
    s.auto = s._model_labels()
    s.edits = np.full(shape, NO_EDIT, np.uint8)
    s.z_range, s.settings, s.extra = (0, 40), seg.Settings(), {}
    s.set_fix_keep({"filled": 0})
    pc = s.ensure_pieces()
    r = s.delete_piece(pc.at(10, 10, 5), s.pieces_gen, force=True)
    assert r["deleted"] == 20 * 20 * 15, r
    s.set_fix_keep(None)
    now = s.labels()
    assert not now[:, :, :25].any() and (now[:, :, 30:] == lab[:, :, 30:]).all()
    assert s.undo() and (s.labels() == lab).all()


def tlog_name():
    from ribprint import tlog
    return tlog.LOG_NAME


def test_print_service_link_and_reveal_folder():
    """After an export: "Reveal export folder" opens only the folder the app saved to
    (never a path from the page), and the optional "Get this printed" link opens
    links.PRINT_SERVICE_URL in the web browser exactly as written: nothing added to it
    (no file names, folders, scan details or version), no other request made, and
    hidden while no plain https address is set."""
    import socket
    import subprocess
    import webbrowser
    from ribprint import links
    from ribprint.app import server as srv

    shipped = links.PRINT_SERVICE_URL
    # a set address that fails the check would hide the link without a word: it must pass
    assert not shipped or links.print_service_url() == shipped, f"PRINT_SERVICE_URL fails the check: {shipped!r}"
    # the order form, not the page about the app: lotsof3d.com/ribprint is that page, and begins the same way
    order = "https://lotsof3d.com/ribprinted"
    assert shipped == order, shipped
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name, start, end in (("README.md", "### No 3D printer?", "\n## "),
                             (os.path.join("packaging", "release_notes.md"), "and a way to get your model printed.**", "\n\n")):
        with open(os.path.join(root, name), encoding="utf-8") as f:
            part = f.read().split(start, 1)[1].split(end, 1)[0]
        assert re.findall(r"\]\((https://lotsof3d\.com[^)]*)\)", part) == [order], name
        assert not re.search(r"lotsof3d\.com/ribprint(?![\w-])", part), name
    good = "https://example.com/print-request"
    for bad in ("", "http://example.com/x", "https://example.com/x?from=ribprint", "https://example.com/#a",
                "https://user@example.com/", "javascript:alert(1)", "file:///etc/passwd", "https:///x"):
        links.PRINT_SERVICE_URL = bad
        assert links.print_service_url() == "", bad
    links.PRINT_SERVICE_URL = good
    assert links.print_service_url() == good

    opened, launched, outside = [], [], []
    real = (webbrowser.open, subprocess.Popen, socket.socket.connect, getattr(os, "startfile", None))

    def watch_connect(sock, addr):    # any connection the app makes other than to itself
        if not (isinstance(addr, tuple) and addr[0] in ("127.0.0.1", "localhost", "::1")):
            outside.append(addr)
        return real[2](sock, addr)
    webbrowser.open = lambda u, *a, **k: opened.append(u) or True
    subprocess.Popen = lambda cmd, *a, **k: launched.append(list(cmd))
    os.startfile = lambda p, *a, **k: launched.append([p])
    socket.socket.connect = watch_connect
    app = srv.App()
    httpd, url = srv.start(app, 0)
    base, key = url.split("/?")[0], app.token
    try:
        with tempfile.TemporaryDirectory() as tmp:
            assert _api(base, key, "reveal_export", {}) == {"opened": False}     # nothing exported yet
            assert not launched
            out = os.path.join(tmp, "Test 2026-12-19 10-00")
            os.makedirs(out)
            open(os.path.join(out, "print_model.3mf"), "wb").close()
            app.session.last_export_dir = out
            # a folder sent by the page is never used: only the app's own export folder
            assert _api(base, key, "reveal_export", {"folder": tmp})["opened"]
            assert len(launched) == 1 and any(out in a for a in launched[0]), launched
            assert not any(a == tmp for a in launched[0])

            assert _api(base, key, "print_service")["available"]
            r = _api(base, key, "open_print_service", {"folder": out, "title": "Jane Testpatient",
                                                       "url": "https://evil.example/"})
            assert r == {"opened": True} and opened == [good], opened   # exactly the set address
            links.PRINT_SERVICE_URL = good + "?scan=1"                     # odd address: not opened at all
            assert not _api(base, key, "print_service")["available"]
            assert _api(base, key, "open_print_service", {}) == {"opened": False} and opened == [good]
            links.PRINT_SERVICE_URL = ""                                   # not set: link hidden, nothing opened
            assert _api(base, key, "print_service") == {"available": False, "name": links.PRINT_SERVICE_NAME}
            assert _api(base, key, "open_print_service", {}) == {"opened": False} and opened == [good]
            assert not outside, outside                                    # no request left this computer
    finally:
        httpd.shutdown()
        webbrowser.open, subprocess.Popen, socket.socket.connect = real[:3]
        if real[3] is None:
            del os.startfile
        else:
            os.startfile = real[3]
        links.PRINT_SERVICE_URL = shipped
    # the page asks the app to open the link with an empty request (nothing to add to it),
    # shows the buttons only after an export, and keeps the link out of the way
    page = (srv.WEB / "app.html").read_text(encoding="utf-8")
    js = (srv.WEB / "app.js").read_text(encoding="utf-8")
    for el in ('id="exportDone" hidden', 'id="btnReveal"', 'id="printService" hidden', 'id="btnPrintService"',
               "Don't have a 3D printer?", "Get this printed by Lotsof3D", "Nothing is uploaded automatically"):
        assert el in page, el
    assert page.index('id="btnExport"') < page.index('id="exportDone"')
    assert 'api("open_print_service", {})' in js and 'api("reveal_export", {})' in js
    assert "window.open" not in js and "location.href =" not in js
    with open(os.path.join(os.path.dirname(HERE), "ribprint", "links.py"), encoding="utf-8") as f:
        assert "PRINT_SERVICE_URL = " in f.read()


def test_inspect_open_rim():
    from ribprint import scan_io
    from ribprint.app.session import NO_EDIT
    s = Session()
    shape = (15, 15, 15)
    s.scan = scan_io.Scan(np.full(shape, 70, np.float32), (1, 1, 1), (0, 0, 0))
    s.edits = np.full(shape, NO_EDIT, np.uint8)
    s.auto = np.zeros(shape, np.uint8)
    s.auto[6:9, 3:12, 3:12] = 1
    s.auto[6:9, 5:10, 5:10] = 0
    s.edits[7, 7, 7] = 1
    before = s.labels()
    p = s.inspect_voxel(7, 7, 7)
    assert p["value"] == 70 and p["automatic"] == "nothing" and p["edit"] == "bone"
    assert p["enclosed"] == ["top-down"] and np.array_equal(s.labels(), before)
    s.auto[7, 7, :7] = 0
    assert s.inspect_voxel(7, 7, 7)["enclosed"] == []


def test_fix_provenance_and_export_selection():
    from ribprint import scan_io
    from ribprint.app.session import NO_EDIT
    s = Session()
    shape = (2, 1, 6)
    s.scan = scan_io.Scan(np.zeros(shape, np.float32), (1, 1, 1), (0, 0, 0))
    s.edits = np.full(shape, NO_EDIT, np.uint8)
    s.auto_fixed = np.zeros(shape, np.uint8)
    s.fixes = np.zeros_like(s.auto_fixed)
    s.auto_fixed[0, 0] = [1, 3, 3, 1, 1, 1]
    s.fixes[0, 0] = [seg.FIX_WALL, seg.FIX_PAD | seg.FIX_WAS_BONE, seg.FIX_PAD,
                     seg.FIX_MARROW | seg.FIX_WAS_DISC, seg.FIX_BRIDGED | seg.FIX_WAS_CARTILAGE, seg.FIX_BRIDGED]
    s.model = "fixed"
    s.auto = s._model_labels()
    assert s.inspect_voxel(0, 0, 4)["fix"] and not s.inspect_voxel(0, 0, 4)["fix_left_out"]

    def exported(z=(0, 2)):
        return seg.export_fixes(s.fixes, z, s.auto, s.edits, NO_EDIT, s.model == "found")

    assert exported()["bridge_materials"] == ["bone"]
    assert s.inspect_voxel(0, 0, 0)["automatic"] == "bone"
    assert exported()["exported_bone_bridge_over_cartilage_voxels"] == 1
    assert not exported((1, 2))["bridge_materials"]
    s.edits[0, 0, 4] = 0
    assert exported()["bridge_materials"] == ["bone"]
    s.edits[0, 0, 5] = 0
    assert not exported()["bridge_materials"]
    s.set_model("found")
    # as found: the wall traced on the scan stays, and is said; every guess is out
    assert exported()["exported_fix_voxels"] == {n: int(n == "wall") for n in seg.FIX_NAMES.values()}
    assert "thin bone walls" in exported()["repair_note"] and "corrections" not in exported()["repair_note"]
    assert s.labels()[0, 0].tolist() == [1, 1, 0, 3, 0, 0]
    probe = s.inspect_voxel(0, 0, 4)
    assert probe["automatic"] == "cartilage" and probe["edit"] == "nothing" and probe["fix"]
    # a guess is said to be left out of this model; a wall followed on the scan is in it
    assert probe["fix_left_out"] is True and s.inspect_voxel(0, 0, 0)["fix_left_out"] is False
    s.edits.fill(NO_EDIT)
    assert s.labels()[0, 0].tolist() == [1, 1, 0, 3, 2, 0]
    # a pad drawn over a traced wall gives it back as found; walled-in marrow stays too
    s.fixes[0, 0, 1], s.fixes[0, 0, 5] = seg.FIX_PAD, seg.FIX_INSIDE
    s.auto = s._model_labels()
    assert s.labels()[0, 0].tolist() == [1, 0, 0, 3, 2, 1]
    assert exported()["exported_fix_voxels"]["inside"] == 1 and s.inspect_voxel(0, 0, 5)["fix"]


def _tiny_series(folder, heights, uid, first=0, **tags):
    """A few small made-up slices at the given heights (mm)."""
    import pydicom
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
    os.makedirs(folder, exist_ok=True)
    for i, z in enumerate(heights):
        meta = pydicom.dataset.FileMetaDataset()
        meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = CTImageStorage, generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = pydicom.dataset.FileDataset(None, {}, file_meta=meta, preamble=bytes(128))
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.Modality = uid + ".1", uid, "CT"
        ds.SeriesDescription, ds.InstanceNumber = "CHEST", first + i + 1
        ds.ImagePositionPatient, ds.ImageOrientationPatient = [0, 0, float(z)], [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing, ds.SliceThickness, ds.Rows, ds.Columns = [1, 1], 2, 16, 16
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleIntercept, ds.RescaleSlope = 0, 1
        ds.PixelData = np.full((16, 16), round(z), np.int16).tobytes()
        for k, v in tags.items():
            setattr(ds, k, v)
        ds.save_as(os.path.join(folder, f"{first + i:04d}.dcm"), enforce_file_format=True)


def test_thick_slices_are_said_before_the_search():
    """What ribprint works best with is said as soon as a scan is open, not after minutes of waiting. A sharp scan
    gets no such note, and nothing promises that its model is right."""
    from ribprint import scan_io
    assert scan_io.sharpness_note(0.8) == scan_io.sharpness_note(1.25) == scan_io.sharpness_note(1.5) == []
    with tempfile.TemporaryDirectory() as tmp:
        for name, step, said in (("sharp", 1.0, False), ("thick", 2.5, True)):
            d = os.path.join(tmp, name)
            _tiny_series(d, [step * i for i in range(40)], "1.2.3.4")
            s = Session()
            s.open(d)
            wait(s)
            notes = s.info()["scan_warnings"]
            assert (len(notes) == 1 and "2.5 mm apart" in notes[0] and "1.25 mm or thinner" in notes[0]) if said else not notes, notes


def test_missing_slices_are_said():
    """A scan with slices missing opens with a warning that also reaches the search's
    warnings (and so report.json and the page). An even one, rounded or not, has none."""
    from ribprint import scan_io
    with tempfile.TemporaryDirectory() as tmp:
        z = [2.0 * i for i in range(40)]
        for name, heights, words in (("even", z, None), ("rounded", [round(0.625 * i, 1) for i in range(40)], None),
                                     ("hole", z[:15] + z[22:], "About 7 slice(s) seem to be missing"),
                                     ("one", z[:15] + z[16:], "About 1 slice(s) seem to be missing"),
                                     ("doubled", z + z[:20], "same height as another")):
            d = os.path.join(tmp, name)
            _tiny_series(d, heights, "1.2.3.4")
            w = scan_io.load_scan(d).warnings
            assert (not w) if words is None else (len(w) == 1 and words in w[0]), (name, w)
        s = Session()
        s.open(os.path.join(tmp, "hole"))
        wait(s)
        assert "missing" in s.info()["scan_warnings"][0]
        assert any(line.startswith("Warning: About 7") for line in s.job["log"])


def test_tilted_scan_is_said():
    """Slices that shift sideways (a tilted scanner) make a slanted model: said when the scan
    opens and in the search's warnings. A straight stack, also one seen at an angle, has none."""
    import pydicom
    from ribprint import scan_io
    with tempfile.TemporaryDirectory() as tmp:
        z = [2.0 * i for i in range(40)]
        c, s = np.cos(0.3), np.sin(0.3)
        for name, across, place, tilted in (
                ("straight", [1, 0, 0, 0, 1, 0], lambda h: [5, 7, h], False),
                ("oblique", [1, 0, 0, 0, c, s], lambda h: [0, -s * h, c * h], False),
                ("tilted", [1, 0, 0, 0, c, s], lambda h: [0, 0, h], True),
                ("shifted", [1, 0, 0, 0, 1, 0], lambda h: [0, h / 4, h], True)):
            d = os.path.join(tmp, name)
            _tiny_series(d, z, "1.2.3.5")
            for i, h in enumerate(z):
                f = os.path.join(d, f"{i:04d}.dcm")
                ds = pydicom.dcmread(f)
                ds.ImageOrientationPatient, ds.ImagePositionPatient = across, [float(v) for v in place(h)]
                ds.save_as(f)
            files = [os.path.join(d, f) for f in sorted(os.listdir(d))]
            w = scan_io.slice_warnings(files)
            assert any("slanted" in x for x in w) == tilted and len(w) == int(tilted), (name, w)
        s = Session()
        s.open(os.path.join(tmp, "shifted"))
        wait(s)
        assert "slanted" in s.info()["scan_warnings"][0]
        assert any(line.startswith("Warning: This scan was made with the scanner tilted") for line in s.job["log"])


def test_series_split_over_folders_is_whole():
    """One series in two folders, some slices in both: listed once and opened whole, in order."""
    import shutil
    from ribprint import scan_io
    with tempfile.TemporaryDirectory() as tmp:
        z = [2.0 * i for i in range(40)]
        a, b = os.path.join(tmp, "A"), os.path.join(tmp, "B")
        _tiny_series(b, z[:12], "1.2.3.4")
        _tiny_series(a, z[12:], "1.2.3.4", first=12)
        shutil.copy(os.path.join(a, "0012.dcm"), os.path.join(b, "copy.dcm"))
        listed = scan_io.list_series(tmp)
        assert [e["slices"] for e in listed] == [40], listed
        for uid in (None, listed[0]["uid"]):
            scan = scan_io.load_scan(tmp, uid)
            assert scan.hu[:, 0, 0].tolist() == z and scan.spacing[0] == 2.0 and not scan.warnings


def test_private_scan_copies():
    import zipfile
    from pathlib import Path
    from unittest.mock import patch
    from ribprint import scan_io, tlog, __main__ as cli
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "source", Path(tmp) / "DOE JANE"
        uid = "1.2.345.6789"
        _tiny_series(src, [0, 2, 4], uid, PatientName="DOE^JANE", PatientID="FAKE12345",
                     PatientBirthDate="19800101", SeriesDescription="CHEST DOE JANE", RescaleSlope=0.125,
                     ImageOrientationPatient=[0.8, 0.6, 0, -0.6, 0.8, 0])
        _tiny_series(src, [10, 12, 14, 16], "1.2.3.8", first=10)
        s = Session()
        s.open(str(src), uid); wait(s)
        with patch.object(s, "_find", side_effect=RuntimeError("search failed")):
            s.find_tissues({})
            while s.job["busy"]:
                time.sleep(0.01)
            assert "search failed" in s.job["error"]
        s.save_scan(str(out), "edited report " + str(out)); wait(s)
        archive, = out.iterdir()
        assert archive.name in s.job["result"]["message"]
        with zipfile.ZipFile(archive) as z:
            assert set(z.namelist()) == {"README.txt", "report.txt", "scan.nrrd",
                                         *(f"DICOM/slice_{i:05d}.dcm" for i in range(3))}
            assert z.read("report.txt").startswith(b"edited report")
            for name in z.namelist():
                for secret in (b"DOE", b"JANE", b"FAKE12345", b"19800101", uid.encode()):
                    assert secret not in name.encode() + z.read(name)
            z.extractall(out)
        for file in (out / "scan.nrrd", out / "DICOM"):
            reopened = scan_io.load_scan(str(file))
            assert np.array_equal(reopened.hu, s.scan.hu)
            assert reopened.hu[1, 0, 0] == 0.25
            assert reopened.direction == s.scan.direction and reopened.spacing == s.scan.spacing
        plain = tlog.save_report(str(out), "edited report")
        assert Path(plain).read_text() == "edited report"
        before = archive.read_bytes()
        with np.testing.assert_raises(FileExistsError):
            scan_io.save_private_report(s.scan, out, "")
        assert archive.read_bytes() == before
        failed = Path(tmp) / "copy-destination"
        with patch.object(scan_io.os, "replace", side_effect=OSError("disk full")):
            with np.testing.assert_raises(OSError):
                scan_io.save_private_report(s.scan, failed, "")
            with np.testing.assert_raises(OSError):
                scan_io.save_nrrd(s.scan, failed)
        assert not list(failed.iterdir())
        s.save_scan(str(out)); wait(s)
        copy = out / "CHEST.nrrd"
        assert copy.name in s.job["result"]["message"]
        before = copy.read_bytes()
        with np.testing.assert_raises(FileExistsError):
            scan_io.save_nrrd(s.scan, out)
        assert copy.read_bytes() == before
        with patch.object(sys, "argv", ["ribprint", str(src), "--nrrd-to", str(failed)]), patch.object(tlog, "setup"):
            cli.main()
        assert np.array_equal(scan_io.load_scan(str(failed / "CHEST.nrrd")).hu, scan_io.load_scan(str(src)).hu)
        (src / "0001.dcm").unlink()
        partial, note = scan_io.save_private_report(s.scan, Path(tmp) / "partial", "")
        with zipfile.ZipFile(partial) as z:
            assert "incomplete" in note and note.encode() in z.read("README.txt")
        # a copied file is a new one on the disk, but still the same slice; another scan's is not
        two = src / "0002.dcm"
        raw, when = two.read_bytes(), two.stat().st_mtime_ns
        two.unlink(); two.write_bytes(raw); os.utime(two, ns=(when, when))
        assert "Only 2 of 3" in scan_io.save_private_report(s.scan, Path(tmp) / "same", "")[1]
        os.utime(two, ns=(when + 10**9, when + 10**9))
        assert "Only 1 of 3" in scan_io.save_private_report(s.scan, Path(tmp) / "changed", "")[1]
        s.open(str(copy)); wait(s)
        s.save_scan(str(failed), "single file"); wait(s)
        with zipfile.ZipFile(failed / archive.name) as z:
            assert set(z.namelist()) == {"README.txt", "report.txt", "scan.nrrd"}


def test_saved_scan_says_which_warnings_it_loses():
    import contextlib, io, zipfile
    from unittest.mock import patch
    from ribprint import scan_io, tlog, __main__ as cli
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "src")
        _tiny_series(src, [0, 2, 4, 20, 22], "1.2.3.4")
        s = Session()
        s.open(src); wait(s)
        lost, = s.scan.warnings
        s.save_scan(os.path.join(tmp, "a")); wait(s)
        assert lost in s.job["result"]["message"]
        path, _ = scan_io.save_private_report(s.scan, tmp, "")
        with zipfile.ZipFile(path) as z:
            assert lost in z.read("README.txt").decode()
        said = io.StringIO()
        with patch.object(sys, "argv", ["ribprint", src, "--nrrd-to", os.path.join(tmp, "b")]), \
                patch.object(tlog, "setup"), contextlib.redirect_stdout(said):
            cli.main()
        assert lost in said.getvalue()


def test_unsafe_scan_copies_refused():
    from ribprint import scan_io
    with tempfile.TemporaryDirectory() as tmp:
        src, out = os.path.join(tmp, "src"), os.path.join(tmp, "out")
        for tags in ({"BurnedInAnnotation": "YES"}, {"SeriesDescription": "SCREENSHOT"}, {"Modality": "MR"}):
            _tiny_series(src, [0, 2, 4], "1.2.3.4", **({"Modality": "MR"} if "Modality" in tags else {}))
            _tiny_series(src, [6], "1.2.3.4", first=3, **tags)
            scan = scan_io.load_scan(src)
            with np.testing.assert_raises(ValueError):
                scan_io.save_nrrd(scan, out)
            with np.testing.assert_raises(ValueError):
                scan_io.save_private_report(scan, out, "")
            assert os.listdir(out) == []
        color = scan_io.Scan(hu=np.zeros((3, 4, 4, 3), np.float32), spacing=(1, 1, 1), origin=(0, 0, 0))
        with np.testing.assert_raises(ValueError):
            scan_io.save_nrrd(color, out)
        assert os.listdir(out) == []


def test_anonymous_copy_blanks_all_patient_fields():
    import pydicom
    from ribprint import scan_io
    with tempfile.TemporaryDirectory() as tmp:
        src, out = os.path.join(tmp, "scan"), os.path.join(tmp, "anon")
        _tiny_series(src, [0, 2, 4], "1.2.3.4", PregnancyStatus=3, SmokingStatus="YES", PatientSexNeutered="ALTERED",
                     PatientWeight=70, PatientName="DOE^JANE")
        assert scan_io.anonymize_dicom_folder(src, out) == 3
        ds = pydicom.dcmread(os.path.join(out, "slice_00000.dcm"))
        left = [(e.keyword, e.value) for e in ds if e.tag.group == 0x10 and e.value not in ("", None)]
        assert left == [("PatientName", "ANONYMOUS")], left


def test_failed_export_leaves_nothing_behind():
    """An export that breaks off must not leave a few files that look like a finished model."""
    from unittest.mock import patch
    from ribprint import scan_io
    from ribprint.app import session as mod
    s = Session()
    shape = (20, 40, 40)
    s.scan = scan_io.Scan(np.zeros(shape, np.float32), (1.0, 1.0, 1.0), (0, 0, 0))
    s.auto = s.auto_fixed = np.zeros(shape, np.uint8)
    s.auto[4:16, 8:20, 8:20], s.auto[4:16, 24:32, 8:20] = 1, 2
    s.fixes, s.edits, s.z_range = np.zeros(shape, np.uint8), np.full(shape, 255, np.uint8), (0, 20)

    def export(where):
        s.export(where)
        while s.job["busy"]:
            time.sleep(0.02)
    full = OSError(28, "No space left on device")
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "mine.txt"), "w") as f:
            f.write("keep")
        with patch.object(mod.threemf, "save_3mf", side_effect=full):
            export(tmp)
            assert "No space" in s.job["error"] and "was removed" in s.job["error"], s.job["error"]
            assert os.listdir(tmp) == ["mine.txt"] and s.last_export_dir is None
            with patch.object(mod.shutil, "rmtree", side_effect=OSError("in use")):
                export(tmp)
            assert "INCOMPLETE" in s.job["error"]
            assert [n.endswith(" INCOMPLETE") for n in sorted(os.listdir(tmp))] == [True, False]
        export(tmp)
        assert not s.job["error"] and "report.json" in os.listdir(s.last_export_dir)


def test_command_line_never_mixes_models():
    """A folder that already holds a model is refused and left alone; a run that fails takes
    its own files away; single-file scans can be anonymized from the command line."""
    import SimpleITK as sitk
    from unittest.mock import patch
    from ribprint import __main__ as cli, pipeline
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "metal.stl"), "w") as f:
            f.write("old")
        try:
            pipeline.convert("no such scan", tmp)
            raise AssertionError("mixed two models")
        except FileExistsError as e:
            assert "metal.stl" in str(e)
        assert os.listdir(tmp) == ["metal.stl"]

        @pipeline._whole_or_nothing
        def breaks(scan_path, out_dir):
            for n in ("bone.stl", "notes.txt"):
                open(os.path.join(out_dir, n), "w").close()
            raise OSError("disk full")
        out = os.path.join(tmp, "out")
        os.mkdir(out)
        try:
            breaks("", out)
            raise AssertionError("the error was hidden")
        except OSError:
            assert os.listdir(out) == ["notes.txt"]
        scan, anon = os.path.join(tmp, "Jane Doe.nrrd"), os.path.join(tmp, "anon")
        sitk.WriteImage(sitk.GetImageFromArray(np.zeros((4, 8, 8), np.int16)), scan)
        with patch.object(sys, "argv", ["ribprint", scan, "--anonymize-to", anon]), patch.object(cli.tlog, "setup"):
            cli.main()
        assert os.listdir(anon) == ["scan_anonymous.nrrd"]


def test_scrub_blanks_folders_below_the_scan():
    from ribprint import tlog
    home = os.path.expanduser("~")
    with patch_private(tlog):
        tlog.private(r"D:\CT CD", "scan")
        for c in (r"D:\CT CD\DOE_JANE\IM1.dcm", r"D:\CT CD 2\DOE_JANE\IM1.dcm", "D:/CT CD/DOE, JANE/IM1.dcm",
                  r"D:\\CT CD\\DOE_JANE\\IM1.dcm", home + r"\Desktop\DOE JANE CT\IM1.dcm",
                  home + "/Desktop/Doe, Jane/IM1.dcm", home + "/scans/O'Jane.dcm", r"E:\Doe, Jane\IM1.dcm"):
            out = tlog.scrub(f"could not read {c}")
            assert "jane" not in out.lower() and "doe" not in out.lower(), (c, out)
            assert tlog.scrub(out) == out, out
        assert tlog.scrub(f'File "{home}/x/ribprint/app/session.py", line 3') == 'File "~/app/session.py", line 3'


def patch_private(tlog):
    from unittest.mock import patch
    return patch.dict(tlog._private, clear=True)


if __name__ == "__main__":
    test_inspect_open_rim()
    test_fix_provenance_and_export_selection()
    t = time.time()
    test_scrub_paths_and_ids()
    test_thick_slices_are_said_before_the_search()
    test_missing_slices_are_said()
    test_tilted_scan_is_said()
    test_series_split_over_folders_is_whole()
    test_private_scan_copies()
    test_saved_scan_says_which_warnings_it_loses()
    test_unsafe_scan_copies_refused()
    test_anonymous_copy_blanks_all_patient_fields()
    test_failed_export_leaves_nothing_behind()
    test_command_line_never_mixes_models()
    test_scrub_blanks_folders_below_the_scan()
    test_log_is_capped_and_crashes_are_caught()
    test_troubleshooting_log_keeps_patient_details_out()
    test_time_estimate_grows_with_scan_size()
    test_picks_soft_tissue_series()
    test_series_grain_recommendation()
    test_list_series_skips_unreadable_header()
    test_slice_shows_edits_without_copying_the_scan()
    test_faint_overlay_is_display_only()
    test_cut_cartilage_is_said_and_shown()
    test_find_tissues_ignores_removed_controls()
    test_cartilage_noise_controls()
    test_empty_preview_says_so()
    test_old_model_not_served_after_opening_another_scan()
    test_gaps_are_listed_and_never_drawn()
    test_stop_frees_the_app_at_once()
    test_stop_and_store_never_mix()
    test_steps_wait_for_a_stopped_one()
    test_no_big_work_beside_a_stopped_step()
    test_failed_model_switch_keeps_the_preview()
    test_fix_slider_all_or_nothing()
    test_height_set_by_hand_beats_the_automatic_one()
    test_last_export_is_of_the_model_shown()
    test_stop_never_waits_for_whole_volume_work()
    test_stop_between_counting_discs_and_calcium()
    test_a_stopped_steps_record_is_closed()
    test_page_after_stop()
    test_page_enlarge()
    test_gaps_and_marrow_are_told_the_same_everywhere()
    test_stop_while_reading_files()
    test_metal_is_its_own_part()
    test_spinal_canal_is_its_own_part()
    test_canal_never_covers_or_loses_anything()
    test_canal_is_in_both_models_and_never_over_tissue()
    test_skin_metal_shows_and_prints_only_if_chosen()
    test_possible_skin_markers_show_and_print_only_if_chosen()
    test_every_scan_starts_as_found()
    test_one_search_two_models()
    test_fix_pieces_shortest_first()
    test_fix_sliders()
    test_delete_with_a_fix_turned_down_takes_its_hidden_fixes()
    test_switching_back_shows_the_kept_3d_model()
    test_delete_in_the_model_as_found_takes_its_hidden_fixes()
    test_delete_never_takes_found_tissue_through_paint()
    test_app_flow()
    test_export_folder_names()
    test_open_nrrd_file()
    test_theme_setting_is_remembered()
    test_update_check()
    test_print_service_link_and_reveal_folder()
    test_fill_sealed_hollows_is_a_choice()
    test_height_change_while_building_is_not_mixed_in()
    test_search_record_is_of_the_search_behind_the_model()
    test_slab_masks_match_whole_volume()
    test_preview_keeps_true_thickness()
    print(f"App test passed ({time.time() - t:.0f}s)")

