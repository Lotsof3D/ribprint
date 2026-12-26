"""Self-check for the packaged app. The build robot runs it after every build:

    ribprint.exe --self-test result.txt

It makes a small fake chest CT (no real patient data), saves it as DICOM files,
runs the whole converter on it, removes the fake patient details, and starts the
app's local web server once. The report goes to result.txt (packaged apps may
have no console). Exit code 0 means everything the app needs was packed inside."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import traceback
import urllib.request

import numpy as np

FAKE_NAME = "SELFTEST^FAKE"
SPACING = (2.5, 2.0, 2.0)          # mm between slices, rows, columns


def _tube(vol, pts, radius, hu, spacing=SPACING):
    """Paint a round tube of `hu` along a list of (z, y, x) points in mm."""
    nz, ny, nx = vol.shape
    for p0, p1 in zip(pts[:-1], pts[1:]):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        steps = max(2, int(np.linalg.norm(p1 - p0) / 0.7))
        for t in np.linspace(0, 1, steps):
            c = p0 + (p1 - p0) * t
            lo = [max(0, int((c[i] - radius) / spacing[i]) - 1) for i in range(3)]
            hi = [min(vol.shape[i], int((c[i] + radius) / spacing[i]) + 2) for i in range(3)]
            z, y, x = np.ogrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            d2 = ((z * spacing[0] - c[0]) ** 2 + (y * spacing[1] - c[1]) ** 2
                  + (x * spacing[2] - c[2]) ** 2)
            vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]][d2 <= radius ** 2] = hu


def fake_chest(seed=1):
    """A small fake chest: body, spine with discs, breastbone, and four ribs that
    join the breastbone through cartilage. Values are in Hounsfield units."""
    nz, ny, nx = 48, 110, 150
    sz, sy, sx = SPACING
    cy, cx = ny * sy / 2, nx * sx / 2                     # body center in mm
    y, x = np.mgrid[0:ny, 0:nx]
    yy, xx = y * sy - cy, x * sx - cx                     # mm from the body center (+y = back)
    vol = np.full((nz, ny, nx), -1000, np.float32)
    vol[:, (xx / 135.0) ** 2 + (yy / 95.0) ** 2 <= 1] = -100   # fat under the skin
    vol[:, (xx / 125.0) ** 2 + (yy / 85.0) ** 2 <= 1] = 40     # muscle and organs
    for side in (-1, 1):                                    # lungs
        lung = ((xx - side * 62) / 48.0) ** 2 + ((yy + 5) / 55.0) ** 2 <= 1
        vol[:, lung] = -820
    # spine: vertebrae (hard shell, softer middle) with discs between them
    for k in range(5):
        z0 = 4 + k * 9
        body_v = ((xx / 17.0) ** 2 + ((yy - 52) / 14.0) ** 2 <= 1)
        core = ((xx / 14.0) ** 2 + ((yy - 52) / 11.0) ** 2 <= 1)
        vol[z0:z0 + 6, body_v] = 650
        vol[z0:z0 + 6, core] = 260
        if k < 4:
            vol[z0 + 6:z0 + 9, body_v] = 95                  # disc
    # breastbone at the front
    bz0, bz1 = 6, 42
    sternum = (np.abs(xx) <= 13) & (np.abs(yy + 74) <= 5)
    vol[bz0:bz1, sternum] = 450
    # ribs (bone) from the spine round to the front, then cartilage to the breastbone
    for side in (-1, 1):
        for zc in (14 * sz, 32 * sz):
            pts = _rib_path(zc, side, cy, cx)
            _tube(vol, pts["bone"], 5.0, 600)
            _tube(vol, pts["cartilage"], 5.0, 120)
    rng = np.random.default_rng(seed)
    vol += rng.normal(0, 12, vol.shape).astype(np.float32)
    return vol


def _rib_path(zc, side, cy, cx):
    """Points (mm) for one rib: bone from beside the spine, round the side of the
    chest to the front, then cartilage on to the edge of the breastbone."""
    bone = []
    for t in np.linspace(0, 1, 30):
        phi = np.deg2rad(80 - 140 * t)            # 80 degrees = by the spine, -60 = at the front
        bone.append((zc - 8 * t, cy + 72 * np.sin(phi), cx + side * 110 * np.cos(phi)))
    end = bone[-1]
    cart = [end, (end[0] - 3, cy - 74, cx + side * 15)]
    return {"bone": bone, "cartilage": cart}


def write_dicom(vol, folder):
    """Save the fake scan as a DICOM series, with fake patient details to remove."""
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
    os.makedirs(folder, exist_ok=True)
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    sz, sy, sx = SPACING
    nz, ny, nx = vol.shape
    for k in range(nz):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
        ds.Modality, ds.SeriesDescription = "CT", "SELF TEST FAKE CHEST"
        ds.PatientName, ds.PatientID, ds.PatientBirthDate = FAKE_NAME, "SELFTEST0001", "19700101"
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
        ds.InstanceNumber = k + 1
        ds.ImagePositionPatient = [-(nx / 2) * sx, -(ny / 2) * sy, k * sz]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing, ds.SliceThickness = [sy, sx], sz
        ds.Rows, ds.Columns = ny, nx
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleIntercept, ds.RescaleSlope = -1024, 1
        ds.PixelData = np.clip(vol[k] + 1024, -32768, 32767).astype(np.int16).tobytes()
        ds.save_as(os.path.join(folder, f"IM{k:04d}.dcm"), enforce_file_format=True)


def run(report_path: str | None = None) -> int:
    lines, failed = [], []

    def note(text):
        lines.append(text)
        print(text, flush=True)

    def check(name, fn, required=True):
        t0 = time.time()
        try:
            res = fn()
            extra = f": {res}" if isinstance(res, str) and res else ""
            note(f"OK    {name} ({time.time() - t0:.1f}s){extra}")
            return res
        except Exception:
            tag = "FAIL" if required else "WARN"
            if required:
                failed.append(name)
            note(f"{tag}  {name} ({time.time() - t0:.1f}s)\n" + traceback.format_exc())
            return None

    from ribprint import __version__
    note(f"ribprint {__version__} self-test on {sys.platform}, Python {sys.version.split()[0]}, "
         f"packaged={bool(getattr(sys, 'frozen', False))}")

    def imports():
        import pydicom
        import scipy
        import SimpleITK as sitk
        import skimage
        import trimesh
        import fast_simplification  # noqa: F401
        return (f"numpy {np.__version__}, scipy {scipy.__version__}, scikit-image {skimage.__version__}, "
                f"SimpleITK {sitk.Version_VersionString()}, pydicom {pydicom.__version__}, "
                f"trimesh {trimesh.__version__}")
    check("libraries load", imports)

    def window_toolkit():
        import webview
        from webview._version import __version__ as ver
        if sys.platform == "win32":
            import webview.platforms.winforms  # noqa: F401  (Edge WebView2 window)
        elif sys.platform == "darwin":
            import webview.platforms.cocoa  # noqa: F401    (Safari WebKit window)
        else:
            return f"pywebview {ver} (Linux uses the web browser unless GTK or Qt is installed)"
        return f"pywebview {ver} with the {sys.platform} window"
    # the app still works without its own window (it opens the web browser), so only warn
    check("app window toolkit", window_toolkit, required=False)

    with tempfile.TemporaryDirectory(prefix="ribprint_selftest_") as tmp:
        scan_dir, out_dir, anon_dir = (os.path.join(tmp, d) for d in ("scan", "out", "anon"))
        vol = check("make fake scan", fake_chest)
        if vol is not None:
            check("save fake scan as DICOM", lambda: write_dicom(vol, scan_dir))

            def nrrd():
                import SimpleITK as sitk
                from ribprint import scan_io
                f = os.path.join(tmp, "fake.nrrd")
                img = sitk.GetImageFromArray(vol.astype(np.int16))
                img.SetSpacing(SPACING[::-1])
                sitk.WriteImage(img, f, useCompression=True)
                entry = scan_io.list_series(f)[0]
                scan = scan_io.load_scan(f, entry["uid"])
                assert scan.hu.shape == vol.shape and abs(scan.spacing[0] - SPACING[0]) < 1e-3
                return f"{entry['slices']} slices read back"
            check("open a one-file scan (.nrrd)", nrrd)

        def convert():
            from ribprint import pipeline
            rep = pipeline.convert(scan_dir, out_dir, log=lambda *_: None,
                                   viewer_title="Self-test")
            parts = rep["parts"]
            assert "bone" in parts and parts["bone"]["triangles"] > 1000, f"too little bone: {parts}"
            assert os.path.getsize(os.path.join(out_dir, "viewer.html")) > 20000, "viewer.html too small"
            import zipfile
            with zipfile.ZipFile(os.path.join(out_dir, "print_model.3mf")) as z:
                model = z.read("3D/3dmodel.model").decode()
                assert "Metadata/model_settings.config" in z.namelist(), "3MF part settings missing"
            assert rep["print_3mf"]["parts"] == list(parts), rep["print_3mf"]
            assert model.count("<component ") == len(parts) and 'name="Bone"' in model, "3MF parts missing"
            found = ", ".join(f"{k} {v['triangles']} triangles" for k, v in parts.items())
            return f"{found}; {rep['spinal_discs_found']} discs; 3MF with {len(parts)} parts"
        check("convert scan to 3D print files", convert)

        def shoulder_finder():
            # leaving out the shoulder blades uses a watershed (compiled code that must be packed in)
            from skimage.segmentation import watershed
            from ribprint import segment as seg
            marks = np.zeros((12, 12, 12), np.int32)
            marks[2, 2, 2], marks[9, 9, 9] = 1, 2
            ws = watershed(np.zeros(marks.shape), marks)
            assert set(np.unique(ws)) == {1, 2}
            assert not seg.shoulder_bones(np.ones((4, 4, 4), bool), None, (1.0, 1.0, 1.0), seg.Settings()).any()
            return "watershed runs"
        check("shoulder blade finder", shoulder_finder)

        def bone_split():
            # clicking a bone deletes that bone only: the model is split into separate bones
            from ribprint import pieces
            lab = np.zeros((40, 60, 60), np.uint8)
            lab[:, 35:41, 27:33] = 1          # a spine up the back
            for z in (8, 20, 32):             # ribs coming off it to each side
                lab[z:z + 3, 36:40, 2:30] = 1
                lab[z:z + 3, 36:40, 30:58] = 1
            pc = pieces.split_all(lab, (2.5, 2.0, 2.0))
            assert "spine" in pc.names and pc.names.count("bone") == 6, pc.names
            # and the spine into vertebrae, at a joint found between them (z = 50 mm)
            pc = pieces.split_all(lab, (2.5, 2.0, 2.0), joints=[{"plane": [50.0, 0.0, 0.0]}])
            assert pc.names.count("vertebra") == 2 and pc.names.count("bone") == 6, pc.names
            return f"{len(pc.names) - 1} pieces"
        check("split the model into separate bones", bone_split)

        def files_private():
            found = []
            for name in os.listdir(out_dir):
                with open(os.path.join(out_dir, name), "rb") as fh:
                    data = fh.read()
                if name.endswith(".3mf"):                  # zipped: look at what's inside
                    import zipfile
                    with zipfile.ZipFile(os.path.join(out_dir, name)) as z:
                        data = b"".join(z.read(n) for n in z.namelist())
                if FAKE_NAME.encode() in data or b"SELFTEST0001" in data:
                    found.append(name)
            assert not found, f"patient details leaked into {found}"
            return f"{len(os.listdir(out_dir))} files, no patient details"
        check("outputs carry no patient details", files_private)

        def decimate():
            import trimesh
            m = trimesh.creation.icosphere(subdivisions=5)
            small = m.simplify_quadric_decimation(face_count=2000)
            assert len(small.faces) < len(m.faces) / 2
            return f"{len(m.faces)} -> {len(small.faces)} faces"
        check("shrink a model for the viewer", decimate)

        def anonymize():
            from ribprint import scan_io
            n = scan_io.anonymize_dicom_folder(scan_dir, anon_dir)
            blob = b"".join(open(os.path.join(anon_dir, f), "rb").read() for f in os.listdir(anon_dir))
            assert n > 0 and FAKE_NAME.encode() not in blob
            return f"{n} files cleaned"
        check("remove patient details from a scan copy", anonymize)

    def server():
        from ribprint.app.server import App, start
        app = App()
        httpd, url = start(app, 0)
        try:
            base = url.split("/?")[0]
            page = urllib.request.urlopen(base + "/", timeout=10).read()
            js = urllib.request.urlopen(base + "/web/app.js", timeout=10)
            core = urllib.request.urlopen(base + "/web/viewer_core.js", timeout=10).read()
            req = urllib.request.Request(base + "/api/status", headers={"X-Ribprint-Key": app.token})
            status = json.loads(urllib.request.urlopen(req, timeout=10).read())
            assert b"ribprint" in page.lower() and len(core) > 1000 and "busy" in status
            assert b'id="work"' in page and "progress" in status, "progress box missing"
            assert b'id="btnReveal"' in page and b'id="btnPrintService"' in page, "export buttons missing"
            req = urllib.request.Request(base + "/api/print_service", headers={"X-Ribprint-Key": app.token})
            assert "available" in json.loads(urllib.request.urlopen(req, timeout=10).read())
            req = urllib.request.Request(base + "/api/stop", data=b"{}", method="POST",
                                         headers={"X-Ribprint-Key": app.token, "Content-Type": "application/json"})
            assert json.loads(urllib.request.urlopen(req, timeout=10).read()) == {"stopping": False}
            return f"app page, progress box, scripts ({js.headers.get('Content-Type')}) and status answer"
        finally:
            httpd.shutdown()
    check("app's local server", server)

    def nvidia_filters():
        from pathlib import Path
        from ribprint import accelerate
        code = Path(accelerate.__file__).with_name("filters.ptx").read_bytes()
        assert b".entry blur(" in code and b".entry grow(" in code and b"\r" not in code, "filters.ptx is damaged"
        state, said = {}, []
        with accelerate.search("auto", said.append, state):
            pass
        packed = f"kernels packed in ({len(code):,} bytes)"
        if state.get("no_gpu"):
            return packed + "; no NVIDIA card on this computer, so searches use the CPU"
        if state.get("reason"):
            return packed + f"; NVIDIA card not used ({state['reason']}), so searches use the CPU"
        return packed + f"; {state['device']} gave the same numbers as the CPU"
    check("NVIDIA graphics card option", nvidia_filters)

    def networks():
        import numpy as np
        from ribprint import anatomy
        assert anatomy.available(), "the networks that name the parts, or onnxruntime, are missing from this copy"
        cube = np.zeros((1, 1, anatomy.PATCH, anatomy.PATCH, anatomy.PATCH), np.float32)
        for file, parts in ((anatomy.RIBS_FILE, 4), (anatomy.SPINE_FILE, 2)):
            out = anatomy._session(file).run(None, {"scan": cube})[0]
            assert out.shape == (1, parts, *cube.shape[2:]) and np.isfinite(out).all(), f"wrong answer: {out.shape}"
        return "both networks load and run on this computer"
    check("networks that name the ribs, cartilage and spine", networks)

    def troubleshooting_log():
        from ribprint import tlog
        folder = tempfile.mkdtemp(prefix="ribprint-log-")
        path = tlog.setup(folder=folder)
        assert path, "the log file could not be made"
        scan = os.path.join(os.path.expanduser("~"), "Scans", "SELFTEST FAKE NAME 1970", "chest.nrrd")
        tlog.private(scan)
        tlog.logger.info(f"Opening {scan}")
        mem, info = tlog.memory(), tlog.system_info()
        assert mem.get("peak_mb") or mem.get("in_use_mb"), f"memory use unknown: {mem}"
        assert info.get("memory_gb"), f"computer memory unknown: {info}"
        text = tlog.report_text("selftest")
        assert "SELFTEST FAKE NAME" not in text and os.path.expanduser("~") not in text, "a path leaked"
        assert "Opening <scan>" in text, "log line missing from the report"
        tlog.closed_normally()
        return f"{info['cpu_cores']} cores, {info['memory_gb']} GB, app using {mem}"
    check("troubleshooting log (memory, computer facts, privacy filter)", troubleshooting_log)

    def licenses():
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "licenses.txt")
        if not getattr(sys, "frozen", False) and not os.path.exists(path):
            return "running from source, nothing packed in"
        text = open(path, encoding="utf-8").read()
        missing = [n for n in ("ribprint", "Python ", "numpy ", "scipy ", "simpleitk ", "pydicom ", "trimesh ")
                   if f"\n{n}".lower() not in text.lower()]
        assert not missing, f"missing: {missing}"
        return f"{len(text) // 1000} kB of license texts"
    check("licenses of the packed-in libraries", licenses)

    note("RESULT: " + ("PASSED" if not failed else "FAILED: " + ", ".join(failed)))
    if report_path:
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    return 0 if not failed else 1
