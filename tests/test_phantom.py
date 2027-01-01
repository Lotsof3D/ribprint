"""End-to-end checks on fake chest CTs. Run:  python tests/test_phantom.py
(or `python -m pytest tests`). No real patient data is used."""
import os
import sys
import tempfile
import threading
import time
from functools import cache

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import euler_number

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import make_phantom  # noqa: E402
import make_phantom_faint as faint  # noqa: E402
import make_phantom_organs as organs  # noqa: E402
from ribprint import bands, mesh as meshlib, pipeline, scan_io, segment, spine, viewer  # noqa: E402

SP = (make_phantom.SZ, make_phantom.SY, make_phantom.SX)


def holes_through(mask):
    """Number of tunnels (holes you could poke a pin through) in a 3D mask."""
    c = ndi.label(mask)[1]
    v = ndi.label(ndi.binary_fill_holes(mask) & ~mask)[1]
    return c + v - euler_number(mask, connectivity=3)


def scores(noise, defects, verbose):
    vol, truth = make_phantom.build(return_truth=True, defects=defects, noise_sd=noise)
    m = segment.segment(vol, SP)
    tb, tc, td, tk = (truth == 1) | (truth == 3), truth == 2, truth == 4, truth == 5
    b, c, d, k = m["bone"], m["cartilage"], m["discs"], m["calcium"]
    # The fake scan has 4 calcium spots loose inside cartilage (findable) and 2 fused
    # to bone (one at a rib tip, one at a disc edge), which the rule can't separate.
    tlab, tn = ndi.label(tk)
    near_true = ndi.binary_dilation(tk, iterations=2)
    klab, kn = ndi.label(k)
    r = {
        "bone_found": (b & tb).sum() / tb.sum(),
        "bone_holes": holes_through(b),
        "cart_dice": 2 * (c & tc).sum() / (c.sum() + tc.sum()),
        "discs": ndi.label(d)[1],
        "disc_precision": (d & td).sum() / max(d.sum(), 1),
        "calcium_found": sum(((tlab == i) & k).sum() > 0.5 * (tlab == i).sum() for i in range(1, tn + 1)),
        "calcium_false": sum(not ((klab == i) & near_true).any() for i in range(1, kn + 1)),
    }
    if verbose:
        print(f"noise {noise} HU, faint spots {defects}: " + ", ".join(
            f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    return r


def test_normal_scan(verbose=False):
    r = scores(25, False, verbose)
    # The thin-wall step (for hollow front rib ends) can leave one tiny ring where a rib
    # of this simple fake meets its cartilage; on a real thin-slice scan it took the
    # rings through the front half of the bone from 93 down to 13.
    assert r["bone_found"] > 0.97 and r["bone_holes"] <= 2
    assert r["cart_dice"] > 0.75
    assert r["discs"] >= 9 and r["disc_precision"] > 0.9   # 9 discs have bone above and below
    assert r["calcium_found"] >= 4 and r["calcium_false"] == 0


def test_noisy_scan_has_no_holes(verbose=False):
    """The problem this tool was made for: scan noise punching holes through vertebrae and ribs."""
    r = scores(55, True, verbose)
    assert r["bone_found"] > 0.95
    assert r["bone_holes"] <= 2          # the old method left 23 here
    assert r["cart_dice"] > 0.6
    assert r["discs"] >= 8 and r["disc_precision"] > 0.85
    assert r["calcium_found"] >= 3 and r["calcium_false"] == 0


def test_files_and_privacy():
    import trimesh
    vol = make_phantom.build()
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "scan")
        make_phantom.write_dicom(vol, src)
        scan = scan_io.load_scan(src)
        assert "PatientName" in scan.phi_found
        import pydicom
        ds = pydicom.dcmread(os.path.join(src, os.listdir(src)[0]))
        path = scan_io.save_nrrd(scan, tmp)
        assert os.path.basename(path) == "CHEST.nrrd"
        with open(path, "rb") as f:
            header = f.read(4096).split(b"\n\n", 1)[0].decode("ascii")
        assert "encoding: gzip" in header and "type: short" in header
        assert [line.split(":")[0] for line in header.splitlines()] == [
            "NRRD0005", "type", "dimension", "space", "sizes", "space directions",
            "space origin", "endian", "encoding"]
        for secret in (ds.PatientName, ds.PatientID, ds.PatientBirthDate, ds.SeriesInstanceUID,
                       ds.StudyInstanceUID, ds.SOPInstanceUID, ds.SeriesDescription, src):
            assert str(secret) not in header + os.path.basename(path)
        reopened = scan_io.load_scan(path)
        assert np.array_equal(reopened.hu, scan.hu)
        assert reopened.spacing == scan.spacing and reopened.origin == scan.origin
        assert reopened.direction == scan.direction
        out = os.path.join(tmp, "out")
        rep = pipeline.convert(src, out, region="whole", log=lambda *a: None)
        for name in ("bone", "spine", "cartilage", "discs", "calcium"):
            assert rep["parts"][name]["watertight"], name
        assert rep["calcium_spots_found"] >= 4
        assert rep["spinal_discs_found"] >= 9
        assert rep["warnings"] == [] and "shoulders_ml" in rep["left_out"]
        assert rep["print_3mf"]["parts"] == ["bone", "spine", "cartilage", "discs", "calcium"]
        assert os.path.exists(os.path.join(out, "spine.stl")) and isinstance(rep["vertebra_joints"], list)
        # the one-color file is one closed outside surface, the size the report says
        assert rep["single_colour"]["watertight"]
        assert all("not watertight" not in w for w in rep["print_warnings"])
        one = trimesh.load(os.path.join(out, "all_parts.stl"))
        assert one.is_watertight and one.is_winding_consistent
        assert np.allclose(one.extents, rep["single_colour"]["size_mm"], atol=0.051)
        assert set(rep["fixes_ml"]) == set(segment.FIX_NAMES.values()) and rep["fixes_ml"]["filled"] > 0
        assert rep["model"] == "with the automatic fixes"
        for f in os.listdir(out):
            data = open(os.path.join(out, f), "rb").read()
            if f.endswith(".3mf"):                      # zipped: check what's inside
                import zipfile
                with zipfile.ZipFile(os.path.join(out, f)) as z:
                    data = b"".join(z.read(n) for n in z.namelist())
            # (long, distinctive strings: short ones like "DOE" turn up by chance in binary data)
            assert b"DOE^JANE" not in data and b"FAKE12345" not in data and b"Fake Hospital" not in data
        anon = os.path.join(tmp, "anon")
        scan_io.anonymize_dicom_folder(src, anon)
        a = scan_io.load_scan(anon)
        assert a.phi_found == ["PatientName"]     # set to ANONYMOUS, everything else blank
        assert a.hu.shape == scan.hu.shape
        anonymize_hard_cases(src, os.path.join(tmp, "anon2"), scan.hu.shape)


def anonymize_hard_cases(src, anon, shape):
    """Patient details that hide in less obvious places on a real scan CD: dates, free
    text, nested sequences, the file header, overlays, the hospital's ID numbers (UIDs),
    the CD's DICOMDIR index and screenshots with the name burned into the picture."""
    import pydicom
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    first = pydicom.dcmread(os.path.join(src, sorted(os.listdir(src))[0]))
    secrets = [b"DOE^JANE", b"FAKE12345", b"Fake Hospital", b"20260122", b"HOSP_CT1", b"ACC998877",
               b"Dr Who", str(first.StudyInstanceUID).encode(), str(first.SeriesInstanceUID).encode()]
    for name in os.listdir(src):
        p = os.path.join(src, name)
        ds = pydicom.dcmread(p)
        secrets.append(str(ds.SOPInstanceUID).encode())
        ds.StudyDate, ds.ImageComments, ds.AccessionNumber = "20260122", "DOE^JANE follow-up", "ACC998877"
        ds.PatientAge, ds.PatientSex = "045Y", "F"
        ds.SeriesDescription = "LOW DOSE CHEST LUNG Dr Who"      # a real CT, not a dose report
        ds.file_meta.SourceApplicationEntityTitle = "HOSP_CT1"
        other = Dataset()
        other.PatientID = "FAKE12345"
        ds.OtherPatientIDsSequence = Sequence([other])
        nested = Dataset()
        nested.PatientName, nested.PatientID = "DOE^JANE", "FAKE12345"
        nested.StudyInstanceUID = first.StudyInstanceUID
        nested.add_new((0x6012, 0x3000), "OW", b"DOE^JANE overlay")
        nested.add_new((0x7000, 0x1234), "UN", b"DOE^JANE")
        ds.file_meta.ImplementationVersionName = "HOSP_CT1"
        ds.preamble = b"HOSP_CT1".ljust(128, b"\0")
        ds.IconImageSequence = Sequence([Dataset()])
        ds.IconImageSequence[0].BitsAllocated = 8
        ds.IconImageSequence[0].PixelData = b"DOE^JANE"
        ds.ReferencedSeriesSequence = Sequence([nested])
        ds.add_new((0x6000, 0x3000), "OW", b"DOE^JANE overlay")   # text drawn over the image
        ds.save_as(p)

    def extra(fname, sop_class, **tags):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = sop_class, generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = sop_class, meta.MediaStorageSOPInstanceUID
        ds.PatientName = "DOE^JANE"
        for k, v in tags.items():
            setattr(ds, k, v)
        ds.save_as(os.path.join(src, fname), enforce_file_format=True)

    def picture():
        return dict(Rows=1, Columns=1, BitsAllocated=8, BitsStored=8, HighBit=7, PixelRepresentation=0,
                    SamplesPerPixel=1, PhotometricInterpretation="MONOCHROME2", PixelData=b"\x00")
    record = Dataset()
    record.PatientName, record.PatientID = "DOE^JANE", "FAKE12345"
    extra("DICOMDIR", "1.2.840.10008.1.3.10", DirectoryRecordSequence=Sequence([record]))
    extra("SC_SCREEN", "1.2.840.10008.5.1.4.1.1.7", **picture())
    extra("CT_BURNED", "1.2.840.10008.5.1.4.1.1.2", BurnedInAnnotation="YES", **picture())
    extra("CT_DOSE", "1.2.840.10008.5.1.4.1.1.2", SeriesDescription="Dose Report", **picture())
    extra("SR_REPORT", "1.2.840.10008.5.1.4.1.1.88.22")
    with open(os.path.join(src, "AUTORUN.INF"), "w") as f:
        f.write("[autorun]\nopen=viewer.exe\n")

    info = {}
    assert scan_io.anonymize_dicom_folder(src, anon, info) == make_phantom.NZ
    assert info["skipped"] == {"index": 1, "screenshot": 3, "no_image": 1} and info["other_files"] == 1, info
    for name in os.listdir(anon):
        raw = open(os.path.join(anon, name), "rb").read()
        for secret in secrets:
            assert secret not in raw, (name, secret)
    a = scan_io.load_scan(anon)
    assert a.phi_found == ["PatientName"] and a.hu.shape == shape    # still one series, all slices
    assert a.description == "LOW DOSE CHEST LUNG"      # scan words kept: the lung-series warning still works
    ds = pydicom.dcmread(os.path.join(anon, sorted(os.listdir(anon))[0]))
    assert ds.ReferencedSeriesSequence[0].StudyInstanceUID == ds.StudyInstanceUID   # renumbered alike
    assert ds.file_meta.MediaStorageSOPInstanceUID == ds.SOPInstanceUID
    assert not ds.PatientSex and not ds.PatientAge and not ds.AccessionNumber
    assert not ds.IconImageSequence and (0x6012, 0x3000) not in ds.ReferencedSeriesSequence[0]
    try:
        scan_io.anonymize_dicom_folder(src, anon)
        raise AssertionError("mixed two anonymous copies")
    except ValueError as e:
        assert "empty" in str(e)
    assert scan_io.safe_series_name("Smith^John 2026-01-26") == "CT"


def test_lifelike_scan(verbose=False):
    """A fake CT shaped like a normal adult rib cage (make_phantom_real.py)."""
    import make_phantom_real as R
    vol, truth = R.build(return_truth=True, noise_sd=25)
    m = segment.segment(vol, (R.SZ, R.SY, R.SX))
    tb, tc, tk = np.isin(truth, (1, 3)), truth == 2, truth == 5
    b, c, d, k = m["bone"], m["cartilage"], m["discs"], m["calcium"]
    tlab, tn = ndi.label(tk)
    klab, kn = ndi.label(k)
    near_true = ndi.binary_dilation(tk, iterations=2)
    r = {
        "bone_found": (b & tb).sum() / tb.sum(),
        "bone_holes": holes_through(b & ~ndi.binary_dilation(np.isin(truth, (3,)), iterations=3)),
        "cart_found": (c & tc).sum() / tc.sum(),
        "cart_precision": (c & tc).sum() / c.sum(),
        "discs": ndi.label(d)[1],
        "calcium_found": sum(((tlab == i) & k).sum() > 0.5 * (tlab == i).sum() for i in range(1, tn + 1)),
        "calcium_false": sum(not ((klab == i) & near_true).any() for i in range(1, kn + 1)),
    }
    if verbose:
        print("lifelike scan: " + ", ".join(f"{a} {v:.2f}" if isinstance(v, float) else f"{a} {v}" for a, v in r.items()))
    assert r["bone_found"] > 0.9
    assert r["cart_found"] > 0.7 and r["cart_precision"] > 0.75
    assert r["discs"] >= 12          # of 13; thin ones that blur into the bone are found as dark layers
    assert r["calcium_found"] >= 5 and r["calcium_false"] == 0   # 6 loose spots; 2 fused to bone
    # cartilage is only looked for around the lungs: that must take in all of it
    z0, z1, x0, x1 = segment.rib_cage_limits(vol, m["body"], (R.SZ, R.SY, R.SX))
    zs, _ys, xs = np.nonzero(tc)
    assert z0 <= zs.min() and zs.max() < z1 and x0 <= xs.min() and xs.max() < x1


def test_real_scan_problems(verbose=False):
    """The lifelike fake CT with what made a real thin-slice scan hard (see
    make_phantom_real.py, real_problems=True): a breastbone and front rib ends with a
    wall one pixel thick around dark marrow, faint cartilage joined into one big piece
    with the liver right behind it, and discs closed off by bony rims. The version
    before this test was added found a fifth of that bone, marked the marrow inside
    it as cartilage, found 2 of 13 discs and marked 54 false calcium spots."""
    import make_phantom_real as R
    vol, truth = R.build(return_truth=True, noise_sd=20, real_problems=True)
    m = segment.segment(vol, (R.SZ, R.SY, R.SX))
    tb, tc, tk = np.isin(truth, (1, 3)), truth == 2, truth == 5
    b, c, d, k = m["bone"], m["cartilage"], m["discs"], m["calcium"]
    y_mm = (np.arange(R.NY) - R.NY / 2) * R.SY
    front_bone = tb & (y_mm < -40)[None, :, None]     # breastbone and the front ends of the ribs
    tlab, tn = ndi.label(tk)
    klab, kn = ndi.label(k)
    near_true = ndi.binary_dilation(tk, iterations=2)
    r = {
        "front_bone_found": (b & front_bone).sum() / front_bone.sum(),
        "front_bone_as_cartilage": (c & front_bone).sum() / front_bone.sum(),
        "bone_holes": holes_through(b & ~ndi.binary_dilation(truth == 3, iterations=3)),
        "cart_found": (c & tc).sum() / tc.sum(),
        "cart_precision": (c & tc).sum() / c.sum(),
        "discs": ndi.label(d)[1],
        "calcium_found": sum(((tlab == i) & k).sum() > 0.5 * (tlab == i).sum() for i in range(1, tn + 1)),
        "calcium_false": sum(not ((klab == i) & near_true).any() for i in range(1, kn + 1)),
    }
    if verbose:
        print("real-scan problems: " + ", ".join(f"{a} {v:.2f}" if isinstance(v, float) else f"{a} {v}" for a, v in r.items()))
    assert r["front_bone_found"] > 0.9 and r["front_bone_as_cartilage"] < 0.05
    assert r["bone_holes"] <= 4
    assert r["cart_found"] > 0.7 and r["cart_precision"] > 0.7
    assert r["discs"] >= 12
    assert r["calcium_found"] >= 5 and r["calcium_false"] == 0


def test_thin_cartilage_and_hollow_rib_ends(verbose=False):
    """The lifelike fake CT with what a real thin-slice scan still got wrong after
    test_real_scan_problems passed (make_phantom_real.py, thin_problems=True): front rib
    ends whose last 12 mm is a faint wall around fatty marrow, open where the rib meets
    its cartilage, and a right 4th cartilage only 5 mm thick. The version before this
    test was added made 3% of the inside of those rib ends bone (they printed as open
    cups) and found none of the thin cartilage."""
    import make_phantom_real as R
    vol, truth = R.build(return_truth=True, noise_sd=12, thin_problems=True)
    m = segment.segment(vol, (R.SZ, R.SY, R.SX))
    b, c = m["bone"], m["cartilage"]
    tc, marrow, thin = np.isin(truth, (2, 6)), truth == 7, truth == 6
    lab, n = ndi.label(marrow)
    per_end = [((lab == i) & b).sum() / (lab == i).sum() for i in range(1, n + 1)]
    r = {
        "rib_end_inside_bone": (b & marrow).sum() / marrow.sum(),
        "worst_rib_end": min(per_end),
        "thin_cart_found": (c & thin).sum() / thin.sum(),
        "cart_found": (c & tc).sum() / tc.sum(),
        "cart_precision": (c & tc).sum() / c.sum(),
        "bone_holes": holes_through(b & ~ndi.binary_dilation(truth == 3, iterations=3)),
        # the solid rib ends are the automatic fixes' work, and every voxel of it is marked,
        # so the app can show it and give the model as found without it
        "rib_end_marked_as_fix": (((m["fixes"] & segment.FIX_KIND) != 0) & marrow).sum() / marrow.sum(),
    }
    if verbose:
        print("thin cartilage, hollow rib ends: " + ", ".join(
            f"{a} {v:.2f}" if isinstance(v, float) else f"{a} {v}" for a, v in r.items()))
    assert r["rib_end_inside_bone"] > 0.8 and r["worst_rib_end"] > 0.7
    assert r["rib_end_marked_as_fix"] > 0.75
    assert r["thin_cart_found"] > 0.6
    assert r["cart_found"] > 0.8 and r["cart_precision"] > 0.75
    assert r["bone_holes"] <= 4


def _thin_tip(sz=2.0, beside=None, gap=None, seed=5):
    """A rib with an even 10 mm cartilage and, under it, a second rib whose cartilage tapers to a tip
    4 mm thick, in muscle. The two lie 12 mm apart, or `gap` mm along the last 30 mm.
    beside: a slab of muscle this bright (HU) lies right behind the tip.
    Returns (scan, spacing, the even cartilage, the tapering one, column positions in mm)."""
    sp = (sz, 0.8, 0.8)
    shape = (int(76 / sz), 130, 190)
    z, y, x = (np.arange(n, dtype=np.float32).reshape([-1 if a == i else 1 for i in range(3)]) * sp[a]
               for a, n in enumerate(shape))
    apart = 12.0 if gap is None else gap
    root = 45.0 - 12.0 - apart if gap is not None else 45.0 - apart - 5.0      # its middle where it leaves the rib
    r = np.interp(x, [62, 90, 130], [5.0, 2.2, 2.0])
    mid = np.interp(x, [62, 90, 130], [root, 45.0 - apart - 2.2, 45.0 - apart - 2.0])
    even = ((z - 50) ** 2 + (y - 24) ** 2 <= 25) & (x >= 62) & (x < 130)
    tip = ((z - mid) ** 2 + (y - 24) ** 2 <= r ** 2) & (x >= 62) & (x < 125)
    hu = np.full(shape, -1000.0, np.float32)
    hu[:, 8:122] = -90.0
    hu[:, 14:46] = 50.0
    hu[:, 46:116] = 45.0
    if beside is not None:
        hu[(np.abs(z - mid) < 12) & (y > 24) & (y < 36) & (x > 88)] = beside
    hu[even | tip] = 112.0
    for q in (50.0, root):                                     # the two ribs, back to the backbone
        hu[((z - q) ** 2 + (y - 24) ** 2 <= 49) & (x < 62)] = 420.0
        hu[(np.abs(z - q) < 7) & (x < 25) & (y > 20) & (y < 75)] = 420.0
    hu[:, 80:110, 20:60] = 300.0
    hu = ndi.gaussian_filter(hu, [0.35, 0.6, 0.6])
    grain = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal(shape, dtype=np.float32), 0.6)
    return hu + grain * (9.0 / grain.std()), sp, even, tip, x


def test_tapering_cartilage_is_followed_to_its_tip():
    """A rib cartilage gets thinner toward its tip, and on the strong blur a tip 4 mm thick fades
    into the muscle around it. The lightly blurred copy shows it, but what it showed was dropped wherever
    it touched cartilage already found, which is just where a tip begins, so the lowest cartilages
    stopped short."""
    for sz in (0.8, 1.5, 2.0, 3.0):
        hu, sp, even, tip, x = _thin_tip(sz)
        found = segment.segment(hu, sp)["cartilage"]
        end = tip & (x > 90)
        assert (found & end).sum() > 0.65 * end.sum(), sz
        assert x[0, 0, np.nonzero((found & tip).any(axis=(0, 1)))[0].max()] > 118.0, sz     # its last mm too
        off = ndi.distance_transform_edt(~(even | tip), sampling=sp) > 1.5
        assert (found & off).sum() * np.prod(sp) / 1000 < 0.05, sz                          # and nothing else


def test_tips_are_followed_where_the_scan_cuts_the_lungs():
    """No thin tip is followed near the top of the lungs, where the vessels to the arms run. In a scan of
    the belly the last slices are the lower ribs instead: the lungs are cut there, still wide, and the
    tips are followed. Lungs that have grown narrow by the last slice are near their top: that scan
    stops at the shoulders, and has the vessels."""
    hu, sp, even, tip, x = _thin_tip(2.0)
    n = hu.shape[0]
    y, col = np.arange(hu.shape[1])[:, None] * sp[1], np.arange(hu.shape[2])[None] * sp[2]
    end = tip & (x > 90)
    for name, sizes, cut in (("cut", np.full(n, 1.0), True), ("at the shoulders", np.linspace(1.0, 0.68, n), False)):
        scan = hu.copy()
        for k in range(n):       # lungs in every slice, the last one included
            scan[k][((y - 66) / 22) ** 2 + ((col - 110) / 36) ** 2 <= sizes[k] ** 2] = -850.0
        lungs = segment.find_lungs(scan, segment.body_mask(scan), sp)
        assert lungs[1] == (0, n) and segment.lungs_cut_at_top(lungs) == cut, name
        # (thin_tips alone: bands.follow goes by where a rib ends, not by height, and finds this tip in both)
        found = segment.segment(scan, sp, segment.Settings(follow_faint=False))["cartilage"]
        assert ((found & end).sum() > 0.65 * end.sum()) == cut, (name, (found & end).sum() / end.sum())
        found = segment.segment(scan, sp)["cartilage"]
        assert (found & end).sum() > 0.65 * end.sum(), name
    assert not segment.lungs_cut_at_top(None) and not segment.lungs_cut_at_top((None, None))


def test_muscle_beside_a_cartilage_tip_is_not_taken():
    """Muscle a little brighter than usual lies right behind the tip: the tip is found, the muscle is not."""
    hu, sp, even, tip, x = _thin_tip(2.0, beside=68.0)
    found = segment.segment(hu, sp)["cartilage"]
    end = tip & (x > 90)
    assert (found & end).sum() > 0.65 * end.sum()
    off = ndi.distance_transform_edt(~(even | tip), sampling=sp) > 2.0
    assert (found & off).sum() * np.prod(sp) / 1000 < 0.1


def test_a_followed_tip_does_not_join_the_next_cartilage():
    """The tip runs 3 mm from the next rib's cartilage. It is found, and the gap stays open."""
    for sz in (0.8, 1.5, 2.0, 3.0):
        hu, sp, even, tip, x = _thin_tip(sz, gap=3.0)
        found = segment.segment(hu, sp)["cartilage"]
        end = tip & (x > 90)
        assert (found & end).sum() > 0.6 * end.sum(), sz
        lab, _ = ndi.label(found, structure=np.ones((3, 3, 3)))
        assert not np.intersect1d(np.unique(lab[found & even]), np.unique(lab[found & tip])).size, sz


def test_what_passes_for_thin_cartilage():
    """What a thin piece as bright as cartilage must also be: brighter than all that lies around it, even
    all through, and not a gap between parts of something bigger already taken for cartilage."""
    s = segment.Settings()
    z, y, x = np.ogrid[:24, :40, :60]
    r = np.hypot(z - 12, y - 20)
    bar = np.broadcast_to((r <= 3.5) & (x > 10) & (x < 50), (24, 40, 60)).copy()
    none, tissue = np.zeros_like(bar), np.ones_like(bar)
    light = np.where(bar, 105.0, 45.0).astype(np.float32)
    grain = np.random.default_rng(2).normal(0, 12, bar.shape).astype(np.float32)

    def passes(known=none, light=light, hu=light + grain):
        return segment._like_cartilage(bar, known, light, tissue, (1.0, 1.0, 1.0), s, hu, 1.25 * 12.0)
    assert passes()
    assert not passes(light=np.where(bar, light, np.where(y > 20, 95.0, light)))       # lit muscle on one side
    hollow = np.where(bar & (r <= 2.0), 55.0, np.where(bar, 170.0, 45.0)).astype(np.float32)
    assert not passes(hu=hollow + grain)                                              # a rib's thin-walled end
    wrapped = np.broadcast_to((r > 3.5) & (r < 9) & (y > 15), bar.shape)
    assert not passes(known=wrapped)
    # bone at its end is what cartilage has; bone all along it is a soft pocket in a bone
    end = np.broadcast_to((r < 7) & (x <= 10), bar.shape)
    along = np.broadcast_to((r > 3.5) & (r < 7) & (y > 20), bar.shape)
    for bone, fine in ((end, True), (along, False)):
        assert segment._like_cartilage(bar, none, light, tissue & ~bone, (1.0, 1.0, 1.0), s, light + grain, 15.0,
                                       bone) == fine


def test_a_small_clump_on_cartilage_is_not_a_tip_in_a_grainy_scan():
    """In a grainy scan, clumps of noise in muscle up to 0.3 ml are as bright as thin cartilage. One that
    touches cartilage is no tip there. A tip of a real one's size is still followed."""
    s = segment.Settings()
    z, y, x = np.ogrid[:40, :40, :80]
    r = np.hypot(z - 20, y - 20)
    cart = np.broadcast_to((r <= 5) & (x > 5) & (x < 30), (40, 40, 80)).copy()
    for end, least, taken in ((38, segment.CART_GRAINY_MIN_ML, False), (38, 0.0, True),
                              (60, segment.CART_GRAINY_MIN_ML, True)):
        tip = np.broadcast_to((r <= 2.5) & (x >= 30) & (x < end), cart.shape)
        img = np.where(cart | tip, 105.0, 45.0).astype(np.float32)
        light, _ = ndi.label(cart | tip)
        out = segment.thin_tips(light, cart, img, np.ones_like(cart), (1.0, 1.0, 1.0), s, 85.0, 40, least_ml=least)
        assert out.any() == taken, (end, least)
        assert not (out & ~tip).any()


def _open_depth(found, start, way, sp, radius=1.0, most=20.0):
    """How far (mm) a thin probe goes in from `start` along `way` (z, y, x mm) before it meets `found`."""
    way = np.asarray(way, float) / np.linalg.norm(way)
    side = np.cross(way, [0.3, 0.5, 0.8])
    side /= np.linalg.norm(side)
    up = np.cross(way, side)
    for d in np.arange(0, most, 0.4):
        for a, b in ((0, 0), (radius, 0), (-radius, 0), (0, radius), (0, -radius)):
            p = np.round((np.asarray(start) + d * way + a * side + b * up) / np.asarray(sp)).astype(int)
            if found[tuple(p)]:
                return float(d)
    return most


def test_rib_ends_as_found(verbose=False):
    """The model as found holds everything the scan shows (make_phantom_ends.py): a front rib
    end with bone all the way round its dark marrow is solid in it. One with no front wall, or
    with a hole about 6 mm wide in its side, is open right into its marrow, and nothing guessed
    is in it. With slices of 2.4 mm a closed one can come out open too, never the other way
    round. Ribs join neither each other nor the breastbone, and the cartilage
    stays cartilage, in both models."""
    import make_phantom_ends as E
    for slices in (1, 2, 3):
        vol, truth, tubes = E.build(slices=slices)
        sp = (E.SP[0] * slices, *E.SP[1:])
        m = segment.segment(vol, sp)
        bone, fixes = m["bone"], m["fixes"]
        found = bone & ~segment.guessed(fixes)
        kind = fixes & segment.FIX_KIND
        assert set(np.unique(kind[found]).tolist()) <= {0, segment.FIX_WALL, segment.FIX_INSIDE}
        assert m["as_found"]["openings"] > 0 and segment.fixes_ml(fixes, sp)["inside"] > 1
        for name, side, back, front in E.ribs():
            tube = tubes[(name, side)]
            marrow = tube & (truth == 3)
            share, fixed = found[marrow].mean(), bone[marrow].mean()
            way = (front - back) / np.linalg.norm(front - back)
            if name == "open":
                depth = _open_depth(found, front + 1.0 * way, -way, sp)
            elif name == "window":
                mid = back + 0.6 * (front - back)
                out = np.array([-1.0, 0, 0]) + way[0] * way           # straight out of the side, downward
                out /= np.linalg.norm(out)
                depth = _open_depth(found, mid + (E.RADIUS + 0.5) * out, -out, sp)
            else:
                depth = 0.0
            if verbose:
                print(f"{sp[0]:.1f} mm slices, {name} rib end: {share:.0%} of its marrow as found, {fixed:.0%} with "
                      f"the fixes, open {depth:.1f} mm deep")
            assert fixed > 0.94, (name, side, fixed)
            if name == "closed":
                assert share > 0.98 or slices == 3, (name, side, share)
            else:
                assert depth > 8 and share < 0.25, (name, side, depth, share)     # right across the marrow
        # each rib's front half is a piece of its own, and so is the breastbone
        for mask in (found, bone):
            lab, _ = ndi.label(mask[:, :62], np.ones((3, 3, 3)))
            sizes = np.bincount(lab.ravel())[1:] * np.prod(sp) / 1000
            assert (sizes > 0.3).sum() == 7, sizes
        cart = truth == 2
        assert (m["cartilage"] & cart).sum() > 0.85 * cart.sum() and (bone & cart).sum() < 0.06 * cart.sum()


def test_openings_in_a_wall_stay_open(verbose=False):
    """walled_in_marrow on bare tubes at many slants: a closed one is solid. An open end or a hole
    6 mm wide in the side opens all of the marrow. A slit too narrow for that stays open past the
    wall and empties the marrow near it only. No filled voxel can hold up another, metal plugs a hole,
    cartilage isn't, two bones are never tied together, and the cut ends of the scan are no opening."""
    sp = (0.8, 0.8, 0.8)
    grid = np.meshgrid(*[(np.arange(70) - 35) * 0.8] * 3, indexing="ij")
    none = np.zeros((70, 70, 70), bool)
    rng = np.random.default_rng(4)

    def run(seen, marrow, hard=none):
        fixes = np.where(marrow, segment.FIX_FILLED, 0).astype(np.uint8)
        return segment.walled_in_marrow(seen | marrow, fixes, hard, sp, 0.05)

    for axis in [(1, 0, 0), (0, 1, 1), (1, 1, 1), *rng.normal(size=(3, 3))]:
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        u = np.cross(a, [1, 0.3, 0.2])
        u /= np.linalg.norm(u)
        v = np.cross(a, u)
        along, p, q = (sum(g * w for g, w in zip(grid, d)) for d in (a, u, v))
        away = np.hypot(p, q)
        tube, inner = (away <= 6.5) & (np.abs(along) <= 17), (away <= 5.2) & (np.abs(along) <= 15.7)
        holes = {"closed": none, "open end": (along > 15.7) & (away <= 5.2),
                 "side hole": (np.abs(along) <= 3) & (np.abs(q) <= 3) & (p > 0),
                 "slit": (np.abs(along) <= 8) & (np.abs(q) <= 1.3) & (p > 0)}
        for name, hole in holes.items():
            marrow = tube & (inner | hole)
            keep, info = run(tube & ~marrow, marrow)
            share = keep[marrow].mean()
            assert not (keep & ~marrow).any()
            if name == "closed":
                assert share == 1 and info["openings"] == 0, (axis, share, info)
                continue
            assert info["openings"] >= 1 and (0.7 < share < 1 if name == "slit" else share < 0.1), (name, axis, share)
            start, way = (17.5 * a, -a) if name == "open end" else (7.0 * u, -u)
            depth = _open_depth(keep, start + 35 * 0.8, way, sp, 0.5)
            if verbose:
                print(f"{name}, axis {np.round(a, 2)}: {share:.0%} of the marrow kept, open {depth:.1f} mm deep")
            assert depth > {"open end": 19.0, "side hole": 11.0, "slit": 1.3}[name], (name, axis, depth)

    # straight up: the wall missing over the end, closed by metal, by cartilage, or by the scan's own end
    z, y, x = grid
    away = np.hypot(y, x)
    wall = (away <= 6.5) & (away > 5.2) & (z <= 10) & (z >= -17) | (away <= 6.5) & (z < -15.7) & (z >= -17)
    marrow = (away <= 5.2) & (z <= 10) & (z >= -15.7)
    lid = (away <= 6.5) & (z > 10) & (z < 13)
    assert run(wall, marrow, lid)[0][marrow].all()                   # metal: seen, so a wall
    assert not run(wall, marrow)[0][marrow & (z > 5) & (away < 3)].any()    # cartilage or nothing there: open
    top = int(np.flatnonzero((z[:, 0, 0] <= 10))[-1]) + 1
    keep, info = segment.walled_in_marrow((wall | marrow)[:top], np.where(marrow, 1, 0).astype(np.uint8)[:top],
                                          none[:top], sp, 0.05)
    assert keep[marrow[:top]].all() and info["openings"] == 0        # the scan stops there
    # filled right through the first slice, solid in the last (this crashed), and every ml counted once
    solid = np.ones((12, 20, 20), bool)
    first = np.zeros(solid.shape, np.uint8)
    first[:7] = segment.FIX_FILLED
    keep, info = segment.walled_in_marrow(solid, first, np.zeros_like(solid), (1.0, 1.0, 1.0), 0.05)
    assert abs(info["inferred_ml"] + info["left_out_ml"] - 2.8) < 0.011 and info["left_out_ml"] >= 0, info
    # two bones with a filled space between them, sealed all round: never tied together
    shell = (np.maximum(np.maximum(np.abs(z), np.abs(y)), np.abs(x)) <= 12)
    space = np.maximum(np.maximum(np.abs(z), np.abs(y)), np.abs(x)) <= 10
    core = np.maximum(np.maximum(np.abs(z), np.abs(y)), np.abs(x)) <= 5
    keep, _ = run(shell & ~space | core, space & ~core)
    assert keep.any() and ndi.label(shell & ~space | core | keep, np.ones((3, 3, 3)))[1] == 2
    # a bone broken right through, a crack 1.6 mm wide that closing filled: still two pieces, each solid
    rod = (away <= 6.5) & (np.abs(z) <= 17)
    crack = rod & (np.abs(z + 0.3 * x) <= 0.8)
    marrow = rod & (away <= 5.2) & (np.abs(z) <= 15.7) | crack
    keep, _ = run(rod & ~marrow, marrow)
    assert ndi.label(rod & ~marrow | keep, np.ones((3, 3, 3)))[1] == 2
    assert not (keep & crack & (away > 5.2)).any() and keep[marrow & (np.abs(z + 0.3 * x) > 4)].mean() > 0.95
    # the same growing as SciPy's, with thick slices too
    seed = rng.random((12, 30, 31)) > 0.997
    room = (rng.random(seed.shape) > 0.4) | seed
    for thick in (0.8, 2.0):
        ref, up = seed, 0.0
        for i in range(5):
            shape = ndi.generate_binary_structure(3, 2 if i % 2 else 1).copy()
            up += 0.8
            if up < thick - 1e-6:
                shape[0] = shape[2] = False
            else:
                up -= thick
            ref = ndi.binary_dilation(ref, shape, mask=room)
        assert np.array_equal(ref, segment._swell(seed, 5, (thick, 0.8, 0.8), room))


def _noisy(hu, sp, seed, sd=12.0):
    """Blurred and grainy, as a scanner makes it."""
    hu = ndi.gaussian_filter(hu.astype(np.float32), np.divide(0.45, sp))
    grain = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal(hu.shape, dtype=np.float32), 0.7)
    return hu + grain * (sd / grain.std())


def test_passages_and_gaps_stay_open_as_found():
    """In the model as found, a canal through a bone stays open from end to end, and two ribs
    joined further back (so one bone, counted over the whole scan) aren't tied together in front."""
    for thick in (0.8, 1.5):
        sp = (thick, 0.8, 0.8)
        half = int(20 / thick)
        z, y, x = np.ogrid[-half - 3:half + 4, -34:24, -24:25]
        away = np.hypot(y * 0.8, x * 0.8)
        for wide, inside in ((8, 45), (16, 105), (24, 105)):
            ring = (away > wide / 2) & (away <= wide / 2 + 4) & (np.abs(z) <= half)
            canal = (away <= wide / 2) & (np.abs(z) <= half)
            m = segment.segment(_noisy(np.where(ring, 480.0, np.where(canal, inside, 45.0)), sp, 27), sp)
            free = (away <= wide / 2) & ~(m["bone"] & ~segment.guessed(m["fixes"]))
            assert ndi.binary_propagation(free & (z == -half - 3), mask=free)[-1].any(), (thick, wide, inside)
        # a gap one or two pixels wide that closing filled
        n = int(10 / thick)
        z, y, x = np.ogrid[-n:n + 1, -20:21, -20:21]
        block = (np.abs(z * thick) <= 6.4) & (np.abs(x) <= 18)
        for gap in (1, 2):
            space = block & (y >= 0) & (y < gap)
            ribs = block & ((y < 0) & (y >= -12) | (y >= gap) & (y < gap + 12)) | space & (x < -14)
            fill = space & ~ribs
            keep, _ = segment.walled_in_marrow(ribs | fill, np.where(fill, 1, 0).astype(np.uint8), np.zeros_like(fill), sp)
            assert ndi.label((ribs | keep) & (x > -6), np.ones((3, 3, 3)))[1] == 2, (thick, gap)


def test_canal_joints_and_bodies_of_the_spine(verbose=False):
    """Three made-up vertebrae whose bodies have no clear wall toward the canal (as around the
    vein there), upright and leaning. Whatever the automatic fixes fill, the canal has no sheet of
    bone in even one slice, the nerve openings and facet joints stay open, the bodies are solid
    in both models, and no disc lies inside a body."""
    import make_phantom_canal
    every = np.ones((3, 3, 3), bool)
    for thick, lean, band in ((0.8, 0, False), (0.8, 20, False), (1.5, -20, False), (0.8, 0, True), (1.5, 15, True)):
        hu, truth, sp = make_phantom_canal.build(thick, lean, band=band)
        m = segment.segment(hu, sp)
        off = segment.guessed(m["fixes"])
        found = (m["bone"] & ~off) | (off & ((m["fixes"] & segment.FIX_WAS_BONE) != 0))
        discs = (m["discs"] & ~off) | (off & ((m["fixes"] & segment.FIX_WAS_DISC) != 0))
        deep = ndi.binary_erosion(truth == 2, every, iterations=2)
        canal = ndi.binary_erosion(truth == 4, np.ones((1, 3, 3), bool), iterations=2)
        gaps, count = ndi.label(truth == 6, every)
        assert count == 4
        for name, bone, disc in (("as found", found, discs), ("with fixes", m["bone"], m["discs"])):
            sheet = int((bone & canal).sum((1, 2)).max())
            nerve = (bone & ndi.binary_erosion(truth == 5, every)).sum()
            # how much of each gap is bone right across, from the one face to the other
            joint = [float((bone | (gaps != i)).all(1)[(gaps == i).any(1)].mean()) for i in range(1, count + 1)]
            solid, false = float(bone[deep].mean()), float(disc[deep].mean())
            if verbose:
                print(f"{thick} mm slices, leaning {lean}, {'banded' if band else 'even'} marrow, {name}: canal {sheet} "
                      f"voxels in the worst slice, nerve openings {nerve}, joints {max(joint):.0%} joined, bodies "
                      f"{solid:.1%} solid, {false:.1%} disc")
            case = (thick, lean, band, name)
            assert sheet == 0 and nerve == 0, (case, sheet, nerve)
            assert max(joint) < 0.5, (case, joint)
            # (as found, a leaning body keeps shallow pits where its back wall is missing)
            assert solid > (0.9 if bone is found else 0.97) and false == 0, (case, solid, false)


def test_thin_discs_in_dense_bone_are_found():
    """In dense bone a thin disc blurs to more than 250 HU, and is still a dark line between two end
    plates: found, in the model as found too, upright or leaning, with nothing found in the bodies."""
    import make_phantom_canal
    for thick, lean in ((0.8, 0), (1.0, 12)):
        hu, truth, sp = make_phantom_canal.build(thick, lean, marrow_hu=340.0, disc_mm=1.2, shell_hu=800.0)
        m = segment.segment(hu, sp)
        found = m["discs"] & ~segment.guessed(m["fixes"])
        lab, n = ndi.label(truth == 3, np.ones((3, 3, 3), bool))
        assert n == 2
        share = [float(found[lab == i].mean()) for i in (1, 2)]
        assert min(share) > 0.5, (thick, lean, share)
        assert not (m["discs"] & ndi.binary_erosion(truth == 2, iterations=4)).any(), (thick, lean)


def _halves(discs):
    lab, n = ndi.label(discs, np.ones((3, 3, 3), bool))
    assert n == 2
    return [lab == 1, lab == 2]


def test_dark_lines_of_thin_discs():
    """A disc thinner than a slice looks fainter: found if its end plates are clear, and a band of
    marrow just as dark, without them, isn't. On thick slices a line shows how wide a disc found
    there is, but makes no joint of its own unless its end plates are clear. A dark layer with fat in
    it is a gap between two bones, whatever lies above and below it."""
    import make_phantom_canal
    from ribprint import spine

    def joints(thick, plate, line, patch=False, fat=None):
        """The upper of two discs as one dark slice between two end plates."""
        hu, truth, sp = make_phantom_canal.build(thick, 0)
        bone = np.isin(truth, (1, 2, 3))
        body = bone & np.isin(truth, (2, 3)).any(0)            # end plates included: they are made below
        hu = np.where(body, 160.0, np.where(bone, 480.0, 40.0))
        low, high = (int(np.median(np.nonzero(p)[0])) for p in _halves(truth == 3))
        discs = np.zeros_like(bone)
        for z in (low, high):
            hu[z - 1:z + 2][body[z - 1:z + 2]] = 260
            hu[z][body[z]] = 60
        discs[low] = body[low]
        hu[high - 1:high + 2][body[high - 1:high + 2]] = plate
        hu[high][body[high]] = line
        if patch:
            _, y, x = (int(np.median(i)) for i in np.nonzero(body[high:high + 1]))
            discs[high, y - 8:y + 9, x - 8:x + 9] = body[high, y - 8:y + 9, x - 8:x + 9]
        layers = np.zeros_like(bone)
        if fat is not None:                                   # a layer over the whole body, a strip of it fat
            layers[high] = discs[high] = body[high]
            y = int(np.median(np.nonzero(body[high])[0]))
            hu[high, y - 3:y + 4][body[high, y - 3:y + 4]] = fat
        lines = np.zeros_like(bone)
        found = spine.find_joints(hu.astype(np.float32), bone & ~discs, discs, sp, layers=layers, lines=lines)[2]
        at = [j for j in found if abs(j["voxel"][0] - high) <= 1]
        return len(at), float(lines[high][body[high]].mean()), discs[high].sum() / body[high].sum()

    assert joints(2.0, 260, 175)[0] == 1                      # 85 darker than its end plates, which are clear
    assert joints(2.0, 160, 75)[0] == 0                       # as dark, with no end plates: marrow
    assert joints(3.0, 195, 80)[0] == 0                       # thick slices, weak end plates: no joint...
    n, wide, before = joints(3.0, 195, 80, patch=True)        # ...but a disc found there is seen in full
    assert n == 1 and before < 0.4 and wide > 0.7, (n, before, wide)
    assert joints(1.5, 260, 60, fat=60)[0] == 1               # the same layer without the fat
    assert joints(1.5, 260, 60, fat=-80)[0] == 0
    assert joints(1.5, 260, 60, fat=-700)[0] == 1             # gas in a worn disc


def test_a_joint_gap_is_no_pinhole():
    """Sealing pinholes: a gap between two thick faces of bone is told from a hole or a crack in
    a thin wall, level or slanting, at any slice thickness."""
    for sp in ((0.8, 0.8, 0.8), (1.5, 0.8, 0.8), (3.0, 0.8, 0.8)):
        z, y, x = np.ogrid[-9:10, -16:17, -16:17]
        z, y, x = z * sp[0], y * 0.8, x * 0.8
        for slant in (0, 1):
            layer = (np.abs(y - slant * x) <= 0.8 * (1 + slant)) & (np.abs(z) <= 5) & (np.abs(x) <= 5)
            assert segment._joint_gaps(layer, sp)[layer].mean() > 0.9, (sp, slant)
        for hole in ((np.abs(y) <= 1.6) & (np.abs(z) <= 1.0) & (np.abs(x) <= 1.0),              # a pinhole
                     (np.abs(y) <= 0.8) & (np.abs(z) <= 0.8) & (np.abs(x) <= 8)):   # a crack along a wall
            hole = np.broadcast_to(hole, (19, 33, 33))
            assert not segment._joint_gaps(hole, sp).any(), sp


def test_dim_walls():
    """Where a fill's outer rim shows a dim wall on the scan (50-90 HU beside the lung), that part
    counts as seen and the marrow behind it stays in the model as found. With no wall to see, or
    beside cartilage, it stays a guess. Grain in the cartilage that fills an open rib end never
    passes for a wall."""
    sp = (0.8, 0.8, 0.8)
    z, y, x = np.ogrid[-16:17, -18:35, -38:20]
    z, y, x = z * 0.8, y * 0.8, x * 0.8
    away = np.hypot(z, y)
    tube = (away <= 7.2) & (x >= -26) & (x <= 0)
    core = (away <= 5.7) & (x >= -24) & (x < -1.6)
    patch = tube & ~core & (z < -3) & (np.abs(x + 12) <= 5)            # the wall no search found
    bone, none = tube, np.zeros(tube.shape, bool)
    fixes = np.where(core | patch, segment.FIX_FILLED, 0).astype(np.uint8)
    below = (z < 0) & ~tube & (np.abs(x + 12) <= 9)
    for wall, under, cart, closed in ((75, -850, none, True), (75, -90, none, True), (-20, -850, none, False),
                                      (45, 45, none, False), (75, -90, below, False)):
        hu = np.where(tube & ~core, 420.0, np.where(core, -20.0, np.where(below, under, 45.0)))
        hu[patch] = wall
        hu += np.random.default_rng(3).normal(0, 4, hu.shape)
        line = segment.dim_walls(hu, bone, cart, fixes, sp, 0.0)
        assert not (line & ~(core | patch)).any()                      # never outside the fill
        marked = np.where(line, segment.FIX_WALL, fixes).astype(np.uint8)
        keep, _ = segment.walled_in_marrow(bone, marked, none, sp)
        share = keep[core].mean()
        assert share > 0.9 if closed else share < 0.3, (wall, under, share)
    # an open end 8 mm wide, full of cartilage, through the whole search
    port = (away <= 4) & (x >= -1.6) & (x <= 0)
    plug = port | (away <= 6.8) & (x > 0) & (x <= 13)
    marrow = (away <= 4.8) & (x >= -22) & (x < -1.6)
    hu = np.where(plug, 115.0, np.where(marrow, -20.0, np.where(tube, 420.0, 45.0)))
    deep = marrow & (away < 4) & (x > -20) & (x < -4)
    for seed in (41, 42, 43):
        m = segment.segment(_noisy(hu, sp, seed), sp)
        found = m["bone"] & ~segment.guessed(m["fixes"])
        assert m["bone"][deep].mean() > 0.95 and found[deep].mean() < 0.1, (seed, found[deep].mean())


def test_wall_on_the_lung():
    """A rib's thin wall right on the lung is found on a grainy scan, at a slant, though it is
    half blurred into the lung, and the rib is solid as found. With only soft tissue there the
    rib stays open, and no bone is ever drawn in the lung."""
    sp = (0.8, 0.8, 0.8)
    grid = np.ogrid[-22:23, -24:40, -70:16]
    for tilt, thick, wall, closed in ((0.35, 1.6, 150, True), (0.35, 1.2, 250, True), (0.8, 1.6, 200, True),
                                      (0.8, 1.2, 300, True), (0.35, 1.6, 45, False), (0.8, 1.6, 45, False)):
        hu = 0.0
        for dz in (-0.27, 0, 0.27):                        # voxels average what lies in them
            for dy in (-0.27, 0, 0.27):
                z, y, x = grid[0] * 0.8 + dz, grid[1] * 0.8 + dy, grid[2] * 0.8
                up, side = (z + tilt * y) / np.hypot(1, tilt), (y - tilt * z) / np.hypot(1, tilt)
                rest = (x >= -54) & (x < -34) & (np.abs(y) <= 17) & (np.abs(z) <= 15)      # the skeleton
                rib = (x >= -36) & (x <= 0) & ((up / 6.4) ** 2 + (side / 8.8) ** 2 <= 1) & (up >= -4.4)
                marrow = (x >= -34) & (x < -1.7) & ((up / 4.7) ** 2 + (side / 7.1) ** 2 <= 1) & (up > thick - 4.4)
                low = rib & (up <= thick - 4.4) & (x > -31) & (x < -4) & (np.abs(side) < 5)
                lung = (up < -4.4) & (x > -34)
                hu = hu + np.where(low, wall, np.where(marrow, -20.0, np.where(rest | rib, 420.0, np.where(lung, -850.0, 45.0)))) / 9
        m = segment.segment(_noisy(hu, sp, 7, 26.0), sp)
        found = m["bone"] & ~segment.guessed(m["fixes"])
        deep = (np.abs(up) < 2) & (np.abs(side) < 4) & (x > -28) & (x < -6)
        share = found[deep].mean()
        assert share > 0.95 if closed else share < 0.05, (tilt, thick, wall, share)
        assert not (m["bone"] & (up < -5.2) & (x > -30)).any(), (tilt, thick, wall)


def test_walls_without_marrow_are_dropped():
    """A wall followed along itself stays only where marrow lies behind it. A band in soft tissue
    (muscle, a tendon, faint cartilage) goes again, with the filling round it; bone never does."""
    bone, fixes, followed = np.zeros((20, 30, 60), bool), np.zeros((20, 30, 60), np.uint8), np.zeros((20, 30, 60), bool)
    bone[5:15, 8:20, 5:30] = True                          # a rib
    fixes[6:14, 9:19, 6:29] = segment.FIX_FILLED           # its marrow
    followed[5, 8:20, 5:30] = True                         # its lower wall, followed
    fixes[5, 8:20, 5:30] = segment.FIX_WALL
    band = (slice(9, 11), slice(12, 16), slice(30, 50))    # a band going on from its end
    bone[band] = followed[band] = True
    fixes[band] = segment.FIX_WALL
    bone[11, 13, 38:48] = True                             # a notch in it smoothed over
    fixes[11, 13, 38:48] = segment.FIX_FILLED
    bone[2:4, 12:16, 40:50] = True                         # other bone close by, seen
    before = fixes.copy()
    drop = segment.unbacked_walls(bone, fixes, followed)
    assert drop[9:11, 12:16, 35:50].all() and drop[11, 13, 38:48].all()
    assert not drop[:, :, :30].any() and not drop[2:4].any()
    assert (drop <= bone).all() and np.array_equal(fixes, before)
    assert not segment.unbacked_walls(bone, fixes, np.zeros_like(bone)).any()


def test_walls_taken_out_become_cartilage_only_on_the_scan():
    """Thin wall taken out again is cartilage only where the scan reads as cartilage. A dark gap with
    cartilage all round it stays a gap, and two pieces of cartilage are never tied together."""
    sp = (0.8, 0.8, 0.8)
    cart, bone, hu = np.zeros((20, 30, 60), bool), np.zeros((20, 30, 60), bool), np.full((20, 30, 60), 40, np.float32)
    cart[4:16, 6:24, 4:56] = True
    hu[cart] = 115
    drop = np.zeros_like(cart)
    drop[9:11, 14, 10:16] = drop[9:11, 14, 40:46] = True
    cart[drop] = False
    hu[9:11, 13:16, 40:46] = 30                                      # the second one lies in a dark gap
    def back(cart):
        return segment.cartilage_under_walls(drop, cart, bone, hu, 85, 190)
    out = back(cart)
    assert out[9:11, 14, 10:16].all() and out.sum() == 12
    hu[drop] = 115
    apart = cart.copy()
    apart[:, 14] = False                                             # now each lies between two pieces
    assert not back(apart).any()
    assert not segment.cartilage_under_walls(drop, cart, bone, np.full_like(hu, 300), 85, 190).any()


def test_dark_marrow_in_closed_rings_is_filled_everywhere():
    """Dark marrow behind the front half is filled where the scan shows its bone closed round it in two views
    at least. A ring in one view (the spinal canal, a nerve opening), a gap between two bones and a space that
    touches cartilage stay open."""
    sp = (0.8, 0.8, 0.8)
    zz, yy, xx = np.meshgrid(*[np.arange(n) * 0.8 for n in (60, 60, 60)], indexing="ij")
    r = np.hypot(yy - 24, xx - 24)
    long = (zz > 8) & (zz < 40)
    def fill(bone, other=None):
        hu = np.where(bone, 400.0, np.where(r < 5, -20.0, 45.0)).astype(np.float32)
        body, fixes = np.ones_like(bone), np.zeros(bone.shape, np.uint8)
        other, closed = np.zeros_like(bone) if other is None else other, np.zeros_like(bone)
        new = segment.closed_shells(hu, bone, fixes, other, body, sp, 6.0, closed)
        return segment.ring_marrow(closed, bone | new, bone | new, other, hu, sp, 6.0, 16.0)
    tube = (r <= 6) & (zz > 6) & (zz < 42)
    marrow = (r <= 4.2) & long
    out = fill(tube & ~marrow)
    inside = marrow & (zz > 12) & (zz < 36)                   # (a ring is judged averaged over three slices)
    assert out[inside].all() and not (out & ~marrow).any()
    through = tube & ~(r <= 4.2)                              # open at both ends: a ring in one view only
    assert not fill(through).any()
    cart = np.zeros_like(tube)
    cart[(r <= 4.2) & (zz > 36) & (zz < 38)] = True
    assert not fill(tube & ~marrow, cart).any()
    # a spinal canal, open at the back between the arches, where the views were misled beside those openings
    canal = (r <= 9.5) & (r > 6.4) & ~((zz % 16 < 5) & (np.abs(xx - 24) < 3) & (yy > 24))
    beside = (r <= 6.4) & (np.abs(xx - 24) > 3)
    hu = np.where(canal, 400.0, 45.0).astype(np.float32)
    none = np.zeros_like(canal)
    assert not segment.ring_marrow(beside, canal, canal, none, hu, sp, 6.0, 16.0).any()
    split = tube & ~marrow & (np.abs(xx - 24) > 1.0)          # two half shells: the marrow lies between two bones
    assert not fill(split).any()


def test_metal_and_calcium_are_no_bone():
    """Metal round marrow proves no marrow, and a plate over two bones doesn't make them one."""
    sp = (0.8, 0.8, 0.8)
    outer, inner = np.zeros((30, 30, 60), bool), np.zeros((30, 30, 60), bool)
    outer[5:25, 5:25, 5:55], inner[7:23, 7:23, 7:53] = True, True
    fixes = np.where(inner, segment.FIX_FILLED, 0).astype(np.uint8)
    none = np.zeros_like(outer)
    keep, info = segment.walled_in_marrow(outer, fixes, none, sp, 0.05)
    assert keep[inner].all() and info["inferred_ml"] == round(inner.sum() * 0.512 / 1000, 2)
    keep, _ = segment.walled_in_marrow(inner, fixes, outer & ~inner, sp, 0.05)
    assert not keep.any()
    # two closed bones 2.4 mm apart, filled in between, with a plate along both
    halves = outer.copy()
    halves[:, :, 28:31] = False
    marrow = inner & halves & ~np.isin(np.arange(60), (26, 27, 31, 32))
    between = inner & ~halves
    fixes = np.where(marrow | between, segment.FIX_FILLED, 0).astype(np.uint8)
    plate = none.copy()
    plate[5:25, 2:5, 15:45] = plate[5:25, 25:28, 15:45] = True
    keep, _ = segment.walled_in_marrow(halves | between, fixes, plate, sp, 0.05)
    lab, _ = ndi.label((halves & ~marrow) | keep, structure=np.ones((3, 3, 3), bool))
    assert not np.intersect1d(np.unique(lab[:, :, :27][halves[:, :, :27]]), np.unique(lab[:, :, 32:][halves[:, :, 32:]])).any()


def test_wall_across_a_break_is_no_bone():
    """Two ends of a broken bone blur into each other. A wall traced across the break isn't what the
    scan shows, so the model as found keeps it open. A dim place in a whole wall stays."""
    sp = (0.8, 0.8, 0.8)
    bone, fixes = np.zeros((20, 30, 60), bool), np.zeros((20, 30, 60), np.uint8)
    hu = np.full(bone.shape, 40, np.float32)
    bone[6:14, 8:20, 5:28] = bone[6:14, 8:20, 31:55] = True          # two halves, 2.4 mm apart
    hu[bone] = 300
    across = (slice(9, 11), slice(10, 18), slice(28, 31))            # a wall traced from one to the other
    bone[across], fixes[across], hu[across] = True, segment.FIX_WALL, 110
    dim = (slice(6, 7), slice(12, 14), slice(15, 17))                # a dim place in the side of one half
    fixes[dim], hu[dim] = segment.FIX_WALL, 110
    taken = segment.walls_in_breaks(hu, bone, fixes, sp, 0.0)
    assert taken[across].all() and taken.sum() == taken[across].sum()
    bone[6:14, 8:10, 28:31] = True                                   # not broken right through
    hu[6:14, 8:10, 28:31] = 300
    assert not segment.walls_in_breaks(hu, bone, fixes, sp, 0.0).any()


def test_walls_of_ribs_at_the_back():
    """The last ribs end at the side or the back. Their thin walls are traced there too, to the
    first slice of the scan, but not on the spine, and not where no marrow lies behind them."""
    sp = (0.8, 0.8, 0.8)
    z, y, x = (g * 0.8 for g in np.ogrid[0:50, 0:170, -90:91])
    hu = np.where(((x / 70) ** 2 + ((y - 68) / 64) ** 2) <= 1, 45.0, -1000.0) + np.zeros((50, 1, 1))
    spine = (np.abs(x) <= 16) & (np.abs(y - 108) <= 14)
    hu[np.broadcast_to(spine, hu.shape)] = 420
    # a rib at the back: thick and bright above, a faint thin shell round marrow in the lowest 15 mm
    oval = np.hypot((x - 52) / 8, (y - 95) / 5)
    inner = np.hypot((x - 52) / 6.6, (y - 95) / 3.6)
    rib, core = np.broadcast_to(oval <= 1, hu.shape), np.broadcast_to(inner <= 1, hu.shape)
    hu[rib] = 420
    hu[rib & (z < 15)] = 200
    hu[rib & (z < 15) & (np.abs(x - 52) > 6)] = 420                    # its two edges are bright right down
    hu[core] = 10
    band = np.broadcast_to((np.abs(x + 52) <= 8) & (np.abs(y - 95) <= 0.8), hu.shape)     # bright and thin, no marrow
    knob = np.broadcast_to((np.abs(x + 41) <= 3) & (np.abs(y - 95) <= 3), hu.shape)
    hu[band] = 160
    hu[knob] = 420
    joint = np.broadcast_to((np.abs(y - 95) <= 2) & (np.abs(x) < 46), hu.shape) & (z > 34)   # both hang on the spine
    hu[joint] = 420
    m = segment.segment(_noisy(hu, sp, 5, 12.0), sp)
    found = m["bone"] & ~segment.guessed(m["fixes"])
    low = rib & ~core & (z < 13)
    assert found[low].mean() > 0.8, found[low].mean()          # its outermost voxels are half blurred away
    assert found[:3][low[:3]].mean() > 0.8, found[:3][low[:3]].mean()
    assert m["bone"][band & (x < -48)].mean() < 0.05


def test_faint_closed_shells_are_found_everywhere():
    """A bone's thin shell little brighter than its marrow is found wherever it lies in the body, if
    the scan shows it closed. A real opening in it stays open, the outside of a wall that is whole
    isn't thickened, and two bones that nearly touch stay two."""
    sp = (0.8, 0.8, 0.8)
    z, y, x = (g * 0.8 for g in np.ogrid[0:50, 0:170, -90:91])
    shape = (50, 170, 181)
    body = np.broadcast_to(((x / 70) ** 2 + ((y - 68) / 64) ** 2) <= 1, shape)
    clean = np.where(body, 45.0, -1000.0)
    clean[np.broadcast_to((np.abs(x) <= 16) & (np.abs(y - 108) <= 14), shape)] = 420       # the spine
    places = {"front": (-30, 30), "side": (52, 85), "beside the spine": (-27, 108)}
    shells, cores = {}, {}
    for name, (cx, cy) in places.items():
        shell = np.broadcast_to(np.hypot((x - cx) / 8, (y - cy) / 4.4) <= 1, shape)
        core = np.broadcast_to(np.hypot((x - cx) / 6.7, (y - cy) / 3.1) <= 1, shape)
        low = shell & (z < 20)
        clean[shell] = 420
        clean[low] = 150
        clean[low & (np.abs(x - cx) > 6.2)] = 420          # only its two edges are bright
        clean[core] = 40
        shells[name], cores[name] = low & ~core & (z > 1) & (z < 18), core
    m = segment.segment(_noisy(clean, sp, 9, 10.0), sp)
    for name in places:
        found = m["bone"] & ~segment.guessed(m["fixes"])
        assert found[shells[name]].mean() > 0.7, (name, found[shells[name]].mean())

    # the step on its own: what was found of a shell before, and what it adds
    def add(hu, bone):
        none = np.zeros(bone.shape, bool)
        return segment.closed_shells(hu, bone, np.zeros(bone.shape, np.uint8), none, np.ones(bone.shape, bool), sp, 6.0)
    zz, yy, xx = np.meshgrid(np.arange(40) * 0.8, np.arange(-30, 31) * 0.8, np.arange(-40, 41) * 0.8, indexing="ij")
    shell = (np.hypot(xx / 8, yy / 4.4) <= 1) & (np.hypot(xx / 6.7, yy / 3.1) > 1)
    core = np.hypot(xx / 6.7, yy / 3.1) <= 1
    seen = shell & (np.abs(xx) > 4)
    hu = np.where(shell, 150.0, 45.0)
    hu[seen] = 420
    new = add(_noisy(hu, sp, 3, 8.0), seen)
    assert (new | seen)[shell].mean() > 0.8 and not (new & core & (np.hypot(xx / 5.5, yy / 2) <= 1)).any()
    # open all along one side: nothing is closed over
    slot = shell & (np.abs(xx) < 2.4) & (yy > 0)
    hu[slot] = 45
    assert not add(_noisy(hu, sp, 3, 8.0), seen).any()
    # whole already: its blurred outside isn't bone (a corner of a shell one voxel thin may fill inside)
    new = add(_noisy(np.where(shell, 420.0, 45.0), sp, 3, 8.0), shell)
    assert not (new & ~core).any() and new.sum() < 0.03 * shell.sum()
    thick = (np.hypot(xx / 8, yy / 4.4) <= 1) & (np.hypot(xx / 5.6, yy / 2.2) > 1)
    assert not add(_noisy(np.where(thick, 420.0, 45.0), sp, 3, 8.0), thick).any()
    # a hole 2 mm wide in a wall that is whole: blurred, it is as bright as a thin wall, but it stays open
    for size in (2.0, 3.0):
        hole = thick & (np.hypot(xx, zz - 16) <= size / 2) & (yy > 0)
        hu = np.where(thick & ~hole, 200.0, 45.0)
        blurred = _noisy(hu, sp, 3, 8.0)
        assert not add(blurred, thick & ~hole & (blurred > 150)).any(), size
    # two of them, one to three pixels apart
    for gap in (0.8, 1.6, 2.4):
        c = 4.4 + gap / 2
        up, down = (np.hypot(xx / 8, (yy - w) / 4.4) <= 1 for w in (c, -c))
        cup, cdown = (np.hypot(xx / 6.7, (yy - w) / 3.1) <= 1 for w in (c, -c))
        both = (up & ~cup) | (down & ~cdown)
        seen = both & (np.abs(xx) > 3.5)
        hu = np.where(both, 160.0, 45.0)
        hu[seen] = 420
        new = add(_noisy(hu, sp, 3, 8.0), seen)
        assert (new | seen)[both].mean() > seen[both].mean() + 0.1, gap
        parts, _ = ndi.label(new | seen | cup | cdown, structure=np.ones((3, 3, 3), bool))
        assert not np.intersect1d(np.unique(parts[cup]), np.unique(parts[cdown])).size, gap


def test_one_bad_spot_does_not_leave_a_big_bone_open():
    """Where sealing would make a ring of bone, the seal is turned down. In a big bone the marrow
    that lies in bone is filled all the same, and the ring stays open."""
    before = np.zeros((30, 40, 60), bool)
    before[4:26, 5:35, 5:45] = True
    slot = np.zeros_like(before)
    slot[6:24, 7:33, 20] = True                            # a slot through the marrow
    before[slot] = False
    before[10:20, 10, 45:55] = before[10:20, 30, 45:55] = True     # two arms: closing them makes a ring
    ring = np.zeros_like(before)
    ring[14:16, 11:30, 53] = True
    assert not segment._seal_fits(before, ring) and not segment._seal_fits(before, slot | ring)
    out = segment._enclosed_parts(before, slot | ring, 5)
    assert out[slot].all() and not out[ring].any()


def test_missed_cartilage_is_not_sealed_as_bone():
    """A dimmer spot the search missed in the cartilage right by a rib end isn't painted as
    bone when the rib end is made solid. The rib end itself still closes, over dark marrow."""
    z, y, x = np.mgrid[0:40, 0:60, 0:90].astype(float)
    away = np.hypot(z - 20, y - 20)
    rib = (away <= 8) & (x <= 45)
    marrow = (away <= 6) & (x > 5) & (x <= 45)             # no front wall: a cup open to its cartilage
    wall = rib & ~marrow
    cart = (away <= 8) & (x > 45) & (x <= 75)
    # bone reaches into the cartilage on two sides, so the closing step spans the spot between
    chip = (x > 45) & (x <= 54) & (away <= 8) & ((y < 14) | (y > 26))
    spot = cart & ~chip & (np.hypot(z - 20, x - 50) <= 4) & (np.abs(y - 20) <= 5)
    hu = np.full(z.shape, 45.0, np.float32)
    hu[cart], hu[spot], hu[marrow], hu[wall | chip] = 115, 85, -20, 400
    bone, found_cart = wall | chip, cart & ~chip & ~spot
    body, sp, s = np.ones(z.shape, bool), (1.0, 1.0, 1.0), segment.Settings()
    body[:, 59:] = True
    before = segment.seal_rib_ends(bone, found_cart, hu, body, sp, s)
    after = segment.seal_rib_ends(bone, found_cart, hu, body, sp, s, hu)
    deep = spot & ~ndi.binary_dilation(marrow)
    assert before[deep].mean() > 0.5, before[deep].mean()     # what went wrong
    assert after[deep].mean() < 0.1, after[deep].mean()
    assert not (after & ~before).any() and not (before & ~after & ~spot).any()     # nothing else moves
    assert np.array_equal(after[marrow], before[marrow]) and after[marrow & (x > 25)].mean() > 0.95


def test_shoulders_and_dye_left_out(verbose=False):
    """The model is the rib cage, spine and breastbone: shoulder blades and collar bones
    are left out (make_phantom_real.py, shoulders=True: joined to the breastbone at a
    joint, to each other at the shoulder, and the left blade to rib 5 by a thin link),
    and so is contrast dye in the bowel, along with the cartilage-bright bowel wall
    around it. Not a single rib voxel may go with them."""
    import make_phantom_real as R
    sp = (R.SZ, R.SY, R.SX)
    vol, truth = R.build(seed=1, noise_sd=18, return_truth=True, shoulders=True)
    m = segment.segment(vol, sp)
    kept = segment.segment(vol, sp, segment.Settings(keep_shoulders=True))
    b, c = m["bone"], m["cartilage"]
    rib, girdle, dye, tc = truth == 1, truth == 8, truth == 9, np.isin(truth, (2, 6))
    near_dye = ndi.binary_dilation(dye, iterations=4)
    r = {
        "rib_found": (b & rib).sum() / rib.sum(),
        "rib_found_keeping_shoulders": (kept["bone"] & rib).sum() / rib.sum(),
        "spine_found": (b & (truth == 3)).sum() / (truth == 3).sum(),
        "shoulders_left": (b & girdle).sum() / girdle.sum(),
        "shoulders_kept_when_asked": (kept["bone"] & girdle).sum() / girdle.sum(),
        "dye_left": (b & dye).sum() / dye.sum(),
        "cart_near_dye": int(((c | m["calcium"]) & near_dye).sum()),
        "cart_found": (c & tc).sum() / tc.sum(),
        "cart_precision": (c & tc).sum() / c.sum(),
        "calcium_spots": ndi.label(m["calcium"])[1],
    }
    if verbose:
        print("shoulders and dye: " + ", ".join(f"{a} {v:.3f}" if isinstance(v, float) else f"{a} {v}" for a, v in r.items())
              + f", left out {m['left_out']}")
    assert r["rib_found"] > 0.93 and r["rib_found"] >= r["rib_found_keeping_shoulders"] - 0.002
    assert r["spine_found"] > 0.98
    assert r["shoulders_left"] < 0.05 and r["shoulders_kept_when_asked"] > 0.95
    assert r["dye_left"] == 0 and r["cart_near_dye"] == 0
    assert r["cart_found"] > 0.8 and r["cart_precision"] > 0.75
    assert r["calcium_spots"] == 6            # the dye in its bright rim must not pass for calcium
    assert m["left_out"]["shoulders_ml"] > 100 and m["left_out"]["dye_ml"] > 2
    assert m["warnings"] == []


def test_contrast_blood_left_out(verbose=False):
    """IV contrast dye makes the blood as bright as bone (a scan looking for clots in the
    lungs). The heart's chambers and the aorta must not print as bone, even where the
    aorta lies against the spine, and the heart's cartilage-bright muscle must not print
    as cartilage. Not a rib or vertebra may go with them (make_phantom_real.py,
    contrast=True)."""
    import make_phantom_real as R
    sp = (R.SZ, R.SY, R.SX)
    vol, truth = R.build(seed=2, noise_sd=18, return_truth=True, contrast=True)
    m = segment.segment(vol, sp)
    b, c = m["bone"], m["cartilage"]
    rib, spine, blood, tc = truth == 1, truth == 3, truth == 10, truth == 2
    r = {
        "blood_left": (b & blood).sum() / blood.sum(),
        "rib_found": (b & rib).sum() / rib.sum(),
        "spine_found": (b & spine).sum() / spine.sum(),
        "cart_found": (c & tc).sum() / tc.sum(),
        "cart_precision": (c & tc).sum() / c.sum(),
        "contrast_ml": m["left_out"]["contrast_ml"],
    }
    if verbose:
        print("contrast: " + ", ".join(f"{a} {v:.3f}" for a, v in r.items()))
    # the same chest without dye: nothing at all is taken for blood, and dye costs no bone
    plain = segment.segment(R.build(seed=2, noise_sd=18), sp)
    assert plain["left_out"]["contrast_ml"] == 0
    assert [sum("real bone beside them" in w for w in x["warnings"]) for x in (m, plain)] == [1, 0]
    assert r["blood_left"] < 0.03
    assert r["rib_found"] > 0.92 and r["rib_found"] >= (plain["bone"] & rib).sum() / rib.sum() - 0.002
    assert r["spine_found"] > 0.98
    assert r["cart_found"] > 0.8 and r["cart_precision"] > 0.75


def _dye_block(dye=True, blurred_shell=False, noise=15.0, soft_bone=False, seed=5):
    """A small made-up block of body: a vertebra, a rib and a solid (marrow-less) bit of rib; with dye also
    a kidney lying against the rib and an aorta lying against the vertebra. Returns (hu, parts, spacing)."""
    from scipy import ndimage as ndi
    sp = (2.0, 1.0, 1.0)
    rng = np.random.default_rng(seed)
    z, y, x = np.meshgrid(np.arange(60) * 2.0, np.arange(120.0), np.arange(170.0), indexing="ij", sparse=True)
    shape = (60, 120, 170)
    hu = np.full(shape, 50.0, np.float32)
    parts = np.zeros(shape, np.uint8)
    mottle = ndi.gaussian_filter(rng.normal(0, 1, shape), 0.8)
    mottle *= 45.0 / mottle.std()

    def bone(r, number, radius):
        inside = np.broadcast_to(r <= radius, shape)
        parts[inside] = number
        hu[inside] = 150.0 if soft_bone else (190.0 + mottle)[inside]
        hu[inside & (r > radius - 2.0)] = 250.0 if soft_bone else 560.0
    organs = []
    if dye:
        kidney = ((x - 120) / 26) ** 2 + ((y - 60) / 22) ** 2 + ((z - 60) / 46) ** 2
        organs = [(np.broadcast_to(kidney <= 1, shape), 4, 215.0), (np.broadcast_to(kidney <= 0.3, shape), 4, 190.0),
                  (np.broadcast_to(np.hypot(x - 45, y - 24) <= 11, shape), 5, 180.0)]
    for where, number, level in organs:
        parts[where], hu[where] = number, level
    bone(np.hypot(x - 45, y - 54), 1, 20.0)             # the vertebra
    bone(np.hypot(y - 88, z - 60), 2, 7.0)              # a rib across the block, under the kidney
    solid = np.broadcast_to(np.hypot(x - 88, y - 25) <= 6, shape)
    parts[solid], hu[solid] = 3, 250.0 if soft_bone else 600.0
    if blurred_shell:                                   # thick slices and streaks: shell and mottling fade
        hu = ndi.gaussian_filter(hu, (1.0, 2.0, 2.0))
    grain = ndi.gaussian_filter(rng.normal(0, 1, shape), 0.6)
    return (hu + grain * (noise / grain.std())).astype(np.float32), parts, sp


def test_strong_dye_leaves_the_spine_and_ribs():
    """Much dye, and a spine whose inside is nearly as bright as it. The scan blurs the outermost voxels of
    the vertebrae darker than their middle, as at the edge of blood, but their hard shell shows a little
    deeper. The spine stays, and so do a rib that touches nothing else, a breastbone that is one part with
    the heart, and the round head of a joint, whose thin shell is all in the blur. The heart and aorta go, and
    so do a big vein with undiluted dye and the one that arches from it to the spine. Like the search,
    this gives the step a copy with what is as bright as metal filled in, and the scan itself as `raw`."""
    from scipy import ndimage as ndi
    sp, shape = (1.5, 1.5, 1.5), (60, 100, 130)
    rng = np.random.default_rng(7)
    z, y, x = np.meshgrid(*[np.arange(n) * v for n, v in zip(shape, sp)], indexing="ij", sparse=True)
    hu, parts = np.full(shape, 50.0, np.float32), np.zeros(shape, np.uint8)
    lung = (np.abs(x - 97.0) > 32) & (np.abs(x - 97.0) < 85) & (np.abs(y - 75.0) < 55) & (z >= 0)
    hu[lung] = -850.0

    def put(where, number, value):
        parts[where], hu[where] = number, value
    r = np.hypot(y - 108.0, x - 97.0) + 0 * z                         # the spine
    put(r < 16, 1, 650.0)
    put(r < 13, 1, 345.0)
    rib = np.hypot(y - 112.0, (z - 45.0) * 0.8) + 0 * x                 # a rib that touches only the spine
    put((rib < 5) & (x > 111) & (x < 175) & (parts == 0), 2, 700.0)
    put((rib < 2) & (x > 116) & (x < 172) & (parts == 2), 2, 350.0)
    put((np.hypot(y - 81.0, x - 101.0) + 0 * z < 11.5) & (parts == 0), 3, 390.0)      # the aorta, against the spine
    put((((z - 45) / 32) ** 2 + ((y - 40) / 25) ** 2 + ((x - 97) / 29) ** 2 < 1) & (parts == 0), 4, 380.0)
    plate = (np.abs(y - 13.0) < 5.5) & (np.abs(x - 97.0) < 13) & (z >= 0)             # the breastbone, against the heart
    put(plate & (parts != 4), 5, 1100.0)
    put((np.abs(y - 13.0) < 3.5) & (np.abs(x - 97.0) < 11) & (z >= 0) & (parts == 5), 5, 270.0)
    ball = np.sqrt((z - 45.0) ** 2 + (y - 30.0) ** 2 + (x - 16.0) ** 2)                # the head of a joint
    put(ball < 13, 6, 1000.0)
    put(ball < 11.5, 6, 345.0)
    vein = np.hypot(y - 48.0, x - 130.0) + 0 * z                                       # undiluted dye, beside the heart
    put((vein < 6.5) & (parts == 0), 7, 800.0)
    put((vein < 4) & (parts == 7), 7, 3500.0)
    along = np.clip(((y - 48.0) * 50 - (x - 130.0) * 18) / (50 ** 2 + 18 ** 2), 0, 1)       # ...arching back to the spine
    arch = np.sqrt((y - 48.0 - 50 * along) ** 2 + (x - 130.0 + 18 * along) ** 2 + (z - 80.0) ** 2)
    put((arch < np.where((along > 0.2) & (along < 0.75), 5.0, 2.5)) & (parts == 0), 8, 2800.0)
    hu += (parts == 1) * ndi.gaussian_filter(rng.normal(0, 1, shape), 0.8) * 90.0      # spongy bone is mottled
    hu = ndi.gaussian_filter(hu, 0.9)
    grain = ndi.gaussian_filter(rng.normal(0, 1, shape), 0.6)
    hu = (hu + grain * (12.0 / grain.std())).astype(np.float32)
    bone = ndi.binary_dilation(parts > 0)              # the bone mask reaches into the blurred edge
    seen = segment.fill_in_metal(hu, hu > 2000, sp, 1.5)
    gone = segment.contrast_blood(bone, seen, (lung, (0, shape[0])), sp, segment.Settings(), noise=12.0, raw=hu)
    share = {k: round(float(gone[bone & (parts == n)].mean()), 3)
             for n, k in ((1, "spine"), (2, "rib"), (3, "aorta"), (4, "heart"),
                          (5, "breastbone"), (6, "joint"), (7, "vein"), (8, "arch"))}
    assert share["spine"] < 0.01 and share["rib"] < 0.01, share
    assert share["breastbone"] < 0.1 and share["joint"] < 0.05, share
    assert share["vein"] > 0.9 and share["arch"] > 0.9, share
    assert share["heart"] > 0.95 and share["aorta"] > 0.9, share


def _whole_bands(cart, mask, case):
    """Each side separately, with one continuous piece running nearly end to end."""
    bands, n = ndi.label(mask)
    for i, box in enumerate(ndi.find_objects(bands), 1):
        band = bands[box] == i
        pieces, _ = ndi.label(cart[box] & band)
        counts = np.bincount(pieces[band])
        counts[0] = 0
        share = counts.max() / band.sum()
        assert share >= 0.75, (case, i, share)
        length = (pieces == counts.argmax()).any(axis=(0, 1)).mean()
        assert length >= 0.90, (case, i, length)
    assert n, case


def test_enhanced_liver_against_cartilage(verbose=False):
    """No isolated cartilage in the liver, even when the two tissues touch."""
    # Slice mm, liver HU, raw noise SD, cartilage HU. Measured light-blur grain 3-10 HU.
    for case in ((0.8, 75, 20, 130), (1.25, 85, 25, 130), (2, 90, 24, 130),
                 (2, 100, 20, 135), (3, 85, 32, 135)):
        hu, sp, truth = organs.organ(*case)
        model = segment.segment(hu, sp)
        cart, band = model["cartilage"], truth["band"]
        # Allow uncertainty at the interface, never a separate speck deeper inside.
        liver = truth["liver"]
        interior = liver & ~ndi.binary_dilation(band, iterations=2)
        if verbose:
            print(case, model["grain_hu"], "HU grain, band", cart[band].mean(),
                  "ml in liver interior", cart[interior].sum() * np.prod(sp) / 1000)
        assert not cart[interior].any(), case
        assert cart[liver].mean() < 0.005, case
        _whole_bands(cart, band, case)


def test_cartilage_little_brighter_than_the_organ_behind_it():
    """A cartilage only 10-25 HU brighter than the liver it lies against is not thrown out with it."""
    for slice_mm, level, cartilage, center, least in ((2, 80, 95, 33, 0.8), (2, 80, 90, 32, 0.55), (2, 90, 115, 36, 0.5),
                                                      (3, 80, 95, 33, 0.7), (3, 83, 95, 33, 0.65)):
        hu, sp, truth = organs.organ(slice_mm, level, 0, cartilage=cartilage, center=center)
        cart = segment.segment(hu, sp)["cartilage"]
        leak = cart & truth["liver"]
        assert ndi.distance_transform_edt(~truth["band"], sampling=sp)[leak].max(initial=0) < 8, (level, cartilage)
        assert cart[truth["band"]].mean() > least, (level, cartilage, cart[truth["band"]].mean())
        assert cart[truth["liver"]].mean() < 0.03, (level, cartilage, cart[truth["liver"]].mean())


def _faint_strip(sp, cut=(), fill=50.0, noise=12.0, left_out=False, seed=1, slant=False):
    """A faint band (72 HU in muscle of 50) between two bones, cut right through at the columns `cut` (or where
    cut(z, x) says; z from the band's middle). left_out: the far bone is one that was left out of the model.
    slant: the far bone ends at a slant. Returns (what is found, band, cut, bones)."""
    z, y, x = np.ogrid[:32, :36, :104]
    shape = (32, 36, 104)
    rod = np.broadcast_to(((z - 16) * sp[0] / 6.5) ** 2 + ((y - 18) * sp[1] / 4) ** 2 <= 1, shape)
    at = np.broadcast_to(x, shape)
    up = np.broadcast_to(z, shape) - 16
    hard = rod & ((at < 23) | (at >= 75 + (up if slant else 0)))
    gap = rod & ~hard & (cut(up, at) if callable(cut) else np.isin(at, cut))
    hu = np.full(shape, 50.0)
    hu[rod], hu[hard] = 72, 500
    hu[gap] = fill
    hu = (hu + noise * np.random.default_rng(seed).standard_normal(shape)).astype(np.float32)
    bone = hard & (at < 50) if left_out else hard
    found = bands.follow(ndi.median_filter(hu, 3), bone, hard, np.zeros(shape, bool),
                         ndi.gaussian_filter(hu, 1) > -20, sp, bone, raw=hu)
    return found, rod & ~hard & ~gap, gap, bone


def test_a_cut_one_voxel_wide_in_faint_cartilage_stays_open():
    """Torn in the middle or right at the bone, filled with fat or with something like muscle: never joined.
    The same band uncut runs from bone to bone."""
    for sp in ((1.0, 1.0, 1.0), (1.25, 0.86, 0.86)):
        for cut, fill in (((), 0), ((48,), -90), ((48,), 50), ((74,), -90), ((74,), 50), ((73, 74), 50)):
            found, band, gap, bone = _faint_strip(sp, cut, fill)
            lab, _ = ndi.label(found | bone, np.ones((3, 3, 3)))
            joined = lab[16, 18, 10] == lab[16, 18, 90]
            assert found[band].mean() > 0.9, (sp, cut, fill, found[band].mean())
            assert joined == (not cut) and not found[gap].any(), (sp, cut, fill, found[gap].sum())


def test_slanted_and_partial_tears_in_faint_cartilage_stay_open():
    """A tear at a slant, one along a rib that ends at a slant, and one only half way through."""
    sp = (1.0, 1.0, 1.0)
    for noise, seed in ((0.0, 1), (12.0, 1), (12.0, 2), (12.0, 3)):
        for name, cut, slant in (("slanted", lambda up, x: (x >= 48 + up) & (x < 50 + up), False),
                                 ("at a slanted rib", lambda up, x: (x >= 73 + up) & (x < 75 + up), True),
                                 ("half way through", lambda up, x: (x >= 48) & (x < 52) & (up < 0), False)):
            found, band, gap, bone = _faint_strip(sp, cut, noise=noise, slant=slant, seed=seed)
            lab, _ = ndi.label(found | bone, np.ones((3, 3, 3)))
            kept, painted = found[band].mean(), found[gap].mean()
            assert kept > 0.85 and painted < 0.15, (name, noise, seed, kept, painted)
            assert (lab[16, 18, 10] == lab[16, 18, 100]) == (name == "half way through"), (name, noise, seed)
    found, band, _, bone = _faint_strip(sp, slant=True)
    lab, _ = ndi.label(found | bone)
    assert found[band].mean() > 0.9 and lab[16, 18, 10] == lab[16, 18, 100]       # untorn, it reaches that rib


ORGAN_SP = (2.0, 2.0, 2.0)


def _trunk():
    """A body with a spine: vertebrae with hard shells and soft insides, thin discs between them, joined at the back."""
    z, y, x = np.mgrid[0:110, 0:110, 0:160].astype(np.float32)
    body = ((y - 55) / 52) ** 2 + ((x - 80) / 76) ** 2 < 1
    hu = np.where(body, 45.0, -1000.0).astype(np.float32)
    bone = np.zeros(body.shape, bool)
    spine = ((y - 78) / 9) ** 2 + ((x - 80) / 11) ** 2 < 1
    for k in range(5, 105, 16):
        v = spine & (z >= k) & (z < k + 13)
        bone |= v
        hu[v] = 180
        hu[v & ~ndi.binary_erosion(v)] = 700
    arch = (abs(x - 80) < 4) & (y > 86) & (y < 94) & (z > 4) & (z < 106)
    bone |= arch
    hu[arch] = 750
    return z, y, x, body, hu, bone


def _kidney(z, y, x, at=(55, 60, 112)):
    """A bright outer layer round a dim middle that isn't in the bone mask."""
    r = np.sqrt(((z - at[0]) / 1.6) ** 2 + (y - at[1]) ** 2 + (x - at[2]) ** 2)
    return (r < 14) & (r > 4)


def _with_noise(hu, seed=0):
    return hu + ndi.gaussian_filter(np.random.default_rng(seed).normal(0, 1, hu.shape), 0.6).astype(np.float32) * 25


def test_a_free_kidney_is_no_bone():
    """A kidney full of dye goes, also where a vessel ties it to the spine, and nothing else does."""
    for tied in (False, True):
        z, y, x, body, hu, bone = _trunk()
        kid = _kidney(z, y, x)
        hu[kid] = 220
        vessel = (abs(z - 55.5) < 1) & (abs(y - 71.5) < 1) & (x > 86) & (x < 106) & tied
        hu[vessel] = 300
        out = segment.loose_organs(bone | kid | vessel, _with_noise(hu), body, ORGAN_SP)
        assert (out & kid).sum() > 0.97 * kid.sum() and not (out & bone).any(), (tied, (out & kid).sum() / kid.sum())


def test_real_bone_is_no_free_organ():
    """What must stay: a soft vertebra standing free in line with the spine, a hard lump, a rib end against a kidney, a lump
    just under the skin, one up against the spine, and a scan with nothing but the spine."""
    z, y, x, body, hu, bone = _trunk()
    assert not segment.loose_organs(bone, _with_noise(hu), body, ORGAN_SP).any()
    free = bone & (z >= 53) & (z < 66)                  # one vertebra with its shell worn soft, cut free of the rest
    b = bone & ~((z > 49) & (z < 70) & (y > 86))
    h = hu.copy()
    h[free] = 200
    assert not (segment.loose_organs(b, _with_noise(h), body, ORGAN_SP) & free).any(), "soft vertebra"
    kid = _kidney(z, y, x)
    h = hu.copy()
    h[kid] = 220
    h[kid & ~ndi.binary_erosion(kid)] = 650
    assert not segment.loose_organs(bone | kid, _with_noise(h), body, ORGAN_SP).any(), "a hard shell"
    for at, what in (((55, 72, 104), "against the spine"), ((55, 28, 112), "under the skin")):
        kid = _kidney(z, y, x, at) & body & ~bone
        h = hu.copy()
        h[kid] = 220
        assert not segment.loose_organs(bone | kid, _with_noise(h), body, ORGAN_SP).any(), what
    kid = _kidney(z, y, x)
    for half, end, goes in ((4, 152, False), (2.5, 134, True)):    # a whole rib joined to it, and just the tip of one
        rib = (abs(z - 55) < half) & (abs(y - 72) < half) & (x > 118) & (x < end) & body
        h = hu.copy()
        h[kid] = 220
        h[rib] = 700
        out = segment.loose_organs(bone | kid | rib, _with_noise(h), body, ORGAN_SP)
        assert not (out & rib).any() and out.any() == goes, ("rib end", half, (out & rib).sum(), out.sum())


def test_two_cartilages_that_touch_are_not_bowel():
    """Two cartilages that dip into the belly stay, also where their parts in the wall touch."""
    shape = (56, 64, 124)
    z, y, x = np.ogrid[:56, :64, :124]
    at = np.broadcast_to(x, shape)
    rods = np.broadcast_to((((z - 16) / 9) ** 2 + ((y - 15) / 6) ** 2 <= 1) | (((z - 38) / 9) ** 2 + ((y - 15) / 6) ** 2 <= 1), shape)
    join = np.broadcast_to((abs(z - 27) <= 5) & (abs(y - 15) <= 3) & (abs(x - 55) <= 3), shape)
    bone = rods & (at >= 95)
    for soft in (rods & (at >= 5) & (at < 95), (rods & (at >= 5) & (at < 95)) | join):
        hu = np.full(shape, 45, np.float32)
        hu[soft], hu[bone] = 110, 500
        cart, _ = segment.cartilage_mask(hu, np.ones(shape, bool), bone, (1.0, 1.0, 1.0), segment.Settings(),
                                         belly=soft & (at < 45))
        assert cart[soft & (at >= 45)].mean() > 0.95
        assert cart[soft & (at < 45)].mean() > 0.95          # the parts that dip in, too


def test_a_wide_faint_gap_stays_open():
    """Six voxels of something nearer to the cartilage (68 HU) than to muscle (50): still darker than the band on
    both sides, so still a gap."""
    z, y, x = np.ogrid[:24, :48, :100]
    rod = np.broadcast_to(((z - 12) / 6.5) ** 2 + ((y - 18) / 4) ** 2 <= 1, (24, 48, 100))
    gap = rod & (x >= 48) & (x < 54)
    for noise, seed in ((0, 1), (6, 1), (6, 2), (6, 3)):
        hu = np.full(rod.shape, 50.0)
        hu[rod] = 68
        hu[rod & ((x < 23) | (x >= 75))] = 500
        hu[gap] = 60
        hu += noise * np.random.default_rng(seed).standard_normal(hu.shape)
        got = segment.segment(hu.astype(np.float32), (1.0, 1.0, 1.0), segment.Settings(skeleton_min_ml=1))
        lab, _ = ndi.label(got["bone"] | got["cartilage"])
        assert lab[12, 18, 10] != lab[12, 18, 90], (noise, seed, got["cartilage"][gap].mean())
        assert got["cartilage"][rod & (x >= 25) & (x < 45)].mean() > 0.7, (noise, seed)


def _sides_joined(cart, bone):
    """Whether the two ends of faint.cut_band hang together through what was found, even by a corner."""
    lab, _ = ndi.label(cart | bone, np.ones((3, 3, 3), bool))
    return bool((set(np.unique(lab[:, :, 2])) & set(np.unique(lab[:, :, -3]))) - {0})


def test_a_gap_the_blur_fills_in_stays_open():
    """Cartilage is searched for on a copy blurred over 3 mm, which lifts a gap of 3 to 6 mm to the brightness of faint
    cartilage. The scan itself shows it, so it stays open, with both its sides there. Not cut, it is one piece."""
    for width, tilt, fill in ((0, 0, 50), (3.0, 0, 50), (3.0, 40, 50), (4.5, 0, 50), (4.5, 20, 65), (6.0, 0, 50)):
        hu, sp, truth = faint.cut_band(width, tilt, fill, seed=2)
        got = segment.segment(hu, sp, segment.Settings(skeleton_min_ml=1))
        assert _sides_joined(got["cartilage"], got["bone"]) == (width == 0), (width, tilt, fill)
        assert got["cartilage"][truth["band"]].mean() > 0.85, (width, tilt, got["cartilage"][truth["band"]].mean())
        # no cut is silent: every one is listed with its place and size, and where the gap is
        cuts, vox = got["repairs"]["cartilage_cut"], got["cut_voxels"]
        assert (len(cuts) > 0) == (len(vox) > 0) and not got["cartilage"][tuple(vox.T)].any()
        assert abs(sum(p["ml"] for p in cuts) - len(vox) * np.prod(sp) / 1000) < 0.01
        if width == 0:
            assert not cuts, cuts
        elif width == 3.0:
            assert cuts and np.min(np.linalg.norm((np.argwhere(truth["gap"]) - cuts[0]["at_voxel"]) * sp, axis=1)) < 3, cuts


def test_tracing_the_edges_does_not_close_a_gap():
    """The search leaves this gap open. The edges are then traced up to 2.5 mm outward from both its sides, and in grain
    they met in the middle."""
    apart = 0
    for seed in range(1, 5):
        hu, sp, truth = faint.cut_band(4.5, noise_sd=32, seed=seed)
        seen = []
        got = segment.segment(hu, sp, segment.Settings(skeleton_min_ml=1, cart_faint_min_hu=0),
                              peek=lambda **m: seen.append(m["cartilage"].copy()) if "cartilage" in m else None)
        apart += not _sides_joined(seen[0], got["bone"])
        assert not _sides_joined(got["cartilage"], got["bone"]), seed
    assert apart >= 3, "the search itself must leave them open, or this shows nothing"


def test_gaps_are_seen_in_many_noise_patterns():
    """gaps_through alone, handed a band with its gap already filled in, the worst case: at every width from 3 mm, every
    angle and in many noise patterns the gap is emptied, and where there is none nothing is taken."""
    for seed in range(1, 7):
        for spacing, width, tilt in (((1.5, 1.5, 1.5), 0, 0), ((1.5, 1.5, 1.5), 3.0, 0), ((1.5, 1.5, 1.5), 3.0, 40),
                                     ((1.5, 1.5, 1.5), 4.5, 20), ((1.5, 1.5, 1.5), 6.0, 40), ((2.5, 0.9, 0.9), 0, 0),
                                     ((2.5, 0.9, 0.9), 4.0, 0)):
            hu, sp, truth = faint.cut_band(width, tilt, noise_sd=30, seed=seed, spacing=spacing)
            whole = truth["band"] | truth["gap"]
            out = bands.gaps_through(hu, whole, truth["bone"], np.ones(hu.shape, bool), sp)
            assert _sides_joined(whole & ~out, truth["bone"]) == (width == 0), (seed, spacing, width, tilt)
            assert out[truth["band"]].mean() < (0.12 if width else 0.001), (seed, spacing, width, tilt)


def test_a_gap_right_beside_the_rib_opens():
    """A gap 4.5 mm from the bone leaves too little cartilage there to tell its side by: the bone is that side. And the sound
    end of a rib, with the same bone beside it, loses nothing."""
    for seed in range(1, 6):
        hu, sp, truth = faint.cut_band(0, seed=seed)
        x = (np.arange(hu.shape[2]) - hu.shape[2] // 2) * 1.5
        dark = np.broadcast_to(65 * np.clip(1.5 - abs(x - 39) / 1.5, 0, 1), hu.shape) * truth["band"]
        for cut in (True, False):
            out = bands.gaps_through(hu - cut * dark.astype(np.float32), truth["band"], truth["bone"], np.ones(hu.shape, bool), sp)
            assert _sides_joined(truth["band"] & ~out, truth["bone"]) == (not cut), (seed, cut)
            assert out.any() == cut and out[truth["band"]].mean() < 0.12, (seed, cut)


def test_half_dark_gaps_open_or_are_said():
    """A gap that is only partly dark (65 HU, muscle 50, cartilage 115), all the way through: it opens, and where grain hides that
    it is at least said. One of 6 mm is still going on where the sides of a narrower one are."""
    for width in (4.5, 6.0):
        opened = 0
        for seed in range(1, 7):
            hu, sp, truth = faint.cut_band(width, 20, 65, seed=seed)
            whole, unsure = truth["band"] | truth["gap"], np.zeros(hu.shape, bool)
            out = bands.gaps_through(hu, whole, truth["bone"], np.ones(hu.shape, bool), sp, unsure)
            apart = not _sides_joined(whole & ~out, truth["bone"])
            opened += apart
            # said at the gap itself, not just somewhere
            assert apart or (unsure & ndi.binary_dilation(truth["gap"], iterations=2)).sum() > 20, (width, seed)
        assert opened >= 5, (width, opened)


def test_a_few_dark_places_do_not_speak_for_a_whole_seam():
    """Where most of a seam can't be read, because its sides are too thin there, what the rest shows is no gap: it is in doubt."""
    raw, sides, seam = np.full((30, 30, 30), 110, np.float32), np.ones((30, 30, 30), int), np.zeros((30, 30, 30), bool)
    raw[:, :, 14:17], sides[:, :, 15:], seam[4:26, 4:26, 14:16] = 50, 2, True
    solid, corner = np.ones(raw.shape, bool), np.zeros(raw.shape, bool)
    corner[:12, :12] = True
    bridge = raw.copy()
    bridge[:, 19:] = 110        # (dark for most of its way, but the cartilage goes on in the rest)
    for hu, there, said in ((raw, solid, True), (raw, corner, None), (raw, ~solid, None), (bridge, solid, None)):
        assert bands._through(seam, sides, hu, there, 50.0, 110.0, np.full(4, 3.0), (1.0, 1.0, 1.0)) is said, said


def test_a_thread_is_no_gap_and_neighbors_are_not_parted():
    """A strip of sound cartilage beside a tear is found a few voxels wide in one place: dark there or not, it stays, and is said. Two
    cartilages that touch side by side are not torn: nothing is taken, and the place is said. A tear at an angle still opens."""
    for kind, seeds in (("partial", (1,)), ("touch", (1, 4, 6, 8)), ("slant", (2, 3, 4))):
        for n in seeds:
            hu, sp, truth = faint.shaped_band(kind, n)
            got = segment.segment(hu, sp, segment.Settings(skeleton_min_ml=1))
            lab, _ = ndi.label(got["cartilage"] | got["bone"], np.ones((3, 3, 3), bool))
            middle = hu.shape[2] // 2
            joined = bool((set(np.unique(lab[truth["bone"] & (np.arange(hu.shape[2]) < middle)]))
                           & set(np.unique(lab[truth["bone"] & (np.arange(hu.shape[2]) > middle)]))) - {0})
            assert joined == (kind != "slant"), (kind, n)
            cut, unsure = got["cut_voxels"], got["unsure_voxels"]
            if kind == "slant":
                assert truth["tear"][tuple(cut.T)].mean() > 0.9, n
            else:
                assert not len(cut) and got["cartilage_dark_not_cut"], (kind, n, len(cut))
            if kind == "partial":
                assert truth["tear"][tuple(unsure.T)].any(), n


def test_a_broken_number_does_not_switch_the_gap_check_off():
    """One voxel that is no number, in the cartilage or in the gap itself: the gap opens as it did, and nothing else changes."""
    hu, sp, truth = faint.cut_band(4.5, 20, seed=2)
    whole = truth["band"] | truth["gap"]
    right = bands.gaps_through(hu, whole, truth["bone"], np.ones(hu.shape, bool), sp)
    assert right.sum() > 100
    for where in ("band", "gap"):
        for number in (np.nan, np.inf):
            broken, at = hu.copy(), np.argwhere(truth[where])
            broken[tuple(at[len(at) // 2])] = number
            out = bands.gaps_through(broken, whole, truth["bone"], np.ones(hu.shape, bool), sp)
            assert not _sides_joined(whole & ~out, truth["bone"]) and (out != right).sum() < 0.05 * right.sum(), (where, number)
            assert np.isnan(number) == np.isnan(broken).any()       # (the scan itself is not touched)


def test_sound_cartilage_is_not_cut():
    """Cartilage that is no gap: brighter and dimmer along its way (down to 85 HU, with muscle at 50) with calcium in its skin, dark
    inside, narrow in one place, and bent. And where two run side by side, the muscle between them costs neither more than its
    edge. These noise patterns are the ones that fooled an earlier rule, which asked how dark the seam is on average."""
    n = (44, 40, 84)
    z, y, x = np.meshgrid(*((np.arange(k) - k // 2) * 1.5 for k in n), indexing="ij")
    u = (z / 7) ** 2 + (y / 5) ** 2
    whole, waist = u <= 1, u <= np.where(abs(x) < 3, 0.25, 1)
    bent = (((np.hypot(x, z + 25) - 25) / 6.5) ** 2 + (y / 5) ** 2 <= 1) & (z > -25)
    pair = (((abs(z) - 8.5) / 7) ** 2 + (y / 5) ** 2 <= 1)
    skin = whole & ~ndi.binary_erosion(whole) & (np.sin(x / 4 + z / 3) > 0.6)
    uneven, brighter = (np.where(skin, 190, np.where(whole, level + 15 * np.sin(x / 6), 50)) for level in (100, 105))
    for name, band, hu, seeds, most in (("uneven", whole, uneven, (1, 2, 6, 11, 20), 0), ("uneven, brighter", whole, brighter, (11, 20), 0),
                                        ("dark inside", whole, np.where(u < 0.42, 55, np.where(whole, 85, 50)), (1, 5, 13, 20), 0),
                                        ("narrow", waist, np.where(waist, 85, 50), (1, 7, 19), 0),
                                        ("bent", bent, np.where(bent, 105, 50), (1, 2, 3), 0),
                                        ("side by side", pair, np.where(pair, 105, 50), (1, 2, 3), 0.05)):
        for seed in seeds:
            grain = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal(n), 0.6)
            scan = (hu + 30 * grain / grain.std()).astype(np.float32)
            unsure = np.zeros(n, bool)
            out = bands.gaps_through(scan, band, np.zeros(n, bool), np.ones(n, bool), (1.5, 1.5, 1.5), unsure)
            assert out[band].mean() <= most, (name, seed, out[band].mean())
            assert not (unsure & (out | ~band)).any()             # in doubt: still cartilage, and not cut as well


def test_a_bone_at_the_edge_of_the_scan_is_no_organ():
    """The scan ends right beside a loose bone with soft marrow: how deep it lies can't be seen. And with no dye
    anywhere in the scan, one deep inside stays as well."""
    z, y, x = np.ogrid[:40, :78, :126]
    z, y, x = (np.broadcast_to(v, (40, 78, 126)) for v in (z, y, x))
    spine = ((y - 36) ** 2 + (x - 25) ** 2 <= 144) & (z > 1) & (z < 38)
    bone = ((y - 36) ** 2 + (x - 88) ** 2 <= 64) & (z >= 8) & (z <= 31)
    hu = np.full(bone.shape, 45, np.float32)
    hu[:, [0, -1]] = hu[:, :, [0, -1]] = -1000
    hu[spine], hu[bone] = 900, 90
    hu[bone & ~ndi.binary_erosion(bone, iterations=2)] = 380
    assert not segment.loose_organs((spine | bone)[:, :, :97], hu[:, :, :97], np.ones((40, 78, 97), bool), ORGAN_SP).any()
    got = segment.segment(hu, ORGAN_SP)
    assert got["bone"][bone].all() and not got["left_out"]["contrast_ml"]


def test_a_short_piece_of_rib_still_holds_its_cartilage():
    """The scan ends a little way into the rib, with a lit liver behind the cartilage: it is found all the same."""
    hu, sp, truth = organs.organ(2, 80, 0, cartilage=95, center=33)
    whole, short = (segment.segment(hu[:, :, :n].copy(), sp)["cartilage"][truth["band"][:, :, :n]].sum() for n in (64, 53))
    assert short > 0.6 * whole > 0, (short, whole)


def test_faint_strip_to_a_left_out_vessel_is_no_cartilage():
    """What ends at a bright vessel that isn't part of the model leads nowhere."""
    assert _faint_strip((1.0, 1.0, 1.0))[0].any()
    assert not _faint_strip((1.0, 1.0, 1.0), left_out=True)[0].any()


def _check_bowel_and_ribs(slice_mm, noise, dip, verbose):
    hu, sp, truth = organs.abdomen(slice_mm, noise, dip)
    model = segment.segment(hu, sp)
    cart = model["cartilage"]
    if verbose:
        print(slice_mm, "mm,", model["grain_hu"], "HU grain",
              {k: float(cart[v].mean()) for k, v in truth.items()})
    assert not cart[truth["bowel"]].any(), (slice_mm, dip)
    for name in ("low", "inward", "first", "second"):
        _whole_bands(cart, truth[name], (slice_mm, dip, name))


def test_bowel_excluded_with_inward_rib_tip(verbose=False):
    """The lowest cartilage curls 30 mm inward, with enhanced bowel behind it."""
    _check_bowel_and_ribs(2, 14, 30, verbose)


def test_bowel_excluded_on_thick_slices(verbose=False):
    """Keep both upper pairs under the clavicles and a 25 mm inward dip below."""
    _check_bowel_and_ribs(3, 15, 25, verbose)


def test_dye_filled_organs_are_no_bone():
    """Dye that makes the kidneys and blood only about as bright as the inside of a bone: they go, and
    the bones they lie against stay whole, solid ones too. Without dye nothing goes, not even a
    vertebra whose shell the scan has blurred away, nor when the noise hides what tells them apart."""
    s = segment.Settings()
    hu, parts, sp = _dye_block()
    gone = segment.dye_filled_parts(parts > 0, hu, sp, s, 15.0)
    for number, name in ((4, "kidney"), (5, "aorta")):
        assert gone[parts == number].mean() > 0.9, name     # (they share a skin with the bone)
    for number, name in ((1, "vertebra"), (2, "rib"), (3, "solid bone")):
        assert gone[parts == number].mean() < 0.01, name
    for blurred in (False, True):
        hu, parts, sp = _dye_block(dye=False, blurred_shell=blurred)
        info = {}
        assert not segment.dye_filled_parts(parts > 0, hu, sp, s, 15.0, info=info).any() and info == {}
    # soft old bone, its shell hardly brighter than the kidney against it: when in doubt, everything stays
    hu, parts, sp = _dye_block(soft_bone=True)
    gone = segment.dye_filled_parts(parts > 0, hu, sp, s, 15.0)
    assert gone[(parts > 0) & (parts < 4)].mean() < 0.01
    # ...and that is said, though little or nothing was left out
    info = {}
    segment.dye_filled_parts(parts > 0, hu, sp, s, 15.0, info=info)
    assert info == {"proven": True, "soft_bone": True}
    assert any("whole ones can show as bone" in w for w in segment.dye_warnings(True))
    # real bone can go with the dye: said in the general warning whenever anything was taken out, and only then
    for soft in (False, True):
        said, kept = segment.dye_warnings(soft, took_out=True), segment.dye_warnings(soft)
        assert len(said) == len(kept) == 1 + soft and said[1:] == kept[1:] and said[0].startswith(kept[0])
        assert "real bone beside them (ribs, spine, breastbone) can be missing" in said[0] and "Paint" in said[0]
        assert not any("bone beside them" in w for w in kept)
    hu, parts, sp = _dye_block(noise=60.0)
    assert not segment.dye_filled_parts(parts > 0, hu, sp, s, 60.0).any()


def _plain_chest(noise=10.0, lungs=True, aorta=None, barium=None, swollen=None, body=None, nz=40):
    """A simple made-up chest: ribs all the way round with cartilage in front, a breastbone and a spine. No dye
    unless aorta (26 mm wide, beside the spine) or barium (in the bowel) gives its HU. swollen and body
    give the HU of an even, solid stretch of rib and of one even, solid vertebra, neither with a shell.
    Returns (HU, spacing, the solid bone, the dye)."""
    from scipy import ndimage as ndi
    sp = (3.0, 1.5, 1.5)
    z, y, x = np.meshgrid(*[np.arange(n) * v for n, v in zip((nz, 200, 220), sp)], indexing="ij", sparse=True)
    hu = np.full((nz, 200, 220), -1000.0, np.float32)

    def put(where, value):
        hu[np.broadcast_to(where, hu.shape)] = value
    put(((x - 165) / 150) ** 2 + ((y - 150) / 105) ** 2 <= 1, 50)
    for cx in (100, 230) if lungs else ():
        put((((x - cx) / 48) ** 2 + ((y - 150) / 70) ** 2 <= 1) & (z > 0), -850)
    out, along = np.sqrt(((x - 165) / 138) ** 2 + ((y - 150) / 93) ** 2), (z + 0.35 * (y - 150)) % 24
    ring = (np.abs(out - 1) < 0.045) & (along < 11)
    put(ring & (y >= 85), 500)
    put((np.abs(out - 1) < 0.022) & (along > 2.5) & (along < 8.5) & (y >= 85), 30)
    put(ring & (y < 85), 110)
    r = np.hypot(x - 165, y - 205)
    put((r <= 18) & (z >= 0), 450)
    put((r <= 15) & (z % 30 > 3), 190)
    put((r <= 18) & (z % 30 < 5), 80)
    put((np.abs(x - 165) < 14) & (np.abs(y - 62) < 6) & (z >= 0), 400)
    solid, dye = np.zeros(hu.shape, bool), np.zeros(hu.shape, bool)
    for value, part, where in ((aorta, dye, (np.hypot(x - 190, y - 180) <= 13) & (z >= 0)),
                         (barium, dye, ((x - 150) / 25) ** 2 + ((y - 130) / 20) ** 2 + ((z - 40) / 25) ** 2 <= 1),
                         (swollen, solid, ((x - 29) / 11) ** 2 + ((y - 150) / 28) ** 2 + ((z - 77.5) / 11) ** 2 <= 1),
                         (body, solid, (r <= 18) & (np.abs(z - 78) <= 12.5))):
        if value:
            put(where, value)
            part |= where
    hu = ndi.gaussian_filter(hu, [0.35, 0.5, 0.5])
    grain = ndi.gaussian_filter(np.random.default_rng(1).standard_normal(hu.shape, dtype=np.float32), 0.6)
    return (hu + grain * (noise / grain.std())).astype(np.float32), sp, ndi.binary_erosion(solid), ndi.binary_erosion(dye)


def test_solid_bone_is_no_dye():
    """Solid, even bone with no shell (an ivory vertebra, a rib swollen by fibrous dysplasia) is built
    just as dye is, in scans with no dye at all. It is in line with the skeleton, so it stays, and
    nothing is said about dye. Beside real dye it stays too, and the dye goes."""
    for case in (dict(swollen=300.0), dict(body=350.0), dict(swollen=220.0, body=230.0, aorta=220.0)):
        hu, sp, bone, dye = _plain_chest(**case)
        m = segment.segment(hu, sp)
        assert m["bone"][bone].mean() > 0.98, (case, m["bone"][bone].mean())
        if "aorta" in case:
            assert m["bone"][dye].mean() < 0.02, case
            assert any("real bone beside them" in w for w in m["warnings"]), m["warnings"]
        else:
            assert m["left_out"]["contrast_ml"] == 0, (case, m["left_out"])
            assert not any("contrast dye" in w for w in m["warnings"]), (case, m["warnings"])


def test_dye_left_in_is_said():
    """Dye too bright, or in too noisy a scan, to be told from solid bone is left in, and that is said,
    as 'may be': it isn't known. Dye in the bowel isn't called dye in the blood."""
    for case in (dict(aorta=500.0), dict(aorta=220.0, noise=45.0, lungs=False)):
        hu, sp, _bone, dye = _plain_chest(**case)
        m = segment.segment(hu, sp)
        assert m["bone"][dye].mean() > 0.8, case                  # (if it goes one day, this test has to change)
        assert m["warnings"].count(segment.MAYBE_DYE_WARNING) == 1, (case, m["warnings"])
        assert not any("This scan has contrast dye" in w for w in m["warnings"]), case
    m = segment.segment(*_plain_chest(noise=45.0)[:2])                 # a noisy scan with no dye: not a word
    assert not any("contrast dye" in w for w in m["warnings"]), m["warnings"]
    hu, sp, _bone, dye = _plain_chest(barium=350.0)
    m = segment.segment(hu, sp)
    assert m["bone"][dye].mean() < 0.02
    said = [w for w in m["warnings"] if "contrast dye" in w]
    assert said and not any("in the blood" in w for w in said), m["warnings"]


def test_weak_dye_whole_body(verbose=False):
    """A whole made-up chest with weak, late dye (make_phantom_dye.py): heart, aorta, kidneys and thyroid
    hardly brighter than the inside of a bone, one kidney against a rib and one against the spine."""
    import make_phantom_dye as D
    vol, truth, organs = D.build(seed=1)
    outline, real = {}, segment.deep_in_cage

    def spy(ring, *rest, **kwargs):
        outline["kidneys"] = ring[organs == D.ORGANS["kidneys"]].mean()
        return real(ring, *rest, **kwargs)
    segment.deep_in_cage = spy
    try:
        m = segment.segment(vol, D.SPACING)
    finally:
        segment.deep_in_cage = real
    # organs taken out of the bone still count for the outline no cartilage is looked for inside. Without them
    # it shrinks, and the liver around them passes for cartilage
    assert outline["kidneys"] > 0.8, outline
    b, bone = m["bone"], np.isin(truth, (1, 3))
    ml = float(np.prod(D.SPACING)) / 1000.0
    kept = {k: float((b & (organs == n) & ~bone).sum() * ml) for k, n in D.ORGANS.items()}
    rib, spine = b[truth == 1].mean(), b[truth == 3].mean()
    if verbose:
        print("weak dye, ml left as bone: " + ", ".join(f"{k} {v:.1f}" for k, v in kept.items())
              + f"; rib {rib:.3f}, spine {spine:.3f}")
    # (of about 330 ml of blood; where the aorta is one part with a vertebra it stays, as anything in doubt)
    assert kept["kidneys"] < 5 and kept["arteries"] < 80
    assert rib > 0.98 and spine > 0.96
    assert m["left_out"]["contrast_ml"] > 300
    # organs can still show, and real bone can be gone: never without a word
    said = [w for w in m["warnings"] if "still be in the model" in w and "real bone beside them" in w]
    assert len(said) == 1, m["warnings"]
    # dye seen, but nothing taken out: the warning says no bone was, and the steps that follow faint walls
    # keep off the scan all the same (a bright vessel beside a rib looks like its wall)
    used, names = [], ("contrast_blood", "dye_filled_parts", "closed_shells")
    before = {n: getattr(segment, n) for n in names}
    trace = segment.ribtrace.mark_walls

    def seen_only(bone, *a, info=None, **k):
        info["proven"] = True
        return np.zeros_like(bone)
    segment.contrast_blood = lambda bone, *a, **k: np.zeros_like(bone)
    segment.dye_filled_parts = seen_only
    segment.closed_shells = lambda *a, **k: used.append("closed_shells") or before["closed_shells"](*a, **k)
    segment.ribtrace.mark_walls = lambda *a: used.append(("dye", a[7]))
    try:
        m = segment.segment(vol, D.SPACING)
    finally:
        segment.ribtrace.mark_walls = trace
        for n, f in before.items():
            setattr(segment, n, f)
    assert used == [("dye", True)] and m["left_out"]["contrast_ml"] == 0, used
    said = [w for w in m["warnings"] if "still be in the model" in w]
    assert len(said) == 1 and "real bone beside them" not in said[0], m["warnings"]


def test_only_the_rib_cage_shapes_its_outline():
    """No cartilage is looked for deep inside the outline of the rib cage. A hand on the belly, an elbow
    beside the body and the front of the hips are bone too, but not part of that outline (cage_bone)."""
    sp = (3.0, 2.0, 2.0)
    Z, Y, X = np.ogrid[:110, :150, :200]
    r = np.sqrt(((X - 100) / 65.0) ** 2 + ((Y - 90) / 45.0) ** 2) + np.zeros((110, 1, 1))
    ring = (r > 0.94) & (r <= 1.0)
    ribs = ring & (Z >= 15) & (Z < 100) & (Z % 5 < 2) & (Y > 60)          # open in front, as ribs are
    spine = (np.abs(X - 100) <= 8) & (np.abs(Y - 128) <= 9) & (Z >= 0)
    front = (np.abs(X - 100) <= 9) & (np.abs(Y - 47) <= 3) & (Z >= 60) & (Z < 95)      # the breastbone
    cage = ribs | spine | front
    lung = (r < 0.9) & (Z >= 40) & (Z < 100) & (np.abs(X - 100) > 20)
    hand = (np.abs(Y - 14) <= 3) & (X > 60) & (X < 110) & (X % 10 < 5) & (Z >= 25) & (Z < 45)
    elbow = ((X - 12) ** 2 + (Y - 70) ** 2 <= 100) & (Z >= 20) & (Z < 60)
    hips = (Z < 12) & (np.abs(X - 100) > 30) & (np.abs(X - 100) < 75) & (np.abs(Y - 40 - np.abs(X - 100) * 0.3) <= 4)
    lungs, limits = (lung, (40, 100)), (0, 105, 25, 175)
    got = segment.cage_bone(cage | hand | elbow | hips, lungs, sp)
    assert (got & cage).sum() == cage.sum() and not (got & (hand | elbow)).any()
    assert np.array_equal(segment.cage_bone(cage, lungs, sp), cage)
    # the wall of the belly, where the lowest cartilage lies, is as far from "deep inside" as without them
    wall = ring & (Y < 60) & (Z >= 25) & (Z < 45)
    deep = [segment.deep_in_cage(m, limits, sp, 30.0) for m in (cage, cage | hand | elbow, got)]
    assert not (deep[0] & wall).any() and (deep[1] & wall).any(), "the made-up hand must matter without cage_bone"
    assert np.array_equal(deep[2][20:], deep[0][20:]) and deep[0].any()
    # a lung that is full of fluid: its ribs still count, and organs inside them stay inside
    one = (lung & (X > 100), (40, 100))
    assert np.array_equal(segment.cage_bone(cage | hand | elbow, one, sp), cage)
    # too little lung to tell where the rib cage is: nothing is left out of the outline
    few = (lung & (Z < 60), (40, 60))
    for unsure in (few, (None, None), None):
        assert np.array_equal(segment.cage_bone(cage | hand, unsure, sp), cage | hand)


def test_a_clip_on_the_skin_is_not_the_rib_cage():
    """An ECG clip on the belly must not push the outline of the rib cage out past the cartilage in the belly wall.
    A loose piece of bone deeper in still shapes it."""
    sp = (2.0, 2.0, 2.0)
    z, y, x = np.ogrid[:60, :100, :120]
    r = np.broadcast_to(((y - 60) / 36) ** 2 + ((x - 60) / 50) ** 2, (60, 100, 120))
    body = np.broadcast_to(((y - 50) / 48) ** 2 + ((x - 60) / 58) ** 2 <= 1, r.shape)
    cage = (r > 0.85) & (r <= 1) & (z > 5) & (z < 55) & body
    clip, loose = np.zeros(r.shape, bool), np.zeros(r.shape, bool)
    clip[28:32, 3:6, 56:64] = True
    loose[28:32, 14:17, 56:64] = True
    got = segment.without_skin_bits(cage | clip | loose, body, sp, 15.0)
    assert np.array_equal(got, cage | loose)
    wall = segment.deep_in_cage(cage | clip, (0, 60, 0, 120), sp, 25.0)[30]
    assert (wall & ~segment.deep_in_cage(got & ~loose, (0, 60, 0, 120), sp, 25.0)[30]).any(), "the clip must matter"


def test_a_hand_on_the_belly_takes_no_cartilage(verbose=False):
    """A whole made-up chest scanned with a hand resting on the upper belly: the cartilage in the wall
    behind the hand is found all the same."""
    import make_phantom_real as R
    vol, truth = R.build(return_truth=True, noise_sd=12)
    sp, front = (R.SZ, R.SY, R.SX), 40
    vol = np.pad(vol, ((0, 0), (front, 0), (0, 0)), constant_values=-1000.0)       # room for the hand
    truth = np.pad(truth, ((0, 0), (front, 0), (0, 0)))
    Z, Y, X = np.ogrid[:vol.shape[0], :vol.shape[1], :vol.shape[2]]
    y0 = front + 2                                                                 # the skin is at front + 13
    flesh = (np.abs(Y - y0) <= 11) & (Z >= 40) & (Z < 68) & (X >= 90) & (X < 212)
    bones = (np.abs(Y - y0) <= 4) & (Z >= 42) & (Z < 66) & (X >= 95) & (X < 207) & (X % 20 < 9)
    vol[flesh & (vol < -300)] = 45.0
    vol[bones] = 600.0
    cart = truth == 2
    lungs = segment.find_lungs(vol, segment.body_mask(vol), sp)
    limits = segment.rib_cage_limits(vol, None, sp, lungs=lungs)
    at_risk = cart & segment.deep_in_cage(np.isin(truth, (1, 3)) | bones, limits, sp, 30.0)
    m = segment.segment(vol, sp)
    ml = float(np.prod(sp)) / 1000.0
    found = (m["cartilage"] & at_risk).sum() / at_risk.sum()
    if verbose:
        print(f"hand on the belly: {at_risk.sum() * ml:.1f} ml of cartilage behind it, {found:.2f} of it found; "
              f"all cartilage {(m['cartilage'] & cart).sum() / cart.sum():.2f}")
    assert at_risk.sum() * ml > 2 and m["bone"][bones].mean() > 0.9, "the made-up hand must be bone and matter"
    assert found > 0.7


def test_long_spine_without_joints_at_the_top_is_said():
    """Vertebrae left joined above the highest joint found are pointed out, one last vertebra is not."""
    joints = [{"z_mm": 30.0 * i} for i in range(1, 6)]
    assert spine._check_spacing(joints) == [] == spine._check_spacing(joints, 150 + 40)
    note, = spine._check_spacing(joints, 150 + 120)
    assert note["what"] == "no_disc_seen" and note["from_mm"] == 150 and "top 120 mm" in note["text"]


def test_warnings_and_series_choice():
    """Plain-words warnings for scans the rules don't suit, and which series opens first."""
    assert segment.scan_warnings(5.0, 150.0) == []
    assert segment.scan_warnings(5, 150, "LUNG BONE MIP.nrrd") == []
    assert "grainy" in segment.scan_warnings(14, 150, "BONE.nii.gz")[0]
    assert "DOE" not in segment.scan_warnings(5, 150, "LUNG DOE")[0]
    assert len(segment.scan_warnings(14.0, 150.0)) == 1                   # grainy: a lung-filter series
    assert "LUNG" in segment.scan_warnings(5.0, 150.0, "7 LUNG 1.0")[0]
    assert "MIP" in segment.scan_warnings(5.0, 150.0, "603 CHEST MIP")[0]
    assert segment.scan_warnings(5.0, 150.0, "MIPMAP") == []
    assert len(segment.scan_warnings(14.0, 400.0, "7 LUNG 1.0")) == 2     # named lung, and far too much cartilage
    assert segment.scan_warnings(5.0, 150.0, slice_mm=2.5, touch_mm2_ml=60) == []
    assert "3.3 mm apart" in segment.scan_warnings(5.0, 150.0, slice_mm=3.27)[0]
    # a cartilage that only meets its rib at the end, and the same one with calcium in its skin
    rod = np.zeros((20, 20, 80), bool)
    rod[5:15, 5:15, 5:75] = True
    rib = rod & (np.arange(80) < 15)
    skin = rod & ~ndi.binary_erosion(rod, iterations=1)
    plain, calcified = (segment.bone_touching_cartilage(b, rod & ~b, (1.0, 1.0, 1.0)) for b in (rib, rib | skin))
    assert plain < 25 and calcified > 2 * segment.CALCIFIED_MM2_ML, (plain, calcified)
    assert segment.scan_warnings(5.0, 150.0, touch_mm2_ml=plain) == []
    assert "calcium" in segment.scan_warnings(5.0, 150.0, touch_mm2_ml=calcified)[0]
    rank = [scan_io.series_rank({"modality": "CT", "description": d}) for d in
            ("2 SOFT TISSUE 0.6", "Body 1.0 B31f", "CHEST 1.25 STND", "7 LUNG 1.0", "Lungs 1.0 B70f",
             "Bone 2mm", "Topogram")]
    assert rank == [0, 0, 0, 1, 1, 1, 1]
    # the starting height: the chest from the lungs, or the whole scan when no lungs are seen
    lung = np.zeros((400, 4, 4), bool)
    assert segment.chest_range((lung, (100, 200)), 400, (2.0, 1.0, 1.0)) == (35, 220)
    assert segment.chest_range((None, None), 400, (2.0, 1.0, 1.0)) == (0, 400)


def test_joins_meet_flush(verbose=False):
    """Where a rib meets its cartilage the two surfaces share the face between them
    and the outside runs straight through: no rounded ends, groove, gap or overlap,
    and smoothing doesn't shrink either part."""
    sp = (0.8, 0.8, 0.8)
    z, y, x = np.mgrid[0:40, 0:40, 0:100].astype(float)
    r_vox = 6.0
    tube = ((z - 19.5) ** 2 + (y - 19.5) ** 2 <= r_vox ** 2) & (x >= 10) & (x < 90)
    bone, cart = tube & (x < 50), tube & (x >= 50)       # a straight rib turning into cartilage
    parts = meshlib.joined_meshes({"bone": bone, "cartilage": cart}, sp, 15,
                                  min_piece_ml={"bone": 0.1, "cartilage": 0.03})
    center = 19.5 * 0.8

    def outside_radius(meshes, x0, x1):
        v = np.vstack([m.vertices for m in meshes])
        v = v[(v[:, 0] >= x0) & (v[:, 0] < x1)]
        dy, dz = v[:, 1] - center, v[:, 2] - center
        sector = ((np.arctan2(dz, dy) + np.pi) / (2 * np.pi) * 36).astype(int) % 36
        best = np.zeros(36)
        np.maximum.at(best, sector, np.hypot(dy, dz))      # the outside in each direction
        return best.mean()
    join = 49.5 * 0.8
    at_join = outside_radius(parts.values(), join - 1.2, join + 1.2)
    away = (outside_radius([parts["bone"]], 16, 28) + outside_radius([parts["cartilage"]], 52, 64)) / 2
    vox_ml = float(np.prod(sp)) / 1000
    volume = {k: abs(m.volume) / 1000 / ((bone if k == "bone" else cart).sum() * vox_ml) for k, m in parts.items()}
    bone_pts = set(map(tuple, np.round(parts["bone"].vertices, 4)))
    shared = sum(tuple(p) in bone_pts for p in np.round(parts["cartilage"].vertices, 4))
    if verbose:
        print(f"joins: outside radius at the join {at_join:.2f} mm, away {away:.2f} mm, "
              f"volume kept {volume}, shared vertices {shared}")
    assert all(m.is_watertight for m in parts.values())
    assert at_join > 0.97 * away                 # the old way pinched in about 8% here
    assert all(abs(v - 1) < 0.03 for v in volume.values())   # the old way lost 12%
    assert shared > 50                           # one meeting face, used by both parts
    # the screen shading gets its own vertices on each side of a sharp edge
    import trimesh
    box = viewer.split_creases(trimesh.creation.box((10, 10, 10)))
    assert len(box.vertices) == 24 and len(box.faces) == 12
    ball = trimesh.creation.icosphere(3)
    assert len(viewer.split_creases(ball).vertices) == len(ball.vertices)


def test_small_loose_pieces_keep_their_size(verbose=False):
    """A detached cartilage tip a few mm across must not shrink to a sliver when the surfaces
    are smoothed, and a piece too small to keep must be said."""
    for sp in ((1.0, 0.75, 0.75), (2.0, 0.75, 0.75)):
        z, y, x = np.ogrid[0:60, 0:90, 0:90]
        rib = np.zeros((60, 90, 90), bool)
        rib[5:55, 10:30, 10:30] = True
        for r in (2.6, 3.0, 4.0, 5.0):
            tip = ((z - 30) * sp[0]) ** 2 + ((y - 60) * sp[1]) ** 2 + ((x - 60) * sp[2]) ** 2 <= r * r
            mesh = meshlib.joined_meshes({"cartilage": rib | tip}, sp, 15, {"cartilage": 0.03})["cartilage"]
            loose = min(mesh.split(only_watertight=False, repair=False), key=lambda p: p.volume)
            got = loose.volume / (tip.sum() * float(np.prod(sp)))
            if verbose:
                print(f"loose tip {2 * r:.0f} mm, {sp[0]:.0f} mm slices: {got:.0%} of its size kept")
            assert mesh.is_watertight and 0.8 < got < 1.2, (sp, r, got)
            assert meshlib.shell_counts(mesh) == (2, 0) and not meshlib.left_out_note({"cartilage": mesh})
        speck = rib.copy()
        speck[30:32, 60:63, 60:63] = True                  # about 0.01 ml: under the limit
        mesh = meshlib.joined_meshes({"cartilage": speck}, sp, 15, {"cartilage": 0.03})["cartilage"]
        placed = meshlib.place_for_printing({"cartilage": mesh})
        assert meshlib.left_out_pieces(placed["cartilage"])["count"] == 1
        with tempfile.TemporaryDirectory() as tmp:
            report = {"parts": {}}
            meshlib.save_stls(placed, None, tmp, report, lambda m: None)
        assert report["parts"]["cartilage"]["small_pieces_left_out"]["count"] == 1
        assert any("detached tip" in w for w in report["print_warnings"]), report["print_warnings"]


def test_thin_loose_piece_is_not_left_blocky():
    """A thin loose piece (a partly hardened voice box, say) that the full smoothing would
    shrink too much is smoothed more lightly, not left as bare voxel steps."""
    z, y, x = np.ogrid[0:50, 0:90, 0:90]
    rib = np.zeros((50, 90, 90), bool)
    rib[5:45, 5:25, 5:25] = True
    slope = 20 + 0.35 * (x - 58)                             # slanted, so its voxels make steps
    ring = (np.abs(np.hypot(y - 58, x - 58) - 20) < 0.8) & (np.abs(z - slope) < 3)
    loose = {}
    for smooth in (0, 15):
        mesh = meshlib.joined_meshes({"bone": rib | ring}, (1.6, 1.6, 1.6), smooth, {"bone": 0.1})["bone"]
        assert mesh.is_watertight and meshlib.shell_counts(mesh) == (2, 0)
        loose[smooth] = min(mesh.split(only_watertight=False, repair=False), key=lambda p: p.volume)
    kept = loose[15].volume / loose[0].volume
    assert abs(kept - 1) <= meshlib.MAX_PIECE_CHANGE + 0.01, kept
    # the typical angle between neighboring faces says how blocky it is
    rough, soft = (float(np.degrees(loose[k].face_adjacency_angles).mean()) for k in (0, 15))
    assert soft < 0.8 * rough, (soft, rough)


def test_slipping_rib_gaps(verbose=False):
    """Slipping rib: a rib-9 cartilage that has come apart (muscle in a ~6 mm gap) must
    stay apart. Cartilage is never joined: short gaps with faint tissue in them are left
    open and listed, and no fix is recorded on cartilage."""
    vol, truth = make_phantom.build(return_truth=True, defects=True, slipping_rib=True)
    _cut, end_a, end_b = make_phantom.slipping_rib_cut()

    def vox(p):
        return (int(round(p[2] / make_phantom.SZ)), int(round(p[1] / make_phantom.SY + make_phantom.NY / 2)),
                int(round(p[0] / make_phantom.SX + make_phantom.NX / 2)))
    m = segment.segment(vol, SP)
    lab = ndi.label(m["cartilage"], np.ones((3, 3, 3)))[0]
    a, b = lab[vox(end_a)], lab[vox(end_b)]
    assert a > 0 and a != b, (a, b)            # found, and the two ends not joined
    gaps = m["cartilage_gaps_open"]
    assert gaps and set(m["repairs"]) == {"bone", "cartilage_cut"}       # joined bone, and cartilage left out: none joined
    assert all(g["median_hu"] > 65 and g["to"] in ("bone", "cartilage") for g in gaps), gaps
    assert not (m["fixes"][m["cartilage"]] & segment.FIX_KIND).any()
    if verbose:
        print(f"slipping rib: ends apart; {len(gaps)} faint spot(s) left open and listed")


def test_metal_found_as_its_own_part(verbose=False):
    """Metal implants (a plate and screws on the spine, a wire round the breastbone) are
    found as their own part, at their true size, and never as bone; the metal's glow
    doesn't turn into a shell of false bone around them; the bone, discs, cartilage and
    calcium around them come out as on the same chest without metal; and an ECG lead on
    the skin is left out of the model but kept apart, as metal at the skin (make_phantom.py,
    metal=True)."""
    vol, truth = make_phantom.build(return_truth=True, metal=True, noise_sd=25)
    plain = make_phantom.build(metal=False, noise_sd=25)
    m = segment.segment(vol, SP)
    p = segment.segment(plain, SP)
    off = segment.segment(vol, SP, segment.Settings(find_metal=False))
    implant, lead = truth == 6, truth == 7
    near = (ndi.distance_transform_edt(~implant, sampling=SP) <= 6.0) & ~implant
    tb = np.isin(truth, (1, 3))
    r = {
        "metal_found": (m["metal"] & implant).sum() / implant.sum(),
        "metal_precision": (m["metal"] & ndi.binary_dilation(implant)).sum() / max(m["metal"].sum(), 1),
        "metal_pieces": m["metal_info"]["pieces"],
        "metal_as_bone": int((m["bone"] & implant).sum()),
        "lead_kept": int(((m["metal"] | m["bone"]) & lead).sum()),
        "false_bone_near": int((m["bone"] & near & ~tb).sum()),
        "false_bone_near_plain": int((p["bone"] & near & ~tb).sum()),
        "false_bone_near_metal_off": int((off["bone"] & near & ~tb).sum()),
        "bone_near_found": (m["bone"] & near & tb).sum() / (near & tb).sum(),
    }
    if verbose:
        print("metal: " + ", ".join(f"{a} {v:.3f}" if isinstance(v, float) else f"{a} {v}" for a, v in r.items()))
    assert r["metal_found"] > 0.95 and r["metal_precision"] > 0.98
    assert r["metal_pieces"] == 2            # the plate with its screws, and the wire
    # only the blurred edges of screw tips inside a vertebra, which the bone around them takes
    assert r["metal_as_bone"] < 0.03 * implant.sum() and r["lead_kept"] == 0
    assert m["metal_info"]["skin_ml"] > 0
    # the lead is kept apart (to show, or print if chosen), where it lies
    sk = np.zeros(vol.shape, bool)
    sk[tuple(m["skin_metal"].T)] = True
    assert m["metal_info"]["skin_pieces"] >= 1 and (sk & ndi.binary_dilation(lead, iterations=2)).sum() > 0.9 * sk.sum()
    assert len(p["skin_metal"]) == 0
    # at most a voxel's worth more bone than without metal, and far less than when metal isn't looked for
    extra = r["false_bone_near"] - r["false_bone_near_plain"]
    assert extra < 0.15 * (r["false_bone_near_metal_off"] - r["false_bone_near_plain"]), r
    assert r["bone_near_found"] > 0.99
    assert (m["bone"] & tb).sum() >= (p["bone"] & tb).sum() - 5
    assert ndi.label(m["discs"])[1] == ndi.label(p["discs"])[1]
    assert ndi.label(m["calcium"])[1] == ndi.label(p["calcium"])[1]
    assert abs(int(m["cartilage"].sum()) - int(p["cartilage"].sum())) < 0.01 * p["cartilage"].sum()
    # parts never overlap
    assert not (m["metal"] & (m["bone"] | m["cartilage"] | m["discs"] | m["calcium"])).any()
    # always says what metal does to the scan, and that plastic implants can't be found
    assert any("Metal was found" in w and "PEEK" in w for w in m["warnings"])
    # a chest without metal: nothing found, nothing said
    assert not p["metal"].any() and p["warnings"] == []
    # a scan that cuts off its brightest values below metal: says metal can't be told from bone
    clipped = segment.segment(np.minimum(vol, 2047.0), SP)
    assert not clipped["metal"].any() and any("can't be told apart from bone" in w for w in clipped["warnings"])
    # the print files: metal as its own closed part, 4th in the 3MF (filament 4, gray)
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "scan")
        make_phantom.write_dicom(vol, src)
        out = os.path.join(tmp, "out")
        rep = pipeline.convert(src, out, region="whole", log=lambda *a: None)
        assert rep["parts"]["metal"]["watertight"] and rep["metal"]["pieces"] == 2
        assert rep["print_3mf"]["parts"][-1] == "metal" and {"bone", "cartilage", "calcium"} <= set(rep["print_3mf"]["parts"])
        assert "PEEK" in rep["metal_note"]
        # viewer.html is often passed on by itself, so it carries the warnings
        assert "Metal was found" in open(os.path.join(out, "viewer.html"), encoding="utf-8").read()
        assert viewer.SLOTS["metal"] == 4
        assert abs(rep["parts"]["metal"]["volume_ml"] - implant.sum() * np.prod(SP) / 1000) < 0.6


def test_metal_bright_dye_is_not_metal(verbose=False):
    """Contrast dye where it is densest (in the vein it is injected into) can be as bright
    as metal. Inside blood left out for dye, it is left out with it, never shown as metal."""
    import make_phantom_real as R
    sp = (R.SZ, R.SY, R.SX)
    vol, truth = R.build(seed=2, noise_sd=18, return_truth=True, contrast=True)
    blood = truth == 10
    # a ball of undiluted dye in the middle of the biggest stretch of blood
    depth = ndi.distance_transform_edt(blood, sampling=sp)
    c = np.unravel_index(np.argmax(depth), blood.shape)
    zz, yy, xx = np.ogrid[:blood.shape[0], :blood.shape[1], :blood.shape[2]]
    ball = (((zz - c[0]) * sp[0]) ** 2 + ((yy - c[1]) * sp[1]) ** 2 + ((xx - c[2]) * sp[2]) ** 2 <= 5.0 ** 2) & blood
    vol = vol.copy()
    vol[ball] = 3071
    m = segment.segment(vol, sp)
    if verbose:
        print(f"dense dye: metal {m['metal'].sum()} voxels, {m['metal_info']}, contrast {m['left_out']['contrast_ml']} ml")
    assert not (m["metal"] & ball).any() and not (m["bone"] & ball).any()
    assert m["metal_info"]["with_dye_ml"] > 0
    assert m["left_out"]["contrast_ml"] > 0


def test_cartilage_gap_to_the_nearer_bone_only():
    """A loose cartilage piece between two ribs has one gap listed, to the nearer one:
    the other is the space to the next rib."""
    from ribprint import repair
    shape, sp = (30, 30, 80), (1.0, 1.0, 1.0)
    hu = np.full(shape, 90.0, np.float32)          # brighter than muscle all along
    bone = np.zeros(shape, bool)
    bone[10:20, 10:20, 2:12] = True                # rib A
    bone[10:20, 10:20, 60:75] = True               # rib B
    cart = np.zeros(shape, bool)
    cart[12:18, 12:18, 19:52] = True               # 7 mm from A, 8 mm from B
    before = cart.copy()
    gaps = repair.open_gaps(cart, hu, sp, 12.0, 65.0, bone)
    assert len(gaps) == 1 and gaps[0]["to"] == "bone" and gaps[0]["to_voxel"][2] < 15, gaps
    assert np.array_equal(cart, before)
    # bone is joined, once, and only across the gap
    out, joins = repair.bridge_gaps(bone | cart, hu, sp, 8.5, 65.0)
    assert len(joins) == 1 and joins[0]["to"] == "bone" and out[:, :, 13:18].any() and not out[:, :, 53:59].any()
    assert (out & (bone | cart)).sum() == (bone | cart).sum()


def test_dark_section_in_a_cartilage_gap_is_said():
    """A gap with a dark stretch in it (more like a real separation) says how wide that is."""
    from ribprint import repair
    cart = np.zeros((12, 12, 50), bool)
    cart[4:8, 4:8, 2:20] = True
    cart[4:8, 4:8, 29:48] = True
    hu = np.full(cart.shape, 95, np.float32)
    hu[:, :, 23:25] = 30
    gaps = repair.open_gaps(cart, hu, (1, 1, 1), 12, 65, np.zeros_like(cart))
    assert len(gaps) == 1 and gaps[0]["median_hu"] > 65 and gaps[0]["dark_span_mm"] >= 1
    hu.fill(95)
    gaps = repair.open_gaps(cart, hu, (1, 1, 1), 12, 65, np.zeros_like(cart))
    assert len(gaps) == 1 and gaps[0]["median_hu"] == 95 and "dark_span_mm" not in gaps[0]


def test_vertebrae_and_thin_discs(verbose=False):
    """Joints between vertebrae are found even where the disc is too thin to show as a
    gap (make_phantom_spine.py: thin, squashed and tilted discs), and nothing is made
    up: no disc in a vertebra whose spongy middle is as dark as a disc, no joint where
    two vertebrae are fused, and every true joint is either found or inside a stretch
    the report says to check. The spine is then split into its vertebrae (one click
    deletes one vertebra) and printed as its own part, without changing the print."""
    import make_phantom_spine as P
    from ribprint import pieces
    sp = (P.SZ, P.SY, P.SX)
    vol, truth = P.build(seed=0, return_truth=True)
    m = segment.segment(vol, sp)
    joints, notes = m["spine_joints"], m["spine_notes"]
    true = P.joint_heights()
    found = [j["z_mm"] for j in joints]
    seen = {}
    for z, d, _tilt in true:
        near = [f for f in found if abs(f - z) <= 2.0]
        checked = any(n["what"] == "no_disc_seen" and n["from_mm"] < z < n["to_mm"] for n in notes)
        seen[z] = "found" if near else ("flagged" if checked else "missed")
        if d == 0:
            assert not near, f"a joint was made up where two vertebrae are fused ({z} mm): {found}"
        assert seen[z] != "missed", (z, found, notes)
    # every joint found is a real one
    assert all(any(abs(f - z) <= 2.0 for z, d, _ in true if d > 0) for f in found), (found, true)
    # discs of 2.4 mm and more, flat or tilted, are all found
    assert all(seen[z] == "found" for z, d, _ in true if d >= 2.4), seen
    thin = [j for j in joints if j["seen"] == "line"]
    assert len(thin) >= 3, joints
    dark = truth == 3
    assert (m["discs"] & dark).sum() < 0.02 * dark.sum() and (m["bone"] & dark).sum() > 0.95 * dark.sum()
    vb = truth >= 10
    assert (m["bone"] & vb).sum() > 0.97 * vb.sum()
    # the vertebrae, one piece each: a piece holds more than one vertebra only where the
    # joint between them was not found (fused, or a disc too thin to see)
    lab = np.zeros(vol.shape, np.uint8)
    lab[m["bone"]], lab[m["cartilage"]], lab[m["discs"]], lab[m["calcium"]] = 1, 2, 3, 4
    pc = pieces.split_all(lab, sp, joints=joints)
    full = np.zeros(vol.shape, np.int32)
    (z0, z1), (y0, y1), (x0, x1) = pc.box
    full[z0:z1, y0:y1, x0:x1] = pc.ids
    verts = [i for i, n in enumerate(pc.names) if n == "vertebra"]
    assert len(verts) >= len(found), pc.names
    for i in verts:
        t = truth[full == i]
        t = t[t >= 10]
        if len(t) < 2000:
            continue
        counts = np.bincount(t - 10)
        held = np.flatnonzero(counts > 0.1 * len(t))          # vertebra numbers, from 1
        assert list(held) == list(range(held[0], held[-1] + 1)), held
        for n in held[:-1]:                 # the joint above vertebra n is joint n - 1
            assert seen[true[n - 1][0]] != "found", (i, held, seen)
    # the spine is its own part, and the ribs part plus the spine part print as the bone did
    parts = meshlib.tissue_meshes({k: m[k] for k in ("bone", "cartilage", "discs", "calcium")}, sp, smooth=0)
    assert "spine" in parts and parts["spine"] is not None
    one = meshlib.joined_meshes({"bone": m["bone"]}, sp, 0)["bone"]
    both = sum(abs(parts[k].volume) for k in ("bone", "spine") if parts.get(k) is not None)
    assert abs(both - abs(one.volume)) < 0.01 * abs(one.volume), (both, one.volume)
    if verbose:
        print(f"vertebrae: {len(joints)} joints ({len(thin)} thin), {len(verts)} vertebrae, "
              + ", ".join(f"{z:.0f} mm {v}" for z, v in seen.items()))


def test_sealed_hollows_filled(verbose=False):
    """Hollows sealed inside bone on every side (dark fatty marrow the hole rules leave
    open) are filled at the end, as a 'filled' fix, so the model with the fixes is
    solid and its print files count and measure it right. Anything that reaches the
    outside (even through one corner), touches other tissue, holds air or is too big
    to be marrow stays open, and the model as found keeps every hollow."""
    sp = (1.0, 1.0, 1.0)
    bone = np.zeros((40, 40, 90), bool)
    bone[5:35, 5:35, 5:85] = True
    hu = np.full(bone.shape, 400.0)
    other = np.zeros_like(bone)
    pockets = {}
    for name, x0 in (("dark", 8), ("cartilage", 20), ("air", 32), ("channel", 44), ("corner", 56), ("big", 68)):
        p = np.zeros_like(bone)
        p[14:26, 14:26, x0:x0 + (14 if name == "big" else 8)] = True     # 1.15 ml, the big one 2 ml
        pockets[name] = p
        bone &= ~p
        hu[p] = 20.0                      # fatty marrow
    hu[pockets["air"]] = -800.0
    other[20, 20, 20] = True              # a voxel of cartilage inside one hollow...
    pockets["cartilage"][20, 20, 20] = False
    bone[20, 20, 20] = False
    bone[5:14, 20, 47] = False            # a channel from another to the outside
    pockets["channel"][5:14, 20, 47] = True
    # one only meets the outside at a corner: a diagonal line of empty voxels to the top
    for k in range(1, 10):
        bone[14 - k, 14 - k, 59] = False
    hu[bone] = 400.0
    filled, info = segment.fill_sealed_hollows(bone, other, hu, sp, max_ml=1.5)
    assert filled[pockets["dark"]].all()
    for name in ("cartilage", "air", "channel", "corner", "big"):
        assert not filled[pockets[name]].any(), name
    assert not (filled & ~pockets["dark"]).any()
    assert info["filled"] == 1 and info["filled_ml"] == round(pockets["dark"].sum() / 1000, 2), info
    # 'big' is bigger than max_ml here; with room for it, it is filled too
    filled2, _ = segment.fill_sealed_hollows(bone, other, hu, sp, max_ml=2.5)
    assert filled2[pockets["big"]].all() and filled2[pockets["dark"]].all()
    assert not filled2[pockets["air"] | pockets["channel"]].any()
    # a flat, disc-dark hollow can be a disc walled in by bony rims between two vertebrae: left open
    disc = np.zeros_like(bone)
    disc[28:31, 10:30, 10:30] = True                 # 3 mm tall, 20 mm wide
    bone2, hu2 = bone & ~disc, hu.copy()
    for flat_hu, filled_ok in ((60.0, False), (200.0, True)):
        hu2[disc] = flat_hu
        f3, _ = segment.fill_sealed_hollows(bone2, other, hu2, sp, 2.5, flat_max_mm=16.0, flat_min_hu=120.0)
        assert f3[disc].all() if filled_ok else not f3[disc].any(), flat_hu
        assert f3[pockets["dark"]].all()             # marrow that isn't flat is still filled

    # print files: a sealed hollow is a hollow, not extra solid and not a separate piece
    solid = np.zeros((40, 40, 40), bool)
    solid[5:35, 5:35, 5:35] = True
    solid[15:25, 15:25, 15:25] = False
    for m in (meshlib.joined_meshes({"bone": solid}, sp, 15)["bone"], meshlib.mask_to_mesh(solid, sp)):
        rep = meshlib.mesh_report(m)
        assert rep["pieces"] == 1 and rep["hollows"] == 1, rep
        assert abs(rep["volume_ml"] - solid.sum() / 1000) < 0.3, rep
    warn = meshlib.print_warnings({"parts": {"bone": {"file": "bone.stl", **rep}}})
    assert len(warn) == 1 and "1 sealed hollow" in warn[0] and "separate pieces" not in warn[0], warn

    # the whole search, on the lifelike fake scan with dark marrow in the breastbone, the
    # rib ends and the lowest four vertebrae
    import make_phantom_real as R
    vol, truth = R.build(noise_sd=20, real_problems=True, thin_problems=True, fatty_marrow=True, return_truth=True)
    m = segment.segment(vol, (R.SZ, R.SY, R.SX))
    bone, fixes = m["bone"], m["fixes"]
    other = m["cartilage"] | m["discs"] | m["calcium"] | m["metal"]
    st = segment.Settings()
    left, _ = segment.fill_sealed_hollows(bone, other, vol, (R.SZ, R.SY, R.SX), st.fill_sealed_ml,
                                          flat_max_mm=st.disc_max_height_mm, flat_min_hu=st.disc_keep_hu)
    assert not left.any()                 # nothing more to fill: the model with the fixes is solid
    found = bone & ~segment.guessed(fixes)
    again, _ = segment.fill_sealed_hollows(found, other, vol, (R.SZ, R.SY, R.SX), segment.Settings().fill_sealed_ml)
    if verbose:
        print(f"sealed hollows: filled {m['sealed_hollows']}, left in the model as found "
              f"{again.sum() * np.prod((R.SZ, R.SY, R.SX)) / 1000:.2f} ml")
    # the fatty vertebral marrow is filled; the lowest vertebra, cut flat by the edge of the scan, keeps a
    # flat dark hollow that could be a disc, so it stays open
    z = np.arange(vol.shape[0])[:, None, None]
    fat = (truth == 3) & (vol < 90) & ndi.binary_erosion(truth == 3, iterations=2) & (z < vol.shape[0] // 2)
    assert fat.sum() > 5000 and bone[fat & (z * R.SZ > 10)].mean() > 0.99, (fat.sum(), bone[fat].mean())
    assert m["sealed_hollows"]["filled"] >= 3 and m["sealed_hollows"]["filled_ml"] > 30, m["sealed_hollows"]
    off = segment.Settings(fill_sealed_ml=0)
    m0 = segment.segment(vol, (R.SZ, R.SY, R.SX), off)
    added = m["bone"] & ~m0["bone"]
    # (its outer rim can be wall the scan shows: dim_walls)
    assert np.isin(fixes[added] & segment.FIX_KIND, (segment.FIX_FILLED, segment.FIX_INSIDE, segment.FIX_WALL)).all()
    assert not (m0["bone"] & ~m["bone"]).any()
    for k in ("cartilage", "discs", "calcium"):
        assert (m[k] == m0[k]).all(), k
    # The whole model as found. Without this fill nothing in it goes missing, and all it has more is marrow
    # space inside seen bone, or that marrow's own dim wall.
    found0 = m0["bone"] & ~segment.guessed(m0["fixes"])
    assert not (found0 & ~found).any()
    assert np.isin(fixes[found & ~found0] & segment.FIX_KIND, (segment.FIX_INSIDE, segment.FIX_WALL)).all()
    kind = fixes & segment.FIX_KIND
    assert np.isin(kind[found], (0, segment.FIX_WALL, segment.FIX_INSIDE)).all()
    assert not (other & found).any()
    # each kind of it is bone in the phantom too, not only the total: within a voxel of it for what is
    # blurred, and marrow space (inferred) truly inside
    real = np.isin(truth, (1, 3, 7))
    close = ndi.binary_dilation(real, structure=np.ones((3, 3, 3), bool))
    share = {name: close[found & (kind == k)].mean() for name, k in (("bone", 0), ("wall", segment.FIX_WALL))}
    share["marrow"] = real[found & (kind == segment.FIX_INSIDE)].mean()
    if verbose:
        print("as found, share that is bone in the phantom:", {k: round(float(v), 4) for k, v in share.items()})
    assert share["bone"] > 0.99 and share["wall"] > 0.95 and share["marrow"] > 0.99, share
    # measured on this phantom: 0.930 in 0.3.32, 0.941 since the walls at the rib ends are bone
    near_cart = ndi.binary_dilation(np.isin(truth, (2, 6)), iterations=2)[m["cartilage"]].mean()
    assert near_cart > 0.935, near_cart


def test_possible_skin_markers(verbose=False):
    """Skin markers that aren't metal (make_phantom.py, markers=True): an oil capsule
    like vitamin E and a flat plastic marker on the skin are found, at any noise, and a
    skin-colored bump of the same size (a mole) and a small thin nipple are not. (On a
    real scan, nipples and wisps blurred with the air read near oil; MARKER_CORE_ML keeps
    them out, checked on that scan, which is never committed.) Nothing is found on a
    chest without markers, or on the lifelike ones, and the whole search keeps them out
    of the model."""
    import make_phantom_real
    import make_phantom_spine
    for noise in (18, 55):
        vol, truth = make_phantom.build(return_truth=True, markers=True, metal=True, noise_sd=noise)
        v, info = segment.possible_markers(vol, segment.body_mask(vol), SP, segment.Settings())
        found = np.zeros(vol.shape, bool)
        found[tuple(v.T)] = True
        got = {name: (found & (truth == lab)).sum() / (truth == lab).sum()
               for lab, name in ((8, "capsule"), (9, "plastic"), (10, "bump"), (11, "nipple"))}
        elsewhere = int((found & ~ndi.binary_dilation(np.isin(truth, (8, 9)), iterations=2)).sum())
        if verbose:
            print(f"markers, noise {noise}: {info}, share found {got}, elsewhere {elsewhere}")
        assert info["pieces"] == 2 and info["oil"] == 1 and info["dense"] == 1, info
        assert got["capsule"] > 0.6 and got["plastic"] > 0.5 and got["bump"] == got["nipple"] == 0, got
        assert elsewhere == 0
    plain = make_phantom.build(noise_sd=25)
    assert segment.possible_markers(plain, segment.body_mask(plain), SP, segment.Settings())[1]["pieces"] == 0
    real = make_phantom_real.build(seed=0)
    real_sp = (make_phantom_real.SZ, make_phantom_real.SY, make_phantom_real.SX)
    assert segment.possible_markers(real, segment.body_mask(real), real_sp, segment.Settings())[1]["pieces"] == 0
    spine = make_phantom_spine.build(seed=0)
    assert segment.possible_markers(spine, segment.body_mask(spine), (0.8, 0.8, 0.8), segment.Settings())[1]["pieces"] == 0
    # the whole search: kept apart, never in the model
    vol, truth = make_phantom.build(return_truth=True, markers=True, noise_sd=25)
    assert not segment.Settings().find_markers
    m = segment.segment(vol, SP, segment.Settings(find_markers=True))
    assert m["markers_info"]["pieces"] == 2 and len(m["skin_markers"])
    lumps = np.isin(truth, (8, 9))
    assert not ((m["bone"] | m["cartilage"] | m["calcium"] | m["metal"]) & lumps).any()


def test_smoothing_and_seed_revert():
    rng = np.random.default_rng(2026)
    hu = rng.normal(75, 35, (50, 36, 70)).astype(np.float32)
    keep = rng.random(hu.shape) > 0.45
    sp = (1.7, 0.7, 0.82)
    for mm in (1.0, 3.0):
        sigma = mm / np.asarray(sp)
        num = ndi.gaussian_filter(np.where(keep, hu, 0), sigma)
        den = ndi.gaussian_filter(keep.astype(np.float32), sigma)
        ref = hu.copy()
        ok = den > 0.05
        ref[ok] = num[ok] / den[ok]
        assert np.array_equal(segment.masked_smooth(hu, keep, sp, mm), ref)
        crop = segment.masked_smooth(hu, keep, sp, mm, (12, 40, 15, 59), noise_slab=(4, 11))
        assert np.array_equal(crop[12:40, :, 15:59], ref[12:40, :, 15:59])
        assert np.array_equal(crop[4:11], ref[4:11]) and np.array_equal(crop[:4], hu[:4])

    hu = np.full((32, 64, 72), 20, np.float32)
    bone = np.zeros_like(hu, bool)
    bone[12:17, 10:15, 8:10] = True
    hu[12:17, 10:15, 10:15] = 100
    hu[12:17, 10:15, 15:40] = 78    # faint growth overruns the volume limit
    hu[12:17, 10:15, 52:57] = 76    # isolated, valid seed outside clear
    settings = segment.Settings(max_cart_piece_ml=0.4, cart_break_mm=0, bone_edge_mm=0)
    for seeds in ([], [(14, 12, 54)]):
        cart, level = segment.cartilage_mask(hu, np.ones_like(bone), bone, (1, 1, 1), settings, seeds)
        assert level < 76 and cart[14, 12, 12] and not cart[14, 12, 25]
        assert bool(cart[14, 12, 54]) == bool(seeds)


@cache
def _chest_wall_scores(slice_mm, muscle_hu):
    """Share one search between tests, retaining only numbers and flags."""
    hu, spacing, truth = faint.build(slice_mm, muscle_hu)
    model = segment.segment(hu, spacing)
    cart, bone = model["cartilage"], model["bone"]
    found = {name: float(cart[mask].mean()) for name, mask in truth.items()}
    attached = {}
    for i, value in enumerate(faint.CART_HU):
        name = f"faint {i}"
        # Count only the continuous part of this band reaching its own rib.
        # A path through another cartilage or the sternum doesn't count.
        band = truth[name]
        labels, _ = ndi.label(cart & band)
        end = ndi.binary_dilation(bone & truth[name + " rib"])
        touching = np.unique(labels[end & band & cart])
        sizes = np.bincount(labels[band])
        attached[value] = float(sizes[touching].max(initial=0) / band.sum())

    # Even a diagonal strand around a break would join the two pieces.
    labels, _ = ndi.label(cart, np.ones((3, 3, 3), bool))
    joined = {}
    for gap in ("muscle gap", "fat gap"):
        left = labels[truth[gap + " medial"] & cart]
        right = labels[truth[gap + " lateral"] & cart]
        joined[gap] = bool(np.intersect1d(left, right).size)
    found["floating rib bone"] = float(bone[truth["floating rib"]].mean())
    # muscle between the ribs, a few mm from the nearest cartilage: no blurred edge reaches that far
    bands = [m for k, m in truth.items() if (k.startswith("faint") and "rib" not in k)
             or k in ("lower", "upper") or k.endswith(("medial", "lateral"))]
    far = ndi.distance_transform_edt(~np.any(bands, axis=0), sampling=spacing) > 3.0
    found["intercostal, away from cartilage"] = float(cart[truth["intercostal"] & far].mean())
    return found, attached, joined


def _chest_walls():
    for slice_mm in (0.8, 1.25, 2.5):
        for muscle in (40, 50, 60):
            yield f"{slice_mm} mm, muscle {muscle} HU", muscle, _chest_wall_scores(slice_mm, muscle)


def test_faint_bands_reach_their_ribs(verbose=False):
    """A band at least 18 HU above muscle should be visible back to its rib end."""
    missed = []
    for case, muscle, (found, attached, _) in _chest_walls():
        if verbose:
            print(case, ", ".join(f"{v} HU {found[f'faint {i}']:.2%} ({attached[v]:.2%} attached)"
                                  for i, v in enumerate(faint.CART_HU)))
        for value, share in attached.items():
            if value - muscle >= 18 and share < 0.70:
                missed.append(f"{case}, cartilage {value} HU: {share:.1%} attached")
    assert not missed, "\n".join(missed)


def test_chest_wall_muscle_and_vessel_are_not_cartilage():
    for case, _, (found, _, _) in _chest_walls():
        assert min(found["lower"], found["upper"]) >= 0.70, case
        assert found["floating rib bone"] >= 0.90, case
        # Allow small boundary errors where muscle abuts a cartilage.
        assert found["intercostal"] < 0.05, (case, found["intercostal"])
        for name in ("intercostal, away from cartilage", "bright pec", "streak", "floating muscle", "vessel"):
            assert found[name] < 0.01, (case, name, found[name])


def test_faint_cartilage_breaks_stay_open():
    for case, _, (found, _, joined) in _chest_walls():
        for gap in ("fat gap", "muscle gap"):
            # Check both pieces are present so a missing band can't pass.
            assert min(found[gap + " medial"], found[gap + " lateral"]) >= 0.50, (case, gap)
            assert not joined[gap], (case, gap)


def test_faint_cartilage_rejection_is_local():
    """Growth into a 512 ml region at one rib must not cost another rib its faint tip."""
    hu = np.full((30, 180, 100), 30, np.float32)
    bone = np.zeros_like(hu, bool)
    for z in (3, 20):
        bone[z:z+5, 10:15, 2:5] = True
        hu[z:z+5, 10:15, 5:10] = 100
    tip = np.s_[20:25, 10:15, 10:18]
    leak = np.s_[2:12, 5:85, 10:90]
    hu[tip] = 78

    def find(settings, seeds=None, light=None):
        return segment.cartilage_mask(hu, np.ones_like(bone), bone, (2, 2, 2), settings, seeds, hu_light=light)[0]

    defaults = segment.Settings()
    reference = find(defaults)
    assert reference[tip].all()
    hu[leak] = 78
    for seeds in ([], [(6, 12, 20)]):
        cart = find(defaults, seeds)
        assert cart[5, 12, 7] and not cart[leak].any()
        assert np.array_equal(cart[18:], reference[18:])
    for floor in (0, 80):
        assert not find(segment.Settings(cart_faint_min_hu=floor))[tip].any()

    # The same tip can be anchored by thin cartilage visible only on the light blur.
    bone[20:25, 1:85, :5] = True  # 16.8 ml, large enough for the thin-cartilage check
    light = hu.copy()
    hu[20:25, 10:15, 5:10] = 78
    assert not find(defaults)[tip].any()
    cart = find(defaults, light=light)
    assert cart[tip].all() and not cart[leak].any()


def test_anterior_wall_guard():
    bone = np.zeros((20, 60, 50), bool)
    bone[6:12, 8:51, 10:15] = True
    bone[6:12, 8:51, 21:26] = True
    bone[6:12, 48:51, 10:26] = True   # connected behind the front half
    hu = np.zeros_like(bone, np.float32)
    hu[8, 10, 15:21] = 140
    settings = segment.Settings(skeleton_min_ml=0.2, min_bone_ml=0.1)
    body = np.ones_like(bone)
    assert not segment.thin_walls(hu, bone, body, (1, 1, 1), settings).any()
    bone[:, :, 21:] = False
    assert segment.thin_walls(hu, bone, body, (1, 1, 1), settings).any()


def test_bone_cut_by_the_scan_edge_is_filled():
    """A hollow bone (a tube of hard wall round marrow) that the scan cuts across, running
    on past its first slice at a slant, is filled where it is cut: the scan's edge is no
    opening in the body. A tube with a real hole in its wall stays open, as does one
    open at the sides of the scan's box (only the first and last slices are walls)."""
    z, y, x = np.mgrid[0:40, 0:40, 0:40].astype(float)
    sp = (1.0, 1.0, 1.0)
    r = np.hypot(y - (12 + 0.3 * z), x - 20)          # slanting along z, through the first slice
    marrow = (r <= 3.5) & (z < 24)
    wall = (r <= 6.5) & (z <= 26) & ~marrow           # closed at its far end, inside the scan
    other = np.zeros(wall.shape, bool)
    hu = np.full(wall.shape, -50.0)
    fill, info = segment.fill_sealed_hollows(wall, other, hu, sp, max_ml=60.0)
    assert fill[marrow].mean() > 0.95 and info["filled"] == 1, info
    assert not (fill & ~marrow).any()
    # the same tube with a hole through its wall halfway along: a real opening, left open
    holed = wall.copy()
    holed[12:16] &= ~(x[12:16] > 22)
    fill2, _ = segment.fill_sealed_hollows(holed, other, hu, sp, max_ml=60.0)
    assert not fill2[marrow].any()
    # cut by the side of the box instead (the scan's field of view): left as it was
    side = np.ascontiguousarray(np.transpose(wall, (1, 0, 2)))
    fill3, _ = segment.fill_sealed_hollows(side, other, np.transpose(hu, (1, 0, 2)), sp, max_ml=60.0)
    assert not fill3.any()

def test_shared_out_filters_give_scipys_numbers():
    """segment.py shares scipy's slow filters out over the cores, and answers "how far" without a whole
    distance map. Every number has to be scipy's own (skimage's for _peaks), or the model would change."""
    from skimage.morphology import h_maxima
    rng = np.random.default_rng(7)
    faces, every = ndi.generate_binary_structure(3, 1), np.ones((3, 3, 3), bool)
    shapes = [None, every, ndi.generate_binary_structure(3, 2), np.ones((1, 3, 3), bool), np.ones((5, 1, 1), bool),
              segment._ball(np.array([2.1, 3.4, 3.4])), segment._ball(np.array([1.2, 4.0, 3.1])), np.array([[[0, 1, 1]]], bool)]
    flat = faces.copy()
    flat[[0, 2], 1, 1] = False
    spacings = [(1.5, 1.5, 1.5), (0.7, 0.7, 0.7), (1.0, 0.68, 0.68), (2.5, 0.8, 0.8)]
    kept = {k: getattr(segment, k) for k in ("QUICK_VOXELS", "QUICK_SPREAD", "QUICK_LEAST")}
    quick = segment.ndi

    def same(a, b, what):
        assert a.dtype == b.dtype and np.array_equal(a, b), (what, mask.shape)
    try:
        for limits in ((1, 1, 1), (10 ** 9, 10 ** 9, 1)):      # shared out, and all on one core
            segment.QUICK_VOXELS, segment.QUICK_SPREAD, segment.QUICK_LEAST = limits
            for i in range(24):
                a = rng.standard_normal(rng.integers(12, 60, 3)).astype(np.float32)
                a = ndi.gaussian_filter(a, (0.0, 1.0, 2.5)[i % 3])
                mask = a > np.quantile(a, (0.03, 0.4, 0.8, 0.97)[i % 4])
                shape, times, sp = shapes[i % len(shapes)], 1 + i % 3, spacings[i % 4]
                for f in ("binary_dilation", "binary_erosion", "binary_opening", "binary_closing"):
                    same(getattr(ndi, f)(mask, shape, times), getattr(quick, f)(mask, shape, times), f)
                for s in (faces, every, flat):
                    (want, n), (lab, m) = ndi.label(mask, s), quick.label(mask, s)
                    assert n == m
                    same(want, lab, "label")
                    assert np.array_equal(np.bincount(want.ravel(), minlength=n + 1), segment._count(lab, n))
                same(ndi.binary_fill_holes(mask), quick.binary_fill_holes(mask), "fill_holes")
                f = (1 + i % 3, 1 + i % 2, 1 + i // 2 % 4)
                whole = np.pad(mask, [(0, -n % k) for n, k in zip(mask.shape, f)])
                blocks = whole.reshape([v for n, k in zip(whole.shape, f) for v in (n // k, k)])
                same(blocks.any(axis=(1, 3, 5)), segment._block_any(mask, f), "block_any")
                sigma, size = [(0.0, 1.3, 1.3), (0.9, 2.2, 0.4)][i % 2], [(1, 3, 3), (5, 3, 7)][i % 2]
                same(ndi.gaussian_filter(a, sigma), quick.gaussian_filter(a, sigma), "gaussian_filter")
                same(ndi.uniform_filter(a, size), quick.uniform_filter(a, size), "uniform_filter")
                same(ndi.median_filter(a, size=3), quick.median_filter(a, size=3), "median_filter")
                depth = ndi.distance_transform_edt(mask, sampling=sp)
                for mm in (1.5, 3.0, 9.0, float(rng.uniform(0.3, 12))):
                    same(depth > mm, segment._farther_than(mask, mm, sp), "farther than")
                    same(depth >= mm, segment._farther_than(mask, mm, sp, True), "at least as far")
                same(depth.astype(np.float32), segment._depth(mask, sp), "depth")
                deepest = ndi.distance_transform_edt(np.pad(mask, 1), sampling=sp).max()
                for mm in (1.5, 3.0, float(deepest), float(deepest) * 0.99, float(deepest) * 1.01):
                    assert segment._narrow(mask, sp, mm) == (deepest <= mm)
                    flat_deep = ndi.distance_transform_edt(np.pad(mask[len(mask) // 2], 1), sampling=sp[1:]).max()
                    assert segment._narrow(mask[len(mask) // 2], sp[1:], mm) == (flat_deep <= mm)
                want = h_maxima(depth.astype(np.float32), 1.0).astype(bool) & (depth.astype(np.float32) >= 2.0)
                same(want, segment._peaks(depth.astype(np.float32), 1.0, 2.0), "peaks")
                flat_mask, sp2 = mask[len(mask) // 2], sp[1:]
                y, x = (rng.integers(0, n, 30) for n in flat_mask.shape)
                away = ndi.distance_transform_edt(flat_mask, sampling=sp2)[y, x]
                same(away.astype(np.float32), segment._depth_at(flat_mask, y, x, sp2), "depth at")
                for mm in (0.7, 1.5, 3.0):
                    for some in (away, away[:1], away[:2], away[:29]):
                        assert segment._median_under(some >= mm, mm, lambda: some) == (np.median(some) < mm)
    finally:
        for k, v in kept.items():
            setattr(segment, k, v)


def test_a_depth_within_rounding_of_its_limit():
    """contrast_blood follows dye only CONTRAST_DEEP_MM deep in the bone, measured in float32: three voxels of
    0.8333333 mm are 2.4999999 mm, which rounds to 2.5 and counts. Other distances are compared unrounded."""
    sp, shape = (1.5, 1.5, 0.8333333), (50, 80, 200)
    z, y, x = np.meshgrid(*[np.arange(n) * v for n, v in zip(shape, sp)], indexing="ij", sparse=True)
    x = x - 83.0
    hu, bone = np.full(shape, 50.0, np.float32), np.zeros(shape, bool)
    lung = (np.abs(x) > 32) & (np.abs(x) < 75) & (np.abs(y - 60.0) < 50) & (z >= 0)
    hu[lung] = -850.0
    spine = np.hypot(y - 95.0, x) + 0 * z
    for where, value in ((spine < 16, 700.0), (spine < 12.5, 220.0),
                         ((np.abs(np.hypot(y - 66.0, x - 3.0)) + 0 * z < 11.5) & (spine >= 16), 600.0),       # the aorta
                         (((z - 37) / 30) ** 2 + ((y - 32) / 22) ** 2 + (x / 27) ** 2 < 1, 600.0)):            # the heart
        hu[where], bone[where] = value, True
    hu = ndi.gaussian_filter(hu, 0.7)
    seen, real = [], segment._farther_than

    def spy(mask, mm, spacing=None, or_just=False):
        out = real(mask, mm, spacing, or_just)
        if abs(mm - segment.CONTRAST_DEEP_MM) < 1e-3 and or_just:
            seen.append((mask.copy(), out.copy()))
        return out
    segment._farther_than = spy
    try:
        gone = segment.contrast_blood(bone, hu, (lung, (0, shape[0])), sp, segment.Settings(), noise=12.0)
    finally:
        segment._farther_than = real
    assert gone.any() and len(seen) == 1, "the dye was not followed"
    mask, out = seen[0]
    far = ndi.distance_transform_edt(mask, sampling=sp)
    want = far.astype(np.float32) >= segment.CONTRAST_DEEP_MM
    assert (want != (far >= segment.CONTRAST_DEEP_MM)).sum() > 100      # (rounding does matter here)
    assert np.array_equal(out, want), int((out != want).sum())

    # limits that a few voxels reach, just reach or just miss, for voxels of odd sizes
    mask = np.zeros((26, 40, 44), bool)
    mask[4:-4, 5:-5, 5:-5] = True
    mask[12, 20, 9], mask[8, 11, 30] = False, False
    odd = (0.8333333, 0.7421875, 0.9765625, 1.25, 0.8, 0.6666667, 0.7, 1.0)
    for i, one in enumerate(odd):
        for sp in ((1.0, 1.0, one), (one, 0.8, 0.8), (1.25, one, one), (one, odd[i - 1], odd[i - 2])):
            far = ndi.distance_transform_edt(mask, sampling=sp)
            least = {2.5, 3.0, *(k * one for k in range(1, 5)), *(float(np.float32(k * one)) for k in range(1, 5)),
                     *(round(k * one, 3) for k in range(1, 5))}
            for mm in least:
                assert np.array_equal(far > mm, segment._farther_than(mask, mm, sp)), (sp, mm)
                assert np.array_equal(far >= mm, segment._farther_than(mask, mm, sp, True)), (sp, mm)
                assert np.array_equal(far.astype(np.float32) >= np.float32(mm),
                                      segment._farther_than(mask, segment._rounds_to(mm), sp, True)), (sp, mm, "rounded")


def test_distance_settings_of_nothing_or_without_end():
    """A distance setting of 0, less than 0 or without end gives the answer a whole distance map gives."""
    sp = (1.0, 0.8, 0.8)
    mask = np.zeros((30, 40, 40), bool)
    mask[5:25, 5:35, 5:35] = True
    far = ndi.distance_transform_edt(mask, sampling=sp)
    for mm in (0.0, -0.0, -1.0, 1e-9, 300.0, 1e6, float("inf")):
        for m in (mask, ~mask, np.zeros_like(mask)):
            d = ndi.distance_transform_edt(m, sampling=sp)
            assert np.array_equal(d > mm, segment._farther_than(m, mm, sp)), mm
            assert np.array_equal(d >= mm, segment._farther_than(m, mm, sp, True)), mm
        assert segment._narrow(mask, sp, mm) == (far.max() <= mm), mm
        assert segment._narrow(mask[15], sp[1:], mm) == (ndi.distance_transform_edt(mask[15], sampling=sp[1:]).max() <= mm), mm
    for across in (0.0, -1.0):
        core = far > across / 2.0
        want = (ndi.distance_transform_edt(~core, sampling=sp) <= across / 2.0) & mask
        assert np.array_equal(segment._thick_parts(mask, sp, across), want), across
    # the settings themselves: a loose bright piece 10 mm from the skeleton, deep in the body
    body, bone = np.ones((60, 100, 100), bool), np.zeros((60, 100, 100), bool)
    bone[5:55, 40:70, 20:50] = True
    loose = np.zeros_like(bone)
    loose[28:32, 50:54, 63:67] = True
    for gap, left_out in ((5.0, True), (0.0, True), (-1.0, True), (20.0, False), (1e6, False), (float("nan"), True)):
        s = segment.Settings(dye_gap_mm=gap, dye_depth_mm=10.0)
        found = segment.loose_dye(bone | loose, np.zeros_like(bone), body, sp, s)
        assert np.array_equal(found, loose if left_out else np.zeros_like(bone)), gap


def test_a_shape_with_gaps_is_left_to_scipy():
    """A structuring element that skips voxels along any direction must not have its gaps closed."""
    mask = np.zeros((24, 40, 44), bool)
    mask[12, 20, 22] = mask[3:9, 5:12, 30:40] = mask[15:20, 25:35, 5:20] = True
    apart = np.zeros((5, 5, 1), bool)
    apart[[0, 2, 4], 2, 0] = True
    corners = np.zeros((5, 5, 5), bool)
    corners[::2, ::2, ::2] = True
    for shape in (apart, corners, *(apart.transpose(p) for p in ((1, 0, 2), (2, 1, 0), (2, 0, 1)))):
        for f in ("binary_dilation", "binary_erosion", "binary_opening", "binary_closing"):
            for times in (1, 2):
                assert np.array_equal(getattr(ndi, f)(mask, shape, times), getattr(segment.ndi, f)(mask, shape, times)), (f, shape.shape)


def test_the_middle_of_27_is_proven():
    """The comparisons that find a median (segment.MIDDLE_STEPS) for every cube of zeros and ones in order along all
    three directions: right for these is right for any numbers. And a voxel without a number is left to scipy."""
    ones = np.stack(np.meshgrid(*[np.arange(4)] * 9, indexing="ij"), -1).reshape(-1, 3, 3)      # ones in each row
    ones = ones[(np.diff(ones, axis=1) >= 0).all((1, 2)) & (np.diff(ones, axis=2) >= 0).all((1, 2))]
    cubes = (np.arange(3) >= 3 - ones[..., None]).reshape(-1, 27)
    assert len(cubes) == 980
    found = segment._middle_step([v.astype(np.float32) for v in cubes.T])
    assert np.array_equal(found, cubes.sum(1) >= 14)
    odd = np.random.default_rng(3).standard_normal((30, 40, 50)).astype(np.float32)
    odd[12, 20, 25], odd[3, 0, 0], odd[29, 39, 10] = np.nan, np.inf, -np.inf
    assert np.array_equal(ndi.median_filter(odd, size=3), segment.ndi.median_filter(odd, size=3), equal_nan=True)


def test_stop_leaves_no_helper_running():
    """Stop, pressed while the cores share a filter, ends the step, and not before every helper has ended."""
    from ribprint import stopping
    event, begun, running = threading.Event(), [], set()

    def work(a, b):
        running.add(a)
        begun.append(a)
        event.set()                                     # (Stop is pressed as soon as the work has started)
        time.sleep(0.02)
        running.discard(a)
    before = threading.active_count()
    with stopping.watch(event):
        try:
            segment._share_out(work, 4000, 1)
            raise AssertionError("a stopped step went on")
        except stopping.Stopped:
            pass
    assert not running and threading.active_count() == before
    assert len(begun) <= segment._cores(), "blocks were begun after Stop"

    def fails(a, b):
        raise MemoryError("no room")
    try:
        segment._share_out(fails, 4000, 1)
        raise AssertionError("a helper's error was lost")
    except MemoryError:
        pass
    assert threading.active_count() == before


if __name__ == "__main__":
    listed = open(__file__, encoding="utf-8").read().split('if __name__ == "__main__":')[-1]
    forgotten = [n for n in list(globals()) if n.startswith("test_") and n + "(" not in listed]
    assert not forgotten, f"never run: {forgotten}"
    test_shared_out_filters_give_scipys_numbers()
    test_a_depth_within_rounding_of_its_limit()
    test_distance_settings_of_nothing_or_without_end()
    test_a_shape_with_gaps_is_left_to_scipy()
    test_the_middle_of_27_is_proven()
    test_stop_leaves_no_helper_running()
    test_only_the_rib_cage_shapes_its_outline()
    test_a_clip_on_the_skin_is_not_the_rib_cage()
    test_a_hand_on_the_belly_takes_no_cartilage(verbose=True)
    test_smoothing_and_seed_revert()
    test_faint_cartilage_rejection_is_local()
    test_enhanced_liver_against_cartilage(verbose=True)
    test_cartilage_little_brighter_than_the_organ_behind_it()
    test_a_cut_one_voxel_wide_in_faint_cartilage_stays_open()
    test_slanted_and_partial_tears_in_faint_cartilage_stay_open()
    test_a_free_kidney_is_no_bone()
    test_real_bone_is_no_free_organ()
    test_two_cartilages_that_touch_are_not_bowel()
    test_a_wide_faint_gap_stays_open()
    test_a_gap_the_blur_fills_in_stays_open()
    test_tracing_the_edges_does_not_close_a_gap()
    test_gaps_are_seen_in_many_noise_patterns()
    test_a_gap_right_beside_the_rib_opens()
    test_half_dark_gaps_open_or_are_said()
    test_a_few_dark_places_do_not_speak_for_a_whole_seam()
    test_a_thread_is_no_gap_and_neighbors_are_not_parted()
    test_a_broken_number_does_not_switch_the_gap_check_off()
    test_sound_cartilage_is_not_cut()
    test_a_bone_at_the_edge_of_the_scan_is_no_organ()
    test_a_short_piece_of_rib_still_holds_its_cartilage()
    test_faint_strip_to_a_left_out_vessel_is_no_cartilage()
    test_bowel_excluded_with_inward_rib_tip(verbose=True)
    test_bowel_excluded_on_thick_slices(verbose=True)
    test_chest_wall_muscle_and_vessel_are_not_cartilage()
    test_faint_cartilage_breaks_stay_open()
    test_faint_bands_reach_their_ribs(verbose=True)
    test_anterior_wall_guard()
    test_openings_in_a_wall_stay_open(verbose=True)
    test_passages_and_gaps_stay_open_as_found()
    test_canal_joints_and_bodies_of_the_spine(verbose=True)
    test_thin_discs_in_dense_bone_are_found()
    test_dark_lines_of_thin_discs()
    test_a_joint_gap_is_no_pinhole()
    test_dim_walls()
    test_wall_on_the_lung()
    test_walls_without_marrow_are_dropped()
    test_wall_across_a_break_is_no_bone()
    test_walls_taken_out_become_cartilage_only_on_the_scan()
    test_dark_marrow_in_closed_rings_is_filled_everywhere()
    test_metal_and_calcium_are_no_bone()
    test_walls_of_ribs_at_the_back()
    test_faint_closed_shells_are_found_everywhere()
    test_one_bad_spot_does_not_leave_a_big_bone_open()
    test_missed_cartilage_is_not_sealed_as_bone()
    test_tapering_cartilage_is_followed_to_its_tip()
    test_tips_are_followed_where_the_scan_cuts_the_lungs()
    test_muscle_beside_a_cartilage_tip_is_not_taken()
    test_a_followed_tip_does_not_join_the_next_cartilage()
    test_what_passes_for_thin_cartilage()
    test_a_small_clump_on_cartilage_is_not_a_tip_in_a_grainy_scan()
    test_rib_ends_as_found(verbose=True)
    test_sealed_hollows_filled(verbose=True)
    test_bone_cut_by_the_scan_edge_is_filled()
    test_cartilage_gap_to_the_nearer_bone_only()
    test_dark_section_in_a_cartilage_gap_is_said()
    test_vertebrae_and_thin_discs(verbose=True)
    test_metal_found_as_its_own_part(verbose=True)
    test_metal_bright_dye_is_not_metal(verbose=True)
    test_possible_skin_markers(verbose=True)
    test_slipping_rib_gaps(verbose=True)
    test_contrast_blood_left_out(verbose=True)
    test_strong_dye_leaves_the_spine_and_ribs()
    test_dye_filled_organs_are_no_bone()
    test_solid_bone_is_no_dye()
    test_dye_left_in_is_said()
    test_weak_dye_whole_body(verbose=True)
    test_joins_meet_flush(verbose=True)
    test_small_loose_pieces_keep_their_size(verbose=True)
    test_thin_loose_piece_is_not_left_blocky()
    test_long_spine_without_joints_at_the_top_is_said()
    test_warnings_and_series_choice()
    test_shoulders_and_dye_left_out(verbose=True)
    test_thin_cartilage_and_hollow_rib_ends(verbose=True)
    test_real_scan_problems(verbose=True)
    test_lifelike_scan(verbose=True)
    test_normal_scan(verbose=True)
    test_noisy_scan_has_no_holes(verbose=True)
    test_files_and_privacy()
    print("All tests passed")
