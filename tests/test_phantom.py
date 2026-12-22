"""End-to-end checks on fake chest CTs. Run:  python tests/test_phantom.py
(or `python -m pytest tests`). No real patient data is used."""
import os
import sys
import tempfile

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import euler_number

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import make_phantom  # noqa: E402
from ribprint import mesh as meshlib, pipeline, scan_io, segment, viewer  # noqa: E402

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
        out = os.path.join(tmp, "out")
        rep = pipeline.convert(src, out, region="whole", log=lambda *a: None)
        for name in ("bone", "spine", "cartilage", "calcium"):
            assert rep["parts"][name]["watertight"], name
        assert rep["calcium_spots_found"] >= 4
        assert rep["spinal_discs_found"] >= 9
        assert rep["warnings"] == [] and "shoulders_ml" in rep["left_out"]
        assert rep["print_3mf"]["parts"] == ["bone", "spine", "cartilage", "calcium"]
        assert os.path.exists(os.path.join(out, "spine.stl")) and isinstance(rep["vertebra_joints"], list)
        # the one-color file is one closed outside surface, the size the report says
        assert rep["single_colour"]["watertight"]
        assert all("not watertight" not in w for w in rep["print_warnings"])
        one = trimesh.load(os.path.join(out, "all_parts.stl"))
        assert one.is_watertight and one.is_winding_consistent
        assert np.allclose(one.extents, rep["single_colour"]["size_mm"], atol=0.051)
        assert set(rep["fixes_ml"]) == set(segment.FIX_NAMES.values()) and rep["fixes_ml"]["filled"] > 0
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
    tb, tc, td, tk = np.isin(truth, (1, 3)), truth == 2, truth == 4, truth == 5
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
    assert r["blood_left"] < 0.03
    assert r["rib_found"] > 0.92 and r["rib_found"] >= (plain["bone"] & rib).sum() / rib.sum() - 0.002
    assert r["spine_found"] > 0.98
    assert r["cart_found"] > 0.8 and r["cart_precision"] > 0.75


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


def test_slipping_rib_gaps(verbose=False):
    """Slipping rib: a rib-9 cartilage that has come apart (muscle in a ~6 mm gap) must
    stay apart, never be joined. Faint cartilage elsewhere is joined on request, and
    every join is listed; with joining off the same spots are listed as gaps left open
    and the cartilage isn't changed there."""
    vol, truth = make_phantom.build(return_truth=True, defects=True, slipping_rib=True)
    _cut, end_a, end_b = make_phantom.slipping_rib_cut()

    def vox(p):
        return (int(round(p[2] / make_phantom.SZ)), int(round(p[1] / make_phantom.SY + make_phantom.NY / 2)),
                int(round(p[0] / make_phantom.SX + make_phantom.NX / 2)))
    on = segment.segment(vol, SP, segment.Settings(join_cart_gaps=True))
    off = segment.segment(vol, SP)
    for m in (on, off):
        lab = ndi.label(m["cartilage"], np.ones((3, 3, 3)))[0]
        a, b = lab[vox(end_a)], lab[vox(end_b)]
        assert a > 0 and a != b, (a, b)            # found, and the two ends not joined
    joins = on["repairs"]["cartilage"]
    assert joins and off["repairs"]["cartilage"] == []
    assert [g["from_voxel"] for g in off["cartilage_gaps_open"]] == [g["from_voxel"] for g in joins]
    extra_off = (off["cartilage"] & ~on["cartilage"]).sum()
    assert extra_off < 0.01 * on["cartilage"].sum(), extra_off
    if verbose:
        print(f"slipping rib: ends apart; {len(joins)} faint spot(s) joined, or listed as open when joining is off")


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


def test_cartilage_joins_one_bone_only():
    """A loose cartilage piece between two ribs joins the nearer one only: joining
    it to both would tie two ribs together."""
    from ribprint import repair
    shape, sp = (30, 30, 80), (1.0, 1.0, 1.0)
    hu = np.full(shape, 90.0, np.float32)          # brighter than muscle all along
    bone = np.zeros(shape, bool)
    bone[10:20, 10:20, 2:12] = True                # rib A
    bone[10:20, 10:20, 60:75] = True               # rib B
    cart = np.zeros(shape, bool)
    cart[12:18, 12:18, 19:52] = True               # 7 mm from A, 8 mm from B
    out, joins = repair.bridge_gaps(cart, hu, sp, 12.0, 65.0, other=bone)
    assert len(joins) == 1 and joins[0]["to"] == "bone" and joins[0]["to_voxel"][2] < 15, joins
    assert out[:, :, 13:18].any() and not out[:, :, 53:59].any()      # joined to A only


def test_dark_section_blocks_cartilage_bridge():
    from ribprint import repair
    cart = np.zeros((12, 12, 50), bool)
    cart[4:8, 4:8, 2:20] = True
    cart[4:8, 4:8, 29:48] = True
    hu = np.full(cart.shape, 95, np.float32)
    hu[:, :, 23:25] = 30
    held = []
    out, joins = repair.bridge_gaps(cart, hu, (1, 1, 1), 12, 65, other=np.zeros_like(cart), held_open=held)
    assert not joins and np.array_equal(out, cart)
    assert len(held) == 1 and held[0]["median_hu"] > 65 and held[0]["dark_span_mm"] >= 1
    hu.fill(95)
    out, joins = repair.bridge_gaps(cart, hu, (1, 1, 1), 12, 65, other=np.zeros_like(cart))
    assert len(joins) == 1 and joins[0]["median_hu"] == 95 and ndi.label(out)[1] == 1


def test_local_faint_edges():
    shape = (20, 40, 65)
    selected = np.zeros(shape, bool)
    selected[8:12, 8:12, 5:16] = True
    selected[8:12, 8:12, 45:56] = True
    selected[8:12, 27:31, 5:16] = True
    selected[8:12, 27:31, 17:25] = True
    light = np.full(shape, 35, np.float32)
    light[:, :, 35:] = 55
    light[selected] = 100
    light[9, 9, 16] = light[9, 9, 56] = light[9, 28, 16] = 70
    def grow(floor):
        return segment._local_faint_edges(light, selected, np.ones(shape, bool),
                                          ndi.binary_dilation(selected, iterations=2),
                                          (1, 1, 1), 76, segment.Settings(cart_faint_min_hu=floor))
    out = grow(65)
    assert out[9, 9, 16] and not out[9, 9, 56] and not out[9, 28, 16]
    assert ndi.label(out)[1] == ndi.label(selected)[1]
    assert np.array_equal(grow(0), selected) and np.array_equal(grow(75), selected)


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
    parts = meshlib.tissue_meshes({"bone": m["bone"], "cartilage": m["cartilage"] | m["discs"],
                                   "calcium": m["calcium"]}, sp, smooth=0)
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
    found = bone & ((fixes & segment.FIX_KIND) == 0)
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
    assert ((fixes[added] & segment.FIX_KIND) == segment.FIX_FILLED).all()
    assert not (m0["bone"] & ~m["bone"]).any()
    for k in ("cartilage", "discs", "calcium"):
        assert (m[k] == m0[k]).all(), k
    assert (found == (m0["bone"] & ((m0["fixes"] & segment.FIX_KIND) == 0))).all()   # as found: unchanged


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


def test_optional_cartilage_tracing():
    assert not segment.Settings().detail_cartilage
    light = np.full((7, 8, 9), 100, np.float32)
    light[3] = 72
    light[:, :, 0] = 72
    v = segment._cartilage_valleys(light, np.ones_like(light, bool), (1, 1, 1), 77, 85)
    assert v[3, :, 1:].all() and not v[:, :, 0].any()
    # A separate bright island counts only during connectivity. The far
    # portion does not touch a rib and would otherwise be missed.
    hu = np.zeros((12, 35, 40), np.float32)
    bone = np.zeros_like(hu, bool)
    bone[3:8, 3:8, 1:4] = True
    hu[3:8, 3:8, 4:34] = 110
    island = np.zeros_like(bone)
    island[3:8, 3:8, 16:19] = True
    hu[island] = 400
    body = np.ones_like(bone)
    s = segment.Settings(detail_cartilage=True, cart_break_mm=0, bone_edge_mm=0)
    a, _ = segment.cartilage_mask(hu, body, bone, (1, 1, 1), s)
    b, _ = segment.cartilage_mask(hu, body, bone, (1, 1, 1), s, scaffold=island)
    assert not a[5, 5, 28] and b[5, 5, 28] and not (b & island).any()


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

if __name__ == "__main__":
    test_optional_cartilage_tracing()
    test_smoothing_and_seed_revert()
    test_faint_cartilage_rejection_is_local()
    test_anterior_wall_guard()
    test_sealed_hollows_filled(verbose=True)
    test_bone_cut_by_the_scan_edge_is_filled()
    test_cartilage_joins_one_bone_only()
    test_dark_section_blocks_cartilage_bridge()
    test_local_faint_edges()
    test_vertebrae_and_thin_discs(verbose=True)
    test_metal_found_as_its_own_part(verbose=True)
    test_metal_bright_dye_is_not_metal(verbose=True)
    test_possible_skin_markers(verbose=True)
    test_slipping_rib_gaps(verbose=True)
    test_contrast_blood_left_out(verbose=True)
    test_joins_meet_flush(verbose=True)
    test_small_loose_pieces_keep_their_size(verbose=True)
    test_warnings_and_series_choice()
    test_shoulders_and_dye_left_out(verbose=True)
    test_thin_cartilage_and_hollow_rib_ends(verbose=True)
    test_real_scan_problems(verbose=True)
    test_lifelike_scan(verbose=True)
    test_normal_scan(verbose=True)
    test_noisy_scan_has_no_holes(verbose=True)
    test_files_and_privacy()
    print("All tests passed")
