"""Loading scans and keeping patient details out of everything we write.

Volumes are returned as numpy arrays in (z, y, x) order, reoriented to LPS:
  x grows toward the patient's Left, y toward Posterior, z toward Superior (head).
Spacing is (z, y, x) in millimeters.
"""
from __future__ import annotations

import gzip
import io
import os
import re
import tempfile
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from .stopping import check

# DICOM tags that identify a person or place, or say when the scan was made. We never
# copy these into outputs, and `anonymize_dicom_folder` blanks them when making a
# shareable copy (it also blanks every name, date and free-text field, see _scrub).
PHI_KEYWORDS = [
    "PatientName", "PatientID", "PatientBirthDate", "PatientBirthTime",
    "PatientAge", "PatientSex", "PatientSize", "PatientWeight",
    "PatientAddress", "PatientTelephoneNumbers", "OtherPatientIDs",
    "OtherPatientNames", "PatientMotherBirthName", "MilitaryRank",
    "EthnicGroup", "PatientComments", "AdditionalPatientHistory",
    "ReferringPhysicianName", "PerformingPhysicianName",
    "OperatorsName", "PhysiciansOfRecord", "InstitutionName",
    "InstitutionAddress", "InstitutionalDepartmentName", "StationName",
    "AccessionNumber", "StudyID", "RequestingPhysician",
    "MedicalRecordLocator", "IssuerOfPatientID", "DeviceSerialNumber",
    "StudyDate", "SeriesDate", "AcquisitionDate", "ContentDate",
    "StudyTime", "SeriesTime", "AcquisitionTime", "ContentTime",
    "StudyDescription", "ProtocolName", "ImageComments",
]


@dataclass
class Scan:
    hu: np.ndarray                 # float32 Hounsfield units (CT) or raw intensity (MRI)
    spacing: tuple                 # (z, y, x) mm
    origin: tuple                  # LPS mm of voxel (0,0,0), (x, y, z) order as ITK gives
    modality: str = "CT"
    description: str = ""
    phi_found: list = field(default_factory=list)  # names of PHI tags that were present (values never kept)
    warnings: list = field(default_factory=list)   # plain words on slices that are missing or unevenly spaced
    direction: tuple = (1., 0., 0., 0., 1., 0., 0., 0., 1.)
    copy_blocked: bool = False
    dicom_sources: list = field(default_factory=list, repr=False)

    @property
    def shape_mm(self):
        return tuple(round(n * s, 1) for n, s in zip(self.hu.shape, self.spacing))


# Single-file 3D scans (often shared online or made by 3D Slicer): NRRD, NIfTI, MetaImage.
VOLUME_EXTS = (".nrrd", ".nhdr", ".nii", ".nii.gz", ".mha", ".mhd")
FILE_PREFIX = "file:"        # list_series marks a single-file scan this way in "uid"
# Header fields in those files that can name a person or place (e.g. copied from DICOM).
_PHI_META = ("patient", "0010|", "institution", "physician", "operator", "accession",
             "0008|0080", "0008|0081", "0008|0090", "0008|1050", "0008|1070", "0020|0010")


def is_volume_file(path) -> bool:
    name = str(path).lower()
    return os.path.isfile(path) and name.endswith(VOLUME_EXTS)


def _volume_entry(path: str) -> dict:
    r = sitk.ImageFileReader()
    r.SetFileName(str(path))
    r.ReadImageInformation()
    size, spacing = r.GetSize(), r.GetSpacing()
    return {"uid": FILE_PREFIX + str(path), "folder": os.path.dirname(str(path)), "file": str(path),
            "slices": int(size[2]) if len(size) > 2 else 1, "modality": "CT",
            "description": os.path.basename(str(path)),
            "slice_mm": round(float(spacing[2]), 2) if len(spacing) > 2 else 0.0}


def _phi_in_header(img: sitk.Image) -> list[str]:
    found = []
    for k in img.GetMetaDataKeys():
        if any(w in k.lower() for w in _PHI_META) and img.GetMetaData(k).strip():
            found.append(k)
    return found


def _pick_series(folder: str) -> tuple[str, list[str]]:
    """Use the same DICOM recommendation as the app, without loading volume files."""
    entries = _folder_series(folder, volumes=False)
    if not entries:
        raise FileNotFoundError(f"No DICOM series found under {folder}")
    uid = entries[0]["uid"]
    return uid, _merged_files(_series_folders(folder)[uid])


def _series_folders(folder: str) -> dict:
    """Every DICOM series under folder: {uid: [(folder, its files in order), ...]}. CDs and
    downloads often spread one series over several folders."""
    found = {}
    for root, _dirs, _files in os.walk(folder):
        check()
        for uid in sitk.ImageSeriesReader.GetGDCMSeriesIDs(root) or []:
            found.setdefault(uid, []).append((root, list(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(root, uid))))
    return found


def _slice_position(path) -> tuple:
    """(the image's own ID, its height along the scan in mm or None, its number in the series,
    where it sits across the scan: an (x, y, z) in mm that is the same for every slice of a
    straight stack, or None)."""
    import pydicom
    check()
    ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=[
        "SOPInstanceUID", "ImagePositionPatient", "ImageOrientationPatient", "InstanceNumber"])
    try:
        across = np.asarray(ds.ImageOrientationPatient, float)
        normal, corner = np.cross(across[:3], across[3:]), np.asarray(ds.ImagePositionPatient, float)
        height = float(normal @ corner)
        height, sideways = (height, corner - height * normal) if np.isfinite(height) else (None, None)
    except (AttributeError, TypeError, ValueError):
        height = sideways = None
    return str(ds.get("SOPInstanceUID", "") or path), height, int(ds.get("InstanceNumber") or 0), sideways


def _merged_files(places) -> list:
    """All the files of one series in slice order, from every folder it is in. A slice that
    is there twice (the same image copied to two folders) counts once."""
    if len(places) == 1:
        return places[0][1]
    unique = {}
    for _root, files in places:
        for f in files:
            uid, height, number, _sideways = _slice_position(f)
            unique.setdefault(uid, (height, number, f))
    slices = list(unique.values())
    by = 1 if any(s[0] is None for s in slices) else 0
    return [s[2] for s in sorted(slices, key=lambda s: s[by])]


TILT_MM = 1.0        # slices that shift sideways by more than this, over the whole scan, are said


def _tilt_warnings(sideways) -> list:
    """Plain words when each slice sits a little to the side of the last (a tilted scanner).
    The slices are stacked straight, so the model comes out slanted by that much."""
    if any(s is None for s in sideways):
        return []
    shift = float(np.linalg.norm(np.ptp(np.asarray(sideways), axis=0)))
    if shift <= TILT_MM:
        return []
    return [f"This scan was made with the scanner tilted, or its slices shift sideways ({shift:.0f} mm over the whole "
            "scan). ribprint can't straighten that yet, so the model is slanted by that much: shapes, angles and gaps "
            "can be wrong. Don't rely on it. Choose another series, or ask for one without tilt."]


def slice_warnings(files) -> list:
    """Plain words when a series has slices missing, doubled, unevenly spaced or shifted sideways. The reader
    spreads the slices evenly over the height, so the anatomy then comes out in the wrong place."""
    if len(files) < 3:
        return []
    try:
        spots = [_slice_position(f) for f in files]
        heights, tilt = [s[1] for s in spots], _tilt_warnings([s[3] for s in spots])
    except Exception:  # noqa: BLE001  (the reader may still manage; say it wasn't checked)
        heights, tilt = [None], []
    if any(h is None for h in heights):
        return ["ribprint couldn't check that this scan has all its slices, because some don't say where they "
                "belong. The model's shape and height may be wrong. Compare it with the original scan."]
    steps = np.diff(np.sort(heights))
    usual = float(np.median(steps))
    doubled = int((steps < 0.01).sum())
    if doubled:
        return [*tilt, f"This series has {doubled} slice(s) at the same height as another, so it may be more than one scan "
                "mixed together. The model's shape and height can be wrong. Don't rely on it: choose another series, "
                "or ask for a new copy of the scan."]
    # positions are often rounded to 0.1 mm, which is not a gap
    odd = np.abs(steps - usual) > max(0.2 * usual, 0.11)
    if not odd.any():
        return tilt
    missing = int(np.maximum(np.round(steps[odd] / usual) - 1, 0).sum())
    what = f"About {missing} slice(s) seem to be missing from this scan" if missing else \
        "The slices of this scan are not evenly spaced"
    return [*tilt, f"{what} (usual step {usual:.2f} mm, largest {steps.max():.2f} mm). The model is stretched or squeezed "
            "there, so ribs and gaps can be in the wrong place. Don't rely on it: copy the whole scan again, or ask "
            "for a new copy."]


SHARP_MM = 1.25               # what ribprint works best with
ROUGHER_MM = 1.6              # said before the search from here on: 1.5 mm scans are what most of the testing was done on


def sharpness_note(slice_mm: float) -> list[str]:
    """Said as soon as a scan is open, before anyone waits for a search that a thinner series would do better."""
    if not slice_mm > ROUGHER_MM:
        return []
    return [f"The slices of this scan are {slice_mm:.1f} mm apart. ribprint works best with sharp scans "
            f"({SHARP_MM:g} mm or thinner). This one still runs, but the model comes out rougher: thin cartilage and "
            "small gaps can be missed or joined. If the scan came with a thinner soft-tissue series, open that one instead."]


def list_series(folder: str) -> list[dict]:
    """List scans with the suggested series first. Opening a single file bypasses ranking."""
    if is_volume_file(folder):
        return [_volume_entry(folder)]
    return _folder_series(folder, volumes=True)


def _folder_series(folder: str, volumes: bool) -> list[dict]:
    import pydicom
    out = []
    samples = {}
    for root, _dirs, files in os.walk(folder):
        for f in sorted(files):
            if volumes and f.lower().endswith(VOLUME_EXTS):
                try:
                    out.append(_volume_entry(os.path.join(root, f)))
                except Exception:
                    pass        # not a readable scan after all
    for uid, places in _series_folders(folder).items():
        root = places[0][0]
        try:      # one damaged or odd file must not hide every other scan on the CD
            files = _merged_files(places)
            ds = pydicom.dcmread(files[0], stop_before_pixels=True)
            samples[root, uid] = (files[len(files) // 2], str(getattr(ds, "StudyInstanceUID", "")))
            entry = {"uid": uid, "folder": root, "slices": len(files),
                     "modality": str(getattr(ds, "Modality", "")),
                     "description": str(getattr(ds, "SeriesDescription", ""))}
            try:
                entry["slice_mm"] = float(getattr(ds, "SliceThickness", 0) or 0)
            except (TypeError, ValueError):
                entry["slice_mm"] = 0.0
        except Exception:
            continue   # load_scan couldn't read its header either
        out.append(entry)
    out.sort(key=lambda s: (series_rank(s), -s["slices"]))
    if len(out) > 1:
        _recommend_series(out, samples)
    return out


def _series_sample(path):
    """Central plane for comparing two reconstructions. Return only a small
    thumbnail and a rough measure of grain, never exported or sent to the UI."""
    from scipy import ndimage as ndi
    r = sitk.ImageFileReader()
    r.SetFileName(str(path))
    r.ReadImageInformation()
    size = r.GetSize()
    if len(size) != 3 or min(size[:2]) < 64 or r.GetNumberOfComponents() != 1:
        return None
    if size[2] > 1:
        r.SetExtractIndex([0, 0, size[2] // 2])
        r.SetExtractSize([size[0], size[1], 1])
    plane = sitk.GetArrayFromImage(r.Execute())[0].astype(np.float32)
    # Select by local average so individual bright/dark noise peaks still count.
    avg = ndi.uniform_filter(plane, size=7)
    soft = (avg > 0) & (avg < 100)
    pairs = soft[:, 1:] & soft[:, :-1]
    if pairs.sum() < 1000:
        return None
    grain = float(np.median(np.abs(np.diff(plane, axis=1)[pairs])))
    thumb = avg[::6, ::6].copy()
    if not np.isfinite(grain) or not np.isfinite(thumb).all() or thumb.std() < 100:
        return None
    return thumb, grain


def _recommend_series(entries, samples):
    """Prefer a substantially smoother reconstruction of the same view.
    Never trade a different body region or a very thick stack for less noise."""
    first = entries[0]
    if series_rank(first) or first["slices"] < 20:
        return
    first["recommendation"] = "Most slices" if first.get("file") else "Plain CT with the most slices"

    def source(e):
        # Keep identifiers internal. Avoid switching studies just because two
        # thumbnails look similar. Single-file scans must share a folder.
        if e.get("file"):
            return e["file"], ("file", e["folder"])
        path, study = samples[e["folder"], e["uid"]]
        return path, ("dicom", study or e["folder"])

    group = source(first)[1]
    height = first["slices"] * first["slice_mm"]
    candidates = []
    for e in entries:
        if series_rank(e) or e["slices"] < 20 or source(e)[1] != group:
            continue
        same = e["slice_mm"] == first["slice_mm"] and e["slices"] == first["slices"]
        if same or (height > 0 and 0 < e["slice_mm"] <= 2 and
                    abs(e["slices"] * e["slice_mm"] / height - 1) < 0.15):
            candidates.append(e)
    if len(candidates) < 2:
        return
    best = first
    for e in candidates:
        try:
            sample = _series_sample(source(e)[0])
        except (RuntimeError, OSError, ValueError):
            sample = None  # missing pixel decoder or unreadable data: keep the header ranking
        if e is first:
            if sample is None:
                return
            ref, initial = sample
            lowest = initial
            continue
        if sample is None:
            continue
        thumb, grain = sample
        if thumb.shape != ref.shape or np.corrcoef(thumb.ravel(), ref.ravel())[0, 1] < 0.95:
            continue
        if grain < lowest and grain <= initial * 0.7:
            best, lowest = e, grain
        elif best is first and initial < grain and initial <= grain * 0.7:
            first["recommendation"] = "Less grain in a matching view"
    if best is not first:
        first.pop("recommendation")
        best["recommendation"] = "Less grain in a matching view"
        entries.remove(best)
        entries.insert(0, best)


# Series that suit bone and cartilage finding badly: sharpened lung or bone series are
# grainy, and the rest are not a plain stack of slices through the body.
_POOR_SERIES = re.compile(r"\b(LUNG|LUNGS|BONE|SHARP|MIP|MINIP|SCOUT|LOCALI[SZ]ER|TOPO\w*|SURVIEW|DOSE|SCREEN\w*)\b")


def series_rank(entry: dict) -> int:
    """0 for a series to open first (plain CT, soft-tissue filter), higher for ones to
    open only if nothing better is there: sharpened lung or bone series, scouts, dose
    reports and the like (judged from the series name), and non-CT scans."""
    rank = 0 if str(entry.get("modality", "CT")).upper() in ("CT", "") else 2
    if not entry.get("file") and _POOR_SERIES.search(str(entry.get("description", "")).upper()):
        rank += 1
    return rank


def _read_watched(reader, progress):
    """reader.Execute(), telling progress(share 0..1) how far it is. If progress
    raises (the app's Stop button), reading is cut short and that error raised."""
    if progress is None:
        return reader.Execute()
    stop = []

    def tick():
        if stop:
            return
        try:
            progress(reader.GetProgress())
        except BaseException as e:  # noqa: BLE001  (nothing raised can cross into SimpleITK; Stopped too)
            stop.append(e)
            reader.Abort()
    reader.AddCommand(sitk.sitkProgressEvent, tick)
    try:
        img = reader.Execute()
    except RuntimeError:
        if stop:
            raise stop[0] from None
        raise
    if stop:
        raise stop[0]
    return img


def load_scan(path: str, series_uid: str | None = None, progress=None) -> Scan:
    """Load a DICOM folder (picks a series as _pick_series does unless one is named) or a NIfTI/NRRD/MHA file.
    series_uid may also name a single-file scan as list_series gives it ("file:<path>").
    progress(share 0..1), if given, hears how far reading has got."""
    import pydicom
    if series_uid and series_uid.startswith(FILE_PREFIX):
        path, series_uid = series_uid[len(FILE_PREFIX):], None
    p = Path(path)
    phi, modality, desc, warnings = [], "CT", "", []
    dicom_sources = []
    copy_blocked = False
    if p.is_dir():
        if series_uid:
            places = _series_folders(path).get(series_uid)
            if not places:
                raise FileNotFoundError(f"Series {series_uid} not found")
            files = _merged_files(places)
        else:
            _uid, files = _pick_series(path)
        ds = pydicom.dcmread(files[0], stop_before_pixels=True)
        phi = [k for k in PHI_KEYWORDS if str(getattr(ds, k, "") or "").strip()]
        modality = str(getattr(ds, "Modality", "CT")) or "CT"
        desc = str(getattr(ds, "SeriesDescription", ""))
        warnings = slice_warnings(files)
        # Remember the decision for these exact slices, even if the CD is removed.
        for f in files:
            check()
            try:
                header = pydicom.dcmread(f, defer_size=1024, specific_tags=[
                    "SOPClassUID", "SOPInstanceUID", "BurnedInAnnotation", "ImageType", "SeriesDescription",
                    "DirectoryRecordSequence", "PixelData"])
                copy_blocked = bool(_skip_reason(header, os.path.basename(f)))
                dicom_sources.append((f, _file_mark(f, header)))
            except Exception:
                copy_blocked = True
            if copy_blocked:
                break
        r = sitk.ImageSeriesReader()
        r.SetFileNames(files)
        img = _read_watched(r, progress)   # applies RescaleSlope/Intercept -> HU for CT
    else:
        r = sitk.ImageFileReader()
        r.SetFileName(str(p))
        img = _read_watched(r, progress)
        phi = _phi_in_header(img)
        desc = p.name
    check()
    img = sitk.DICOMOrient(img, "LPS")
    check()
    arr = sitk.GetArrayFromImage(img).astype(np.float32)  # (z, y, x)
    sx, sy, sz = img.GetSpacing()
    return Scan(hu=arr, spacing=(sz, sy, sx), origin=img.GetOrigin(),
                direction=img.GetDirection(), copy_blocked=copy_blocked, dicom_sources=dicom_sources,
                modality=modality, description=desc, phi_found=phi, warnings=warnings)


NRRD_NOTICE = ("This is still your scan. Share it only privately with someone you trust, "
               "never on a public GitHub issue.")


def nrrd_notice(scan):
    """What to say of a saved .nrrd. It can't hold the warnings about this scan's slices, so
    opened again it looks sound: they are said here."""
    lost = ("The .nrrd file does not carry these warnings about this scan: " + " ".join(scan.warnings) + " "
            if scan.warnings else "")
    return lost + NRRD_NOTICE


def _file_mark(path, ds):
    """Tells whether a slice's file is still the one that was opened (another CD can use the same
    names). No inode: USB sticks and network folders can give a file a new one at any time."""
    now = os.stat(path)
    return now.st_size, now.st_mtime_ns, str(getattr(ds, "SOPInstanceUID", ""))


def _write_nrrd(scan, target):
    """Stream only the open search input, without a second full-size image or source metadata."""
    if scan.copy_blocked:
        raise ValueError("A slice may be a screenshot or have text in the picture, or could not be "
                         "checked. No file was saved.")
    if scan.modality != "CT":
        raise ValueError("Only CT scans can be saved this way. Ribprint reads every .nrrd as CT.")
    hu = scan.hu
    if hu.ndim != 3:
        raise ValueError("This scan has color pictures, which may be pictures of a screen. No file was saved.")
    short = (hu.min() >= -32768 and hu.max() <= 32767 and
             all(np.array_equal(layer, layer.astype(np.int16)) for layer in hu))
    dtype = "<i2" if short else "<f4"

    def vector(values):
        return "(" + ",".join(str(float(v)) for v in values) + ")"

    axes = np.asarray(scan.direction).reshape(3, 3).T * np.asarray(scan.spacing[::-1])[:, None]
    header = ("NRRD0005\n"
              f"type: {'short' if short else 'float'}\n"
              "dimension: 3\nspace: left-posterior-superior\n"
              f"sizes: {' '.join(map(str, hu.shape[::-1]))}\n"
              f"space directions: {' '.join(map(vector, axes))}\n"
              f"space origin: {vector(scan.origin)}\n"
              "endian: little\nencoding: gzip\n\n")
    target.write(header.encode("ascii"))
    with gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0, compresslevel=3) as data:
        for layer in hu:
            data.write(np.ascontiguousarray(layer, dtype=dtype))


@contextmanager
def _new_file(out):
    taken = f"{out.name} already exists. Choose another folder."
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():         # said before the long work, and made sure of after it
        raise FileExistsError(taken)
    tmp = tempfile.NamedTemporaryFile(dir=out.parent, suffix=".tmp", delete=False)
    try:
        with tmp:
            yield tmp
            tmp.flush()
            os.fsync(tmp.fileno())       # a USB stick may be pulled out right after "Saved"
        # Take the name first, which fails if it is in use, then put the complete file there.
        # Not a hard link: USB sticks (FAT, exFAT) and many network folders have none.
        try:
            out.open("xb").close()
        except FileExistsError:
            raise FileExistsError(taken) from None
        try:
            os.replace(tmp.name, out)
        except BaseException:
            out.unlink()
            raise
    finally:
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)


def save_nrrd(scan: Scan, dst: str) -> str:
    out = Path(dst) / (safe_series_name(scan.description) + ".nrrd")
    with _new_file(out) as target:
        _write_nrrd(scan, target)
    return str(out)


def save_private_report(scan, dst, text):
    """The caller supplies scrubbed report text. Keep only one DICOM slice at a time."""
    import pydicom
    out = Path(dst) / "ribprint private report with scan.zip"
    missing = ""
    with _new_file(out) as target, zipfile.ZipFile(target, "w") as archive:
        archive.writestr("report.txt", text)
        with archive.open("scan.nrrd", "w", force_zip64=True) as image:
            _write_nrrd(scan, image)
        sources = scan.dicom_sources
        clean = _dicom_cleaner()
        copied = 0
        for path, original in sources:
            try:
                ds = pydicom.dcmread(path)
                if _file_mark(path, ds) != original:
                    continue
                why = clean(ds, os.path.basename(path))
                if not why:
                    buf = io.BytesIO()
                    ds.save_as(buf)
            except Exception:
                continue
            if why == "screenshot":
                raise ValueError("A picture may contain text. No report was saved.")
            if not why:
                archive.writestr(f"DICOM/slice_{copied:05d}.dcm", buf.getbuffer(), zipfile.ZIP_DEFLATED)
                copied += 1
        if not sources:
            missing = "The scan came from one file, so there are no DICOM files."
        elif copied != len(sources):
            missing = (f"The DICOM copy is incomplete. Only {copied} of {len(sources)} files could be "
                       "checked and cleaned. Use scan.nrrd for the full pictures.")
        archive.writestr("README.txt", nrrd_notice(scan) + "\nKnown patient details were removed.\n"
                         "report.txt is the troubleshooting text. scan.nrrd holds the pictures as opened, "
                         "without DICOM warnings. DICOM/ holds cleaned source images when available. "
                         "Other series are left out.\n" + missing)
    return str(out), missing


def anonymize_volume_file(src: str, dst: str) -> str:
    """Write a copy of a single-file scan (.nrrd, .nii.gz, .mha) to folder `dst` with only
    the image and its size and position kept: every other header field is dropped.
    Returns the new file's path."""
    img = sitk.ReadImage(str(src))
    clean = sitk.GetImageFromArray(sitk.GetArrayFromImage(img))
    clean.SetSpacing(img.GetSpacing())
    clean.SetOrigin(img.GetOrigin())
    clean.SetDirection(img.GetDirection())
    os.makedirs(dst, exist_ok=True)
    # Keep known scan words from the file name ("... LUNG.nrrd" -> "scan_anonymous LUNG.nrrd"),
    # to help distinguish anonymous copies without retaining the raw filename.
    words = safe_series_name(re.sub(r"\.(nii\.gz|[a-z]+)$", "", os.path.basename(str(src)), flags=re.I))
    out = os.path.join(dst, "scan_anonymous.nrrd" if words == "CT" else f"scan_anonymous {words}.nrrd")
    sitk.WriteImage(clean, out, useCompression=True)
    return out


# --- making a shareable copy of a DICOM scan (anonymize_dicom_folder) ---
# Value types that hold names, dates and times, or free text: blanked wherever they are,
# also deep inside nested sequences, since a fixed list of tags always misses some.
_BLANK_VRS = {"PN", "DA", "DT", "TM", "LO", "SH", "LT", "ST", "UT", "UC", "UR", "AS", "AE"}
# Sequences that only describe the patient or the request: emptied as a whole.
_BLANK_SEQUENCES = {
    "OtherPatientIDsSequence", "OtherPatientNamesSequence", "ReferencedPatientSequence",
    "RequestAttributesSequence", "InstitutionCodeSequence", "PatientInsurancePlanCodeSequence",
    "ReferringPhysicianIdentificationSequence", "PerformingPhysicianIdentificationSequence",
    "PhysiciansOfRecordIdentificationSequence", "OperatorIdentificationSequence",
    "RequestingPhysicianIdentificationSequence", "ReferencedPatientPhotoSequence", "IconImageSequence",
}
_DICOMDIR_CLASS = "1.2.840.10008.1.3.10"
_SECONDARY_CAPTURE = "1.2.840.10008.5.1.4.1.1.7"     # screenshots; .7.1-.7.4 are its multi-frame kinds
_STANDARD_UID = "1.2.840.10008."                      # DICOM's own UIDs (kinds of file), not this scan's
# Pictures of a screen (dose reports, "patient protocol" pages) often show the patient's
# name in the image itself, which no tag cleaning can remove. ("LOW DOSE CHEST" is a real CT.)
_SCREENSHOT_NAME = re.compile(r"\b(DOSE\s*(REPORT|INFO\w*|SUMMARY)|PATIENT\s*PROTOCOL|SCREEN\s*(SAVE|CAPTURE|SHOT))\b")
# Words kept from a series name: enough for series_rank and scan_warnings to steer away
# from grainy lung/bone series and MIPs, but never free text a hospital typed (a name,
# a date, a clinic).
_SAFE_SERIES_WORDS = {
    "CT", "LUNG", "LUNGS", "BONE", "SHARP", "MIP", "MINIP", "SCOUT", "LOCALIZER", "LOCALISER",
    "TOPO", "TOPOGRAM", "SURVIEW", "SOFT", "TISSUE", "STANDARD", "STD", "STND", "BODY",
    "CHEST", "THORAX", "ABDOMEN", "ABD", "PELVIS", "MEDIASTINUM", "MEDIASTINAL", "AXIAL", "AX",
    "CORONAL", "COR", "SAGITTAL", "SAG", "THIN", "THICK", "LOW", "DOSE", "CONTRAST", "WO", "WITH",
    "WITHOUT", "IV", "ANGIO", "CTA", "PE", "HIGH", "RES", "RECON", "SUPER", "SMOOTH", "DETAIL",
    "LIVER", "SPINE", "RIB", "RIBS", "SCREEN", "MM", "VOLUME", "HELICAL", "SPIRAL",
}


def safe_series_name(description: str) -> str:
    """A series name cut down to known scan words (e.g. "CHEST WO 2.0 LUNG Dr Smith"
    -> "CHEST WO LUNG"), or "CT" if none are left."""
    words = [w for w in re.findall(r"[A-Z]+", str(description or "").upper()) if w in _SAFE_SERIES_WORDS]
    return " ".join(words) or "CT"


def _skip_reason(ds, name: str) -> str | None:
    """Why a DICOM file must not go into a shareable copy, or None to copy it."""
    meta = getattr(ds, "file_meta", None)
    kinds = {str(getattr(ds, "SOPClassUID", "") or ""),
             str(getattr(meta, "MediaStorageSOPClassUID", "") or "") if meta is not None else ""}
    if name.upper() == "DICOMDIR" or _DICOMDIR_CLASS in kinds or "DirectoryRecordSequence" in ds:
        return "index"
    if any(k == _SECONDARY_CAPTURE or k.startswith(_SECONDARY_CAPTURE + ".") for k in kinds):
        return "screenshot"
    if "PixelData" not in ds:
        return "no_image"
    if str(getattr(ds, "BurnedInAnnotation", "") or "").strip().upper() == "YES":
        return "screenshot"
    image_type = " ".join(str(v) for v in (getattr(ds, "ImageType", None) or [])).upper()
    if "SCREEN SAVE" in image_type or _SCREENSHOT_NAME.search(str(getattr(ds, "SeriesDescription", "") or "").upper()):
        return "screenshot"
    return None


def _scrub(ds, new_uid) -> None:
    """Blank everything that can identify the patient, in place, nested sequences included."""
    from pydicom.sequence import Sequence
    top, phi = ds, set(PHI_KEYWORDS)
    series_name = safe_series_name(getattr(ds, "SeriesDescription", ""))

    def clean(dataset, elem):
        kw, vr = elem.keyword, elem.VR
        # walk visits nested datasets too. Unknown binary payloads can hold text.
        if (elem.tag.group & 0xFF00) in (0x5000, 0x6000) or vr == "UN":
            del dataset[elem.tag]
        elif elem.tag.group == 0x0010 and vr not in _BLANK_VRS | {"SQ", "CS", "DS", "IS"}:
            del dataset[elem.tag]      # a number about the patient (such as pregnancy status) has no blank
        elif vr == "SQ":
            if kw in _BLANK_SEQUENCES or elem.tag.group == 0x0010:
                elem.value = Sequence()
        elif kw == "PatientName" and dataset is top:
            elem.value = "ANONYMOUS"
        elif kw == "SeriesDescription":
            elem.value = series_name if dataset is top else ""
        elif vr in _BLANK_VRS or kw in phi or elem.tag.group == 0x0010:    # 0010: all about the patient
            elem.value = ""
        elif vr == "UI" and elem.value:
            vals = list(elem.value) if elem.VM > 1 else [elem.value]
            new = [v if str(v).startswith(_STANDARD_UID) else new_uid(v) for v in vals]
            elem.value = new if elem.VM > 1 else new[0]

    ds.remove_private_tags()
    ds.walk(clean)
    # The file preamble and file_meta are outside walk(). Retain only encoding
    # and SOP information, never sender, implementation or private payloads.
    ds.preamble = bytes(128)
    meta = getattr(ds, "file_meta", None)
    if meta is not None:
        from pydicom.uid import PYDICOM_IMPLEMENTATION_UID
        for tag in list(meta.keys()):
            if meta[tag].keyword not in {"MediaStorageSOPClassUID", "MediaStorageSOPInstanceUID",
                                        "TransferSyntaxUID", "FileMetaInformationVersion"}:
                del meta[tag]
        meta.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID
        if "SOPInstanceUID" in ds:
            meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        elif meta.get("MediaStorageSOPInstanceUID"):
            meta.MediaStorageSOPInstanceUID = new_uid(meta.MediaStorageSOPInstanceUID)
    ds.PatientIdentityRemoved = "YES"


def _dicom_cleaner():
    from pydicom.uid import generate_uid
    uids = {}

    def new_uid(old):
        old = str(old).strip()
        if old not in uids:
            uids[old] = generate_uid()
        return uids[old]

    def clean(ds, name):
        try:
            why = _skip_reason(ds, name)
            if not why:
                _scrub(ds, new_uid)
                if "PixelData" not in ds:
                    return "uncleanable"
            return why
        except (ValueError, TypeError, OverflowError, OSError):
            return "uncleanable"

    return clean


def anonymize_dicom_folder(src: str, dst: str, summary: dict | None = None) -> int:
    """Copy a DICOM folder with everything that can identify the patient removed, so a
    scan can be shared with whoever does the printing. Returns the number of files
    written. Names, dates and times, free text, overlays and the hospital's ID numbers
    (UIDs, renumbered the same way across the copy so series stay together) are
    removed; the series name keeps only known scan words (safe_series_name). Files
    that can't be cleaned are left out: the CD's DICOMDIR index (it lists the patient's
    name), screenshots and pictures with text burned into them, and non-image files.
    If `summary` (a dict) is given, it gets "copied", "skipped" ({reason: count}) and
    "other_files" (files that aren't DICOM at all, like a CD's viewer program)."""
    import pydicom
    clean = _dicom_cleaner()
    dest = Path(dst).resolve()
    if dest == Path(src).resolve() or (dest.exists() and any(dest.iterdir())):
        raise ValueError("Choose an empty folder for the anonymous copy so scans cannot be mixed.")
    n, skipped, other = 0, {}, 0
    for root, dirs, files in os.walk(src):
        dirs[:] = sorted(d for d in dirs if (Path(root) / d).resolve() != dest)
        for name in sorted(files):
            f = os.path.join(root, name)
            try:
                ds = pydicom.dcmread(f)
            except Exception:
                other += 1
                continue
            why = clean(ds, name)
            if why:
                skipped[why] = skipped.get(why, 0) + 1
                continue
            dest.mkdir(parents=True, exist_ok=True)
            with (dest / f"slice_{n:05d}.dcm").open("xb") as target:
                ds.save_as(target)
            n += 1
    if summary is not None:
        summary.update(copied=n, skipped=skipped, other_files=other)
    return n
