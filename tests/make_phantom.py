"""Builds a fake chest CT (a 'phantom') as a DICOM series, with fake patient
details, so the converter can be tested without real patient data.

Has: body, lungs, spine, 12 rib pairs, sternum, costal cartilage (ribs 1-7 to the
sternum, 8-10 joining the rib above, 11-12 floating), a scanner table, and noise.
Coordinates in mm, LPS: x = patient left, y = posterior, z = up.
"""
import sys
from pathlib import Path

import numpy as np
import pydicom
from scipy import ndimage as ndi
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid, CTImageStorage

NX, NY, NZ = 256, 200, 120
SX, SY, SZ = 1.2, 1.2, 2.5


def grid():
    x = (np.arange(NX) - NX / 2) * SX
    y = (np.arange(NY) - NY / 2) * SY
    z = np.arange(NZ) * SZ
    return np.meshgrid(z, y, x, indexing="ij")


def paint_tube(vol, pts, radius, hu, inner_hu=None, shell=1.5, truth=None, label=0):
    """Paint a tube along points (N,3 in x,y,z mm)."""
    r_vox = int(np.ceil(radius / min(SX, SY))) + 1
    rz = int(np.ceil(radius / SZ)) + 1
    for px, py, pz in pts:
        ix, iy, iz = int(px / SX + NX / 2), int(py / SY + NY / 2), int(pz / SZ)
        zs, ys, xs = slice(max(iz - rz, 0), iz + rz + 1), slice(max(iy - r_vox, 0), iy + r_vox + 1), slice(max(ix - r_vox, 0), ix + r_vox + 1)
        Z, Y, X = np.meshgrid(np.arange(zs.start, min(zs.stop, NZ)) * SZ,
                              (np.arange(ys.start, min(ys.stop, NY)) - NY / 2) * SY,
                              (np.arange(xs.start, min(xs.stop, NX)) - NX / 2) * SX, indexing="ij")
        d = np.sqrt((X - px) ** 2 + (Y - py) ** 2 + (Z - pz) ** 2)
        sub = vol[zs, ys, xs]
        if truth is not None:
            truth[zs, ys, xs][d <= radius] = label
        if inner_hu is None:
            sub[d <= radius] = hu
        else:
            sub[(d <= radius) & (d > radius - shell)] = np.maximum(sub[(d <= radius) & (d > radius - shell)], hu)
            inner = d <= radius - shell
            sub[inner] = np.where(sub[inner] >= hu, sub[inner], inner_hu)


def rib_path(side, z0, th0, th1, zdrop, n=300, rx=118, ry=78):
    th = np.linspace(th0, th1, n)
    x = side * rx * np.sin(th)
    y = ry * np.cos(th)
    z = z0 - zdrop * (th - th0) / np.pi
    return np.stack([x, y, z], 1), th


def slipping_rib_cut(half_mm=3.0):
    """Where the slipping-rib phantom's right rib-9 cartilage has come apart: a mask
    of the cut band (about 6 mm long) and the mm (x, y, z) points just either side."""
    z0 = 285 - 8 * 17
    pts, _ = rib_path(1, z0, 0.22, 0.72 * np.pi, 55)
    c, th = rib_path(1, 0, 0.72 * np.pi, 0.90 * np.pi, 0, n=200)
    c[:, 2] = pts[-1, 2] + 22 * (th - 0.72 * np.pi) / (0.18 * np.pi)
    mid, t = c[60], c[61] - c[59]
    t /= np.linalg.norm(t)
    Z, Y, X = grid()
    rel = np.stack([X - mid[0], Y - mid[1], Z - mid[2]], -1)
    along = rel @ t
    cut = (np.abs(along) < half_mm) & (np.linalg.norm(rel, axis=-1) < 9.0)
    return cut, mid - (half_mm + 4) * t, mid + (half_mm + 4) * t


# the disc the fake spinal plate spans: z 120-127.5 mm (discs start every 30 mm)
PLATE_DISC_Z = 120.0


def metal_parts():
    """Masks of the fake scan's metal (see build(metal=True)): {"implant": mask, "skin": mask}."""
    Z, Y, X = grid()
    # plate: 2 mm thick, 14 mm wide, from 18 mm below to 25 mm above the disc's bottom,
    # just in front of the vertebral bodies (their front is at y = 62 - 17 = 45 mm)
    z0, z1 = PLATE_DISC_Z - 18, PLATE_DISC_Z + 25
    plate = (np.abs(X) <= 7) & (Y >= 41.5) & (Y <= 44) & (Z >= z0) & (Z <= z1)
    screws = np.zeros(plate.shape, bool)
    for zc in (z0 + 7, z1 - 7):              # one level in each vertebra
        for xc in (-3.5, 3.5):
            screws |= ((X - xc) ** 2 + (Z - zc) ** 2 <= 2.0 ** 2) & (Y >= 41.5) & (Y <= 58)
    # wire round the breastbone (sternum: |x| < 14, y = -84 +- 5), 1 mm thick
    wz = 200.0
    ring = np.sqrt((np.maximum(np.abs(X) - 14, 0) ** 2) + (np.maximum(np.abs(Y + 84) - 5, 0) ** 2))
    wire = (np.abs(ring - 1.6) <= 1.0) & (np.abs(Z - wz) <= 1.2)
    # ECG lead on the skin of the left chest: a thin cable lying along the body's outline
    th = np.arctan2(Y, X)
    edge = (X / 140) ** 2 + (Y / 98) ** 2
    lead = (np.abs(np.sqrt(edge) - 1.0) <= 0.012) & (np.abs(th + 1.2) <= 0.25) & (np.abs(Z - 180) <= 1.5)
    return {"implant": plate | screws | wire, "skin": lead}


def marker_parts():
    """Masks of the fake scan's skin lumps (see build(markers=True)): {"capsule": an oil
    capsule (vitamin E) taped on the front of the chest, "plastic": a flat plastic marker,
    "bump": a skin-colored bump of the same size (a nipple or a mole), "nipple": a small thin
    one, both no marker}."""
    Z, Y, X = grid()

    def skin_y(x):                       # the front of the body's outline at x
        return -98 * np.sqrt(1 - (x / 140) ** 2)
    capsule = ((X - 40) / 3.5) ** 2 + ((Y - skin_y(40) + 2.5) / 3.5) ** 2 + ((Z - 150) / 6) ** 2 <= 1
    plastic = ((X + 40) / 5) ** 2 + ((Z - 175) / 5) ** 2 <= 1
    plastic &= np.abs(Y - skin_y(-40) + 1.6) <= 1.6
    bump = (X + 75) ** 2 + (Y - skin_y(-75)) ** 2 + (Z - 200) ** 2 <= 5 ** 2
    # a small, thin nipple: blurred with the air, most of it reads darker than skin, near oil
    nipple = ((X - 75) / 4) ** 2 + ((Y - skin_y(75) + 0.5) / 2) ** 2 + ((Z - 200) / 4) ** 2 <= 1
    return {"capsule": capsule, "plastic": plastic, "bump": bump, "nipple": nipple}


def build(seed=0, return_truth=False, defects=False, noise_sd=18.0, calcium=True, slipping_rib=False, metal=False,
          markers=False):
    """noise_sd: CT noise in HU. ~15-25 is a normal-dose scan; 50-70 is a
    low-dose or thick-body scan, where thresholds start leaving holes.
    slipping_rib: the right rib-9 cartilage comes apart, with muscle in a ~6 mm gap
    (as in slipping rib syndrome): a real separation that must never be joined.
    metal: metal implants, many times brighter than bone (8000 HU, like titanium) before
    the scanner's blur, then cut off at 3071 HU, where most scanners stop:
    a plate on the front of the spine across one disc, held by two screws into each
    vertebra (as after a spinal fusion), and a wire looped round the breastbone (as
    after heart surgery); plus an ECG lead lying on the skin, which is not an implant.
    Truth label 6 is implant metal, 7 the ECG lead.
    markers: the body gets a layer of fat under thin skin, and on the skin an oil capsule
    (about -110 HU, like vitamin E), a flat plastic marker (300 HU), a skin-colored bump and a
    small thin nipple; truth labels 8, 9, 10 and 11 (see marker_parts)."""
    rng = np.random.default_rng(seed)
    Z, Y, X = grid()
    vol = np.full((NZ, NY, NX), -1000.0, np.float32)
    truth = np.zeros(vol.shape, np.uint8)  # 1 = rib, 2 = cartilage, 3 = spine/sternum, 4 = disc, 5 = calcium
    body = (X / 140) ** 2 + (Y / 98) ** 2 <= 1
    vol[body] = 45
    if markers:
        # under 1.5 mm of skin, 12 mm of fat
        depth = (1 - np.sqrt((X / 140) ** 2 + (Y / 98) ** 2)) * 98
        vol[body & (depth > 1.5) & (depth < 13.5)] = -100
    # lungs
    for sx in (-1, 1):
        lung = ((X - sx * 62) / 48) ** 2 + ((Y - 5) / 62) ** 2 + ((Z - 215) / 80) ** 2 <= 1
        vol[lung & body] = -850
    # table under the patient (outside the body)
    vol[(Y > 112) & (Y < 120) & (np.abs(X) < 150)] = 250
    # spine: vertebrae with a thin hard shell (cortex, ~1 mm) around spongy bone (~150 HU),
    # separated by discs (~80 HU) every 30 mm
    r2 = X ** 2 + (Y - 62) ** 2
    spine = (r2 <= 17 ** 2) & (Z < 295)
    disc = (np.mod(Z, 30.0) < 7.5)
    vol[spine & disc] = 80
    truth[spine & disc] = 4
    vert = spine & ~disc
    vol[vert] = 150
    shell = vert & ((r2 > 15.8 ** 2) | (np.mod(Z, 30.0) < 9.0) | (np.mod(Z, 30.0) > 28.5))
    vol[shell] = 600
    truth[vert] = 3
    # sternum
    st = (np.abs(X) < 14) & (np.abs(Y + 84) < 5) & (Z > 160) & (Z < 265)
    vol[st] = 450
    truth[st] = 3

    for side in (-1, 1):
        for i in range(1, 13):
            z0 = 285 - (i - 1) * 17
            if i <= 7:
                th_end, cart_end = 0.78 * np.pi, np.pi * 0.985
            elif i <= 10:
                th_end, cart_end = 0.72 * np.pi, 0.90 * np.pi
            else:
                th_end, cart_end = 0.55 * np.pi, None
            pts, _ = rib_path(side, z0, 0.22, th_end, 55)
            paint_tube(vol, pts, 5.0, 650, inner_hu=200, shell=1.0, truth=truth, label=1)
            if cart_end:
                end_z = pts[-1, 2]
                # cartilage of ribs 8-10 curves up toward the rib above (costal margin)
                rise = 0 if i <= 7 else 22
                c, th = rib_path(side, end_z, th_end, cart_end, 0, n=200)
                c[:, 2] = end_z + rise * (th - th_end) / (cart_end - th_end)
                paint_tube(vol, c, 4.5, 130, truth=truth, label=2)
                if calcium and i in (4, 5):
                    # calcium flecks inside the cartilage
                    paint_tube(vol, c[len(c) // 2: len(c) // 2 + 1], 2.5, 450, truth=truth, label=5)
                if calcium and i == 6 and side == 1:
                    # calcium growing out of the rib tip into the cartilage
                    paint_tube(vol, c[2:30], 3.5, 500, truth=truth, label=5)
    truth[(truth == 2) & (vol > 300)] = 1
    if calcium:
        # a calcium spot at the front edge of a spinal disc
        paint_tube(vol, np.array([[0.0, 48.0, 93.75]]), 3.0, 400, truth=truth, label=5)
    if defects:
        # Real scans have thin, faint spots: ribs whose cortex blurs to ~150 HU and
        # cartilage that fades to ~70 HU for a few millimeters.
        for side in (-1, 1):
            for i in (8, 9, 10):
                z0 = 285 - (i - 1) * 17
                pts, _ = rib_path(side, z0, 0.22, 0.72 * np.pi, 55)
                for frac in (0.45, 0.8):
                    seg = pts[int(frac * len(pts)): int(frac * len(pts)) + 12]
                    faint = np.zeros_like(vol)
                    paint_tube(faint, seg, 5.4, 1)
                    vol[faint > 0] = np.where(truth[faint > 0] > 0, 150, vol[faint > 0])
                c, th = rib_path(side, 0, 0.72 * np.pi, 0.90 * np.pi, 0, n=200)
                c[:, 2] = (pts[-1, 2]) + 22 * (th - 0.72 * np.pi) / (0.18 * np.pi)
                seg = c[95:110]
                faint = np.zeros_like(vol)
                paint_tube(faint, seg, 4.9, 1)
                vol[faint > 0] = np.where(truth[faint > 0] == 2, 72, vol[faint > 0])
    if metal:
        for kind, part in metal_parts().items():
            vol[part] = 8000
            truth[part] = 6 if kind == "implant" else 7
    if markers:
        for label, (kind, part) in zip((8, 9, 10, 11), marker_parts().items()):
            vol[part] = {"capsule": -110, "plastic": 300, "bump": 45, "nipple": 45}[kind]
            truth[part] = label
    if slipping_rib:
        cut = slipping_rib_cut()[0] & (truth == 2)
        vol[cut], truth[cut] = 45, 0
    # Scanners blur a little (about 1 mm), which dims thin bone shells.
    vol = ndi.gaussian_filter(vol, [0.6 / SZ, 0.6 / SY, 0.6 / SX])
    # CT noise is grainy rather than pixel-by-pixel: blur white noise a little,
    # then scale it back up to the target strength.
    noise = ndi.gaussian_filter(rng.normal(0, 1, vol.shape).astype(np.float32), 0.8)
    vol += noise * (noise_sd / noise.std())
    if metal:
        vol = np.minimum(vol, 3071.0)       # where most scanners stop
    return (vol, truth) if return_truth else vol


def write_dicom(vol, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    for k in range(NZ):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
        ds.Modality, ds.SeriesDescription = "CT", "PHANTOM CHEST"
        ds.PatientName, ds.PatientID, ds.PatientBirthDate = "DOE^JANE", "FAKE12345", "19800101"
        ds.InstitutionName = "Fake Hospital"
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
        ds.InstanceNumber = k + 1
        ds.ImagePositionPatient = [-(NX / 2) * SX, -(NY / 2) * SY, k * SZ]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing, ds.SliceThickness = [SY, SX], SZ
        ds.Rows, ds.Columns = NY, NX
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleIntercept, ds.RescaleSlope = -1024, 1
        ds.PixelData = np.clip(vol[k] + 1024, -32768, 32767).astype(np.int16).tobytes()
        # shuffle file names so the loader must sort by position, like real CDs
        ds.save_as(out / f"IM{(k * 37) % NZ:04d}", enforce_file_format=True)


if __name__ == "__main__":
    write_dicom(build(), sys.argv[1])
    print("phantom written to", sys.argv[1])
