"""Command line:  python -m ribprint SCAN_FOLDER OUTPUT_FOLDER [options]"""
import argparse

import json

from . import pipeline, scan_io, segment, stand, tlog


def main():
    p = argparse.ArgumentParser(prog="ribprint",
                                description="Turn a chest/abdomen CT into 3D-printable rib and cartilage models.")
    p.add_argument("scan", help="DICOM folder (e.g. copied off the scan CD) or a .nrrd, .nii.gz or .mha file")
    p.add_argument("out", nargs="?", help="folder for the print files (3MF, STLs, viewer.html)")
    p.add_argument("--list", action="store_true", help="just list the series in the folder")
    copies = p.add_mutually_exclusive_group()
    copies.add_argument("--nrrd-to", metavar="FOLDER", help="save the selected CT series as one compressed .nrrd")
    copies.add_argument("--anonymize-to", help="write a copy of the scan with patient details removed, then stop")
    p.add_argument("--region", choices=["chest", "whole", "lower-ribs"], default="chest",
                   help="chest = the rib cage height with the spine (all of a chest CT, just the chest of a "
                        "whole-body scan); whole = everything scanned; lower-ribs = band around ribs 8-12")
    p.add_argument("--z-range", nargs=2, type=float, metavar=("BOTTOM_MM", "TOP_MM"),
                   help="keep only this height band, in mm from the first slice")
    d = segment.Settings()
    p.add_argument("--bone-hu", type=float, default=d.bone_hu)
    p.add_argument("--cart-lo", type=float, default=d.cart_lo_hu)
    p.add_argument("--cart-hi", type=float, default=d.cart_hi_hu)
    p.add_argument("--seed", nargs=3, type=float, action="append", metavar=("Z", "Y", "X"),
                   help="voxel inside cartilage the tool missed (repeatable)")
    p.add_argument("--scale", type=float, default=1.0, help="1.0 = life size")
    p.add_argument("--smooth", type=int, default=15, help="smoothing strength (0 = raw voxel steps)")
    p.add_argument("--no-cartilage-noise-compensation", action="store_true",
                   help="turn off automatic compensation for grainy scans")
    p.add_argument("--no-discs", action="store_true", help="don't look for spinal discs")
    p.add_argument("--no-canal", action="store_true",
                   help="don't look for the spinal canal (it is filled in, as a part of its own, so supports can't go up it)")
    p.add_argument("--calcium-hu", type=float, default=200,
                   help="calcium sensitivity: lower finds fainter calcium (default 200 HU)")
    p.add_argument("--no-calcium", action="store_true", help="don't look for calcium buildup")
    p.add_argument("--no-metal", action="store_true",
                   help="don't look for metal implants (screws, plates, wires); metal then shows as bone")
    p.add_argument("--keep-shoulders", action="store_true",
                   help="keep the shoulder blades, collar bones and arm bones (left out by default)")
    p.add_argument("--fill-hollows", action="store_true",
                   help="save the one-color file (all_parts.stl) with its sealed hollows filled in solid; "
                        "its outside stays the same, and the 3MF and the separate parts keep the hollows")
    p.add_argument("--stand", nargs="?", const="", metavar="WORDS",
                   help="also save a display stand made to measure for the print at this --scale (stand.3mf), with these "
                        "words on the front of its base")
    p.add_argument("--title", default="3D model from CT scan", help="title shown in viewer.html")
    p.add_argument("--no-viewer", action="store_true", help="don't make viewer.html")
    a = p.parse_args()
    tlog.private(a.scan, "scan")
    if a.out:
        tlog.private(a.out, "folder")
    if a.anonymize_to:
        tlog.private(a.anonymize_to, "folder")
    if a.nrrd_to:
        tlog.private(a.nrrd_to, "folder")
    tlog.setup(track_run=False)
    tlog.logger.info("Command line: " + json.dumps({**{k: v for k, v in vars(a).items()
                                                       if k not in ("scan", "out", "anonymize_to", "nrrd_to", "title")},
                                                    "stand": a.stand is not None}))      # never the words on it

    if a.list:
        for s in scan_io.list_series(a.scan):
            mark = "  (recommended, " + s["recommendation"] + ")" if s.get("recommendation") else ""
            print(f"{s['slices']:4d} slices  {s['modality']:3s} {s['slice_mm']:.1f} mm  {s['description']}{mark}")
        return
    if a.nrrd_to:
        try:
            with tlog.step("saving the scan"):
                scan = scan_io.load_scan(a.scan)
                f = scan_io.save_nrrd(scan, a.nrrd_to)
        except (ValueError, OSError) as e:
            p.error(str(e))
        print(f"Saved {f}. {scan_io.nrrd_notice(scan)}")
        return
    if a.anonymize_to and scan_io.is_volume_file(a.scan):
        f = scan_io.anonymize_volume_file(a.scan, a.anonymize_to)
        print(f"Wrote {f} without any extra header details")
        return
    if a.anonymize_to:
        info = {}
        n = scan_io.anonymize_dicom_folder(a.scan, a.anonymize_to, info)
        print(f"Wrote {n} anonymized files to {a.anonymize_to}")
        for why, k in sorted(info["skipped"].items()):
            print(f"Left out {k} file(s): {why.replace('_', ' ')} (can't be cleaned safely)")
        if info["other_files"]:
            print(f"Left out {info['other_files']} file(s) that aren't DICOM")
        if n == 0:
            raise SystemExit("No scan slices were copied.")
        return
    if not a.out:
        p.error("OUTPUT_FOLDER is required")
    try:
        pipeline.check_output_folder(a.out)
    except FileExistsError as e:
        p.error(str(e))
    if a.stand is not None:
        try:
            stand.check_words(a.stand)
        except stand.NoStand as e:
            p.error("no display stand can be made: " + e.for_screen())
    s = segment.Settings(bone_hu=a.bone_hu, cart_lo_hu=a.cart_lo, cart_hi_hu=a.cart_hi,
                         find_discs=not a.no_discs, find_canal=not a.no_canal,
                         find_calcium=not a.no_calcium, find_metal=not a.no_metal,
                         calc_hu=a.calcium_hu, calc_peak_hu=a.calcium_hu + 100,
                         keep_shoulders=a.keep_shoulders,
                         auto_cart_noise=not a.no_cartilage_noise_compensation)
    def log(msg):
        print(msg, flush=True)
        tlog.logger.info(str(msg))
    with tlog.step("converting (command line)"):
        pipeline.convert(a.scan, a.out, region=a.region, z_range_mm=a.z_range, settings=s,
                         seeds_vox=a.seed, scale=a.scale, smooth_iters=a.smooth,
                         make_viewer=not a.no_viewer, viewer_title=a.title, log=log,
                         fill_hollows=a.fill_hollows, stand=a.stand)


if __name__ == "__main__":
    main()
