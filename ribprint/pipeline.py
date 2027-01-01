"""One call from scan to print files. The desktop app (step 2) will call this.

Output files (all in millimeters, lined up with each other for multi-color prints):
  bone.stl        ribs, breastbone and any other bone (shoulder blades, collar bones and arms
                  left out)                                                            -> ivory
  spine.stl       the spine: vertebrae with their arches and processes                -> ivory
  cartilage.stl   costal cartilage                                                     -> translucent yellow
  discs.stl       spinal discs                                                         -> translucent yellow
  spinal_canal.stl  the space the spinal cord runs through, filled in (not the cord's shape),
                  so no supports go up it                                              -> translucent yellow
  calcium.stl     calcium buildup found inside cartilage or discs                      -> red
  metal.stl       metal implants: screws, plates, rods, wires, clips (if any)          -> gray
  all_parts.stl   everything together, for a one-color print
  print_model.3mf all of the above in one file, as separate named, colored parts lined up in
                  place: open it in Bambu Studio / OrcaSlicer / PrusaSlicer / Cura and give each
                  part its own filament (it suggests four, so a printer that holds four can do it)
  stand.3mf, stand_arm.stl, stand_base.stl
                  a display stand made to measure for the print, only when asked for (see stand.py)
  viewer.html     one-file 3D viewer to share: turn, zoom, hide parts, download the 3MF or STLs
  report.json     what was found, what was repaired, and places worth checking by hand
"""
from __future__ import annotations

import functools
import json
import os
from dataclasses import asdict

import numpy as np
from scipy import ndimage as ndi

from . import mesh as meshlib, scan_io, segment as seg, threemf, viewer


def estimate_noise(hu: np.ndarray, body: np.ndarray, spacing) -> float:
    """Rough CT noise level in HU (see segment.estimate_noise)."""
    return seg.estimate_noise(hu, body, spacing)


OUTPUT_FILES = tuple(n + ".stl" for n in ("bone", "spine", "cartilage", "discs", "spinal_canal", "calcium", "metal",
                                          "skin_metal", "skin_markers", "all_parts", "stand_arm", "stand_base")) + (
    "print_model.3mf", "stand.3mf", "viewer.html", "report.json")


def _made_here(out_dir) -> list:
    return [n for n in OUTPUT_FILES if os.path.exists(os.path.join(out_dir, n))]


def check_output_folder(out_dir):
    """Refuse a folder that already holds a model: a file only the old one has (metal.stl,
    say) would be left beside the new one and pass for part of it. Nothing is deleted."""
    old = _made_here(out_dir)
    if old:
        raise FileExistsError(f"The output folder already holds a model ({', '.join(old)}). Choose a new or empty "
                              "folder, so two models can't be mixed.")


def _whole_or_nothing(fn):
    """Only into a folder without a model, and if saving fails, without leaving part of one. fn returns the report, and what
    there is to do once all of the model is saved: from then on nothing takes the model's files away again."""
    @functools.wraps(fn)
    def run(scan_path, out_dir, *args, **kw):
        check_output_folder(out_dir)
        try:
            report, extra = fn(scan_path, out_dir, *args, **kw)
        except BaseException:
            for name in _made_here(out_dir):     # none were there before, so these are this run's
                try:
                    os.remove(os.path.join(out_dir, name))
                except OSError:
                    kw.get("log", print)(f"Warning: couldn't remove the unfinished {name}. Don't print it.")
            raise
        extra()
        return report
    return run


@_whole_or_nothing
def convert(scan_path: str, out_dir: str, region: str = "chest",
            z_range_mm: tuple | None = None, settings: seg.Settings | None = None,
            seeds_vox: list | None = None,
            scale: float = 1.0, smooth_iters: int = 15, make_viewer: bool = True,
            viewer_title: str = "3D model from CT scan", log=print, fill_hollows: bool = False,
            stand: str | None = None) -> dict:
    """region: 'chest' (the rib cage height, with the spine beside it: the whole scan for
    a chest CT, just the chest on a whole-body scan), 'whole' (everything scanned) or
    'lower-ribs' (a height band around ribs 8-12, with the spine at that height).
    z_range_mm: (bottom, top) in mm from the first slice, overrides the region.
    fill_hollows: save the one-color file with its sealed hollows filled in (off unless
    asked for; the separate parts and the 3MF keep them: see mesh.fill_one_color).
    stand: also save a display stand for the print, with these words on its base ("" for none)."""
    settings = settings or seg.Settings()
    scan = scan_io.load_scan(scan_path)
    log(f"Loaded {scan.modality} scan: {scan.hu.shape[0]} slices, {scan.shape_mm} mm")
    for w in scan.warnings:
        log("Warning: " + w)
    if scan.phi_found:
        log(f"Patient details found in the scan ({len(scan.phi_found)} fields). "
            "They are not copied into any output file.")
    if scan.modality not in ("CT", ""):
        log("Warning: automatic bone/cartilage finding is tuned for CT. MRI support comes later.")

    body = seg.body_mask(scan.hu)
    noise = estimate_noise(scan.hu, body, scan.spacing)
    log(f"Scan noise: about {noise:.0f} HU" + ("  (noisy scan: holes are repaired automatically, "
                                               "but check the cartilage)" if noise > 40 else ""))

    n = scan.hu.shape[0]
    if z_range_mm:
        z_range = (int(z_range_mm[0] / scan.spacing[0]), int(z_range_mm[1] / scan.spacing[0]) + 1)
    elif region == "lower-ribs":
        z_range = seg.lower_ribs_range(scan.hu, body, scan.spacing)
    elif region == "chest":
        z_range = seg.chest_range(seg.find_lungs(scan.hu, body, scan.spacing), n, scan.spacing)
        if z_range == (0, n):
            z_range = None
        else:
            log(f"Keeping the chest: {z_range[0] * scan.spacing[0]:.0f}-{z_range[1] * scan.spacing[0]:.0f} mm "
                f"of the scan's {n * scan.spacing[0]:.0f} mm (use --region whole for all of it)")
    else:
        z_range = None

    if z_range:
        log(f"Keeping slices {z_range[0]}-{z_range[1]} "
            f"({z_range[0]*scan.spacing[0]:.0f}-{z_range[1]*scan.spacing[0]:.0f} mm from bottom)")
    del body
    spacing = scan.spacing
    masks = seg.segment(scan.hu, spacing, settings, z_range, seeds_vox, log=log,
                        description=scan.description)
    slice_notes = scan.warnings
    del scan
    masks.pop("body", None)
    repair_info = seg.export_fixes(masks["fixes"], z_range or (0, n))
    fixes_ml = seg.fixes_ml(masks.pop("fixes"), spacing)    # how much the automatic fixes added

    n_discs = int(ndi.label(masks["discs"], np.ones((3, 3, 3), bool))[1])   # a tilted thin disc steps from slice to slice
    n_calc = int(ndi.label(masks["calcium"])[1])
    calc_ml = float(masks["calcium"].sum() * np.prod(spacing) / 1000)
    metal_info = masks.pop("metal_info", {})
    canal_info = masks.pop("canal_info", None) or {"found": False}
    tissue = {name: masks.pop(name, None) for name in ("bone", "cartilage", "discs", "canal", "calcium", "metal")}
    placed, single = meshlib.print_meshes(tissue, spacing, scale, smooth_iters, progress=log)
    canal_report = viewer.canal_report(canal_info, tissue["canal"], spacing)      # (the canal as printed)
    del tissue
    filled = None
    if fill_hollows:
        single, filled = meshlib.fill_one_color(placed, single)

    os.makedirs(out_dir, exist_ok=True)
    report = {
        **repair_info, "method": "threshold", "scale": scale,
        "model": "with the automatic fixes",     # (the app can also save the model as found)
        "noise_hu": round(noise, 1),
        "spinal_discs_found": n_discs,
        # where one vertebra meets the next ("seen": "disc" found as a gap, or "line": a disc too
        # thin to show as a gap, drawn from its dark line), and places on the spine worth a look
        "vertebra_joints": masks.get("spine_joints", []),
        "spine_notes": [n["text"] for n in masks.get("spine_notes", [])],
        # the space the spinal cord runs through, filled in, and stretches of it left open
        "canal": canal_report,
        **({"canal_note": viewer.CANAL_NOTE} if "spinal_canal" in placed else {}),
        "calcium_spots_found": n_calc, "calcium_ml": round(calc_ml, 2),
        # metal found (screws, plates, wires...), and metal left out: at the skin (ECG leads),
        # metal-bright contrast dye in the blood, in left-out shoulders and arms
        "metal": metal_info,
        **({"metal_note": seg.METAL_NOTE} if metal_info.get("pieces") else {}),
        "gaps_repaired": {"bone": len(masks["repairs"]["bone"])},
        # places to check against the slices: a join can hide a real separation, and an
        # open gap can be faint cartilage the rules missed (voxel numbers are z, y, x)
        "cartilage_gaps_open": masks.get("cartilage_gaps_open", []),
        "bone_joins": masks["repairs"]["bone"],
        **seg.cut_report(masks["repairs"].get("cartilage_cut", []), masks.get("cartilage_dark_not_cut", [])),
        # what the automatic steps added (filled bone, bone joined across gaps, sealed rib
        # ends...), in ml; the desktop app can show where, or leave the guesses out. "wall"
        # (followed on the scan) and "inside" (marrow space inside seen bone: inferred, not seen)
        # are in the model as found too. "as_found": see walled_in_marrow
        "fixes_ml": fixes_ml, "as_found": masks.get("as_found", {}),
        "walls_left_out": masks.get("walls_left_out", {}),
        "loose_cartilage_to_check": masks["loose_cartilage"],
        "left_out": masks.get("left_out", {}), "warnings": [*slice_notes, *masks.get("warnings", [])],
        "grain_hu": masks.get("grain_hu"), "cartilage_search": masks.get("cartilage_search"),
        "slices_kept": list(z_range) if z_range else [0, n],
        "settings": asdict(settings), "parts": {},
    }
    log(f"Spinal discs found: {n_discs}" + ("  -> discs.stl" if "discs" in placed else ""))
    if masks.get("spine_joints"):
        log(f"Joints between vertebrae found: {len(masks['spine_joints'])} (the spine is saved as spine.stl)")
    if viewer.canal_words(canal_info):
        log(viewer.canal_words(canal_info) + ("  -> spinal_canal.stl" if "spinal_canal" in placed else ""))
    log(f"Cartilage left out at {len(report['cartilage_cuts'])} dark spot(s), {len(report['cartilage_dark_not_cut'])} left as "
        "found. " + seg.CUT_NOTE)
    log(f"Calcium spots found: {n_calc} ({calc_ml:.2f} ml)" + ("  -> calcium.stl" if n_calc else ""))
    if metal_info.get("pieces"):
        log(f"Metal pieces found: {metal_info['pieces']} ({metal_info['ml']:.2f} ml)  -> metal.stl")
    meshlib.save_stls(placed, single, out_dir, report, log)
    if filled is not None:      # asked for, and said in the report: what was filled, and in which file
        report["hollows_filled"] = filled
        log(filled["note"])
    if threemf.usable(placed):
        report["print_3mf"] = {"file": "print_model.3mf",
                               "parts": threemf.save_3mf(placed, os.path.join(out_dir, "print_model.3mf"),
                                                         viewer_title, note=report["repair_note"])}
        log("Saved print_model.3mf with " + ", ".join(placed))
    if make_viewer and placed:
        # viewer.html is often passed on by itself, so it carries every warning too
        note = " ".join([*report["warnings"], viewer.colors_note(n_discs, n_calc, "metal" in placed,
                                                                 "spinal_canal" in placed)])
        if viewer.canal_left_open(canal_report):
            note += " " + viewer.canal_left_open(canal_report)
        if report["spine_notes"]:
            note += " On the spine, worth a look: " + " ".join(report["spine_notes"])
        note += meshlib.filled_viewer_note(filled)
        if meshlib.left_out_note(placed):
            note += " " + meshlib.left_out_note(placed)
        report["viewer_faces"] = viewer.build_viewer(placed, os.path.join(out_dir, "viewer.html"),
                                                     title=viewer_title, note=note, single=single,
                                                     repair_info=repair_info)
        log("Saved viewer.html: open it in any browser to turn the model around")
    if masks["loose_cartilage"]:
        log(f"{len(masks['loose_cartilage'])} cartilage piece(s) don't touch bone: worth a look "
            "(listed in report.json)")
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)

    def display_stand():
        if stand is not None:
            from . import stand as standlib
            standlib.save(placed, single, scale, stand, out_dir, report, log)
    return report, display_stand
