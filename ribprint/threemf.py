"""Save the print as one .3mf file: bone, spine, cartilage, spinal discs, the spinal canal, calcium and
metal (those the scan has) as separate, named, colored parts of one model, lined up exactly as in the body.

Checked by opening real files in Bambu Studio 2.9, OrcaSlicer 2.5, PrusaSlicer 2.7 and
UltiMaker Cura 5.14 (December 2026; again with all five parts, bone, spine, cartilage,
calcium and metal, with every part named and in place; the discs and the spinal canal became parts of
their own later, are written the same way, and haven't been opened in them yet):
  Bambu Studio  one object with named parts, but all on filament 1: it opens any 3MF
                with Metadata/model_settings.config as a project and drops filament
                choices made by other programs, so the user picks one per part. (Without
                that file it offers "Simplify Colors" filament matching instead, but then
                names the parts "<title>", "<title>_2", ... and OrcaSlicer loses the names
                and filaments too, so we keep it.)
  OrcaSlicer    one object with named parts; it adds filaments 1/2/3(/4) and the parts use them.
  PrusaSlicer   asks "load as a single object having multiple parts?": Yes gives one
                object with named parts on extruders 1/2/3(/4).
  Cura          one group of named models, pre-set to extruders 1/2/3(/4) (on printers with
                that many; a missing extruder falls back to 1). Ungrouping keeps them in place.

What is inside (plain 3MF core spec, plus small hints that slicers which don't know
them simply skip):
  3D/3dmodel.model
    basematerials 1    the suggested color of each part, shown by 3D viewers
    objects 2, 3, ...  one closed mesh per part, each with its name and color, plus Cura
                       hints: which extruder, and "don't drop this part to the bed"
    last object        the whole model, made of the parts as components (no moves: they stay put)
    build              one item: the whole model, moved to the middle of a typical print bed
  Metadata/model_settings.config
                       part names for Bambu Studio / OrcaSlicer, and filament numbers
                       (OrcaSlicer uses them; Bambu Studio resets every part to 1)
"""
from __future__ import annotations

import time
import zipfile
from xml.sax.saxutils import quoteattr

import numpy as np

# part names, colors and filament numbers (1 bone ivory, 2 cartilage, discs and spinal canal
# translucent yellow, 3 calcium red, 4 metal gray) are shared with the viewer's own 3MF download
from .viewer import PART_STYLE, SLOTS
# where the model's middle goes on the bed (mm): fits Bambu, Prusa and most 220 mm beds
BED_CENTER = (110.0, 110.0)

CORE_NS = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
CURA_NS = "http://software.ultimaker.com/xml/cura/3mf/2015/10"

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
 <Default Extension="config" ContentType="application/xml"/>
</Types>
"""
RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""


def style(name: str) -> tuple:
    """(part name shown in the slicer, color, filament number, suggested filament)."""
    label, color, _, note = PART_STYLE.get(name, (name.title(), "#BBBBBB", 1.0, ""))
    return label, color, SLOTS.get(name, max(SLOTS.values()) + 1), note


def usable(meshes: dict) -> dict:
    """The parts worth saving, in the order of SLOTS (empty parts left out)."""
    order = [k for k in SLOTS if k in meshes] + [k for k in meshes if k not in SLOTS]
    return {k: meshes[k] for k in order
            if meshes[k] is not None and len(meshes[k].faces) > 0}


def _esc(s) -> str:
    return quoteattr(str(s))[1:-1]


def _num(x: float) -> str:
    return f"{float(x) + 0.0:.4f}"          # + 0.0 turns -0.0 into 0.0


def _chunks(n, size=200_000):
    for a in range(0, n, size):
        yield a, min(n, a + size)


def _write_mesh(f, mesh):
    v = np.asarray(mesh.vertices, dtype=np.float64)
    t = np.asarray(mesh.faces, dtype=np.int64)
    f.write(b"   <mesh>\n    <vertices>\n")
    for a, b in _chunks(len(v)):
        f.write("".join('     <vertex x="%.4f" y="%.4f" z="%.4f"/>\n' % tuple(r)
                        for r in (v[a:b] + 0.0).tolist()).encode())
    f.write(b"    </vertices>\n    <triangles>\n")
    for a, b in _chunks(len(t)):
        f.write("".join('     <triangle v1="%d" v2="%d" v3="%d"/>\n' % tuple(r)
                        for r in t[a:b].tolist()).encode())
    f.write(b"    </triangles>\n   </mesh>\n")


def model_settings(title: str, names: list) -> str:
    """Metadata/model_settings.config: part names and filaments for Bambu Studio and
    OrcaSlicer (they read it even from files other programs made)."""
    whole = len(names) + 2
    rows = ['<?xml version="1.0" encoding="UTF-8"?>', "<config>",
            f'  <object id="{whole}">',
            f'    <metadata key="name" value={quoteattr(title)}/>',
            '    <metadata key="extruder" value="1"/>']
    for i, k in enumerate(names):
        label, _, slot, _ = style(k)
        rows += [f'    <part id="{i + 2}" subtype="normal_part">',
                 f'      <metadata key="name" value={quoteattr(label)}/>',
                 f'      <metadata key="extruder" value="{slot}"/>',
                 "    </part>"]
    rows += ["  </object>", "</config>", ""]
    return "\n".join(rows)


def save_3mf(meshes: dict, path: str, title: str = "3D model from CT scan",
             app: str = "ribprint", note: str = "") -> list:
    """Write meshes (name -> trimesh, in mm, already placed together) to path as one
    3MF. Returns the names of the parts saved, in order."""
    parts = usable(meshes)
    if not parts:
        raise ValueError("Nothing to save: the model is empty")
    if note.startswith("Artificial "):
        title += " [artificial bridges]"
    names = list(parts)
    styles = [style(k) for k in names]
    allv = np.vstack([np.asarray(parts[k].vertices) for k in names])
    lo, hi = allv.min(0), allv.max(0)
    move = (BED_CENTER[0] - (lo[0] + hi[0]) / 2, BED_CENTER[1] - (lo[1] + hi[1]) / 2, -lo[2])
    tip = ", ".join(f"{s[0].lower()} {s[3]}" for s in styles if s[3])
    whole = len(names) + 2

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", RELS)
        entry = zipfile.ZipInfo("3D/3dmodel.model", time.localtime()[:6])
        entry.compress_type = zipfile.ZIP_DEFLATED
        with z.open(entry, "w", force_zip64=True) as f:
            f.write(('<?xml version="1.0" encoding="UTF-8"?>\n'
                     f'<model unit="millimeter" xml:lang="en-US" xmlns="{CORE_NS}" xmlns:cura="{CURA_NS}">\n'
                     f' <metadata name="Title">{_esc(title)}</metadata>\n'
                     f' <metadata name="Application">{_esc(app)}</metadata>\n'
                     f' <metadata name="Description">{_esc(note + " Suggested filaments: " + tip)}</metadata>\n'
                     ' <resources>\n  <basematerials id="1">\n').encode())
            for label, color, _, _ in styles:
                f.write(f'   <base name={quoteattr(label)} displaycolor="{color}FF"/>\n'.encode())
            f.write(b"  </basematerials>\n")
            for i, k in enumerate(names):
                label, _, slot, _ = styles[i]
                f.write((f'  <object id="{i + 2}" type="model" name={quoteattr(label)} pid="1" pindex="{i}">\n'
                         "   <metadatagroup>\n"
                         f'    <metadata name="cura:extruder_nr" preserve="1">{slot - 1}</metadata>\n'
                         '    <metadata name="cura:drop_to_buildplate" preserve="1">False</metadata>\n'
                         "   </metadatagroup>\n").encode())
                _write_mesh(f, parts[k])
                f.write(b"  </object>\n")
            f.write(f'  <object id="{whole}" type="model" name={quoteattr(title)}>\n   <components>\n'.encode())
            for i in range(len(names)):
                f.write(f'    <component objectid="{i + 2}"/>\n'.encode())
            f.write(b"   </components>\n  </object>\n </resources>\n <build>\n")
            f.write(f'  <item objectid="{whole}" transform="1 0 0 0 1 0 0 0 1 '
                    f'{_num(move[0])} {_num(move[1])} {_num(move[2])}"/>\n'.encode())
            f.write(b" </build>\n</model>\n")
        z.writestr("Metadata/model_settings.config", model_settings(title, names))
    return names


def save_objects_3mf(objects: list, path: str, title: str, app: str = "ribprint") -> None:
    """Separate objects side by side on the bed in one 3MF, unlike save_3mf, whose parts make one model.
    objects: [(name, (x, y) where its middle goes on the bed, [(part name, mesh, color, filament number), ...]), ...],
    each resting on z = 0. The same hints for slicers as save_3mf."""
    colors = list(dict.fromkeys((color, slot) for _, _, parts in objects for _, _, color, slot in parts))
    config, build, wholes = ['<?xml version="1.0" encoding="UTF-8"?>', "<config>"], [], []
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", RELS)
        entry = zipfile.ZipInfo("3D/3dmodel.model", time.localtime()[:6])
        entry.compress_type = zipfile.ZIP_DEFLATED
        with z.open(entry, "w", force_zip64=True) as f:
            f.write(('<?xml version="1.0" encoding="UTF-8"?>\n'
                     f'<model unit="millimeter" xml:lang="en-US" xmlns="{CORE_NS}" xmlns:cura="{CURA_NS}">\n'
                     f' <metadata name="Title">{_esc(title)}</metadata>\n'
                     f' <metadata name="Application">{_esc(app)}</metadata>\n'
                     ' <resources>\n  <basematerials id="1">\n'
                     + "".join(f'   <base name="Filament {slot}" displaycolor="{color}FF"/>\n' for color, slot in colors)
                     + "  </basematerials>\n").encode())
            number = 2
            for name, (x, y), parts in objects:
                first = number
                for label, mesh, color, slot in parts:
                    f.write((f'  <object id="{number}" type="model" name={quoteattr(label)} pid="1" '
                             f'pindex="{colors.index((color, slot))}">\n   <metadatagroup>\n'
                             f'    <metadata name="cura:extruder_nr" preserve="1">{slot - 1}</metadata>\n'
                             '    <metadata name="cura:drop_to_buildplate" preserve="1">False</metadata>\n'
                             "   </metadatagroup>\n").encode())
                    _write_mesh(f, mesh)
                    f.write(b"  </object>\n")
                    number += 1
                wholes.append(f'  <object id="{number}" type="model" name={quoteattr(name)}>\n   <components>\n'
                              + "".join(f'    <component objectid="{i}"/>\n' for i in range(first, number))
                              + "   </components>\n  </object>\n")
                lo = np.min([m.bounds[0] for _, m, _, _ in parts], axis=0)
                hi = np.max([m.bounds[1] for _, m, _, _ in parts], axis=0)
                build.append(f'  <item objectid="{number}" transform="1 0 0 0 1 0 0 0 1 {_num(x - (lo[0] + hi[0]) / 2)} '
                             f'{_num(y - (lo[1] + hi[1]) / 2)} {_num(-round(float(lo[2]), 4))}"/>\n')
                config += [f'  <object id="{number}">', f'    <metadata key="name" value={quoteattr(name)}/>',
                           '    <metadata key="extruder" value="1"/>']
                for i, (label, _, _, slot) in enumerate(parts, first):
                    config += [f'    <part id="{i}" subtype="normal_part">', f'      <metadata key="name" value={quoteattr(label)}/>',
                               f'      <metadata key="extruder" value="{slot}"/>', "    </part>"]
                config.append("  </object>")
                number += 1
            f.write(("".join(wholes) + " </resources>\n <build>\n" + "".join(build) + " </build>\n</model>\n").encode())
        z.writestr("Metadata/model_settings.config", "\n".join([*config, "</config>", ""]))
