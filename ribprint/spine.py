"""Finding the vertebrae, one by one, and the thin discs between them.

The bone step finds the whole spine as bone. Thick discs (most of the lower back)
come out as gaps in it and are found as discs. Thin discs do not: in the upper
back a healthy disc is only a few millimeters tall, and a disc worn or squashed
flat (after an injury, say) can be thinner still, so the bone above and below
blur together and the spine comes out as one solid column, with no sign of where
one vertebra ends and the next begins.

A thin disc still shows on the scan as a thin dark line across the vertebral
body, with the bright end plates of the two vertebrae just above and just below
it. Here that line is looked for in the vertebral bodies only, on a lightly
blurred copy of the scan:

  1. The middle of the spine is followed up the scan (it can curve: scoliosis,
     or a hunched upper back), and the vertebral body is outlined in each slice.
  2. Each spot is scored by how much darker it is than the brightest bone a few
     millimeters above it AND a few millimeters below it. Inside a vertebra
     (spongy bone, even when dark) there is no bright bone on both sides that
     close, so it scores low; a thin disc scores high.
  3. High-scoring spots that join up are judged as one line. It counts as a
     joint between two vertebrae only if it is clearly dark, thin, roughly flat
     (it may tilt), and runs across most of the vertebral body. Small dark
     spots (veins, marrow, noise) don't.
  4. Where a joint is found inside what was bone, its dark line becomes disc,
     shaped as one smooth pad, so the model shows the vertebrae apart.

Nothing is made up: a joint is only drawn where the scan shows its dark line. If
a disc is too thin for the scan to show, the two vertebrae stay joined in the
model, as the scan shows them, and the report says where the spine has an
unusually long stretch with no disc seen (and where two disc lines come
unusually close), so the slices can be checked there.
"""
from __future__ import annotations

import numpy as np

from . import pieces
from .segment import ndi      # scipy.ndimage on several cores
from .stopping import check

LOOK_MM = 5.0          # bright end plates are looked for this far above and below a spot
BLUR_MM = 1.5          # in-slice blur before scoring (the scan's own grain would score too)
SLAB_MM = 6.0          # the spine's middle is judged on a slab this wide, side to side
MIN_DARK_HU = 90.0     # a joint's line is on average at least this much darker than the end
                       #    plates on both sides of it (spongy bone and noise score ~0-60)
FAINT_DARK_HU = 75.0   # ...or this much, if its end plates stand out by FAINT_PLATE_HU: a disc thinner than a
FAINT_PLATE_HU = 60.0  #    slice blurs with them, and a band of dark marrow in a vertebra has none (~20 or less)
MAX_LINE_HU = 250.0    # ...and itself no brighter than this on average (disc, not bone), or than the middle
                       #    of this spine's own bone where that is denser: a thin line blurs with it
MIN_COVER = 0.6        # ...and runs across at least this share of the vertebral body
MAX_TILT_DEG = 40.0    # ...tilted no more than this from level
MAX_SPREAD_MM = 2.5    # ...and flat: its points lie this close to one tilted plane
PLATE_MM = 2.5        # a disc's end plates: the bone this close above and below it...
FAR_MM = (4.0, 8.0)    # ...is brighter than the bone this far off...
MIN_PLATE_HU = 25.0    # ...by at least this much (spongy bone around a dark band in a vertebra: ~0)
PLATE_SLICE_MM = 2.0   # end plates can only be told apart from the bone behind them on slices this
                       #    thin or thinner. On thicker slices thin discs are left to segment's
                       #    dark_disc_layers
SAME_JOINT_MM = 3.0    # lines closer than this (at the spine's middle) are the same joint
LEVEL_FILL = 0.3       # a disc fills this share of its upright box (as segment's disc_min_fill), or it leans
FAT_HU = (-150.0, 0.0) # fat is this dark (gas, in a worn disc, is far darker). A gap between two bones holds some...
FAT_SHARE = 0.05       # ...a disc none: a line, or a piece that needs end plates, with more than this is no disc
LEAN_PLATE_HU = 75.0   # ...and then its end plates stand out this much (real ones: about 90 or more)
SQUASHED_HU = 15.0     # marrow of a squashed vertebra is this much brighter than the discs beside it...
SQUASHED_SHARE = 1.25  # ...which are at most this many times a usual vertebra apart...
SQUASHED_MM = 30.0     # ...or this far, with too few others to compare with
SHORT_MM = 10.0        # two joints closer than this are worth a look (thinnest vertebrae, in the
                       #    neck, are about 12-15 mm from one disc to the next)
LONG_SHARE = 1.7       # a stretch this many times longer than the usual vertebra nearby, with no
                       #    disc seen, is worth a look too
TOP_SHARE = 2.5        # the same above the highest joint, where the last vertebra can be a tall one


def _body_outline(bone, discs, line, spacing):
    """Front and back (y) of the vertebral body in each slice (-1 where unknown),
    from a slab through the middle of the spine. Discs found as gaps count as body,
    and so do gaps up to a tall disc's height between bone above and below."""
    nz, ny, nx = bone.shape
    hw = max(1, int(round(SLAB_MM / spacing[2])))
    frac = np.zeros((nz, ny), np.float32)
    for z in range(nz):
        x = int(round(line[z, 1]))
        a, b = max(0, x - hw), min(nx, x + hw + 1)
        frac[z] = (bone[z, :, a:b] | discs[z, :, a:b]).mean(1)
    k = max(2, int(round(16.0 / spacing[0])))
    col = ndi.binary_closing(np.pad(frac >= 0.5, ((k, k), (0, 0))), np.ones((k, 1), bool))[k:-k]
    front = np.full(nz, -1)
    back = np.full(nz, -1)
    for z in range(nz):
        ly = int(round(line[z, 0]))
        if not 0 <= ly < ny:
            continue
        lab, n = ndi.label(col[z])
        L = lab[ly]
        if not L:       # the middle line fell in the spinal canal: take the run in front of it
            ahead = [i for i in range(1, n + 1) if np.flatnonzero(lab == i)[-1] < ly]
            L = ahead[-1] if ahead else 0
        if L:
            idx = np.flatnonzero(lab == L)
            front[z], back[z] = idx[0], idx[-1]
    known = front >= 0
    if known.sum() < 3:
        return front, back
    win = max(3, int(round(40.0 / spacing[0])) | 1)    # about two vertebrae: rides over a rib head or two
    zs = np.arange(nz)
    f = np.interp(zs, zs[known], front[known])
    b = np.interp(zs, zs[known], back[known])
    f = ndi.median_filter(f, win, mode="nearest")
    b = ndi.median_filter(b, win, mode="nearest")
    out_f = np.where(known, np.rint(f), -1).astype(int)
    out_b = np.where(known, np.rint(b), -1).astype(int)
    return out_f, out_b


def find_joints(hu, bone, discs, spacing, log=None, layers=None, lines=None):
    """The joints between vertebral bodies, from the bottom of the scan up. layers: the part of
    `discs` that was bone until its dark layer was seen (segment.dark_disc_layers).
    lines: a mask to mark the dark lines themselves in, voxel by voxel as the scan shows them,
    where `thin` is a smooth pad fitted to each.

    Returns (thin, marrow, joints, notes):
      thin    mask of disc tissue found at joints that had been taken for bone
              (for the caller to move from bone to discs)
      marrow  mask of 'discs' that are dark spongy bone in the middle of a vertebra,
              with no end plates around them (for the caller to give back to bone)
      joints  list of dicts: z_mm (height at the spine's middle, from the first
              slice), voxel (z, y, x at the spine's middle), tilt_deg, plane
              ([a, b, c]: z_mm = a + b*y_mm + c*x_mm, from the first voxel), and
              "seen": "disc" (a disc found as a gap) or "line" (a thin dark line,
              made into disc here)
      notes   plain-words places worth checking against the slices"""
    log = log or (lambda *a: None)
    thin = np.zeros_like(bone)
    if not bone.any():
        return thin, np.zeros_like(bone), [], []
    line = pieces.spine_line(bone | discs, spacing)
    if line is None:
        return thin, np.zeros_like(bone), [], []
    nz, ny, nx = bone.shape
    sz, sy, sx = spacing
    front, back = _body_outline(bone, discs, line, spacing)
    known = front >= 0
    if known.sum() < 3:
        return thin, np.zeros_like(bone), [], []
    # the box around the vertebral bodies (with room for scoliosis to the side)
    y0 = max(0, int(front[known].min()) - 3)
    y1 = min(ny, int(back[known].max()) + 4)
    xr = int(round(40.0 / sx))
    x0 = max(0, int(np.floor(line[:, 1].min())) - xr)
    x1 = min(nx, int(np.ceil(line[:, 1].max())) + xr + 1)
    box = (slice(0, nz), slice(y0, y1), slice(x0, x1))
    b3, d3 = bone[box], discs[box]
    k = max(2, int(round(16.0 / sz)))
    solid = ndi.binary_closing(np.pad(b3 | d3, ((k, k), (0, 0), (0, 0))), np.ones((k, 1, 1), bool))[k:-k]
    # the vertebral body in each slice: an oval a little wider than deep
    body = np.zeros(b3.shape, bool)
    yy = np.arange(y1 - y0, dtype=np.float32)[:, None]
    xx = np.arange(x1 - x0, dtype=np.float32)[None, :]
    for z in np.flatnonzero(known):
        half = (back[z] - front[z]) * sy / 2 - 1.5
        if half < 4.0:
            continue
        cy = (front[z] + back[z]) / 2 - y0
        cx = line[z, 1] - x0
        body[z] = ((yy - cy) * sy / half) ** 2 + ((xx - cx) * sx / (1.25 * half)) ** 2 <= 1.0
    body &= solid
    if not body.any():
        return thin, np.zeros_like(bone), [], []
    img = ndi.gaussian_filter(hu[box].astype(np.float32), [0, BLUR_MM / sy, BLUR_MM / sx])
    usual = float(np.median(img[body]))
    most = max(MAX_LINE_HU, usual)
    h = max(2, int(round(LOOK_MM / sz)))
    up = np.full(img.shape, -1e4, np.float32)
    down = np.full(img.shape, -1e4, np.float32)
    for i in range(1, h + 1):
        check()
        np.maximum(up[i:], img[:-i], out=up[i:])
        np.maximum(down[:-i], img[i:], out=down[:-i])
    dark = np.minimum(up, down) - img       # how much darker than the bone above AND below
    del up, down
    dark[~body] = 0
    # near the first and last slice a vertebra may be cut off by the edge of the scan, and
    # its spongy middle, between an end plate and the edge, would pass for a thin disc
    edge = h + max(1, int(round(LOOK_MM / sz)))
    dark[:edge] = 0
    dark[-edge:] = 0
    plates_seen = sz <= PLATE_SLICE_MM
    cand = ndi.binary_opening(dark >= MIN_DARK_HU / 2, np.ones((1, 2, 2), bool))
    lab, n = ndi.label(cand, np.ones((3, 3, 3), bool))
    area = body.sum((1, 2))
    found = []          # (z at the middle, plane coefficients, voxels, seen)
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        m = lab[sl] == i
        if m.sum() < 20:
            continue
        zz, yy_, xx_ = np.nonzero(m)
        zz = zz + sl[0].start
        yy_ = yy_ + sl[1].start
        xx_ = xx_ + sl[2].start
        foot = np.unique(yy_ * (x1 - x0) + xx_)
        zc = int(np.median(zz))
        cover = len(foot) / max(1, int(area[zc]))
        if cover < MIN_COVER:
            continue
        a = np.c_[np.ones(len(zz)), yy_ * sy, xx_ * sx]
        coef, *_ = np.linalg.lstsq(a, zz * sz, rcond=None)
        spread = float(np.std(zz * sz - a @ coef))
        tilt = float(np.degrees(np.arctan(np.hypot(coef[1], coef[2]))))
        mean_dark = float(dark[zz, yy_, xx_].mean())
        mean_hu = float(img[zz, yy_, xx_].mean())
        if (mean_dark < FAINT_DARK_HU or mean_hu > most or tilt > MAX_TILT_DEG or _has_fat(img[zz, yy_, xx_])
                or spread > MAX_SPREAD_MM):
            continue
        score = _end_plates(m, sl, img, body, spacing)
        # On thick slices most end plates can't be told apart: there a line only stands for a joint of
        # its own if they are clear, and else shows how far a disc found at the same place goes.
        clear = mean_dark >= MIN_DARK_HU and plates_seen
        if score is not None and score[1] >= (MIN_PLATE_HU if clear else FAINT_PLATE_HU):
            found.append((zz, yy_, xx_, coef, tilt))
        elif score is not None and score[1] >= MIN_PLATE_HU and not plates_seen and mean_dark >= MIN_DARK_HU:
            found.append((zz, yy_, xx_, coef, tilt, "part"))
        # (no end plates right against it: a dark band inside a vertebra)
    del lab, cand
    # discs found as gaps are joints too, if they are one: a real disc has the bright end
    # plates of two vertebrae right above and below it. Spongy bone can be dark enough in
    # the middle of a vertebra (fatty marrow, thinning bone) to pass for a disc, but has
    # only more spongy bone around it: that is given back to the bone.
    not_disc = np.zeros(b3.shape, bool)
    dlab, _ = ndi.label(d3, np.ones((3, 3, 3), bool))
    for i, sl in enumerate(ndi.find_objects(dlab), start=1):
        if sl is None:
            continue
        piece = dlab[sl] == i
        inb = piece & body[sl]
        zz, yy_, xx_ = np.nonzero(inb)
        if not len(zz):
            continue
        zz = zz + sl[0].start
        yy_ = yy_ + sl[1].start
        xx_ = xx_ + sl[2].start
        # (it already passed for a disc by its shape; here it only has to lie across the body)
        if len(np.unique(yy_ * (x1 - x0) + xx_)) < 0.15 * max(1, int(area[int(np.median(zz))])):
            continue
        score = _end_plates(piece, sl, img, body, spacing)
        # Only its darkness is checked: a disc that shows as a gap is never taken away for
        # want of clear end plates (dense bone, or a scan too soft to show them).
        # A dark layer inside bone never showed as a gap, so it needs them, like a thin line does:
        # a dark band across a vertebra has none.
        # A piece that only counts as flat along its own leaning plane (segment._flat_shape) has less
        # to show for itself, so it needs clear ones: the marrow of a squashed vertebra has weak ones,
        # and near the first and last slice, where they can't be judged, a gap between two arches passes.
        size, need = np.count_nonzero(piece), -np.inf
        if plates_seen and size < LEVEL_FILL * piece.size:
            need = LEAN_PLATE_HU
        elif plates_seen and layers is not None and 2 * np.count_nonzero(piece & layers[box][sl]) > size:
            need = MIN_PLATE_HU
        dull = (need == LEAN_PLATE_HU) if score is None else (score[0] < MIN_DARK_HU / 2 or score[1] < need)
        if dull or (need > 0 and _has_fat(img[sl][piece])):
            not_disc[sl] |= piece
            continue
        a = np.c_[np.ones(len(zz)), yy_ * sy, xx_ * sx]
        coef, *_ = np.linalg.lstsq(a, zz * sz, rcond=None)
        found.append((zz, yy_, xx_, coef, float(np.degrees(np.arctan(np.hypot(coef[1], coef[2])))), "disc"))
    del dlab

    def mid_z(coef, z):
        cy = ((front[z] + back[z]) / 2 - y0) * sy
        cx = (line[z, 1] - x0) * sx
        return float(coef[0] + coef[1] * cy + coef[2] * cx)

    joints = []
    for item in found:
        zz, yy_, xx_, coef, tilt = item[:5]
        seen = item[5] if len(item) > 5 else "line"
        zc = int(np.clip(np.median(zz), 0, nz - 1))
        zm = mid_z(coef, zc)
        joints.append({"z_mm": zm, "coef": coef, "tilt": tilt, "seen": seen, "vox": (zz, yy_, xx_)})
    joints.sort(key=lambda j: j["z_mm"])
    # one joint can show as a disc and as dark lines along its edges: keep one, and the lines with it
    merged = []
    rank = {"part": 0, "line": 1, "disc": 2}
    for j in joints:
        j["lines"] = [j["vox"]] if j["seen"] != "disc" else []
        if merged and j["z_mm"] - merged[-1]["z_mm"] < SAME_JOINT_MM:
            both = merged[-1]["lines"] + j["lines"]
            if rank[j["seen"]] > rank[merged[-1]["seen"]]:
                merged[-1] = j
            merged[-1]["lines"] = both
            continue
        merged.append(j)
    merged = [j for j in merged if j["seen"] != "part"]
    merged = _without_squashed(merged, img)
    # make the thin joints' dark lines into disc: one smooth pad, where the line is
    t3 = np.zeros(b3.shape, bool)
    out = []
    for j in merged:
        zz, yy_, xx_ = j["vox"]
        if j["seen"] == "line":
            t3 |= _pad(yy_, xx_, j["coef"], body, spacing)
        for at in j["lines"] if lines is not None else ():
            if j["seen"] == "line":
                lines[box][at] = True
            elif not plates_seen:       # on thick slices a disc can show as a patch of its line
                lines[box][at] = img[at] < usual        # (no brighter than this spine's bone usually is)
        zc = int(np.clip(round(j["z_mm"] / sz), 0, nz - 1))
        c = j["coef"]
        out.append({"z_mm": round(j["z_mm"], 1),
                    "voxel": [zc, int(round((front[zc] + back[zc]) / 2)), int(round(line[zc, 1]))],
                    "tilt_deg": round(j["tilt"], 1), "seen": j["seen"],
                    # the joint's plane, in mm from the scan's first voxel: z = a + b*y + c*x
                    "plane": [round(float(c[0] - c[1] * y0 * sy - c[2] * x0 * sx), 3),
                              round(float(c[1]), 5), round(float(c[2]), 5)]})
    t3 &= b3            # only bone becomes disc: found discs and the soft tissue around stay as they are
    thin[box] = t3
    marrow = np.zeros_like(bone)
    marrow[box] = not_disc
    notes = _check_spacing(out, (int(np.flatnonzero(known)[-1]) + 1) * sz)
    log(f"Found {len(out)} joints between vertebrae ({sum(j['seen'] == 'line' for j in out)} with discs too thin "
        f"to show as a gap: drawn from their dark line)")
    if not_disc.any():
        log(f"{ndi.label(not_disc, np.ones((3, 3, 3), bool))[1]} 'disc(s)' in the middle of a vertebra were dark "
            "spongy bone, not disc: given back to the bone")
    return thin, marrow, out, notes


def _without_squashed(joints, img):
    """Leave out dark lines that are the marrow of a vertebra squashed flat: it has end plates
    close above and below too. Told from a disc by two things together: it is clearly brighter
    than the discs on both sides of it, and without it those two are one vertebra apart."""
    out = list(joints)
    hu = {id(j): float(img[j["vox"]].mean()) for j in joints}
    for j in joints:
        i = next(k for k, o in enumerate(out) if o is j)
        if j["seen"] != "line" or not 0 < i < len(out) - 1:
            continue
        below, above = out[i - 1], out[i + 1]
        apart = above["z_mm"] - below["z_mm"]
        zs = [o["z_mm"] for o in out]
        usual = [b - a for k, (a, b) in enumerate(zip(zs, zs[1:])) if k not in (i - 1, i) and b - a >= SHORT_MM]
        most = SQUASHED_SHARE * float(np.median(usual)) if len(usual) >= 2 else SQUASHED_MM
        if apart <= most and hu[id(j)] >= max(hu[id(below)], hu[id(above)]) + SQUASHED_HU:
            out.pop(i)
    return out


def _has_fat(values):
    """Is more than FAT_SHARE of a dark layer as dark as fat? Then it is a gap between two bones.
    (Beside gas, the blurred edge of the gas is that dark too.)"""
    gas = float((values <= FAT_HU[0]).mean())
    return float((values < FAT_HU[1]).mean()) - gas > max(FAT_SHARE, 2 * gas)


def _end_plates(piece, sl, img, body, spacing):
    """Judge the bone just above and just below a dark layer (a found disc, or a dark
    line), column by column through the vertebral body. Returns (contrast, plates),
    medians in HU, or None where it can't be judged (too close to the scan's first
    or last slice, or too few columns):
      contrast  how much darker the layer is than the brightest bone within LOOK_MM
                above its top and below its bottom
      plates    how much brighter the bone right against the layer (PLATE_MM) is than
                the bone a little farther off (FAR_MM), on its dimmer side. A disc lies
                between the hard, bright end plates of two vertebrae; a dark band inside
                a vertebra has only more spongy bone around it, as bright near as far."""
    sz = spacing[0]
    z0 = sl[0].start
    nz = img.shape[0]
    near_n = max(1, int(np.ceil(PLATE_MM / sz)))
    far_a, far_b = max(near_n + 1, int(round(FAR_MM[0] / sz))), max(near_n + 2, int(round(FAR_MM[1] / sz)) + 1)
    look = max(2, int(round(LOOK_MM / sz)))
    reach = max(look, far_b)
    inb = piece & body[sl]
    ys, xs = np.nonzero(inb.any(0))
    con, pl = [], []
    for y, x in zip(ys, xs):
        check()
        zs = np.flatnonzero(piece[:, y, x]) + z0
        bot, top = int(zs.min()), int(zs.max())
        if bot - reach < 0 or top + reach >= nz:
            continue
        col = img[:, y + sl[1].start, x + sl[2].start]
        up, down = col[top + 1:top + 1 + reach], col[bot - reach:bot][::-1]
        con.append(min(up[:look].max(), down[:look].max()) - col[bot:top + 1].mean())
        pl.append(min(up[:near_n].max() - np.median(up[far_a:far_b]),
                      down[:near_n].max() - np.median(down[far_a:far_b])))
    if len(con) < 10:
        return None
    return float(np.median(con)), float(np.median(pl))


def _pad(yy, xx, coef, body, spacing):
    """A smooth pad where a thin dark line is: its outline (seen from above, with
    small holes and nicks closed) by its own thickness, along its tilted plane."""
    sz, sy, sx = spacing
    shape = body.shape
    foot = np.zeros(shape[1:], bool)
    foot[yy, xx] = True
    r = max(1, int(round(2.0 / min(sy, sx))))
    disk = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r
    foot = ndi.binary_closing(np.pad(foot, r + 1), disk)[r + 1:-(r + 1), r + 1:-(r + 1)]
    foot = ndi.binary_fill_holes(foot)
    # thickness: the line's own, column by column (typical value), at least one slice
    cols = np.bincount(yy * shape[2] + xx)
    cols = cols[cols > 0]
    half = max(0.5, float(np.median(cols)) / 2) * sz
    out = np.zeros(shape, bool)
    fy, fx = np.nonzero(foot)
    zc = coef[0] + coef[1] * fy * sy + coef[2] * fx * sx
    lo = np.clip(np.ceil((zc - half) / sz - 0.5).astype(int), 0, shape[0] - 1)
    hi = np.clip(np.floor((zc + half) / sz - 0.5).astype(int), 0, shape[0] - 1)
    hi = np.maximum(hi, lo)
    for k in range(int((hi - lo).max()) + 1):
        z = lo + k
        ok = z <= hi
        out[z[ok], fy[ok], fx[ok]] = True
    return out & body


def _check_spacing(joints, top_mm=None):
    """Places worth a look: two joints unusually close together, or a long stretch
    of spine with no disc seen (a disc too thin for the scan to show, or vertebrae
    that are joined). Judged against the vertebrae nearby, so it suits any spine.
    top_mm: how high the spine goes on in the scan. (Below the lowest joint is the sacrum, one block in anyone.)"""
    notes = []
    if len(joints) < 2:
        return notes
    zs = np.array([j["z_mm"] for j in joints])
    gaps = np.diff(zs)
    for i, g in enumerate(gaps):
        lo, hi = zs[i], zs[i + 1]
        if g < SHORT_MM:
            notes.append({"what": "close_joints", "from_mm": round(float(lo), 1), "to_mm": round(float(hi), 1),
                          "text": f"Two disc lines only {g:.0f} mm apart, {lo:.0f}-{hi:.0f} mm from the bottom of "
                                  "the scan: check the slices there"})
            continue
        near = np.r_[gaps[max(0, i - 3):i], gaps[i + 1:i + 4]]
        near = near[near >= SHORT_MM]
        if len(near) >= 2 and g > LONG_SHARE * float(np.median(near)):
            notes.append({"what": "no_disc_seen", "from_mm": round(float(lo), 1), "to_mm": round(float(hi), 1),
                          "text": f"No disc seen for {g:.0f} mm, {lo:.0f}-{hi:.0f} mm from the bottom of the scan "
                                  "(longer than the vertebrae nearby). A disc there may be too thin for this scan "
                                  "to show, or two vertebrae may be joined; the model shows them joined, as the "
                                  "scan does. Check the slices there"})
    near = gaps[-4:][gaps[-4:] >= SHORT_MM]
    if top_mm is not None and len(near) >= 2 and top_mm - zs[-1] > TOP_SHARE * float(np.median(near)):
        notes.append({"what": "no_disc_seen", "from_mm": round(float(zs[-1]), 1), "to_mm": round(float(top_mm), 1),
                      "text": f"No disc seen in the top {top_mm - zs[-1]:.0f} mm of the spine, from {zs[-1]:.0f} mm above "
                              "the bottom of the scan. The discs there may be too thin for this scan to show, so the "
                              "model shows those vertebrae joined. Check the slices there"})
    return notes
