"""A more lifelike fake chest CT, shaped like a normal adult rib cage.

Compared with make_phantom.py (a simple cylinder cage used by the unit tests):
- ribs start at the spine, sweep back, then curve forward and DOWN, are flat
  (about 12 mm tall, 6 mm thick) with a thin hard shell, and get wider down to rib 8;
- costal cartilage: ribs 1-7 run to the breastbone (lower ones angling up), ribs 8-10
  join the cartilage above to form the costal margin, ribs 11-12 have small caps;
- breastbone with manubrium, body and a cartilage xiphoid;
- spine T1-L3 with vertebral bodies, discs, spinal canal, arches, spinous and
  transverse processes, a normal thoracic curve and optional scoliosis;
- lungs with a domed diaphragm, a fat layer under the skin, CT blur and grainy noise;
- calcium: flecks inside cartilage of ribs 5-7, one fused to a rib 7 tip, one in a disc.

build(real_problems=True) adds what made a real thin-slice scan hard to read:
- the breastbone and the front ends of ribs 2-10 have a wall one pixel thick around
  fatty (dark) marrow, so a blur makes them look like cartilage, not bone;
- costal cartilage is faint (about 100 HU next to muscle at about 38), and thicker, as in
  most adults; the lower cartilage is one joined piece: cartilages 5-7 touch each other
  and both 7th ones meet the xiphoid;
- the liver (about 58 HU) sits right behind the lower cartilage, and the ribs sit in
  muscle (the chest wall), with the lung a few mm inside;
- darker vertebral marrow (about 135 HU), and bony rims at the sides and front of each
  disc that close the disc off in front-on (coronal) slices.

build(thin_problems=True) adds, on top of that, what a real thin-slice scan still got
wrong after those fixes:
- the last 12 mm of each front rib end has a fainter wall (about 150 HU) around fatty
  marrow, with no wall at all at the very end where the rib meets its cartilage: a
  hollow cup facing the cartilage;
- the right 4th cartilage is only 5 mm thick, so a strong blur spreads it into the
  muscle around it and it never looks as bright as cartilage there.

build(shoulders=True) adds what a model of the rib cage should leave out:
- shoulder blades: curved plates behind the ribs, about 2 cm out from them, from rib 2
  to rib 7, each with a thick outer edge; the left one touches rib 5 through a thin
  bony link (as blurred scans show);
- collar bones from the top corners of the breastbone (joined to it by a thin link, as
  at a joint) out to the shoulder blades, joined to them at the shoulder;
- the lungs stay inside the ribs (they bulge out between the back ribs otherwise);
- contrast dye: two bright blobs in the belly, each in a rim of bowel wall as bright
  as cartilage.

Coordinates in mm, LPS: x = patient left, y = posterior, z = up.
Labels in the truth volume: 1 rib, 2 cartilage, 3 spine/sternum, 4 disc, 5 calcium;
with thin_problems also 6 the thin cartilage and 7 the marrow inside the hollow rib
ends (so 6 counts as cartilage and 7 as rib); with shoulders also 8 shoulder blades
and collar bones, and 9 the dye; with contrast also 10 the dye-filled blood.

build(fatty_marrow=True) makes the marrow of the lowest four vertebral bodies dark and
fatty (about 30 HU), sealed in by each body's wall: hollows the hole rules leave open.

build(contrast=True) adds IV contrast dye in the blood, as for a scan looking for clots
in the lungs: the heart's two chambers and the aorta are as bright as bone (380 HU),
the heart's muscle wall as bright as cartilage, and the aorta runs down the left front
of the spine lying against the vertebral bodies.
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

NX, NY, NZ = 300, 250, 140
SX, SY, SZ = 1.1, 1.1, 2.5
Z_T1 = 330.0            # height of the first rib's head
LEVEL = 24.0            # one thoracic vertebra + disc


def _idx(p):
    return np.array([p[2] / SZ, p[1] / SY + NY / 2, p[0] / SX + NX / 2])


def paint_balls(mask, pts, r):
    """Mark every voxel within r mm of any point (N,3 in x,y,z mm)."""
    rz, ry, rx = int(np.ceil(r / SZ)) + 1, int(np.ceil(r / SY)) + 1, int(np.ceil(r / SX)) + 1
    for p in pts:
        iz, iy, ix = np.round(_idx(p)).astype(int)
        z0, z1 = max(iz - rz, 0), min(iz + rz + 1, NZ)
        y0, y1 = max(iy - ry, 0), min(iy + ry + 1, NY)
        x0, x1 = max(ix - rx, 0), min(ix + rx + 1, NX)
        if z0 >= z1 or y0 >= y1 or x0 >= x1:
            continue
        Z, Y, X = np.meshgrid(np.arange(z0, z1) * SZ, (np.arange(y0, y1) - NY / 2) * SY,
                              (np.arange(x0, x1) - NX / 2) * SX, indexing="ij")
        mask[z0:z1, y0:y1, x0:x1] |= (X - p[0]) ** 2 + (Y - p[1]) ** 2 + (Z - p[2]) ** 2 <= r * r


def resample(path, step=1.0):
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.arange(0, s[-1], step)
    return np.stack([np.interp(t, s, path[:, k]) for k in range(3)], 1)


def paint_flat_tube(mask, path, thick, tall):
    """A tube with a flat cross-section: `thick` across, `tall` in the up-down
    direction, made of overlapping balls stacked along the local vertical."""
    pts = resample(path, 0.8)
    tang = np.gradient(pts, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
    up = np.array([0, 0, 1.0])[None] - (tang[:, 2:3]) * tang
    up /= np.linalg.norm(up, axis=1, keepdims=True) + 1e-9
    r = thick / 2
    n = max(1, int(np.ceil((tall - thick) / r)))
    for k in range(n + 1):
        off = -(tall - thick) / 2 + k * (tall - thick) / max(n, 1) if tall > thick else 0.0
        paint_balls(mask, pts + off * up, r)


def bezier(p0, p1, p2, n=60):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def spine_x(z, scoliosis_mm):
    zmin, zmax = 0.0, Z_T1 + 10
    return scoliosis_mm * np.sin(np.pi * (z - zmin) / (zmax - zmin)) * np.sin(2 * np.pi * (z - zmin) / (zmax - zmin) + 0.6)


def spine_y(z):
    # thoracic kyphosis: the middle of the thoracic spine sits further back
    return 38 + 8 * np.sin(np.pi * np.clip((z - 60) / (Z_T1 - 60), 0, 1))


A = [60, 85, 104, 117, 126, 132, 136, 138, 137, 133, 126, 116]      # half-width of each rib (mm)
B = [50, 64, 74, 81, 85, 88, 90, 90, 89, 87, 84, 82]                # front-back reach
PHI_END = [0.86, 0.83, 0.80, 0.78, 0.76, 0.74, 0.72, 0.68, 0.64, 0.60, 0.52, 0.42]  # x pi
DROP = [25, 45, 58, 68, 76, 82, 88, 92, 92, 88, 70, 55]             # how far each rib falls front-to-back
CART_UP = [0, 2, 6, 10, 16, 24, 34]                                 # cartilage rise to the breastbone
YC = -10.0


def rib_path(i, side, scol):
    """Bone part of rib i (1-12), side +1 = left, -1 = right. Returns (N,3)."""
    a, b = A[i - 1], B[i - 1]
    zh = Z_T1 - (i - 1) * LEVEL
    xs, ys = spine_x(zh, scol), spine_y(zh)
    phi0 = np.arcsin(min(40.0 / a, 0.95))
    phi1 = PHI_END[i - 1] * np.pi
    phi = np.linspace(phi0, phi1, 400)
    u = (phi - phi0) / (np.pi - phi0)
    x = side * a * np.sin(phi) + xs * (1 - u)
    y = YC + b * np.cos(phi)
    z = zh + 6 * np.sin(np.clip(u * 4, 0, np.pi)) - DROP[i - 1] * u ** 1.3
    body = np.stack([x, y, z], 1)
    head = np.array([[xs + side * 16, ys + 4, zh], [xs + side * 28, ys + 14, zh + 2]])
    return np.vstack([head, bezier(head[-1], np.array([body[0, 0], ys + 26, zh + 3]), body[0], 20), body])


def sternum_y(z):
    lv = np.clip((Z_T1 - z) / LEVEL, 0, 9)
    k = np.clip(np.round(lv).astype(int), 0, 11)
    return YC - np.array(B)[k] - 4


THIN_CART = (4, -1)     # thin_problems: the right 4th cartilage is thin...
THIN_SIZE = (5, 8)      # ...this thick and tall (mm)


def build(seed=0, noise_sd=25.0, scoliosis_mm=0.0, calcium=True, return_truth=False,
          real_problems=False, thin_problems=False, shoulders=False, contrast=False, fatty_marrow=False):
    rng = np.random.default_rng(seed)
    hard = real_problems or thin_problems
    z = np.arange(NZ) * SZ
    y = (np.arange(NY) - NY / 2) * SY
    x = (np.arange(NX) - NX / 2) * SX
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    vol = np.full((NZ, NY, NX), -1000.0, np.float32)
    truth = np.zeros(vol.shape, np.uint8)

    # body: skin, fat layer, muscle/organs
    body = (X / 165) ** 2 + (Y / 124) ** 2 <= 1
    inner = (X / 152) ** 2 + (Y / 113) ** 2 <= 1
    vol[body] = -90
    vol[inner] = 38 if hard else 50
    # lungs with a domed diaphragm (higher at the front)
    z_dia = (Z_T1 - 9 * LEVEL) + 25 + 0.35 * (-Y) + 0.004 * X ** 2
    for sx in (-1, 1):
        if shoulders:
            # the top of each lung is a dome that rises a little above the first rib,
            # inside its ring (the ribs then sit right on the lungs all the way up)
            t = np.clip((Z - (Z_T1 - 40)) / 58.0, 0, 1)
            k = np.sqrt(np.maximum(1 - t ** 2, 1e-6))
            lung = (((X - sx * (72 - 30 * t)) / (58 * k)) ** 2 + ((Y + 2) / (78 * k)) ** 2 <= 1) & (Z > z_dia)
        else:
            lung = (((X - sx * 72) / 58) ** 2 + ((Y + 2) / 78) ** 2 <= 1) & (Z < Z_T1 - 5) & (Z > z_dia)
        vol[lung & inner] = -850
    blood = np.zeros(vol.shape, bool)
    if contrast:
        # the heart between the lungs: a muscle wall as bright as cartilage around two
        # chambers of dye-filled blood as bright as bone
        hz = Z_T1 - 165
        heart = ((X - 12) / 50) ** 2 + ((Y + 38) / 42) ** 2 + ((Z - hz) / 48) ** 2 <= 1
        vol[heart & inner] = 95
        for cx in (-8, 30):
            blood |= ((X - cx) / 20) ** 2 + ((Y + 36) / 30) ** 2 + ((Z - hz) / 38) ** 2 <= 1
        # the aorta: up out of the heart, over the top and down the left front of the spine,
        # lying against the vertebral bodies (its wall fades into them on a scan)
        down = []
        for zz in np.arange(Z_T1 - 75, 10, -2.0):
            xs, ys = spine_x(zz, scoliosis_mm), spine_y(zz)
            down.append([xs + 0.6 * 27, ys - 0.8 * 25, zz])
        down = np.array(down)
        arch = bezier(np.array([10.0, -45.0, hz + 30]), np.array([8.0, -20.0, Z_T1 - 20]), down[0], 40)
        paint_balls(blood, resample(np.vstack([arch, down]), 1.0), 11.0)
        blood &= inner
    if hard:
        # the liver fills the right upper belly, under the dome, right behind the lower cartilage
        vol[inner & (Z < z_dia - 2) & (X < 50) & (Y < 70)] = 58
    # scanner table
    vol[(Y > 128) & (Y < 135) & (np.abs(X) < 165)] = 250

    bone = np.zeros(vol.shape, bool)       # bone shapes (cortex/marrow assigned later)
    spine = np.zeros(vol.shape, bool)
    discs = np.zeros(vol.shape, bool)
    cart = np.zeros(vol.shape, bool)
    canal = np.zeros(vol.shape, bool)
    rims = np.zeros(vol.shape, bool)     # bony rims at the disc edges (real_problems only)
    fat_vb = np.zeros(vol.shape, bool)   # vertebral bodies with fatty marrow (fatty_marrow only)

    # spine T1-L3, level by level
    for lev in range(15):
        zc = Z_T1 - lev * LEVEL - 2 if lev < 12 else Z_T1 - 11 * LEVEL - 2 - (lev - 11) * 34
        hgt = 19 if lev < 12 else 26
        dz = 5 if lev < 12 else 8
        rad = 14 + 6 * min(lev, 11) / 11 + (3 if lev >= 12 else 0)
        xs, ys = spine_x(zc, scoliosis_mm), spine_y(zc)
        slab = np.abs(Z - zc) <= hgt / 2
        vb = slab & ((X - xs) ** 2 + ((Y - ys) / 0.85) ** 2 <= rad ** 2)
        spine |= vb
        if lev >= 11:
            fat_vb |= vb
        ring = slab & ((X - xs) ** 2 + (Y - (ys + rad + 9)) ** 2 <= 13 ** 2)
        hole = slab & ((X - xs) ** 2 + (Y - (ys + rad + 9)) ** 2 <= 8 ** 2)
        spine |= ring & ~hole
        canal |= hole
        sp_ = (np.abs(Z - (zc - 4)) <= 5) & (np.abs(X - xs) <= 3.5) & (Y > ys + rad + 18) & (Y < ys + rad + 42)
        spine |= sp_
        if lev < 12:
            tp = (np.abs(Z - zc) <= 5) & (np.abs(Y - (ys + rad + 10)) <= 5) & (np.abs(X - xs) <= 38)
            spine |= tp
        dsk = (np.abs(Z - (zc - hgt / 2 - dz / 2)) <= dz / 2) & ((X - xs) ** 2 + ((Y - ys) / 0.85) ** 2 <= rad ** 2)
        if hard and lev < 12:
            # a rim of bone at the sides and front of the disc (open at the back)
            edge = dsk & ((X - xs) ** 2 + ((Y - ys) / 0.85) ** 2 > (rad - 1.8) ** 2) & (Y < ys + 0.5 * rad)
            rims |= edge
            dsk &= ~edge
        discs |= dsk

    # ribs and cartilage
    rib_paths, cart_paths = {}, {}
    rib_end = np.zeros(vol.shape, bool)  # thin-walled front rib ends (real_problems only)
    for i in range(1, 13):
        for side in (-1, 1):
            p = rib_path(i, side, scoliosis_mm)
            rib_paths[(i, side)] = p
            thick, tall = (6, 12) if 2 <= i <= 10 else ((7, 9) if i == 1 else (5, 8))
            paint_flat_tube(bone, p, thick, tall)
            if hard and 2 <= i <= 10:
                s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
                paint_flat_tube(rib_end, p[s >= s[-1] - 35], thick + 1, tall + 1)
    for i in range(1, 13):
        for side in (-1, 1):
            p = rib_paths[(i, side)]
            end = p[-1]
            if i <= 7:
                st_z = end[2] + CART_UP[i - 1]
                st = np.array([side * (16 if i > 1 else 22), sternum_y(st_z) + 3, st_z])
                mid = np.array([(end[0] + st[0]) / 2 + side * 10, (end[1] + st[1]) / 2 - 6, (end[2] + st[2]) / 2 + 2])
                c = bezier(end, mid, st)
                if thin_problems and (i, side) == THIN_CART:
                    paint_flat_tube(cart, c, *THIN_SIZE)
                else:
                    paint_flat_tube(cart, c, *((9, 14) if hard and i > 1 else (7, 10 if i > 2 else 9)))
            elif i <= 10:
                above = cart_paths[(i - 1, side)]
                tgt = above[int(len(above) * 0.55)] - np.array([0, 0, 5])
                mid = np.array([(end[0] + tgt[0]) / 2 + side * 6, (end[1] + tgt[1]) / 2 - 8, (end[2] + tgt[2]) / 2 - 4])
                c = bezier(end, mid, tgt)
                paint_flat_tube(cart, c, *((7, 11) if hard else (6, 8)))
            else:
                d = p[-1] - p[-8]
                c = np.stack([end, end + 12 * d / np.linalg.norm(d)])
                paint_flat_tube(cart, c, 4.5, 6)
            cart_paths[(i, side)] = c
    if hard:
        for side in (-1, 1):
            for i in (5, 6):      # joints between neighboring cartilages
                a, b = cart_paths[(i, side)], cart_paths[(i + 1, side)]
                paint_flat_tube(cart, np.stack([a[int(len(a) * 0.7)], b[int(len(b) * 0.7)]]), 6, 7)
            e = cart_paths[(7, side)][-1]       # both 7th cartilages reach the xiphoid
            paint_flat_tube(cart, np.stack([e, np.array([side * 2.0, e[1] + 1, e[2] - 3])]), 6, 7)
    if thin_problems:
        tips = [rib_paths[(i, side)][-1] for i in range(2, 11) for side in (-1, 1)]
        last = np.zeros(vol.shape, bool)       # the last 12 mm of the front rib ends
        paint_balls(last, tips, 12.0)
        last &= rib_end & bone
        cap = np.zeros(vol.shape, bool)        # the very end of each rib
        paint_balls(cap, tips, 4.0)
        # cartilage plugs the end of its rib; it does not sheathe the rib's sides
        cart &= ~(ndi.binary_dilation(last, structure=np.ones((1, 3, 3), bool), iterations=2) & ~cap)
        thin_c = np.zeros(vol.shape, bool)
        paint_flat_tube(thin_c, cart_paths[THIN_CART], *THIN_SIZE)
        thin_c &= cart
    # sternum: manubrium, body, cartilage xiphoid
    st = np.zeros(vol.shape, bool)
    z_top = Z_T1 + 4
    z_man = Z_T1 - 1.3 * LEVEL
    z_body = Z_T1 - 6.3 * LEVEL
    ys_ = sternum_y(Z)
    in_t = np.abs(Y - ys_) <= 6
    st |= in_t & (Z <= z_top) & (Z > z_man) & (np.abs(X) <= 26 - 8 * (z_top - Z) / (z_top - z_man))
    st |= in_t & (Z <= z_man) & (Z > z_body) & (np.abs(X) <= 15)
    xiph = (np.abs(Y - ys_ - 2) <= 3.5) & (Z <= z_body) & (Z > z_body - 32) & (np.abs(X) <= 9 - 5 * (z_body - Z) / 32)

    girdle = np.zeros(vol.shape, bool)
    dye = np.zeros(vol.shape, bool)
    if shoulders:
        # shoulder blades: a shell 20-26 mm outside an ellipse that follows ribs 4-7 at the back
        re_ = np.sqrt((X / 128.0) ** 2 + ((Y + 10) / 86.0) ** 2)
        blade = (re_ >= 1.23) & (re_ <= 1.30) & (Y > 5) & (np.abs(X) >= 55) & (np.abs(X) <= 125)
        blade &= (Z <= Z_T1 - 30) & (Z >= Z_T1 - 150 + 0.5 * (np.abs(X) - 55))
        girdle |= blade
        for side in (-1, 1):
            # thick outer edge, the shoulder end, and the collar bone back to the breastbone
            edge = np.array([[side * 122.0, 30.0 + 8, Z_T1 - 30], [side * 112.0, 50.0, Z_T1 - 100]])
            paint_flat_tube(girdle, resample(edge, 1.0), 10, 10)
            top = np.array([side * 120.0, 34.0, Z_T1 - 32])
            tip = np.array([side * 134.0, 22.0, Z_T1 + 10])
            paint_flat_tube(girdle, resample(np.stack([top, tip]), 1.0), 12, 12)
            # the collar bone stops 3 mm short of the breastbone, joined by a thin link (the joint)
            near_st = np.array([side * 35.0, sternum_y(Z_T1 - 2.0) + 2, Z_T1 - 2.0])
            mid = np.array([side * 85.0, -62.0, Z_T1 + 8])
            paint_flat_tube(girdle, bezier(near_st, mid, tip), 14, 14)
            paint_flat_tube(girdle, resample(np.stack([near_st, near_st - np.array([side * 14.0, 0, 0])]), 0.5), 4, 4)
        # the left blade touches rib 5 through a thin bony link
        r5 = rib_path(5, 1, scoliosis_mm)
        k = int(np.argmin(np.abs(r5[:, 0] - 75.0) + 1000 * (r5[:, 1] < 0)))
        link_end = r5[k] + np.array([0, 4.0, 0])
        out_pt = link_end + np.array([0.0, 22.0, 0.0])
        paint_flat_tube(girdle, resample(np.stack([link_end, out_pt]), 0.5), 4, 4)
        # contrast dye in the bowel: bright blobs deep in the belly, away from the bones
        paint_balls(dye, [[30.0, -25.0, 62.0], [36.0, -18.0, 70.0]], 7.0)
        paint_balls(dye, [[55.0, 15.0, 40.0]], 6.0)

    if shoulders:
        from skimage.morphology import convex_hull_image
        cage = bone | spine | st
        inside = np.zeros(vol.shape, bool)
        win = int(round(15 / SZ))          # the ribs within 15 mm up or down outline the cage here
        for k in range(NZ):
            near_k = cage[max(0, k - win):k + win + 1].any(axis=0)
            if near_k.sum() > 20:
                inside[k] = ndi.binary_erosion(convex_hull_image(near_k), iterations=4)
        vol[(vol < -500) & inner & ~inside] = 38 if hard else 50
    if hard:
        # Ribs sit in the chest wall, with muscle between and around them; the lung
        # starts a few mm inside. (Without this, the lungs above run right up to the ribs.)
        near = ndi.distance_transform_edt(~(bone | cart | st), sampling=(SZ, SY, SX)) <= 6
        vol[near & inner & (vol < -500)] = 38
    # assign tissue values: hard shell (cortex) around spongy bone
    allbone = bone | spine | st | girdle
    shell = allbone & ~ndi.binary_erosion(allbone, structure=np.ones((1, 3, 3), bool))
    shell |= allbone & ~ndi.binary_erosion(allbone, structure=np.ones((3, 1, 1), bool))
    vol[discs & ~allbone] = 95 if hard else 85
    vol[canal] = 15
    vol[(cart | xiph) & ~allbone] = 100 if hard else 125
    vol[allbone] = 210
    vol[spine & ~shell] = 135 if hard else 160   # spongy vertebral bodies are less dense
    vol[shell] = 620
    if hard:
        thin = (st | (rib_end & bone)) & ~spine
        vol[thin & ~shell] = 15            # fatty marrow...
        vol[thin & shell] = 330            # ...inside a wall one pixel thick
        vol[rims & ~allbone] = 300
    if fatty_marrow:
        # dark fatty marrow (about 30 HU) in the lowest four vertebral bodies, as in many
        # older people: sealed in by the body's own wall, too dark for the hole rules
        vol[fat_vb & ~shell] = 30
    if thin_problems:
        vol[thin_c & ~allbone] = 110       # the thin cartilage (as bright as the real one: 80-120 HU)
        vol[last & ~shell] = -20           # fatty marrow...
        vol[last & shell] = 150            # ...in a fainter wall...
        vol[last & shell & cap] = 100      # ...with no wall at the very end: a hollow cup
    if contrast:
        vol[blood & ~allbone] = 380        # dye-filled blood
        truth[blood & ~allbone] = 10
    if shoulders:
        wall = ndi.binary_dilation(dye, structure=np.ones((3, 3, 3), bool), iterations=2) & ~dye & ~allbone
        vol[wall] = 115                    # bowel wall, as bright as cartilage
        vol[dye] = 330
    truth[cart | xiph] = 2
    truth[discs & ~allbone] = 4
    truth[spine | st | (rims & ~allbone)] = 3
    truth[girdle & ~(bone | spine | st)] = 8
    truth[dye] = 9
    truth[bone] = 1
    if thin_problems:
        truth[thin_c & (truth == 2)] = 6
        truth[rib_end & bone & ~shell & ~spine] = 7

    if calcium:
        flecks = np.zeros(vol.shape, bool)
        for i in (5, 6, 7):
            for side in (-1, 1):
                c = cart_paths[(i, side)]
                paint_balls(flecks, c[int(len(c) * (0.35 + 0.1 * (i - 5))):][:1], 2.4)
        fused = np.zeros(vol.shape, bool)
        paint_flat_tube(fused, cart_paths[(7, 1)][:14], 5, 7)          # calcium growing from rib 7 tip
        dc = np.zeros(vol.shape, bool)
        zc = Z_T1 - 8 * LEVEL - 2 - 19 / 2 - 2.5
        paint_balls(dc, [[spine_x(zc, scoliosis_mm), spine_y(zc) - 15, zc]], 3.0)
        for m, hu in ((flecks, 430), (fused, 480), (dc, 400)):
            vol[m] = hu
            truth[m] = 5

    vol = ndi.gaussian_filter(vol, [0.6 / SZ, 0.6 / SY, 0.6 / SX])     # scanner blur
    noise = ndi.gaussian_filter(rng.normal(0, 1, vol.shape).astype(np.float32), 0.8)
    vol += noise * (noise_sd / noise.std())
    return (vol, truth) if return_truth else vol


def write_dicom(vol, out, name="DOE^JANE"):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid, CTImageStorage
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    for k in range(vol.shape[0]):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
        ds.Modality, ds.SeriesDescription = "CT", "LIFELIKE PHANTOM CHEST"
        ds.PatientName, ds.PatientID, ds.PatientBirthDate = name, "FAKE12345", "19800101"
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
        ds.save_as(out / f"IM{(k * 37) % vol.shape[0]:04d}", enforce_file_format=True)


if __name__ == "__main__":
    scol = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    write_dicom(build(scoliosis_mm=scol), sys.argv[1])
    print("lifelike phantom written to", sys.argv[1])
