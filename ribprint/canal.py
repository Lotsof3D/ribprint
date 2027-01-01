"""The space inside the bony spinal canal, filled from wall to wall as a part of its own.

It is never called the spinal cord: a CT can't tell the cord from the fluid, nerves and fat
round it. What the scan does show is the bone round that space, and the space is held to it:

  1. Look for spots that may be the canal (_spots): empty, with bone nearly all round, a broad
     block of bone in front and only a narrow one behind. That is a vertebra seen from above. The
     marrow of a hollow bone is brighter inside than fluid, nerves and fat are.
  2. Of all ways up through those spots take the one with the most to show for it (_chain), and
     keep what lies on one smooth line (_line). A spine bends slowly: a nerve hole of the
     sacrum, or the marrow of a hip, lies off to the side of it.
  3. Follow the walls along that line (_follow): measure in every slice how far the bone is in
     every direction (_rays). Where it is seen on all sides, there is a ring. Between two rings,
     where the nerves leave or an arch is missing, the walls run on from one to the other (_walls).
  4. In the sacrum the wall in front is often too thin for the bone search, and behind it lies
     soft marrow that looks like more of the canal. The roof is thick, though, and the canal lies
     right in front of it. So there the front wall is looked for in the scan's own brightness,
     from the roof forward (_profile, _fronts), and where neither shows the canal ends (_lost).
  5. Where the path leads through a wall or runs in marrow, it isn't in the canal (_blocked, _marrow).
     Of the pieces that are left, the one with the most to show for it is the canal (_ends). But where the
     canal goes straight on past a wall, that was no wall: grain, or streaks of metal.
  6. Ask whether it is a spine at all (_is_spine). A thigh bone or a hip can look like a canal too.
  7. Fill the stretches held by rings, and up to the end of the scan where that comes before the next ring
     (_settled). Every other stretch with vertebrae round it (_carry_on) stays open and is named in
     info["missing"]: filling a wrong space is worse than leaving one open.

All this is done twice. The bone search's own fixes now and then take the canal for marrow, in scans of the
neck most of all, and fill it with bone. So the first look is only at bone the scan shows. What fills up the
canal found then is no bone (_plugs), and the second look is at all the rest.

All lengths are for an adult. They are scaled by the size of the canal found (`size`), so that
a child's spine is judged by its own measure.
"""
import itertools

import numpy as np

from .stopping import check, ndi

ANGLES = np.arange(120) * (2 * np.pi / 120)     # every 3 degrees: 0 left, 30 back, 60 right, 90 front
FRONT, BACK, RIGHT, LEFT = np.r_[80:101], np.r_[20:41], np.r_[50:71], np.r_[110:120, 0:11]      # the middle of each side
NERVES = np.r_[58:69], np.r_[112:120, 0:3]      # where the nerves leave at both sides: a little further forward
USUAL_MM = 7.5         # half the width of an adult's canal where it is narrowest
STEP_MM = 3.0          # spots are looked for this often up the scan...
GRID_MM = 1.5          # ...on squares about this wide
AHEAD_MM = .5          # how closely the brightness in front of the roof is read
RADIUS_MM = (2.5, 16.0)  # half the width of an empty spot that can be the canal
WALL_MM = 20.0         # a wall farther from the middle than this isn't the canal's
PLUG_MM = 4.0          # what a fix filled in and is at least this wide can fill up the canal: less is a smoothed wall
PLUG_SHARE = .8        # and somewhere it takes up this much of it, and of its back half: less can be a vertebra that bulges in
CRACK_MM = 3.5         # a space narrower than this isn't the canal: low in the sacrum it is still 4 mm deep
HOLE_MM2 = 2500.0      # an empty space closed in by bone and no larger than this is marrow: part of its bone
BEND_MM = (30.0, 45.0)   # no spine bends tighter than a circle this wide: front to back, and to the side
PROOF_MM = 12.0        # a spine shows for at least this much height
APART_MM = 240.0       # half a spine: what lies farther off than this, with no canal in between, is another bone
DISC_MM3 = 500.0       # less disc than this is a speck: even a thin one is ten times as large
NERVE_MM = 100.0       # with no disc to be seen, a spine has openings at both sides at least this often...
SHORT_MM = 60.0        # ...and a piece shorter than this, two vertebrae, proves nothing
SOFT_HU = 30.0         # what is this much brighter than the inside of the canal, in front of it, isn't the canal
MARROW_HU = 50.0       # where the inside itself is this much brighter than elsewhere, it is the marrow of a bone
CANAL_HU = 60.0, 100.0   # fluid, nerves and fat are rarely brighter than the first of these and never than the second
NEAR_MM = 2.5          # a wall this close to where it should be is that wall
RING_GAP_MM = 45.0     # a wall not seen for longer than this (more than a vertebra) isn't known...
FRONT_GAP_MM = 10.0    # below the neck of the sacrum the front has to be seen more closely: right in front of it is marrow
END_MM = 5.0           # past the last ring the walls are only trusted this far...
EDGE_MM = 20.0         # ...or this far, where the scan itself ends
SACRUM_MM = 140.0      # no sacrum is taller than this
WIDER = 1.35           # a wall this many times as far away as at the next rings isn't the canal's
SKULL_MM2 = 1500.0     # where bone closes round a space this large, more than twice any canal, the skull has begun...
OPENING_MM = 15.0      # ...which it does this far above the last vertebra
TAIL_MM = (16.0, 20.0)   # the tail bone has no canal: it is less deep from front to back than this, or narrower


def _coarse(bone, discs, spacing):
    """Bone and discs on a coarser grid. Returns (walls, the grid's steps in mm)."""
    fz, fy, fx = (max(1, int(mm / s + .35)) for mm, s in zip((STEP_MM, GRID_MM, GRID_MM), spacing))
    nz, ny, nx = bone.shape
    pad = (0, -ny % fy), (0, -nx % fx)
    walls = np.zeros((-(-nz // fz), -(-ny // fy), -(-nx // fx)), bool)
    for k in range(len(walls)):
        check()
        level = slice(k*fz, min(nz, (k+1)*fz))
        n = (bone[level] | discs[level]).sum(0, dtype=np.uint8)
        n = np.pad(n, pad).reshape(walls.shape[1], fy, walls.shape[2], fx).sum((1, 3))
        walls[k] = n >= .3 * fy * fx * (level.stop - level.start)
    return walls, tuple(f*s for f, s in zip((fz, fy, fx), spacing))


def _inside(hu, spacing, path, size):
    """How bright the scan is on the path itself, level by level."""
    _, sy, sx = spacing
    ball = np.arange(-2., 3.)*size
    out = np.empty(len(path))
    for z, (y, x) in enumerate(path):
        spots = np.meshgrid((y+ball)/sy-.5, (x+ball)/sx-.5, indexing="ij")
        out[z] = np.median(ndi.map_coordinates(hu[z], spots, order=1, mode="nearest"))
    return out


def _spots(walls, step, hu, spacing, size=1.):
    """Empty spots with bone nearly all round. One row each: height, y, x, half width (mm), the
    share of directions with a wall near, how solid the block in front of it is, how solid the one
    behind, and how bright the scan is there."""
    dz, sy, sx = step
    angle = np.arange(36) * (2*np.pi/36)
    sin, cos = np.sin(angle), np.cos(angle)
    d = np.arange(1., 26*size, 1.)
    out = []
    for k, wall in enumerate(walls):
        check()
        rows, cols = np.flatnonzero(wall.any(1)), np.flatnonzero(wall.any(0))
        if len(rows) < 8 or len(cols) < 8:
            continue
        oy, ox = rows[0]-2, cols[0]-2
        wall = np.pad(wall[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1], 2)
        wall &= ndi.uniform_filter(wall.astype(np.float32), 3, mode="constant") > .27      # no lone specks
        labels, _ = ndi.label(~ndi.binary_closing(wall, np.ones((3, 3), bool)))
        area = np.bincount(labels.ravel()) * sy * sx
        inner = area < HOLE_MM2 * size**2
        inner[0] = True
        inner[np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]]] = False
        solid = wall | inner[labels]
        half = ndi.distance_transform_edt(~wall, sampling=(sy, sx))
        y, x = np.nonzero((half == ndi.maximum_filter(half, 2*int(round(3/sy))+1))
                          & (half >= RADIUS_MM[0]*size) & (half <= RADIUS_MM[1]*size))
        if not len(y):
            continue
        r = half[y, x]

        def look(picture, dy, dx):
            i = np.rint(y[(...,) + (None,)*(dy.ndim-1)] + dy/sy).astype(int)
            j = np.rint(x[(...,) + (None,)*(dx.ndim-1)] + dx/sx).astype(int)
            inside = (i >= 0) & (i < wall.shape[0]) & (j >= 0) & (j < wall.shape[1])
            return picture[i.clip(0, wall.shape[0]-1), j.clip(0, wall.shape[1]-1)] & inside

        each = len(y), len(angle), len(d)
        hit = look(wall, np.broadcast_to(sin[:, None]*d, each), np.broadcast_to(cos[:, None]*d, each))
        far = np.where(hit.any(2), d[hit.argmax(2)], np.inf)
        near = 2.4*r + 4*size
        seen = (far <= near[:, None]).mean(1)
        some = seen >= .6
        y, x, r, far, near, seen = y[some], x[some], r[some], far[some], near[some], seen[some]
        if not len(y):
            continue
        middle = _middle(far, np.column_stack(((y+oy+.5)*sy, (x+ox+.5)*sx)), WALL_MM*size)
        # The block in front: from the front wall on, in three strips side by side. All three are
        # solid in front of a canal. Behind it, only the middle one is (the process).
        wide = np.maximum(r, 6.5*size)[:, None, None]
        across = wide * np.linspace(-1.2, 1.2, 9)
        turned = []
        for turn in (0, -2, 2, -4, 4):         # the body may lie turned, by up to 40 degrees
            block = []
            for ahead in (27+turn, (9+turn) % 36):
                wall_at = np.minimum(np.median(far[:, (ahead + np.arange(-2, 3)) % 36], axis=1), near)
                deep = wall_at[:, None, None] + wide*np.linspace(.3, 1.6, 6)[:, None]
                up, side = sin[ahead % 36], cos[ahead % 36]
                strips = look(solid, up*deep + side*across, side*deep - up*across)
                block.append(strips.reshape(len(y), 6, 3, 3).mean((1, 3)).min(1))
            turned.append(block)
        turned = np.array(turned)
        best = (turned[:, 0]-turned[:, 1] - .05*(np.arange(5) > 0)[:, None]).argmax(0)
        level = np.nan_to_num(hu[min(int((k+.5)*dz/spacing[0]), len(hu)-1)])
        out.append(np.column_stack([np.full(len(y), (k+.5)*dz), middle, r, seen, *turned[best, :, np.arange(len(y))].T,
                                    _inside([level]*len(y), spacing, middle, size)]))
    return np.concatenate(out) if out else np.zeros((0, 8))


def _worth(spots, size):
    """0 to 1: how much each spot looks like the canal of a vertebra seen from above."""
    r, seen, front, behind, bright = spots[:, 3:].T
    ramp = lambda v, lo, hi: ((v-lo) / (hi-lo)).clip(0, 1)
    return (ramp(seen, .7, .9) * ramp(front, .6, .9) * ramp(front-behind, 0, .25) * ramp(r/size, 2.5, 4.5)
            * ramp(-bright, -CANAL_HU[1], -CANAL_HU[0]))


def _chain(spots, worth, step):
    """The best way up through the spots: most to show for it, with few leaps to the side.
    Returns their row numbers from the bottom up."""
    use = np.flatnonzero(worth > .2)
    if not len(use):
        return use
    z, y, x = spots[use, :3].T
    level = np.rint(z/step - .5).astype(int)
    start = np.searchsorted(level, np.arange(level[-1]+2))
    total, before = worth[use].copy(), np.full(len(use), -1)
    for k in range(level[-1]+1):
        check()
        a, b, lo = start[k], start[k+1], start[max(0, k - int(APART_MM/step))]
        if a == b or a == lo:
            continue
        rise = z[a] - z[lo:a]
        aside = np.hypot(x[a:b, None] - x[lo:a], .7*(y[a:b, None] - y[lo:a]))
        gain = total[lo:a] - .2*np.maximum(0, aside-3)**2/rise - .02*(rise-step)
        i = gain.argmax(1)
        gain = gain[np.arange(b-a), i]
        total[a:b] += gain.clip(0)
        before[a:b] = np.where(gain > 0, lo+i, -1)
    way = [int(total.argmax())]
    while before[way[-1]] >= 0:
        way.append(before[way[-1]])
    return use[way[::-1]]


def _fits(line, points, size):
    """How far off the line's own course each point (height, y, x) is: 0 on it, 1 as far as a spine
    can bend from there (BEND_MM), more than 1 off it. line: its last points; a spot's middle is a
    few millimeters off at times."""
    z, aside = line[:, 0], line[:, 1:]
    mid = z.mean()
    slope = (z-mid) @ (aside-aside.mean(0)) / ((z-mid)**2 + (2*size)**2).sum()
    on = points[:, 0]-mid
    bend = (on**2 - np.ptp(z)**2/12) * (1 + slope @ slope)**1.5     # a slanting line leaves its course sooner
    off = np.array([3.5, 2.5])*size + bend[:, None] / (2*size*np.array(BEND_MM))
    off = np.minimum(off, np.array([14., 8.])*size)
    return np.hypot(*((points[:, 1:] - aside.mean(0) - slope*on[:, None]) / off).T)


def _line(spots, worth, chain, size, step):
    """The spots of the canal, from the bottom up. The chain is cut where it leaves its own course:
    the sacrum's nerve holes and the hip bones lie off to the side of the canal, and so does the
    marrow in front of it. The part with most to show for it is the canal. It is carried on from
    both ends, and parts farther up or down that lie on its way are added: between them vertebrae
    or their arches are missing."""
    reach = RING_GAP_MM*size
    place = spots[:, :3]
    runs = []
    for i in chain:
        check()
        run = runs[-1] if runs else []
        near = [j for j in run if place[i, 0]-place[j, 0] <= 30*size + place[i, 0]-place[run[-1], 0]]
        if run and place[i, 0]-place[run[-1], 0] <= reach and _fits(place[near], place[[i]], size)[0] <= 1:
            run.append(i)
        else:
            runs.append([i])
    # only spots with the block in front: the marrow of the lower sacrum has just a thin wall there
    fair = np.flatnonzero((spots[:, 4] >= .7) & (spots[:, 5] >= .8) & (spots[:, 7] < CANAL_HU[1]))
    line = []
    for run in sorted(runs, key=lambda run: -worth[run].sum()):
        if worth[run].sum()*step < PROOF_MM*size:
            break
        if line:
            above = place[run[0], 0] > place[line[-1], 0]
            end, other = (line[-1], run[0]) if above else (line[0], run[-1])
            rise = abs(place[other, 0]-place[end, 0])
            if not above and place[run[-1], 0] >= place[line[0], 0]:
                continue
            aside = place[other, 1:]-place[end, 1:]
            if rise <= reach or rise > APART_MM*size or np.hypot(*aside) > .5*rise:
                continue
        for way in (-1, 1):
            while True:
                check()
                end = run[0 if way < 0 else -1]
                rise = way*(place[fair, 0]-place[end, 0])
                on = fair[(rise > 0) & (rise <= reach)]
                if line:
                    on = on[(place[on, 0] < place[line[0], 0]) | (place[on, 0] > place[line[-1], 0])]
                if not len(on):
                    break
                last = [j for j in run if abs(place[j, 0]-place[end, 0]) <= 30*size]
                off = _fits(place[last], place[on], size)
                cost = np.where(off <= 1, off + .5*(1-worth[on]) + .03*abs(place[on, 0]-place[end, 0])/size, np.inf)
                if not np.isfinite(cost.min()):
                    break
                i = int(on[cost.argmin()])
                run = [i, *run] if way < 0 else [*run, i]
        line = sorted([*line, *run], key=lambda i: place[i, 0])
    return line


def _through(line, at, mm):
    """The course of a line (height, y, x) at the heights `at`: at each one the straight line that
    fits it best within some `mm`. Past its ends it goes straight on."""
    z = line[:, 0]
    grid = np.arange(z[0], z[-1]+1.)      # every millimeter, so that a gap weighs as much as a crowd
    p = np.stack([np.interp(grid, z, c) for c in line[:, 1:].T], 1)
    w = np.exp(-.5*((at.clip(z[0], z[-1])[:, None]-grid) / mm)**2)
    w /= w.sum(1, keepdims=True)
    mid = w @ grid
    t = w * (grid-mid[:, None])
    return w @ p + (t @ p) / ((t*grid).sum(1)[:, None] + 1e-9) * (at-mid)[:, None]


def _window(volume, first, corner, wide, fill=0):
    """A square window of each slice from `first` on, at its own corner: a block that follows the canal."""
    out = np.full((len(corner), wide[0], wide[1]), fill, volume.dtype)
    for k, (i, j) in enumerate(corner):
        if not k % 32:
            check()
        y = slice(max(i, 0), min(i+wide[0], volume.shape[1]))
        x = slice(max(j, 0), min(j+wide[1], volume.shape[2]))
        if y.start < y.stop and x.start < x.stop:
            out[k, y.start-i:y.stop-i, x.start-j:x.stop-j] = volume[first+k, y, x]
    return out


def _profile(hu, spacing, path, rays, size):
    """How bright the scan is in front of the canal's roof: for columns side by side at every level, by
    the distance from the roof. The back wall of a hollow body, above all in the sacrum, is often too thin
    and faint for the bone search, and then the marrow looks like part of the canal. But the canal always
    lies right in front of its roof, and that is thick. Averaged over some millimeters along the roof, what
    lies in front of it stands out.
    Returns (x of the columns, y of the roof, brightness level by level, the same averaged up and down
    too, how bright the inside of the canal is, how much brighter a wall has to be)."""
    dz, sy, sx = spacing
    n = len(path)
    across = np.arange(-8., 9.)*size
    back = np.arange(2, 59)[::-1]
    d = np.arange(0, 28*size, AHEAD_MM)
    up = min(max(1, int(round(6*size/dz))), n-1)
    behind = np.where(rays[:, back] <= WALL_MM*size, rays[:, back], 1e3)
    behind = ndi.percentile_filter(np.pad(behind, ((up, up), (0, 0)), mode="reflect"), 34, (2*up+1, 5), mode="nearest")[up:n+up]
    for k in range(len(back)):
        on = np.flatnonzero(behind[:, k] < 1e3)
        if len(on):
            behind[:, k] = np.interp(np.arange(n), on, behind[on, k])
    level = np.empty((n, len(across), len(d)), np.float32)
    roof = np.empty((n, len(across)))
    for z, (y, x) in enumerate(path):
        if not z % 32:
            check()
        roof[z] = y + np.interp(across, behind[z]*np.cos(ANGLES[back]), behind[z]*np.sin(ANGLES[back]))
        points = (roof[z][:, None]-d)/sy-.5, np.repeat(((x+across)/sx-.5)[:, None], len(d), 1)
        ndi.map_coordinates(hu[z], points, order=1, mode="nearest", output=level[z])
    level = ndi.gaussian_filter(level, (0, 2, 1), mode="nearest")
    near = ndi.gaussian_filter(level, (3*size/dz, 0, 0), mode="nearest")
    # the grain left after averaging: how much places a little farther up differ
    grain = np.median(abs(near[up:, :, 4:16]-near[:-up, :, 4:16])) if up else 0.
    return path[:, 1:]+across, roof, level, near, np.median(_inside(hu, spacing, path, size)), max(SOFT_HU, 4*grain)


def _smooth(deep, dz, size):
    """A wall is a surface: what shows at one height only is grain."""
    up = min(max(1, int(round(8*size/dz))), len(deep)-1)
    return ndi.median_filter(np.pad(deep, ((up, up), (0, 0)), mode="reflect"), (2*up+1, 5), mode="nearest")[up:len(deep)+up]


def _first(profile, dz, size, sacrum):
    """How far in front of the roof the first wall is, 1e3 where none shows: what is brighter than the
    inside of the canal, or, in the sacrum, a line brighter than what lies within 4 mm on both its sides."""
    _, _, _, near, fluid, least = profile
    d = np.arange(near.shape[2])*AHEAD_MM
    span = 2*int(round(4*size/AHEAD_MM))+1
    before, after = (ndi.minimum_filter1d(near, span//2+1, axis=2, origin=side*(span//4), mode="nearest") for side in (1, -1))
    thin = (near >= ndi.maximum_filter1d(near, 5, axis=2, mode="nearest")) & (near-before >= least) & (near-after >= least/2)
    thin[sacrum:] = False         # farther up the back walls are thicker, and nerve roots and veins show like this
    # the bright edge of the roof itself comes first: a wall is only what lies beyond the soft inside
    wall = ((near >= fluid+least) & np.maximum.accumulate(near < fluid+least, axis=2)) | thin
    wall[:, :, d < 2.5*size] = False
    return _smooth(np.where(wall.any(2), d[wall.argmax(2)], 1e3), dz, size)


def _farther(profile, dz, size, neck, deep):
    """The same below the neck of the sacrum, where the canal holds fat and only gets narrower: the
    farthest place where it gets brighter by enough that isn't farther than the wall was so far. deep:
    how far it is at the neck."""
    _, _, _, near, _, least = profile
    d = np.arange(near.shape[2])*AHEAD_MM
    span = 2*int(round(4*size/AHEAD_MM))+1
    rise = near[:neck]-ndi.minimum_filter1d(near[:neck], span//2+1, axis=2, origin=span//4, mode="nearest") >= least
    rise[:, :, 1:] &= ~rise[:, :, :-1]
    rise[:, :, d < 2.5*size] = False
    out = np.full(rise.shape[:2], 1e3)
    for z in range(neck-1, -1, -1):
        on = rise[z] & (d <= 1.2*deep + 1.5*size)
        out[z] = np.where(on.any(1), d[len(d)-1-on[:, ::-1].argmax(1)], 1e3)
        here = np.median(out[z:z+3, 4:13])
        deep = min(deep, here)
    return _smooth(out, dz, size)


def _shows(profile, deep):
    """The levels where that wall shows at the very level: beyond it, it is brighter than before it."""
    level, least = profile[2], profile[5]
    at = np.rint(deep/AHEAD_MM).astype(int)[:, :, None] + np.arange(-6, 7)
    step = np.take_along_axis(level, at.clip(0, level.shape[2]-1), 2)
    return ((step[:, :, 6:].max(2)-np.median(step[:, :, :5], axis=2) >= least) & (deep < 1e3))[:, 4:13].mean(1) >= .5


def _up_to(profile, deep, path, size):
    """How far that front wall is from the path in each of the ANGLES (mm), inf where there is none."""
    x_of, y_of = profile[0], np.where(deep < 1e3, profile[1]-deep, np.nan)
    ahead = np.arange(66, 115)
    d = np.arange(0, WALL_MM*size, .5)
    dy, dx = np.sin(ANGLES[ahead])[:, None]*d, np.cos(ANGLES[ahead])[:, None]*d
    out = np.full((len(path), len(ANGLES)), np.inf)
    for z, (y, x) in enumerate(path):
        hit = y+dy <= np.interp(x+dx, x_of[z], y_of[z], np.nan, np.nan)
        out[z, ahead] = np.where(hit.any(1), d[hit.argmax(1)], np.inf)
    return out


def _firm(walls, least, box=(3, 3, 3)):
    """Walls without lone specks: at least so many of the voxels in a box round each one are wall too."""
    return walls & (ndi.uniform_filter(walls.astype(np.float32), box, mode="nearest") > (least-.5)/np.prod(box))


def _rays(walls, spacing, path, reach):
    """How far the first wall is in each of the ANGLES from the path (mm), inf when there is none
    within reach. walls: a box of slices, one for each point of the path."""
    d = np.arange(.5, reach, .5*min(spacing[1:]))
    dy, dx = np.sin(ANGLES)[:, None]*d / spacing[1], np.cos(ANGLES)[:, None]*d / spacing[2]
    out = np.empty((len(path), len(ANGLES)))
    for z, (y, x) in enumerate(path):
        if not z % 16:
            check()
        i = np.rint(y/spacing[1]-.5 + dy).astype(int)
        j = np.rint(x/spacing[2]-.5 + dx).astype(int)
        inside = (i >= 0) & (i < walls.shape[1]) & (j >= 0) & (j < walls.shape[2])
        hit = walls[z][i.clip(0, walls.shape[1]-1), j.clip(0, walls.shape[2]-1)] & inside
        out[z] = np.where(hit.any(1), d[hit.argmax(1)], np.inf)
    return out


def _middle(rays, path, reach):
    """The path moved to the middle between opposite walls, where both are seen."""
    half = rays.shape[1]//2
    one, other = rays[:, :half], rays[:, half:]
    both = (one <= reach) & (other <= reach)
    push = (np.where(both, one, 0.) - np.where(both, other, 0.)) / 2
    angle = np.arange(half) * (np.pi/half)
    way = np.column_stack((np.sin(angle), np.cos(angle)))
    # the shift that best agrees with every pair of walls seen
    a = np.einsum("zk,ki,kj->zij", both.astype(float), way, way) + .5*np.eye(2)
    return path + np.linalg.solve(a, (push @ way)[..., None])[..., 0]


def _rings(walls):
    """The levels with bone nearly all round, and on each of the four sides. walls: whether there is one
    in each direction."""
    return (walls.mean(1) >= .8) & np.all([walls[:, side].mean(1) >= .6 for side in (FRONT, BACK, RIGHT, LEFT)], axis=0)


def _step_back(walls, spacing, path, reach, size):
    """Of two hollow spaces one behind the other the canal is the rear one: the other is the marrow of a vertebra.
    So where bone closes all round another space right behind the one the path runs in, the path moves back into
    that. It has to be as wide as a canal, and go on for a while: the marrow of an arch or a process doesn't."""
    dz, sy, sx = spacing
    across = np.arange(-14., 15., 2)*size
    deep = np.arange(0, 32*size, .5)
    there = path.copy()
    for z, (y, x) in enumerate(path):
        if not z % 32:
            check()
        rows = np.rint((y+deep)/sy-.5).astype(int)
        cols = np.rint((x+across)/sx-.5).astype(int).clip(0, walls.shape[2]-1)
        middle = np.zeros(len(across))
        for k, bone in enumerate(walls[z][rows[rows < walls.shape[1]]][:, cols].T):
            ends = np.flatnonzero(np.diff(bone.astype(np.int8)))[:3]/2      # of this space, the wall behind it, the next space
            if len(ends) == 3 and not bone[0] and ends[1]-ends[0] <= 8*size and ends[2]-ends[1] >= 5*size:
                middle[k] = ends[1:].mean()
        run = max(_runs(middle > 0), key=len, default=[])
        if len(run) >= 5:
            there[z] = y + np.median(middle[run]), x + across[run].mean()
    back = there[:, 0] > path[:, 0]
    if back.any():
        back &= _rings(_rays(walls, spacing, there, reach) <= WALL_MM*size)
        back = ndi.binary_opening(back, np.ones(max(1, int(round(9*size/dz))), bool))
    return np.where(back[:, None], there, path)


def _thin(rays, size):
    """The levels where the path lies in bone, or in a crack of it. Nothing is known about the canal there."""
    front, back, right, left = (np.median(rays[:, side], axis=1) for side in (FRONT, BACK, RIGHT, LEFT))
    return np.minimum(front+back, right+left) < CRACK_MM*size


def _between(rays, rings, dz, size):
    """The canal's outline at every level: at a ring, what most of the rings within a few millimeters and
    most of the directions beside it agree on. Between two rings it runs straight from one to the other."""
    on = np.flatnonzero(rings)
    beside = np.sort(np.stack([np.roll(rays[on], k, axis=1) for k in range(-2, 3)]), axis=0)[2]
    beside = np.minimum(beside, 1e3)
    known = np.empty(beside.shape)
    for i, z in enumerate(on):
        near = beside[abs(on-z)*dz <= 13*size]
        known[i] = np.partition(near, len(near)//3, axis=0)[len(near)//3]
    around = np.arange(len(ANGLES))
    for i in np.flatnonzero((known >= 1e3).any(1)):         # a direction open at all of these rings: from wall to wall
        k = np.flatnonzero(known[i] < 1e3)
        known[i] = np.interp(around, k, known[i, k], period=len(ANGLES))
    levels = np.arange(len(rays))
    out = np.stack([np.interp(levels, on, known[:, k]) for k in range(rays.shape[1])], 1)
    return ndi.gaussian_filter(out, (3*size/dz, 2), mode=("nearest", "wrap"))


def _walls(rays, rings, dz, size):
    """The canal's outline at every level: where the walls within a few millimeters up and down agree. An
    opening is spanned from wall to wall. Where the roof is missing for longer, the whole back half comes
    from the rings above and below instead: what is left of the arches stands farther out."""
    n, turns = rays.shape
    whole = _between(rays, rings, dz, size)
    up = min(max(1, int(round(13*size/dz))), n-1)
    near = np.where(rays <= WIDER*whole + 3*size, rays, 1e3)
    near = np.pad(near, ((up, up), (0, 0)), mode="reflect")
    out = ndi.percentile_filter(near, 34, (2*up+1, 5), mode="wrap")[up:n+up]
    known = out < 1e3
    roof = known[:, BACK].mean(1) >= .5
    levels = np.arange(n)
    for k in range(turns):
        on = np.flatnonzero(known[:, k])
        out[:, k] = np.interp(levels, on, out[on, k]) if len(on) else whole[:, k]
    out[~roof, :61] = whole[~roof, :61]
    return ndi.gaussian_filter(out, (3*size/dz, 2), mode=("nearest", "wrap"))


def _sacrum(path, disc, dz, size):
    """The level where the sacrum begins, 0 if none shows. From there on down the canal leans back by more
    than 25 degrees. A hunched back leans too, but not only in the lowest part of the spine, and where the scan
    ends in the middle of one, discs lie farther down than any sacrum's first vertebra. Some sacra stand
    more upright than that: then it is what lies below the lowest disc (at the level `disc`, -1 if there is none),
    if that is more than two vertebrae."""
    if len(path) < 2:
        return 0
    steep = np.gradient(ndi.gaussian_filter1d(path[:, 0], 4*size/dz, mode="nearest"), dz) < -.45
    tall = int((SACRUM_MM+EDGE_MM)*size/dz)
    top = np.flatnonzero(steep[:min(len(path)-int(40*size/dz), tall)])
    if len(top) and not steep[top[-1]+1:top[-1]+2].any():
        return 0 if 0 <= disc < top[-1]+1 - SHORT_MM*size/dz else int(top[-1])+1
    return disc if disc*dz > SHORT_MM*size else 0


def _fronts(bony, profile, wall, path, outline, sacrum, dz, size):
    """Choose between the front wall the bone search found and the faint one, and leave out what isn't the
    canal's front at all. Above the sacrum it is the bone, unless that lies much farther than the outline
    (a body whose back wall is missing): what is soft and bright there is a bulging disc.
    The canal of the sacrum is deepest in its first vertebra, and from there on down it only gets narrower.
    Where its front seems to step away from the roof again, the thin back wall of a hollow body wasn't seen,
    and what lies in between is marrow. So there the bone only counts where it isn't farther from the roof
    than the front was so far. Else the faint wall does, and also where all between the two is as bright as
    marrow. Below where the canal has clearly narrowed (the neck), it is the nearer one of both.
    Returns (rays, the level of the neck, 0 if there is none, how far the faint wall is from the roof)."""
    near = _up_to(profile, wall, path, size)
    rays = np.where(near < bony-2*size, near, bony)
    up = max(1, int(round(6*size/dz)))
    deep = np.where(rays <= WALL_MM*size, rays, 2*WALL_MM*size)
    back = ndi.percentile_filter(deep[:, 26:35], 34, (2*up+1, 9), mode="nearest")[:, 4]
    deep = np.median(deep[:, 86:95], axis=1) + back
    deep = ndi.maximum_filter1d(deep, max(1, int(round(3*size/dz))), mode="nearest")        # no lone specks
    rays = np.where((near < bony) & (bony > outline+NEAR_MM*size), near, bony)
    neck, most, least, first = 0, 0., 0., sacrum
    for z in range(sacrum-1, -1, -1):
        if deep[z] < 30*size:
            if not most or (sacrum-z)*dz <= 30*size:
                most, first = max(most, deep[z]), z
                least = most
            if deep[z] <= .7*most or deep[z] > 1.2*least + 1.5*size:
                neck, least = z+1, min(least, deep[z])
                break
            least = min(least, deep[z])
    if neck:
        wall = wall.copy()
        wall[:neck] = _farther(profile, dz, size, neck, least)
        near[:neck] = _up_to(tuple(part[:neck] for part in profile[:2]), wall[:neck], path[:neck], size)
    _, _, _, lit, fluid, more = profile
    d = np.arange(lit.shape[2])*AHEAD_MM
    ahead = -np.sin(ANGLES[68:113])
    far = 1.2*most + 1.5*size          # how far from the roof the front can be
    for z in range(max(first, neck)-1, -1, -1):
        bone, faint = bony[z, 68:113], near[z, 68:113]
        between = lit[z, 4:13][:, (d > np.median(wall[z, 4:13])+size) & (d < np.median(bony[z, 86:95])+back[z]-size)]
        marrow = between.size and np.median(between) >= fluid+more
        bone = np.where(back[z] + ahead*bone <= far, bone, np.inf)
        rays[z, 68:113] = np.minimum(bone, faint) if z < neck or marrow else np.where(bone < 1e3, bone, faint)
        far = min(far, 1.2*(np.median(rays[z, 86:95]) + back[z]) + 1.5*size)
    return rays, neck, wall


def _lean(firm, path, origin, z, spacing, size):
    """How much farther back the bone round the path lies in slice z than in the slice above it (mm)."""
    dz, sy, sx = spacing
    _, rows, cols = firm.shape

    def edges(k, y, x):
        i = np.floor((y-origin[k, 0])/sy).astype(int)
        j = np.floor((x-origin[k, 1])/sx).astype(int)
        inside = (i >= 0) & (i < rows) & (j >= 0) & (j < cols)
        return np.diff((firm[k][i.clip(0, rows-1), j.clip(0, cols-1)] & inside).astype(np.int8), axis=-1)

    y, x = path[z+1, 0] + np.arange(-20., 20., .5*sy)*size, np.arange(-8., 9., 2)[:, None]*size
    back = np.arange(0., 2*dz, .5*sy)
    alike = (edges(z, y+back[:, None, None], path[z, 1]+x) * edges(z+1, y, path[z+1, 1]+x)).sum((1, 2))
    return back[ndi.uniform_filter1d(alike.astype(float), 3, mode="nearest").argmax()]


def _blocked(firm, rings, path, origin, spacing, size, sacrum, disc):
    """The levels where the path can't be in the canal: there the way from one slice to the next leads through
    a wall. In the sacrum the walls lean so far that a thin one moves by more than its own thickness from slice
    to slice, and the way could slip past it: there it is also measured along with them. origin: where the
    window of each slice begins.
    Returns (those levels, the levels that aren't known). In a long gap between two rings the path is only a
    guess. When that leads through a wall, it says nothing about the canal above and below, but in the gap
    itself nothing is known. And where the canal goes straight on past the wall, that was no wall of the canal,
    but grain in it, or streaks of metal: the marrow of a vertebra lies well to the front. That of the sacrum
    doesn't, so this only counts above the lowest disc (at the level `disc`, -1 if there is none)."""
    dz, sy, sx = spacing
    _, rows, cols = firm.shape
    out, lost = np.zeros((2, len(path)), bool)
    leaning = sacrum + int(30*size/dz) if sacrum else 0         # a vertebra more: a path that got lost there leans otherwise
    share = np.linspace(0, .5, 9)[:, None]         # half of the way in each of the two slices
    for z in range(len(path)-1):
        check()
        for back in {0., _lean(firm, path, origin, z, spacing, size)} if z < leaning else {0.}:
            for k, to in ((z, path[z+1]+(back, 0)), (z+1, path[z]-(back, 0))):
                i, j = np.floor((path[k] + share*(to-path[k]) - origin[k])/(sy, sx)).astype(int).T
                inside = (i >= 0) & (i < rows) & (j >= 0) & (j < cols)
                out[z] |= not inside.all() or firm[k, i[inside], j[inside]].any()
    on = np.flatnonzero(rings)
    place = np.column_stack((np.arange(len(path))*dz, path))
    for a, b in zip(on[:-1], on[1:]):
        if not out[a:b].any():
            continue
        below, above = (on[(way*(on-end) >= 0) & (way*(on-end)*dz <= 30*size)] for way, end in ((-1, a), (1, b)))
        if (b-a)*dz > RING_GAP_MM*size:
            lost[a+1:b] = True
            out[a:b] = False
        elif a >= max(leaning, disc) and disc >= 0 and \
                max(_fits(place[below], place[[b]], size), _fits(place[above], place[[a]], size)) <= .5:
            out[a:b] = False
    return out, lost


def _marrow(hu, spacing, path, profile, size):
    """The levels where the path runs in the marrow of a bone. That holds a fine net of bone, which makes it
    much brighter than the canal is inside, for several millimeters up and down."""
    near = min(int(round(6*size/spacing[0])), len(path)-1)
    inside = np.pad(_inside(hu, spacing, path, size), near, mode="reflect")
    inside = ndi.median_filter(inside, 2*near+1)[near:len(path)+near]
    return inside >= profile[4] + max(MARROW_HU, profile[5])


def _ends(blocked, marrow, show):
    """The lowest and the highest level that can be the canal. Where the path leads through a wall it was lost:
    of the pieces between, the one with most to show for it is the canal. Going down, it was also lost where the
    path runs in marrow: the body of the sacrum lies right where the canal of the lower back points to. show:
    how much the levels up to each one have to show, added up."""
    weigh = lambda run: show[run[-1]]-show[run[0]]
    run = max(_runs(~blocked), key=weigh, default=np.arange(1))
    low, top = int(run[0]), int(run[-1])+1
    middle = low + int(np.searchsorted(show[run], (show[run[0]]+show[run[-1]])/2))
    return max([low, *(np.flatnonzero(marrow[:middle])+1)]), top


def _lost(low, rays, firm, front, spacing, path, size, neck):
    """Going down the sacrum from its neck, the lowest level that can still be the canal. low: the lowest one
    as far as is known without this. front: the levels where the front wall is seen. The bodies of the
    sacrum are often hollow, and the wall between that hollow and the canal is thin. So it has to be seen,
    at the lowest level too. And where another hollow space, closed by bone, shows behind what is taken for
    the roof, no more than a little farther back than the canal has been so far, that one is the canal:
    this one is a body's marrow."""
    dz, sy, sx = spacing
    back = np.arange(2, 59)[::-1]
    across = np.arange(-6., 7., 2)*size
    up = max(1, int(round(6*size/dz)))
    roof = np.full((neck+up, len(across)), np.nan)
    since = neck                      # the lowest level so far where the front was seen
    for z in range(min(len(path), neck+up)-1, low-1, -1):
        check()
        y, x = path[z]
        on = rays[z, back] <= WALL_MM*size
        if on.sum() > 10:
            r, angle = rays[z, back][on], ANGLES[back][on]
            roof[z] = y + np.interp(across, r*np.cos(angle), r*np.sin(angle), np.nan, np.nan)
        if z >= neck:
            continue
        behind = 0
        for start, before, col in zip(roof[z], np.fmax.reduce(roof[z+1:z+up+1], axis=0, initial=np.nan), across):
            if np.isfinite(start) and np.isfinite(before):
                deep = np.arange(start, before+12*size, .5)
                rows = np.rint(deep/sy-.5).astype(int).clip(0, firm.shape[1]-1)
                bone = firm[z, rows, min(max(int(round((x+col)/sx-.5)), 0), firm.shape[2]-1)]
                hollow = np.flatnonzero(~bone & (deep <= before+4*size))
                behind += len(hollow) >= 3 and bone[hollow[-1]:].any()
        if behind > len(across)/2:
            break
        if front[z]:
            since = z
        elif (since-z)*dz > FRONT_GAP_MM*size:
            break
    return since if neck > low else low


def _settled(seen, close, front, wrong, ends, dz, size, whole, sacrum):
    """The levels held by their walls: a ring all round, or between two rings with every wall seen near
    enough above and below. front: the levels where the front wall is seen. wrong: where the path runs in marrow
    or isn't known. ends: the lowest and the highest level that can be the canal. whole: whether the scan itself ends
    there. It can end before the next ring: then the canal goes on towards that end as long as half of the walls or
    more lie just where they should (close). Not in a sacrum: there the canal ends somewhere itself."""
    n = len(seen)
    seen = ndi.uniform_filter(seen.astype(np.float32), (3, 5), mode=("nearest", "wrap")) > .5
    far = np.full(seen.shape, RING_GAP_MM*size)
    far[:, :61] = np.inf          # where the front and both sides go on, so does the roof: arches were taken out there
    levels = np.arange(n)
    gap = np.full(seen.shape, np.inf)
    for k in range(seen.shape[1]):
        on = np.flatnonzero(seen[:, k])
        if len(on):
            i = np.searchsorted(on, levels)
            gap[:, k] = np.where((i > 0) & (i < len(on)), on[np.minimum(i, len(on)-1)] - on[np.maximum(i-1, 0)], np.inf)
            gap[on, k] = 0
    held = gap*dz <= far
    fine = held.mean(1) >= .92
    out = np.zeros(n, bool)
    rings = np.flatnonzero(_rings(seen))
    out[rings] = True
    for a, b in zip(rings[:-1], rings[1:]):
        if fine[a+1:b].all():
            out[a+1:b] = True
    if len(rings):
        on = ndi.uniform_filter1d(close.mean(1), 2*int(6*size/dz)+1, mode="nearest") >= .5
        for way, end in (range(rings[0])[::-1], whole[0] and not sacrum), (range(rings[-1]+1, n), whole[1]):
            if end and len(way)*dz <= RING_GAP_MM*size:
                out[list(itertools.takewhile(on.__getitem__, way))] = True
    out[:ends[0]] = out[ends[1]:] = out[wrong] = False
    front = front & ~wrong
    more = int(END_MM*size/dz + .01)
    for run in _runs(out):
        if (run[-1]-run[0]+1)*dz < 10*size and len(run) < n:
            out[run] = False
            continue
        # past the last ring go on while the front wall is there, but not far. The scan itself may
        # end before the next ring.
        down = run[0] if whole[0] and ends[0] == 0 and run[0]*dz <= EDGE_MM*size else more
        up = n if whole[1] and ends[1] == n and (n-1-run[-1])*dz <= EDGE_MM*size else more
        a = run[0]-min(down, int(np.argmin(np.r_[front[:run[0]][::-1], False])))
        b = run[-1]+1+min(up, int(np.argmin(np.r_[front[run[-1]+1:], False])))
        out[max(ends[0], a):min(ends[1], b)] = True
    return out


def _runs(on):
    """The stretches of levels that are on."""
    on = np.flatnonzero(on)
    return np.split(on, np.flatnonzero(np.diff(on) > 1)+1) if len(on) else []


def _carry_on(walls, step, size, start, way, highest):
    """Follow the vertebrae themselves up or down, from the canal at `start` (height, y, x in mm): at every
    level the bone that touches what was followed so far, in front of the canal and behind it, however
    flat a sacrum lies. Only a strip down the middle is looked at: at both sides the hips are joined to it.
    highest: the height of the highest disc. Below that a large space closed in by bone isn't the inside of
    the skull, but the marrow of a big vertebra or sacrum.
    Returns the height where they end: at the tail bone, below the skull or at the end of the scan."""
    dz, sy, sx = step
    square = np.ones((3, 3), bool)
    k, x, end = int(start[0]/dz), start[2], start[0]
    near = np.zeros(walls.shape[1:], bool)
    rows = slice(max(0, int((start[1]-30*size)/sy)), max(0, int((start[1]+15*size)/sy)+1))
    near[rows, max(0, int((x-9*size)/sx)):max(0, int((x+9*size)/sx)+1)] = True
    while 0 <= k < len(walls) and abs((k+.5)*dz-end) <= EDGE_MM*size:
        check()
        cols = slice(max(0, int((x-24*size)/sx)), max(0, int((x+24*size)/sx)+1))
        solid = ndi.binary_fill_holes(ndi.binary_closing(np.pad(walls[k, :, cols], 2), square))[2:-2, 2:-2]
        labels, _ = ndi.label(solid)
        on = np.isin(labels, np.setdiff1d(labels[near[:, cols]], 0))
        ii, jj = np.nonzero(on)
        deep, wide = ((np.ptp(ii)+1)*sy, (np.ptp(jj)+1)*sx) if len(ii) else (0, 0)
        if wide >= TAIL_MM[1]*size and (way > 0 or deep >= TAIL_MM[0]*size):
            near[:] = False
            near[:, cols] = on
            near = ndi.binary_dilation(near, square, iterations=max(1, int(round(3*size/sy))))
            if way > 0 and end >= highest:         # is the skull reached? A head is nearly full-grown early: no `size` here
                empty, _ = ndi.label(~ndi.binary_closing(np.pad(walls[k], 2), square))
                area = np.bincount(empty.ravel())
                area[[0, empty[0, 0]]] = 0
                if (area[np.unique(empty[2:-2, 2:-2][near])]*sy*sx > SKULL_MM2).any():
                    return end - OPENING_MM*size
            end = (k+1)*dz if way > 0 else k*dz
            x += np.clip((jj.mean()+.5+cols.start)*sx-x, -.5*dz, .5*dz)
        k += way
    return end


def _search(walls, step, hu, spacing):
    """Where the canal may be. Returns (its spots from the bottom up, how much each looks like a canal, the
    size of this body next to an adult's)."""
    size = 1.
    for _ in range(2):
        spots = _spots(walls, step, hu, spacing, size)
        worth = _worth(spots, size)
        line = _line(spots, worth, _chain(spots, worth, step[0]), size, step[0])
        if not line:
            break
        found = float(np.clip(np.median(spots[line, 3])/USUAL_MM, .5, 1.3))
        if found > .85*size:
            size = min(size, found)
            break
        size = found          # a small body: once more, by its own measure
    return spots[line], worth[line], size


def _is_spine(seen, at, line, worth, step, dz, size):
    """Whether what was followed is a spine, when no disc shows in front of it. A thigh bone or a hip can
    look like a canal for a while. Only a spine looks like one for much of the way and has openings for the
    nerves at both sides that come back at every vertebra. Each of them lies between two vertebrae: not far
    below it and not far above it there is something that looks like a canal. seen: the levels between the
    lowest and the highest spot, and at: their heights."""
    both = np.all([seen[:, side].mean(1) < .5 for side in NERVES], axis=0)
    like = line[worth > .5, 0]
    near = lambda rise: ((rise >= 0) & (rise <= RING_GAP_MM*size)).any()
    openings = sum(len(run)*dz >= 3*size and near(at[run[0]]-like) and near(like-at[run[-1]]) for run in _runs(both))
    tall = len(seen)*dz
    return openings >= 2 and SHORT_MM <= tall <= openings*NERVE_MM*size and worth.sum()*step >= .4*tall


def _fill(settled, radius, path, solid, free, corner, shape, spacing):
    """The space inside the walls at the settled levels, up to the bone itself. radius: how far the walls are
    from the path, in each of the ANGLES. corner: where the window of every level lies in the scan's slice,
    and shape: how large that is. Returns (rows and columns of the scan, what is filled there)."""
    _, sy, sx = spacing
    wide = np.array(solid.shape[1:])
    yy, xx = ((np.arange(n)+.5)*s for n, s in zip(wide, (sy, sx)))
    first, last = corner.min(0).clip(0), np.minimum(corner.max(0)+wide, shape)
    out = np.zeros((len(path), *(last-first)), bool)
    for z in np.flatnonzero(settled):
        if not z % 16:
            check()
        y, x = yy[:, None]-path[z, 0], xx[None]-path[z, 1]
        turn = np.rint(np.arctan2(y, x) * (len(ANGLES)/(2*np.pi))).astype(int)
        tube = (np.hypot(y, x) <= radius[z][turn] + .3*np.hypot(sy, sx)) & ~solid[z] & free[z]
        i, j = np.nonzero(tube)
        out[z, i+corner[z, 0]-first[0], j+corner[z, 1]-first[1]] = True
    # one piece per stretch: no loose crumbs behind a joint
    labels, count = ndi.label(out)
    keep = np.zeros(count+1, bool)
    for run in _runs(settled):
        part = slice(run[0], run[-1]+1)
        inside = np.bincount(labels[part][out[part]], minlength=count+1)
        keep |= inside > .1*inside.max()
    out &= keep[labels]
    return tuple(map(slice, first, last)), out


def _follow(hu, bone, discs, taken, spacing, line, worth, step, size):
    """Follow the walls of the canal from slice to slice along a line of spots. Returns None where this is no
    spine, or else (a part of the scan, what to fill in it, the share of the walls round that which isn't seen,
    the lowest and the highest point (height, y, x) of the canal)."""
    dz, sy, sx = spacing
    n = len(bone)
    more = EDGE_MM*size
    first, last = max(0, int((line[0, 0]-more)/dz)), min(n, int((line[-1, 0]+more)/dz)+1)
    at = (np.arange(first, last)+.5)*dz
    inner = (at >= line[0, 0]-step) & (at <= line[-1, 0]+step)
    path = _through(line[:, :3], at, 6*size)
    show = np.interp(at, line[:, 0], np.cumsum(worth))
    # a window round the path in every slice
    reach = 24*size
    wide = tuple(2*int(np.ceil((reach+6*size)/s))+1 for s in (sy, sx))
    corner = np.rint(path/(sy, sx) - np.array(wide)/2).astype(int)
    origin = corner*(sy, sx)
    yy, xx = (np.arange(wide[0])+.5)*sy, (np.arange(wide[1])+.5)*sx
    disc = _window(discs, first, corner, wide)
    solid = _window(bone, first, corner, wide) | disc
    free = ~_window(taken, first, corner, wide, True)
    soft = np.nan_to_num(_window(hu, first, corner, wide)).clip(-150, 100)
    soft[~free] = 0
    firm = _firm(solid, 6)
    ahead = [disc[z][yy < y-4*size][:, abs(xx-x) <= WALL_MM*size].sum() for z, (y, x) in enumerate(path-origin)]
    sure = sum(ahead)*dz*sy*sx >= DISC_MM3*size**3
    lowest = int(next(iter(np.flatnonzero(np.array(ahead)*sy*sx >= 100*size**2)), -1))        # of the lowest disc, -1: none

    path = _step_back(firm, spacing, path-origin, reach, size) + origin
    profile = None
    for turn in range(5):
        rays = bony = _rays(firm, spacing, path-origin, reach)
        if profile is not None:
            rays, neck, faint = _fronts(bony, profile, wall, path-origin, outline, _sacrum(path, lowest, dz, size), dz, size)
        rays[_thin(rays, size)] = np.inf
        rings = _rings(rays <= WALL_MM*size) & inner
        if not rings.any():
            break
        if turn == 4:
            break
        outline = _walls(rays, rings, dz, size)
        if turn < 2:             # the first path may lie beside the canal: once more when it has moved to the middle
            profile = _profile(soft, spacing, path-origin, rays, size)
            wall = _first(profile, dz, size, _sacrum(path, lowest, dz, size))
        near = (abs(rays-outline) <= 5*size).mean(1)         # between the rings: enough of the walls near where they should be
        moved = np.where(rings[:, None], _middle(rays, path, WALL_MM*size), _middle(outline, path, np.inf))
        path = _through(np.column_stack((at, moved))[rings | (near > .4)], at, 4*size)
    for _ in range(2):          # once more, only from rings that lie on the outline themselves
        if rings.any():
            limit = _walls(rays, rings, dz, size)
            seen = rays <= limit + NEAR_MM*size
            rings = _rings(seen) & inner
    if not rings.any():
        return (slice(0), False, 0., line[[0, -1], :3]) if sure else None
    if not sure and not _is_spine(seen[inner], at[inner], line, worth, step, dz, size):
        return None

    # a thin wall that leans a lot has few others round it in the next slices: here a line of three counts as a wall
    sacrum = _sacrum(path, lowest, dz, size)
    blocked, lost = _blocked(firm | _firm(solid, 3, (1, 3, 3)), rings, path, origin, spacing, size, sacrum, lowest)
    marrow = _marrow(soft, spacing, path-origin, profile, size)
    low, top = _ends(blocked, marrow, show)
    low = _lost(low, bony, firm, seen[:, FRONT].mean(1) >= .5, spacing, path-origin, size, neck)
    front = _shows(profile, faint) | ((bony <= limit+NEAR_MM*size)[:, FRONT].mean(1) >= .5)
    near = int(round(6*size/dz))         # short gaps in it don't count, but it goes on past neither end
    front |= ndi.binary_closing(np.pad(front, near+1), np.ones(2*near+1, bool))[near+1:-near-1]
    settled = _settled(seen, abs(rays-limit) <= NEAR_MM*size, front, marrow | lost, (low, top), dz, size,
                       (first == 0, last == n), sacrum)

    beside, filled = _fill(settled, np.where(seen, rays, limit), path-origin, solid, free, corner, bone.shape[1:], spacing)
    full = np.flatnonzero(filled.any((1, 2)))
    ends = (full if len(full) else np.flatnonzero(inner))[[0, -1]]
    unseen = float(1-seen[full].mean()) if len(full) else 0.
    return (slice(first, last), *beside), filled, unseen, np.column_stack((at, path))[ends]


def _plugs(canal, guessed, spacing):
    """Which of the bone that is only a guess fills up the canal. Not the rims: the fixes smooth a wall by
    a voxel or two, and that is no plug. Nor what nowhere closes it, its back half too: where a broken vertebra bulges
    into the canal, its soft marrow was filled in rightly, and its back wall can be too faint to tell. (Where that
    touches a plug, the two can't be told apart. So whoever reads the result is told where bone was taken out.)"""
    out = np.zeros(canal.shape, bool)
    square = np.ones((3, 3), bool)
    thick = max(1, int(round(PLUG_MM/2/min(spacing[1:]))))
    for z in np.flatnonzero((canal & guessed).any((1, 2))):
        check()
        inside = canal[z] & guessed[z]
        core = ndi.binary_erosion(inside, square, iterations=thick)
        if core.any():
            out[z] = ndi.binary_dilation(core, square, iterations=thick+1, mask=inside)
    row = np.arange(canal.shape[1])[:, None]
    for where in ndi.find_objects(out.view(np.uint8)):
        labels, count = ndi.label(out[where], np.ones((3, 3, 3), bool))
        most = np.zeros(count+1)
        for level, whole in zip(labels, canal[where[0]]):
            check()
            behind = whole & (2*row > whole.argmax(0) + len(row)-1-whole[::-1].argmax(0))
            most = np.maximum(most, np.minimum(*(np.bincount(level[part[where[1:]]], minlength=count+1)/max(1, np.count_nonzero(part))
                                                 for part in (whole, behind))))
        out[where] &= (most >= PLUG_SHARE)[labels]
    return out


def find_canal(hu, bone, discs, taken, spacing, log=None, guessed=None):
    """Fill the space inside the spinal canal. Returns (mask, info): what is filled and where, and
    in info["missing"] every stretch with vertebrae round it that stays open.
    guessed: which of the bone is only the guess of an automatic fix. Such a fix now and then takes a stretch of
    the canal for marrow and fills it up, and then the walls can't be followed there. So look first at the
    bone the scan shows, and then again at all of it but what fills up the canal found. (Not only the first
    look: without the marrow filled in, a vertebra with a thin back wall is open to the canal.) Only there the
    canal lies over bone, and there it isn't bone."""
    if guessed is not None and (bone & guessed).any():
        first, _ = find_canal(hu, bone & ~guessed, discs, taken, spacing)
        plugs = _plugs(first, bone & guessed, spacing)
        if plugs.any():
            bone = bone & ~plugs
    check()
    mask = np.zeros(bone.shape, bool)
    info = dict(found=False, ml=0., from_mm=None, to_mm=None, missing=[], open_share=0.,
                note="Could not follow a spinal canal surrounded by bone.")
    if min(bone.shape) < 3:
        return mask, info
    n = len(bone)
    spacing = dz, sy, sx = tuple(float(s) for s in spacing)
    walls, step = _coarse(bone, discs, spacing)
    line, worth, size = _search(walls, step, hu, spacing)
    canal = _follow(hu, bone, discs, taken, spacing, line, worth, step[0], size) if len(line) else None
    disc = np.array([np.count_nonzero(level) for level in discs])*sy*sx         # how much of it there is in every slice
    if canal:
        where, filled, unseen, points = canal
        mask[where] = filled
    else:
        # no canal to be seen anywhere, but where there are discs there is a spine
        there = np.flatnonzero(disc)
        if disc.sum()*dz < DISC_MM3:
            return mask, info
        points = [((z+.5)*dz, *((np.argwhere(discs[z]).mean(0)+.5)*(sy, sx) + (20, 0))) for z in there[[0, -1]]]
    full = mask.any((1, 2))
    # how far there are vertebrae round the canal
    highest = dz*(1+np.flatnonzero(disc >= 100).max(initial=-1))
    start, stop = (_carry_on(walls, step, size, point, way, highest) for point, way in zip(points, (-1, 1)))
    inside = np.zeros(n, bool)
    inside[int(round(start/dz)):int(round(stop/dz))] = True
    for run in _runs(inside & ~full):
        info["missing"].append(dict(from_mm=float(run[0]*dz), to_mm=float((run[-1]+1)*dz),
                                    text="Could not follow the walls of the spinal canal here."))
    if full.any():
        zs = np.flatnonzero(full)
        info.update(found=True, ml=float(mask.sum()*np.prod(spacing)/1000), from_mm=float(zs[0]*dz),
                    to_mm=float((zs[-1]+1)*dz), open_share=unseen, note="")
    if log:
        log(f"Spinal canal: {info['ml']:.0f} ml filled over {full.sum()*dz:.0f} mm; "
            f"{sum(m['to_mm']-m['from_mm'] for m in info['missing']):.0f} mm left open")
    return mask, info
