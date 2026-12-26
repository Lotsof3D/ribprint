"""What each part of the scan is: rib, breastbone, rib cartilage or spine, from two small trained networks.

Everything happens on this computer. The networks are two files that come with ribprint; nothing is
downloaded, sent or reported, and this module opens no connection. It only says what a place most likely is. It has
mostly seen whole cartilage and draws straight across a tear, so where a part ends, and whether it is torn, is
never taken from here: see evidence.py."""
from __future__ import annotations

import os

import numpy as np

from .stopping import check, ndi

BACK, RIB, STERNUM, CARTILAGE, SPINE = range(5)
HERE = os.path.dirname(__file__)
RIBS_FILE, SPINE_FILE = (os.path.join(HERE, n) for n in ("anatomy.onnx", "anatomy_spine.onnx"))
VOXEL_MM = 1.5                                  # what both networks were trained on:
PATCH = 128                                     # ...cubes of this many voxels,
STEP = 0.8                      # of a cube from one to the next. Half (0.5) takes 1.2 to 2.5 times as long for the same answer:
                                # at most 0.006 better overlap with the labels on six real scans
RIBS_HU = -110.0, 1302.0, 291.98966, 261.53174  # ...with the brightness cut off and scaled like this
SPINE_HU = -96.0, 1514.0, 367.3293, 320.85874
SPINE_ROOM_MM = 45.0                            # the spine reaches this far behind the ribs
OFF_CENTER_MM = 30.0
SPINE_WIDE = 176                                # ...and this many voxels wide is enough for a sacrum that sits off center
LEAST_ML = 40.0                                 # less rib than this found: not a chest the networks know


def available() -> bool:
    """Whether the networks and what runs them are here (a copy from source can lack them)."""
    if not (os.path.exists(RIBS_FILE) and os.path.exists(SPINE_FILE)):
        return False
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def look(hu, spacing, log, progress=None):
    """(find_parts for this scan, None), or (None, why not): then the older rules name the parts, and that is said."""
    tell = progress or (lambda *a: None)
    if not available():
        why = "The part of ribprint that recognizes ribs and cartilage is missing from this copy"
    else:
        from .segment import body_mask
        text = "Recognizing the ribs, cartilage and spine"
        tell(0.0, text)
        try:
            parts = find_parts(hu, spacing, body_mask(hu), progress=lambda x: tell(x, text))
        except MemoryError:
            parts, why = None, "There wasn't enough memory to recognize the ribs and cartilage"
        else:
            if parts is not None:
                log("Ribs, breastbone, cartilage and spine named by the trained networks, on this computer")
                return parts, None
            why = "ribprint didn't recognize a rib cage in this scan"
    log(why + ": the older rules name the parts")
    return None, why + ", so it used its older rules. They make more mistakes: compare the model with the slices."


def _session(file, threads=None):
    import onnxruntime as ort
    ort.disable_telemetry_events()              # (Microsoft's Windows builds can report usage to Windows)
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads or max(1, (os.cpu_count() or 2) - 1)
    o.enable_cpu_mem_arena = False
    return ort.InferenceSession(file, o, providers=["CPUExecutionProvider"])


def _starts(n):
    """Where the cubes start along one side, evenly spread."""
    steps = int(np.ceil((n - PATCH) / (PATCH * STEP))) + 1
    return np.round(np.linspace(0, n - PATCH, steps)).astype(int) if steps > 1 else np.array([0])


def _weight():
    g = np.exp(-0.5 * ((np.arange(PATCH) - (PATCH - 1) / 2) / (PATCH / 8)) ** 2)
    w = (g[:, None, None] * g[:, None] * g).astype(np.float32)
    return np.maximum(w / w.max(), 1e-4)


def _vote(small, file, scale, parts, threads, tell):
    """What the network in `file` makes of `small` (1.5 mm voxels, HU, the network's way round): a score for each part."""
    low, high, mean, std = scale
    size = np.array(small.shape)
    pad = [((max(PATCH - n, 0)) // 2, (max(PATCH - n, 0) + 1) // 2) for n in size]
    full = np.pad((np.clip(small, low, high) - mean) / std, pad, constant_values=(low - mean) / std).astype(np.float32)
    votes, seen, w, net = np.zeros((parts, *full.shape), np.float32), np.zeros(full.shape, np.float32), _weight(), _session(file, threads)
    places = [(z, y, x) for z in _starts(full.shape[0]) for y in _starts(full.shape[1]) for x in _starts(full.shape[2])]
    for i, (z, y, x) in enumerate(places):
        check()
        tell(i / len(places))
        s = np.s_[z:z + PATCH, y:y + PATCH, x:x + PATCH]
        votes[(slice(None), *s)] += net.run(None, {"scan": np.ascontiguousarray(full[s])[None, None]})[0][0] * w
        seen[s] += w
    for v in votes:
        v /= seen
    return votes[(slice(None), *(slice(a, a + n) for (a, _), n in zip(pad, size)))]


def _spine_box(ribs):
    """Where to look for the spine: around the back ends of the ribs, over the whole height. None if there are none."""
    at = np.argwhere(ribs)
    if len(at) * VOXEL_MM ** 3 / 1000 < LEAST_ML:
        return None
    # (network's way round: the back comes first) the ribs reach furthest in toward the middle at the back
    y0, y1 = np.percentile(at[:, 1], (0.5, 99.5))
    mid = np.median(at[:, 2])
    if abs(mid - ribs.shape[2] / 2) * VOXEL_MM > OFF_CENTER_MM:       # ribs on one side only: the spine is not at their
        across = slice(None)                                          # middle, so look all the way across
    else:
        across = slice(max(int(mid) - SPINE_WIDE // 2, 0), int(mid) + SPINE_WIDE // 2)
    k, deep = int(SPINE_ROOM_MM / VOXEL_MM), int((y1 - y0) * 0.55)
    return (slice(None), slice(max(int(y0) - k, 0), int(y0) + max(deep, PATCH - k)), across)


def find_parts(hu: np.ndarray, spacing, body: np.ndarray | None = None, threads=None, progress=None) -> np.ndarray | None:
    """BACK, RIB, STERNUM, CARTILAGE or SPINE for every voxel of the scan (z, y, x in LPS order, HU), or None if there
    is hardly any rib in it. body: where the person is; nothing outside is looked at."""
    tell = progress or (lambda share: None)
    whole = hu.shape
    box = tuple(slice(0, n) for n in whole)
    if body is not None and body.any():
        box = tuple(slice(max(s.start - 4, 0), s.stop + 4) for s in ndi.find_objects(body.astype(np.uint8))[0])
    part = hu[box].astype(np.float32)
    shape = part.shape
    zoom = np.array(spacing, float) / VOXEL_MM
    if np.abs(zoom - 1).max() > 0.01:
        part = ndi.zoom(part, zoom, order=3, mode="nearest", grid_mode=True)
    check()
    small = part[:, ::-1, ::-1]                 # the networks know scans the other way round, side to side and front to back
    votes = np.full((5, *small.shape), -99.0, np.float32)
    votes[:4] = _vote(small, RIBS_FILE, RIBS_HU, 4, threads, lambda x: tell(0.8 * x))
    where = _spine_box(votes[:4].argmax(0) == RIB)
    if where is None:
        return None
    back, spine = _vote(small[where], SPINE_FILE, SPINE_HU, 2, threads, lambda x: tell(0.8 + 0.2 * x))
    # as far above "nothing" as the second network puts it: so it has to beat what the first one is sure of
    votes[(SPINE, *where)] = votes[(BACK, *where)] + spine - back
    del back, spine, part, small
    votes = votes[:, :, ::-1, ::-1]
    out = np.zeros(whole, np.uint8)
    if votes.shape[1:] == shape:
        out[box] = votes.argmax(0)
        return out
    # back to the scan's own voxels, one part at a time: only two of them are ever held
    top, mine = None, np.zeros(shape, np.uint8)
    for k in range(len(votes)):
        check()
        v = ndi.zoom(votes[k], np.array(shape) / votes.shape[1:], order=1, mode="nearest", grid_mode=True)
        if top is None:
            top = v
        else:
            more = v > top
            mine[more] = k
            np.maximum(top, v, out=top)
    out[box] = mine
    return out
