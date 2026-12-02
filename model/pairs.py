"""Helpers for reading and editing the correspondence list.

Sides are addressed with the strings ``'CAGE'`` and ``'TARGET'`` everywhere in
the add-on; :func:`points` maps a side to the matching point collection.
"""

import colorsys

SIDES = ('CAGE', 'TARGET')


def other(side):
    return 'TARGET' if side == 'CAGE' else 'CAGE'


def settings(context):
    return context.scene.mesh_wrap


def obj_for(mw, side):
    return mw.cage if side == 'CAGE' else mw.target


def points(pair, side):
    return pair.cage_points if side == 'CAGE' else pair.target_points


def coords(pair, side):
    return [tuple(p.co) for p in points(pair, side)]


def set_coords(pair, side, cos):
    coll = points(pair, side)
    coll.clear()
    for co in cos:
        coll.add().co = co


# ---------------------------------------------------------------- status ---

def has_side(pair, side):
    return len(points(pair, side)) > 0


def is_point_pair(pair):
    """A single landmark on each side (or on the one side drawn so far)."""
    counts = [len(pair.cage_points), len(pair.target_points)]
    drawn = [c for c in counts if c]
    return bool(drawn) and all(c == 1 for c in drawn)


def is_complete(pair):
    n_c, n_t = len(pair.cage_points), len(pair.target_points)
    if not n_c or not n_t:
        return False
    # a point on one side must be matched by a point on the other
    return (n_c == 1) == (n_t == 1)


def missing_side(pair):
    """The side still to be drawn, or None when both exist."""
    if not pair.cage_points:
        return 'CAGE'
    if not pair.target_points:
        return 'TARGET'
    return None


def sample_count(pair):
    return 1 if is_point_pair(pair) else max(2, pair.samples)


# ------------------------------------------------------------- resampling ---

# (scene, uid, side) -> (source points, points last written from them), so
# stepping the count down and back up resamples the original shape instead of
# losing detail each time.  Any other edit of the points starts a new source.
_SOURCES = {}
_QUIET = [0]


def set_samples_quietly(pair, count):
    """Set ``pair.samples`` without the sidebar's resample-on-change (for
    code that has already placed the points itself)."""
    _QUIET[0] += 1
    try:
        pair.samples = count
    finally:
        _QUIET[0] -= 1


def resample_pair(context, pair, count):
    """Respace both halves of ``pair`` to ``count`` points with the editor's
    resampling (:func:`sampling.resample_stroke`, as for clicked points),
    snapped back onto the surface.  Halves that already have ``count``
    points are left alone."""
    import numpy as np

    from . import display, sampling, snapping
    if _QUIET[0] or is_point_pair(pair) or count < 2:
        return
    scene = pair.id_data
    mw = getattr(scene, "mesh_wrap", None)
    if mw is None:
        return
    depsgraph = None
    for side in SIDES:
        cur = coords(pair, side)
        obj = obj_for(mw, side)
        if len(cur) < 2 or len(cur) == count or obj is None:
            continue
        slot = (scene.name, pair.uid, side)
        src, last = _SOURCES.get(slot, (None, None))
        if last is None or len(last) != len(cur) or not np.allclose(
                np.asarray(last), np.asarray(cur), atol=1e-7):
            src = cur
        closed = pair.closed and len(src) > 2
        # exactly what the editor does with clicked points: world space,
        # Catmull-Rom through the points, even arc-length spacing
        M = np.array(obj.matrix_world)
        world = np.asarray(src, float) @ M[:3, :3].T + M[:3, 3]
        pts = sampling.resample_stroke(world, 'POINTS', closed, count)
        pts = (pts - M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T
        if depsgraph is None:
            depsgraph = context.evaluated_depsgraph_get()
        pts = snapping.to_side(mw, side, depsgraph, pts)
        out = [tuple(map(float, p)) for p in pts]
        set_coords(pair, side, out)
        _SOURCES[slot] = (src, [tuple(p.co) for p in points(pair, side)])
    display.invalidate(pair.uid)


# ------------------------------------------------------- mirror twins ---

# A curve's mirrored twin is recognised by shape: both curves resampled to
# TWIN_SAMPLES points, mean nearest-point distance both ways within
# TWIN_SHAPE_TOL of the curve's extent plus TWIN_SIZE_TOL of the mesh size.
TWIN_SAMPLES = 32
TWIN_SHAPE_TOL = 0.05
TWIN_SIZE_TOL = 0.005


def size_local(obj):
    """Largest dimension of ``obj`` in its own (local) units."""
    scale = max(abs(s) for s in obj.matrix_world.to_scale()) or 1.0
    return max(max(obj.dimensions) / scale, 1e-6)


def mirror_twin(mw, pair, side):
    """The pair whose ``side`` curve is the mirror image of ``pair``'s
    across local X, or None.  It can be ``pair`` itself: a curve across the
    centre (lip line) mirrors onto itself.

    Twins aren't linked in the data (templates, Mirror, hand-drawn curves),
    so they are recognised by shape, as the template guide does; direction,
    start point and point count don't matter."""
    import numpy as np

    from . import sampling
    obj = obj_for(mw, side)
    mine = coords(pair, side)
    if not mine or obj is None:
        return None
    n = TWIN_SAMPLES if len(mine) > 1 else 1
    mirrored = sampling.resample(mine, n, pair.closed) * (-1.0, 1.0, 1.0)
    extent = float(np.ptp(mirrored, axis=0).max()) if n > 1 else 0.0
    tol = TWIN_SHAPE_TOL * extent + TWIN_SIZE_TOL * size_local(obj)
    best = None
    for other_pair in mw.pairs:
        cos = coords(other_pair, side)
        if not cos or (len(cos) > 1) != (n > 1):
            continue
        theirs = sampling.resample(cos, n, other_pair.closed)
        d = np.linalg.norm(mirrored[:, None] - theirs[None], axis=2)
        score = max(float(d.min(axis=1).mean()), float(d.min(axis=0).mean()))
        if score <= tol and (best is None or score < best[0]):
            best = (score, other_pair)
    return None if best is None else best[1]


def twin_of(mw, pair):
    """The other pair mirroring ``pair`` across X (checked on the cage,
    then the target), or None, also for a pair that is its own mirror."""
    for side in SIDES:
        twin = mirror_twin(mw, pair, side)
        if twin is not None:
            return None if twin.uid == pair.uid else twin
    return None


def mirror_samples(context, pair):
    """With Mirror X on, give ``pair``'s mirrored twin the same point count
    (respaced along its own shape).  Returns the twin it changed, or None."""
    scene = pair.id_data
    mw = getattr(scene, "mesh_wrap", None)
    if _QUIET[0] or mw is None or not mw.symmetry or is_point_pair(pair):
        return None
    count = pair.samples
    twin = twin_of(mw, pair)
    if twin is None or is_point_pair(twin):
        return None
    if twin.samples == count and all(
            len(points(twin, s)) in (0, count) for s in SIDES):
        return None
    set_samples_quietly(twin, count)
    resample_pair(context, twin, count)
    return twin


def counts(mw):
    complete = sum(1 for p in mw.pairs if is_complete(p))
    return complete, len(mw.pairs) - complete


def matched_sample_total(mw):
    return sum(sample_count(p) for p in mw.pairs
               if p.enabled and is_complete(p))


def active_pair(mw):
    if 0 <= mw.pair_index < len(mw.pairs):
        return mw.pairs[mw.pair_index]
    return None


def index_of_uid(mw, uid):
    for i, p in enumerate(mw.pairs):
        if p.uid == uid:
            return i
    return -1


def by_uid(mw, uid):
    i = index_of_uid(mw, uid)
    return mw.pairs[i] if i >= 0 else None


# ------------------------------------------------------------- creation ---

_GOLDEN = 0.6180339887498949


def palette_color(k):
    """Distinct, saturated colour for the k-th pair (golden-ratio hues)."""
    hue = (0.08 + k * _GOLDEN) % 1.0
    sat = 0.62 if k % 2 else 0.74
    return colorsys.hsv_to_rgb(hue, sat, 0.98)


def new_pair(mw, name=None):
    mw.uid_counter += 1
    uid = mw.uid_counter
    pair = mw.pairs.add()
    pair.uid = uid
    pair.name = name or f"Pair {uid}"
    pair.color = palette_color(uid - 1)
    pair.samples = mw.default_samples
    mw.pair_index = len(mw.pairs) - 1
    return pair


def remove(mw, index):
    if not 0 <= index < len(mw.pairs):
        return
    mw.pairs.remove(index)
    if mw.pair_index >= len(mw.pairs):
        mw.pair_index = len(mw.pairs) - 1
    elif mw.pair_index > index:
        mw.pair_index -= 1


# ------------------------------------------------------------ snapshots ---
# Used by the curve editor's private undo history.

_FIELDS = ('uid', 'name', 'closed', 'samples', 'weight', 'lock', 'hidden',
           'enabled')


def snapshot(mw):
    data = []
    for p in mw.pairs:
        rec = {f: getattr(p, f) for f in _FIELDS}
        rec['color'] = tuple(p.color)
        rec['CAGE'] = coords(p, 'CAGE')
        rec['TARGET'] = coords(p, 'TARGET')
        data.append(rec)
    return {'pairs': data, 'index': mw.pair_index,
            'uid_counter': mw.uid_counter}


def restore(mw, snap):
    mw.pairs.clear()
    for rec in snap['pairs']:
        p = mw.pairs.add()
        for f in _FIELDS:
            setattr(p, f, rec[f])
        p.color = rec['color']
        set_coords(p, 'CAGE', rec['CAGE'])
        set_coords(p, 'TARGET', rec['TARGET'])
    mw.uid_counter = max(mw.uid_counter, snap['uid_counter'])
    mw.pair_index = min(snap['index'], len(mw.pairs) - 1)
