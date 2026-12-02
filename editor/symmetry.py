"""The X symmetry line: where a mesh crosses the world X=0 plane.

Drawn on the meshes in the editor while X symmetry is on, so the artist can
see the centre line strokes snap to and can't cross.  While the centre-line
tolerance is being set, two lighter lines show the band it covers.  The slice is computed
once per mesh (vectorised, on native-typed arrays so it stays quick on
multi-million-face targets) and kept as a GPU batch until the mesh or its
transform changes.
"""

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix

from ..model import meshdata
from . import paint

COLOR = (1.0, 0.24, 0.32, 0.85)     # Blender's X-axis red
WIDTH = 1.75
DEPTH_BIAS = 2e-4                   # pull the line just in front of the surface
ORTHO_BIAS = 0.01                   # same, orthographic: fraction of view distance

BAND_COLOR = (1.0, 0.55, 0.6, 0.7)  # tolerance band: lighter red
BAND_WIDTH = 1.25
BAND_REACH = 0.02                  # band cache covers +-2% of the mesh size

_CACHE = {}       # object name -> (key, batch or None)
_BAND = {}        # object name -> (key, reach, near-plane data, {offset: batch})


def _key(obj, mesh):
    m = obj.matrix_world
    return (len(mesh.vertices), len(mesh.edges), len(mesh.polygons),
            tuple(round(m[i][j], 6) for i in range(4) for j in range(4)))


def _near_plane(obj, mesh, reach):
    """The part of ``mesh`` that can cross a plane X = c with |c| <= reach
    (world units): those edges' end points and the face loops through them.
    Built once in a full pass; slicing it at any such c is then cheap, even
    on multi-million-face meshes."""
    nv, ne, nl = len(mesh.vertices), len(mesh.edges), len(mesh.loops)
    if not nv or not ne or not nl:
        return None
    M = np.array(obj.matrix_world, dtype=np.float64)
    co = meshdata.positions(mesh)
    x = co @ M[0, :3].astype(np.float32) + np.float32(M[0, 3])

    ev = meshdata.edge_vertices(mesh)
    xa, xb = x[ev[:, 0]], x[ev[:, 1]]
    near = (np.minimum(xa, xb) <= reach) & (np.maximum(xa, xb) >= -reach)
    del xa, xb
    eidx = np.flatnonzero(near)
    if not len(eidx):
        return None
    a, b = ev[eidx, 0], ev[eidx, 1]
    del ev
    sub_of_edge = np.full(ne, -1, np.int64)
    sub_of_edge[eidx] = np.arange(len(eidx))

    edge_of_loop = meshdata.corner_edges(mesh)
    lidx = np.flatnonzero(near[edge_of_loop])
    loop_edge = sub_of_edge[edge_of_loop[lidx]]
    del edge_of_loop, sub_of_edge
    starts = meshdata.face_starts(mesh)
    face = np.searchsorted(starts, lidx, side='right') - 1
    # loops are in face order: renumber the faces compactly
    face = np.cumsum(np.r_[0, face[1:] != face[:-1]])
    return {"M": M, "xa": x[a].astype(np.float64),
            "xb": x[b].astype(np.float64), "ca": co[a], "cb": co[b],
            "loop_edge": loop_edge, "face": face}


def _slice(near, c):
    """World-space segments (2k, 3) where the mesh crosses X = c."""
    if near is None:
        return np.zeros((0, 3), np.float32)
    xa, xb = near["xa"], near["xb"]
    cross = (xa > c) != (xb > c)
    cidx = np.flatnonzero(cross)
    if not len(cidx):
        return np.zeros((0, 3), np.float32)
    t = ((xa[cidx] - c) / (xa[cidx] - xb[cidx]))[:, None]
    ca, cb = near["ca"][cidx], near["cb"][cidx]
    local = ca + t * (cb - ca)
    M = near["M"]
    world = local @ M[:3, :3].T + M[:3, 3]
    world[:, 0] = c
    point_of_edge = np.full(len(xa), -1, np.int64)
    point_of_edge[cidx] = np.arange(len(cidx))

    # pair up the crossing edges face by face
    lmask = cross[near["loop_edge"]]
    crossing_edges = near["loop_edge"][lmask]
    face = near["face"][lmask]
    if not len(face):
        return np.zeros((0, 3), np.float32)
    # faces crossed an even number of times: consecutive crossings pair up
    first = np.r_[True, face[1:] != face[:-1]]
    rank = np.arange(len(face)) - np.maximum.accumulate(
        np.where(first, np.arange(len(face)), 0))
    count = np.bincount(face)[face]
    keep = (count % 2 == 0)
    sel = np.flatnonzero(keep & (rank % 2 == 0))
    sel = sel[sel + 1 < len(face)]
    sel = sel[face[sel + 1] == face[sel]]
    p0 = point_of_edge[crossing_edges[sel]]
    p1 = point_of_edge[crossing_edges[sel + 1]]
    segs = np.empty((2 * len(sel), 3), np.float32)
    segs[0::2] = world[p0]
    segs[1::2] = world[p1]
    return segs


def plane_segments(obj, mesh, offset=0.0):
    """World-space line segments (2k, 3) where ``mesh`` crosses X=offset."""
    return _slice(_near_plane(obj, mesh, abs(offset)), offset)


def batch_for(obj, mesh):
    """Cached GPU batch of the symmetry line on ``obj`` (or None)."""
    key = _key(obj, mesh)
    hit = _CACHE.get(obj.name)
    if hit is not None and hit[0] == key:
        return hit[1]
    segs = plane_segments(obj, mesh)
    batch = None
    if len(segs):
        batch = batch_for_shader(paint.shader('POLYLINE_UNIFORM_COLOR'),
                                 'LINES', {"pos": segs})
    _CACHE[obj.name] = (key, batch)
    return batch


def _band(obj, mesh, offset):
    """Cached GPU batch of the lines at X = +-offset on ``obj`` (or None)."""
    key = _key(obj, mesh)
    hit = _BAND.get(obj.name)
    if hit is None or hit[0] != key or hit[1] < offset:
        reach = max(3.0 * offset, BAND_REACH * max(obj.dimensions))
        hit = (key, reach, _near_plane(obj, mesh, reach), {})
        _BAND[obj.name] = hit
    batches = hit[3]
    k = round(float(offset), 9)
    if k not in batches:
        if len(batches) > 32:
            batches.clear()
        segs = np.concatenate((_slice(hit[2], k), _slice(hit[2], -k)))
        batches[k] = (batch_for_shader(paint.shader('POLYLINE_UNIFORM_COLOR'),
                                       'LINES', {"pos": segs})
                      if len(segs) else None)
    return batches[k]


def _draw_batch(batch, color, width):
    proj = gpu.matrix.get_projection_matrix()
    bias = Matrix.Identity(4)
    if abs(proj[3][3]) > 0.5:
        # orthographic: scaling depth does nothing near the view centre, so
        # shift by a fixed distance toward the viewer (scaled with the zoom)
        rv3d = getattr(bpy.context, "region_data", None)
        dist = rv3d.view_distance if rv3d is not None else 1.0
        bias[2][3] = -ORTHO_BIAS * dist * abs(proj[2][2])
    else:
        bias[2][2] = 1.0 - DEPTH_BIAS
    sh = paint.shader('POLYLINE_UNIFORM_COLOR')
    with gpu.matrix.push_pop_projection():
        gpu.matrix.load_projection_matrix(bias @ proj)
        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('LESS_EQUAL')
        gpu.state.depth_mask_set(False)
        sh.bind()
        sh.uniform_float("color", color)
        sh.uniform_float("lineWidth", width)
        sh.uniform_float("viewportSize", paint._viewport())
        batch.draw(sh)
        gpu.state.depth_test_set('NONE')
        gpu.state.blend_set('NONE')


def draw(obj, mesh, band=0.0):
    """POST_VIEW: the symmetry line on ``obj``, depth-tested, plus the
    centre-line tolerance band (lines at X = +-band) when ``band`` > 0."""
    batch = batch_for(obj, mesh)
    if batch is not None:
        _draw_batch(batch, COLOR, WIDTH)
    if band > 0.0:
        batch = _band(obj, mesh, band)
        if batch is not None:
            _draw_batch(batch, BAND_COLOR, BAND_WIDTH)


def invalidate():
    _CACHE.clear()
    _BAND.clear()
