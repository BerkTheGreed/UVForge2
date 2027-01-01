"""UV validation helpers of the test runner (run inside Blender). They share no code with the add-on."""

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree


def _read(items, name, size=1, kind=np.int32):
    out = np.empty(len(items) * size, kind)
    items.foreach_get(name, out)
    return out.reshape(-1, size) if size > 1 else out


def uvs(obj):
    """Active UVs, one row per loop"""
    return _read(obj.data.uv_layers.active.uv, "vector", 2, np.float32).astype(float)


def uv_triangles(obj):
    """(UV triangles, area of each in the mesh, its polygon)"""
    me = obj.data
    me.calc_loop_triangles()
    co = _read(me.vertices, "co", 3, np.float32).astype(float)[_read(me.loop_triangles, "vertices", 3)]
    area = 0.5 * np.linalg.norm(np.cross(co[:, 1] - co[:, 0], co[:, 2] - co[:, 0]), axis=1)
    return uvs(obj)[_read(me.loop_triangles, "loops", 3)], area, _read(me.loop_triangles, "polygon_index")


def _sides(obj):
    """(start, end, first and last vertex, edge, polygon) of every loop. start, end: UVs along its edge"""
    me, uv = obj.data, uvs(obj)
    first, count = _read(me.polygons, "loop_start"), _read(me.polygons, "loop_total")
    after = np.arange(len(uv)) + 1
    after[first + count - 1] = first
    v = _read(me.loops, "vertex_index")
    return uv, uv[after], v, v[after], _read(me.loops, "edge_index"), np.repeat(np.arange(len(first)), count)


def uv_island_ids(obj, eps=1e-5):
    """Number of the UV island of every polygon. Polygons hang together where they share their UVs along an edge."""
    p, q, v, w, edge, poly = _sides(obj)
    order = np.argsort(edge, kind="stable")
    a, b = order[:-1], order[1:]
    same = edge[a] == edge[b]
    a, b = a[same], b[same]
    turn = (v[a] == w[b])[:, None]
    start, end = np.where(turn, q[b], p[b]), np.where(turn, p[b], q[b])
    joined = (np.abs(p[a] - start) < eps).all(1) & (np.abs(q[a] - end) < eps).all(1)
    root = list(range(len(obj.data.polygons)))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for i, j in zip(poly[a[joined]].tolist(), poly[b[joined]].tolist()):
        root[find(i)] = find(j)
    return np.unique([find(i) for i in range(len(root))], return_inverse=True)[1]


def nearest_face(obj, co):
    """Index of the face of ``obj`` nearest to object-space ``co``."""
    me = obj.data
    bvh = BVHTree.FromPolygons([v.co for v in me.vertices], [tuple(p.vertices) for p in me.polygons])
    return bvh.find_nearest(Vector(co))[2]


def _texels(tri_uv, res):
    """(triangle, texel) of every texel whose center lies inside a triangle"""
    t = tri_uv * res - 0.5
    lo = np.clip(np.ceil(t.min(1)), 0, res).astype(int)
    size = np.maximum(np.clip(np.floor(t.max(1)) + 1, 0, res).astype(int) - lo, 0)
    n = size.prod(1)
    k = np.repeat(np.arange(len(t)), n)
    i = np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n)
    x, y = lo[k, 0] + i % size[k, 0], lo[k, 1] + i // size[k, 0]
    p = t[k]
    side = [(p[:, j, 0] - p[:, j - 1, 0]) * (y - p[:, j - 1, 1]) - (p[:, j, 1] - p[:, j - 1, 1]) * (x - p[:, j - 1, 0])
            for j in range(3)]
    inside = (np.min(side, 0) > 1e-6) | (np.max(side, 0) < -1e-6)
    return k[inside], (y * res + x)[inside]


def overlap_ratio(tri_uv, res=1024):
    """(share of the covered texels that are covered more than once, share of the texture that is covered)"""
    count = np.bincount(_texels(tri_uv, res)[1], minlength=res * res)
    return float((count > 1).sum() / max((count > 0).sum(), 1)), float((count > 0).mean())


def padding(obj, most):
    """Smallest distance between two UV islands, ``most`` when they are farther apart"""
    p, q, _v, _w, edge, poly = _sides(obj)
    ids = uv_island_ids(obj)
    # outline: sides without a partner in the same island
    key = np.sort(np.round(np.concatenate([p, q], 1) / 1e-5).astype(np.int64).view(np.int64).reshape(-1, 2, 2), axis=1)
    _names, at, count = np.unique(
        np.column_stack([edge, key.reshape(-1, 4)]), axis=0, return_inverse=True, return_counts=True
    )
    rim = np.flatnonzero(count[at.reshape(-1)] == 1)
    steps = np.maximum(np.ceil(np.linalg.norm(q[rim] - p[rim], axis=1) / (0.25 * most)), 1).astype(int)
    k = np.repeat(rim, steps)
    share = (np.arange(len(k)) - np.repeat(np.cumsum(steps) - steps, steps)) / np.repeat(steps, steps)
    spots, own = p[k] + share[:, None] * (q[k] - p[k]), ids[poly[k]]
    tree = KDTree(len(spots))
    for i, (x, y) in enumerate(spots.tolist()):
        tree.insert((x, y, 0.0), i)
    tree.balance()
    near = most
    for (x, y), island in zip(spots.tolist(), own.tolist()):
        for _co, j, d in tree.find_range((x, y, 0.0), near):
            if own[j] != island:
                near = min(near, d)
    return near


def density(obj, pick):
    """Mean texel density (UV length per length) of the polygons for which pick(polygon) holds"""
    tri_uv, area, poly = uv_triangles(obj)
    on = np.array([bool(pick(p)) for p in obj.data.polygons])[poly]
    return float(np.sqrt(np.abs(signed_area(tri_uv[on])).sum() / max(area[on].sum(), 1e-30)))


def signed_area(tri_uv):
    a, b = tri_uv[:, 1] - tri_uv[:, 0], tri_uv[:, 2] - tri_uv[:, 0]
    return 0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])


def report(obj):
    """overlap (of anything), pack_overlap (of different islands), coverage, in_bounds, distortion (of areas), flipped
    (share of triangles that lie the wrong way round), islands"""
    tri_uv, area, poly = uv_triangles(obj)
    ids = uv_island_ids(obj)
    overlap, coverage = overlap_ratio(tri_uv)
    k, texel = _texels(tri_uv, 1024)
    pairs = np.unique(texel.astype(np.int64) * (len(ids) + 1) + ids[poly[k]])
    several = np.unique(pairs // (len(ids) + 1), return_counts=True)[1] > 1
    signed, ok = signed_area(tri_uv), area > 1e-12
    scale = np.abs(signed[ok]).sum() / area[ok].sum()
    off = np.log(np.maximum(np.abs(signed[ok]) / (area[ok] * scale), 1e-6))
    return dict(
        overlap=overlap,
        pack_overlap=float(several.mean()) if len(several) else 0.0,
        coverage=coverage,
        in_bounds=bool((tri_uv >= -1e-4).all() and (tri_uv <= 1 + 1e-4).all()),
        distortion=float(np.sqrt((area[ok] * off**2).sum() / area[ok].sum())),
        flipped=float((signed[ok] < 0).mean()),
        islands=int(ids.max()) + 1,
    )
