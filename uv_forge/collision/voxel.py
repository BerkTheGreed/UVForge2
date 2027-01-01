"""Voxel helpers: classify the space around a mesh into *outside* and
*inside* (robust to small holes and overlapping parts) and find the
"violation points": empty space inside the object's hull that is farther
than the tolerance from the real surface.  A collision hull that contains
such a point would make characters collide with thin air."""

import numpy as np

_LATTICE = {}


def _lattice(k):
    lat = _LATTICE.get(k)
    if lat is None:
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing='ij')
        m = (i + j) <= k
        lat = (i[m] / k, j[m] / k)
        _LATTICE[k] = lat
    return lat


def surface_grid(V, T, origin, h, shape):
    """Boolean grid of voxels touched by the surface."""
    grid = np.zeros(shape, dtype=bool)
    if len(T) == 0:
        return grid
    a = V[T[:, 0]]
    b = V[T[:, 1]]
    c = V[T[:, 2]]
    ab = b - a
    ac = c - a
    longest = np.maximum(np.maximum(np.linalg.norm(ab, axis=1), np.linalg.norm(ac, axis=1)),
                         np.linalg.norm(c - b, axis=1))
    k = np.clip(np.ceil(longest / (0.4 * h)).astype(np.int64), 1, 600)
    lim = np.array(shape) - 1
    for kv in np.unique(k):
        sel = np.nonzero(k == kv)[0]
        u, v = _lattice(int(kv))
        step = max(1, 600000 // max(len(u), 1))
        for s in range(0, len(sel), step):
            idx = sel[s:s + step]
            pts = (a[idx, None, :] + ab[idx, None, :] * u[None, :, None] +
                   ac[idx, None, :] * v[None, :, None]).reshape(-1, 3)
            ijk = np.floor((pts - origin) / h).astype(np.int64)
            np.clip(ijk, 0, lim, out=ijk)
            grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    return grid


def dilate6(g):
    out = g.copy()
    out[1:] |= g[:-1]
    out[:-1] |= g[1:]
    out[:, 1:] |= g[:, :-1]
    out[:, :-1] |= g[:, 1:]
    out[:, :, 1:] |= g[:, :, :-1]
    out[:, :, :-1] |= g[:, :, 1:]
    return out


def _sweep(ext, free, axis):
    """Mark whole free runs along ``axis`` that touch an outside voxel."""
    e = np.moveaxis(ext, axis, -1)
    f = np.moveaxis(free, axis, -1)
    shape = e.shape
    length = shape[-1]
    e2 = e.reshape(-1, length)
    f2 = f.reshape(-1, length)
    seg = np.cumsum(~f2, axis=1)
    gid = np.arange(e2.shape[0], dtype=np.int64)[:, None] * (length + 1) + seg
    mark = np.zeros(e2.shape[0] * (length + 1), dtype=bool)
    mark[gid[e2]] = True
    new = mark[gid] & f2
    return np.moveaxis(new.reshape(shape), -1, axis)


def outside_grid(solid):
    """Flood fill the outside space from the grid border."""
    free = ~solid
    ext = np.zeros_like(solid)
    ext[0] = free[0]
    ext[-1] = free[-1]
    ext[:, 0] = free[:, 0]
    ext[:, -1] = free[:, -1]
    ext[:, :, 0] = free[:, :, 0]
    ext[:, :, -1] = free[:, :, -1]
    count = int(ext.sum())
    for _ in range(64):
        for axis in (0, 1, 2):
            ext = _sweep(ext, free, axis)
        new = int(ext.sum())
        if new == count:
            break
        count = new
    return ext


class VoxelInfo:
    __slots__ = ("points", "depth", "h")

    def __init__(self, points, depth, h):
        self.points = points
        self.depth = depth
        self.h = h


def violation_points(V, T, hull, tolerance, resolution, bvh, max_points=250000):
    """Empty-space points inside ``hull`` deeper than ``tolerance``."""
    bmin = V.min(0)
    bmax = V.max(0)
    extent = bmax - bmin
    longest = float(extent.max())
    if longest <= 0 or hull.planes is None:
        return VoxelInfo(np.zeros((0, 3)), np.zeros(0), 0.0)
    h = longest / float(resolution)
    pad = 2
    dims = np.maximum(np.ceil(extent / h).astype(np.int64), 1) + 2 * pad
    origin = bmin - pad * h
    solid = surface_grid(V, T, origin, h, tuple(dims))
    solid = dilate6(solid)
    ext = outside_grid(solid)
    idx = np.argwhere(ext)
    if len(idx) == 0:
        return VoxelInfo(np.zeros((0, 3)), np.zeros(0), h)
    centers = origin + (idx + 0.5) * h
    from .hull import points_inside
    inside = points_inside(centers, hull, margin=0.25 * h)
    pts = centers[inside]
    if len(pts) > max_points:
        step = int(np.ceil(len(pts) / max_points))
        pts = pts[::step]
    if len(pts) == 0:
        return VoxelInfo(pts, np.zeros(0), h)
    depth = np.empty(len(pts))
    find = bvh.find_nearest
    for i, p in enumerate(pts.tolist()):
        hit = find(p)
        depth[i] = hit[3] if hit[0] is not None else 0.0
    keep = depth > tolerance
    pts, depth = pts[keep], depth[keep]
    # Thin out shallow points on large empty regions: deep points are all
    # kept (they drive the splits), shallow ones only need sparse samples.
    limit = 12000
    if len(pts) > limit:
        deep = depth >= 2.0 * tolerance
        shallow_idx = np.nonzero(~deep)[0]
        budget = max(limit - int(deep.sum()), limit // 4)
        if len(shallow_idx) > budget:
            step = int(np.ceil(len(shallow_idx) / budget))
            shallow_idx = shallow_idx[::step]
        sel = np.concatenate((np.nonzero(deep)[0], shallow_idx))
        if len(sel) > 2 * limit:
            sel = sel[np.argsort(-depth[sel])[:2 * limit]]
        pts, depth = pts[sel], depth[sel]
    return VoxelInfo(pts, depth, h)
