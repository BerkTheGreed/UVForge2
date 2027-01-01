"""Approximate convex decomposition tuned for game collision (UE UCX).

Algorithm
---------
1. Weld the evaluated mesh and split it into connected parts.
2. Voxelise to find *violation points*: empty space inside the object's
   hull that is farther than the tolerance from the real surface.
3. Best-first splitting: the piece whose hull swallows the deepest
   violation point is cut by the plane that minimises the summed hull
   volume of the resulting connected pieces.  Candidate planes run through
   real feature planes of the mesh (rows of vertices: floors, step treads,
   door jambs, ...) on the local axes and on the dominant face directions,
   plus planes through the deepest violation point.  Cuts are exact (the
   triangles are clipped), so hull faces follow the real slopes.
4. Merge pass: neighbouring pieces whose combined hull stays within the
   tolerance are merged back; if there are still more hulls than allowed
   the cheapest merges are forced.
5. Every hull is thickened if flat and reduced to the vertex budget.
"""

import math
import time

import numpy as np
from mathutils.bvhtree import BVHTree

from . import geometry as geo
from . import hull as hl
from . import voxel as vx

QUALITY = {
    'LOW': dict(tol=0.05, res=48),
    'MEDIUM': dict(tol=0.025, res=64),
    'HIGH': dict(tol=0.012, res=96),
}


class Params:
    def __init__(self, **kw):
        self.mode = 'AUTO'          # AUTO, SINGLE, BOX, PARTS
        self.quality = 'MEDIUM'
        self.max_hulls = 12
        self.max_verts = 32
        self.min_thickness = 0.02
        self.tolerance = 0.0        # absolute override in scene units (0 = auto)
        self.drop_small = True
        self.time_limit = 30.0
        for k, v in kw.items():
            setattr(self, k, v)


class _Piece:
    __slots__ = ("V", "T", "hull", "conc", "deep", "splittable", "normal")

    def __init__(self, V, T, hull, diag):
        self.V = V
        self.T = T
        self.hull = hull if hull is not None else hl.compute_hull(V, diag)
        self.conc = 0.0
        self.deep = None
        self.splittable = True
        self.normal = geo.triangle_normals(V, T).sum(0)


class _Item:
    _next = 0
    __slots__ = ("uid", "hull", "normal", "points")

    def __init__(self, hull, normal, points):
        _Item._next += 1
        self.uid = _Item._next
        self.hull = hull
        self.normal = normal
        self.points = points


class _Context:
    def __init__(self, diag, tol, vinfo, params):
        self.diag = diag
        self.tol = tol
        order = np.argsort(-vinfo.depth, kind='stable')
        self.vp = vinfo.points[order]   # deepest first
        self.vd = vinfo.depth[order]
        self.h = vinfo.h
        self.params = params

    def concavity(self, hull):
        """Depth of the deepest empty-space point inside ``hull``."""
        if hull.planes is None or len(self.vp) == 0:
            return 0.0, None
        lo = hull.bmin - 1e-9
        hi = hull.bmax + 1e-9
        idx = np.nonzero(np.all((self.vp >= lo) & (self.vp <= hi), axis=1))[0]
        if len(idx) == 0:
            return 0.0, None
        normals = hull.planes[:, :3].T
        offsets = hull.planes[:, 3] - 0.25 * self.h
        for start in range(0, len(idx), 1024):
            chunk = idx[start:start + 1024]
            inside = np.all(self.vp[chunk] @ normals <= offsets, axis=1)
            if inside.any():
                j = chunk[int(np.argmax(inside))]   # first hit = deepest
                return float(self.vd[j]), self.vp[j]
        return 0.0, None

    def evaluate(self, piece):
        piece.conc, piece.deep = self.concavity(piece.hull)


def _aabb_volume(V):
    if len(V) == 0:
        return 0.0
    return float(np.prod(V.max(0) - V.min(0)))


def _split_parts(V, T, n, d, eps):
    (Vn, Tn), (Vp, Tp) = geo.split_plane(V, T, n, d, eps)
    if len(Tn) == 0 or len(Tp) == 0:
        return None
    return geo.components(Vn, Tn) + geo.components(Vp, Tp)


def _choose_split(piece, ctx):
    V, T = piece.V, piece.T
    diag = ctx.diag
    eps = diag * 1e-7
    delta = diag * 2e-4
    axes = [np.array((1.0, 0.0, 0.0)), np.array((0.0, 1.0, 0.0)), np.array((0.0, 0.0, 1.0))]
    extra = geo.dominant_directions(V, T, count=3, exclude=axes)
    candidates = []
    quant = diag * 2e-5
    for di, n in enumerate(axes + extra):
        s = V @ n
        lo, hi = float(s.min()), float(s.max())
        ext = hi - lo
        if ext < diag * 1e-4:
            continue
        margin = 0.02 * ext
        nfeat = 3 if di < 3 else 1
        qv = np.round(s / quant).astype(np.int64)
        vals, counts = np.unique(qv, return_counts=True)
        pos = vals * quant
        ok = (pos > lo + margin) & (pos < hi - margin) & (counts >= 3)
        if ok.any():
            pos = pos[ok]
            counts = counts[ok]
            top = np.argsort(-counts, kind='stable')[:nfeat]
            for d in pos[top]:
                candidates.append((n, float(d) - delta))
                candidates.append((n, float(d) + delta))
        if piece.deep is not None:
            d = float(piece.deep @ n)
            if lo + margin < d < hi - margin:
                candidates.append((n, d))
        if di < 3 and piece.deep is None:
            candidates.append((n, (lo + hi) * 0.5))

    scored = []
    for n, d in candidates:
        parts = _split_parts(V, T, n, d, eps)
        if parts is None:
            continue
        scored.append((sum(_aabb_volume(pv) for pv, _pt in parts), parts))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0])
    best = None
    for _score, parts in scored[:6]:
        cost = sum(hl.compute_hull(pv, diag, approx=True).volume for pv, _pt in parts)
        if best is None or cost < best[0] - 1e-12 * diag ** 3:
            best = (cost, parts)
    _cost, parts = best
    return [_Piece(pv, pt, None, diag) for pv, pt in parts]


def _merge(pieces, ctx, max_hulls):
    items = [_Item(p.hull, p.normal, None) for p in pieces]
    diag = ctx.diag
    gap = max(ctx.tol, 2.0 * ctx.h)
    cache = {}

    def adjacent(a, b):
        return bool(np.all(a.hull.bmin - gap <= b.hull.bmax) and np.all(b.hull.bmin - gap <= a.hull.bmax))

    def merged(a, b):
        key = (a.uid, b.uid) if a.uid < b.uid else (b.uid, a.uid)
        res = cache.get(key)
        if res is None:
            pts = np.vstack((a.hull.verts, b.hull.verts))
            h = hl.compute_hull(pts, diag)
            conc, _deep = ctx.concavity(h)
            added = h.volume - a.hull.volume - b.hull.volume
            res = (h, conc, added)
            cache[key] = res
        return res

    # 1. free merges: the union stays as accurate as the tolerance
    while len(items) > 1:
        best = None
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                if not adjacent(a, b):
                    continue
                h, conc, added = merged(a, b)
                if conc > ctx.tol:
                    continue
                if best is None or added < best[0]:
                    best = (added, i, j, h)
        if best is None:
            break
        _added, i, j, h = best
        a, b = items[i], items[j]
        items = [it for k, it in enumerate(items) if k not in (i, j)]
        items.append(_Item(h, a.normal + b.normal, None))

    # 2. forced merges until the hull budget is met
    while len(items) > max(1, max_hulls):
        best = None
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                h, conc, added = merged(a, b)
                cost = conc + 0.25 * math.copysign(abs(added) ** (1.0 / 3.0), added)
                if not adjacent(a, b):
                    cost += ctx.tol
                if best is None or cost < best[0]:
                    best = (cost, i, j, h)
        _cost, i, j, h = best
        a, b = items[i], items[j]
        items = [it for k, it in enumerate(items) if k not in (i, j)]
        items.append(_Item(h, a.normal + b.normal, None))
    return items


def _finish(points, normal, params, tol, diag):
    pts = hl.thicken(points, params.min_thickness, normal)
    simplify_tol = min(0.25 * tol, 0.004 * diag) if tol > 0 else 0.002 * diag
    pts = hl.simplify(pts, max(4, int(params.max_verts)), simplify_tol)
    h = hl.compute_hull(pts, diag)
    return h.verts if len(h.verts) >= 4 else pts


def _drop_small(items, diag, total_volume):
    """Remove tiny hulls (bolts, decals...) unless that removes too much."""
    small = []
    keep = []
    for it in items:
        ext = it.hull.bmax - it.hull.bmin
        if float(ext.max()) < 0.03 * diag and it.hull.volume < 2e-4 * total_volume:
            small.append(it)
        else:
            keep.append(it)
    if not keep:
        return items
    if sum(it.hull.volume for it in small) > 0.05 * total_volume:
        return items
    return keep


def decompose(V, T, params, progress=None):
    """Return a list of (k,3) point arrays, one convex hull each."""
    t_start = time.perf_counter()
    if len(T) == 0 or len(V) < 3:
        return []
    bmin, bmax = V.min(0), V.max(0)
    diag = float(np.linalg.norm(bmax - bmin))
    if diag <= 0.0:
        return []
    quality = QUALITY.get(params.quality, QUALITY['MEDIUM'])
    tol = params.tolerance if params.tolerance > 0 else quality['tol'] * diag
    raw_V, raw_T = geo.compact(V, T)
    # Dense meshes are analysed on a lightly clustered copy (cells of
    # diag/300, far below the tolerance); the kept vertices are original
    # vertices, so hulls stay on the real surface.
    weld_eps = diag * 1e-6 if len(T) <= 20000 else diag / 300.0
    V, T = geo.weld(V, T, weld_eps)
    if len(T) == 0:
        return []
    normal_all = geo.triangle_normals(V, T).sum(0)

    def report(f):
        if progress:
            progress(f)

    if params.mode == 'SINGLE':
        return [_finish(hl.compute_hull(V, diag).verts, normal_all, params, tol, diag)]
    if params.mode == 'BOX':
        box = hl.oriented_box(V)
        return [hl.thicken(box, params.min_thickness, normal_all)]

    if params.mode == 'PARTS':
        # true loose parts: touching parts stay separate (no welding)
        items = []
        for pv, pt in geo.components(raw_V, raw_T):
            h = hl.compute_hull(pv, diag)
            items.append(_Item(h, geo.triangle_normals(pv, pt).sum(0), None))
        if params.drop_small and len(items) > 1:
            total = sum(it.hull.volume for it in items) or 1.0
            items = _drop_small(items, diag, total)
        return [_finish(it.hull.verts, it.normal, params, tol, diag) for it in items]

    # ---- AUTO ----------------------------------------------------------
    parts = geo.components(V, T)
    report(0.05)
    full = hl.compute_hull(V, diag)
    bvh = BVHTree.FromPolygons(V.tolist(), T.tolist(), all_triangles=True)
    vinfo = vx.violation_points(V, T, full, tol, quality['res'], bvh)
    ctx = _Context(diag, tol, vinfo, params)
    report(0.2)
    pieces = [_Piece(pv, pt, None, diag) for pv, pt in parts]
    for p in pieces:
        ctx.evaluate(p)
    max_pieces = int(min(96, max(params.max_hulls * 2, params.max_hulls + 8)))
    while len(pieces) < max_pieces:
        if time.perf_counter() - t_start > params.time_limit:
            break
        cands = [p for p in pieces if p.splittable and p.conc > tol]
        if not cands:
            break
        p = max(cands, key=lambda x: x.conc)
        new = _choose_split(p, ctx)
        if not new:
            p.splittable = False
            continue
        for q in new:
            ctx.evaluate(q)
        pieces.remove(p)
        pieces.extend(new)
        report(0.2 + 0.6 * min(1.0, len(pieces) / float(max_pieces)))

    report(0.85)
    items = _merge(pieces, ctx, params.max_hulls)
    if params.drop_small and len(items) > 1:
        total = sum(it.hull.volume for it in items) or 1.0
        items = _drop_small(items, diag, total)
    report(0.95)
    return [_finish(it.hull.verts, it.normal, params, tol, diag) for it in items]
