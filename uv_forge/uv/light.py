"""Works on a light copy of a dense surface: makes the copy, brings the seams found there back and lends its layout."""

import heapq
import math
from collections import Counter

import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from .charts import Layout, faults
from .surface import INF, PI, components, from_mesh

ALIKE = 0.95  # share of the surface that has to mirror itself before the copy is made symmetric


def _tree(co, idx):
    tree = KDTree(len(idx))
    for i in idx:
        tree.insert(co[i], i)
    tree.balance()
    return tree


def plane_of(s, sym):
    """(axis, position) of the plane a surface mirrors itself in, exactly or nearly. None without one."""
    if sym is not None:
        return sym.axis, sym.mid
    if s.nv < 200 or not s.area.any():
        return None
    tree = BVHTree.FromPolygons(s.co.tolist(), s.tri.tolist())
    points = s.co[np.random.RandomState(1).choice(s.nv, 600, p=s.area / s.area.sum())]
    best = None
    for axis in range(3):
        x = s.co[:, axis]
        if np.ptp(x) < 0.01 * math.sqrt(s.total):
            # flat along this axis: every point is its own image
            continue
        for mid in {0.5 * float(x.min() + x.max()), float((x * s.area).sum() / s.area.sum())}:
            for _ in range(4):
                q = points.copy()
                q[:, axis] = 2 * mid - q[:, axis]
                hits = [tree.find_nearest(p) for p in q]
                d = np.array([h[3] for h in hits])
                off = np.array([h[0][axis] for h in hits]) - q[:, axis]
                mid += 0.5 * float(off[d <= np.quantile(d, 0.7)].mean())
            share = float((d < 0.02 * math.sqrt(s.total)).mean())
            if best is None or share > best[0] + 0.02:
                best = share, axis, mid
    return best[1:] if best and best[0] > ALIKE else None


def lighter(s, vis, plane, vertices, scene):
    """(copy of a surface with about that many vertices, its visibility), its own exact mirror image when there is a
    plane. scene: one to run the modifier in"""
    me = bpy.data.meshes.new("uv_forge")
    corners = s.lv.tolist()
    me.from_pydata(s.co.tolist(), [], [corners[a : a + n] for a, n in zip(s.ls.tolist(), s.lt.tolist())])
    ratio = 2.0 * vertices / max(len(s.tri), 1)
    if ratio < 0.8:
        me = decimated(me, ratio, scene)
    if plane is not None:
        _mirror(me, *plane, math.sqrt(s.total))
    p = from_mesh(me, np.eye(4))
    bpy.data.meshes.remove(me)
    tree = _tree(s.co, range(s.nv))
    near = [tree.find_n(x, 8) for x in p.co]
    at = np.array([[i for _c, i, _d in q] for q in near])
    d = np.array([[x for _c, _i, x in q] for q in near])
    # only spots that face the same way count: the two sides of a lip lie close together
    w = np.maximum((s.normals[at] * p.normals[:, None]).sum(2), 1e-3) ** 2
    w /= d + 0.5 * d.mean(1, keepdims=True) + 1e-12
    return p, (vis[at] * w).sum(1) / w.sum(1)


def decimated(me, ratio, scene, held=()):
    """A mesh with a share of the triangles, the given one is removed. held: vertices that go last"""
    ob = bpy.data.objects.new("uv_forge", me)
    scene.collection.objects.link(ob)
    try:
        m = ob.modifiers.new("light", 'DECIMATE')
        m.ratio = ratio
        m.use_collapse_triangulate = True
        if len(held):
            m.vertex_group = ob.vertex_groups.new(name="held").name
            m.invert_vertex_group = True
            m.vertex_group_factor = 1000
            ob.vertex_groups[0].add(held, 1.0, 'REPLACE')
        layer = scene.view_layers[0]
        layer.update()
        return bpy.data.meshes.new_from_object(ob.evaluated_get(layer.depsgraph))
    finally:
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)


def _mirror(me, axis, mid, size):
    """Replaces one half of a mesh by the image of the other."""
    at, normal = [0.0] * 3, [0.0] * 3
    at[axis], normal[axis] = mid, 1.0

    def flat(v):
        return abs(v.co[axis] - mid) < 1e-6 * size

    bm = bmesh.new()
    bm.from_mesh(me)
    geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
    bmesh.ops.bisect_plane(
        bm, geom=geom, dist=2e-3 * size, plane_co=at, plane_no=normal, clear_inner=True, use_snap_center=True
    )
    # faces folded into the plane would lie on their own image
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if all(flat(v) for v in f.verts)], context='FACES')
    new = bmesh.ops.duplicate(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:])["geom"]
    for v in new:
        if isinstance(v, bmesh.types.BMVert):
            v.co[axis] = 2 * mid - v.co[axis]
    bmesh.ops.reverse_faces(bm, faces=[f for f in new if isinstance(f, bmesh.types.BMFace)])
    bmesh.ops.remove_doubles(bm, verts=[v for v in bm.verts if flat(v)], dist=1e-6 * size)
    bm.to_mesh(me)
    bm.free()


# ---------------------------------------------------------------------------
# Seams back to the dense surface
# ---------------------------------------------------------------------------


def transfer(p, seam, s, weight, sym=None):
    """The seams found on the light copy p routed over the edges of the surface s, None when they part it differently
    there."""
    router = _Router(p, seam, s, weight, sym)
    out = router.run()
    if out is None:
        return None
    _drop_specks(p, seam, s, out, sym)
    a, b = _islands(p, seam), _islands(s, out)
    for least in (0.01, 0.0):
        x, y = [i for i in a if i[0] > least], [i for i in b if i[0] > least]
        if len(x) == len(y) and all(
            abs(i[0] - j[0]) < 0.02 + 0.3 * i[0] and j[1] <= i[1] and j[2] <= i[2] for i, j in zip(x, y)
        ):
            return out
    return None


def _islands(s, seam):
    """[(share of the surface, rims worth the name, handles)] of the islands, largest first"""
    layout = Layout(s, seam)
    area = np.bincount(layout.lab, s.farea, s.nf) / s.total
    bad = faults(s, seam)
    least = 0.02 * math.sqrt(s.total)
    return sorted(
        (
            (float(area[q]), sum(float(s.el[s.le[c]].sum()) > least for c in loops), bad.get(q, (0, 0))[0])
            for q, loops in layout.loops.items()
        ),
        reverse=True,
    )


def _drop_specks(p, seam, s, out, sym):
    """Gives pieces much smaller than every island of the light copy back to the neighbor with the longest border."""
    size = np.bincount(p.labels(seam), p.farea, p.nf)
    least = min(0.5 * float(size[size > 0].min()) / p.total, 0.01) * s.total
    for _ in range(200):
        lab = s.labels(out)
        size = np.bincount(lab, s.farea, s.nf)
        q = int(np.argmin(np.where(size > 0, size, INF)))
        if size[q] >= least:
            return
        e = np.flatnonzero(out & ~s.border)
        a, b = lab[s.ef[e]].T
        k = (a == q) != (b == q)
        if not k.any():
            return
        e, other = e[k], np.where(a == q, b, a)[k]
        e = e[other == int(np.argmax(np.bincount(other, s.el[e])))]
        out[e] = False
        if sym is not None:
            image = sym.e[e]
            out[image[image >= 0]] = False


class _Router:
    """Finds a way over the edges of the surface s for every run of seams of the light copy p."""

    def __init__(self, p, seam, s, weight, sym):
        self.p, self.s, self.sym = p, s, sym
        self.runs, self.loose = p.runs(seam)
        self.grid = math.sqrt(p.total / max(p.nv, 1))
        self.cost = (s.el * (weight + 0.3 * float((s.el * weight).mean() / s.el.mean()))).tolist()
        rim = np.flatnonzero(s.on_rim).tolist()
        self.every = _tree(s.co, range(s.nv))
        self.rim = _tree(s.co, rim) if rim else self.every
        self.plane = self.in_plane = None
        rank = p.co.copy()
        if sym is not None:
            rank[:, sym.axis] = np.abs(rank[:, sym.axis] - sym.mid)
            if sym.on.any():
                self.plane = _tree(s.co, np.flatnonzero(sym.on).tolist())
                self.in_plane = rank[:, sym.axis] < 1e-4 * math.sqrt(s.total)
        # the same order of places for a run and its mirror image, whichever way they were walked
        rank = np.round(rank / (1e-4 * math.sqrt(s.total)))
        self.rank = np.argsort(np.argsort(rank[:, 2] * 1e10 + rank[:, 1] * 1e5 + rank[:, 0]))
        self.at = {}
        self.used = set()

    def _nearest(self, tree, v):
        """Vertex closest to vertex v of the copy, on the same side of the cloth and not taken by another end"""
        near = [i for _c, i, _d in tree.find_n(self.p.co[v], 12)]
        same = [i for i in near if float(self.p.normals[v] @ self.s.normals[i]) > 0.3] or near[:1]
        return next((i for i in same if i not in self.used), same[0])

    def _place(self, v):
        if v in self.at:
            return self.at[v]
        p, s = self.p, self.s
        x = self._nearest(self.rim if p.on_rim[v] else self.every, v)
        if not p.on_rim[v] and self.plane is not None and self.in_plane[v]:
            # stay on the mirror plane where the full mesh has vertices there
            y = self._nearest(self.plane, v)
            if np.linalg.norm(s.co[y] - p.co[v]) < np.linalg.norm(s.co[x] - p.co[v]) + 0.5 * self.grid:
                x = y
        self.at[v] = x
        self.used.add(x)
        return x

    def _ways(self):
        """The runs as lists of vertices whose ends come to lie at different places"""
        rank, co = self.rank, self.p.co
        todo = []
        ends = Counter(v for _edges, vs in self.runs for v in {vs[0], vs[-1]})
        for _edges, vs in self.runs:
            if vs[0] == vs[-1] and len(vs) > 3 and ends[vs[0]] == 1:
                k = int(np.argmax(rank[vs[:-1]]))
                vs = vs[k:-1] + vs[: k + 1]
            todo.append(vs)
        ways = []
        while todo:
            vs = todo.pop()
            a, b = self._place(vs[0]), self._place(vs[-1])
            line = co[vs]
            length = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
            # one that bends back goes by way of its middle
            if len(vs) > 2 and (a == b or length > 1.5 * float(np.linalg.norm(line[-1] - line[0]))):
                i, j = (len(vs) - 1) // 2, len(vs) // 2
                k = i if rank[vs[i]] >= rank[vs[j]] else j
                todo += [vs[: k + 1], vs[k:]]
            elif a != b:
                ways.append(vs)
        return ways

    def run(self):
        s, sym = self.s, self.sym
        out = np.zeros(s.ne, bool)
        ways = self._ways()
        self.taken = set()
        got, images = {}, []
        for vs in sorted(ways, key=lambda q: -len(q)):
            a, b = self.at[vs[0]], self.at[vs[-1]]
            line = self.p.co[vs]
            es = None
            # the mirror image of a finished run
            for first, last, image, mirrored in images:
                if {first, last} == {a, b} and len(mirrored) == len(vs):
                    if _off(mirrored, line).max() < 0.5 * self.grid:
                        es = image if first == a else image[::-1]
                        break
            r = self.grid
            while es is None and r < 20 * self.grid:
                es = self._route(a, b, line, r)
                r *= 2.5
            if es is None:
                return None
            out[es] = True
            self.taken.update(s.ev[es].ravel().tolist())
            got[a, b] = es
            if sym is not None and len(es):
                image = sym.e[es]
                if (image >= 0).all() and sym.v[a] >= 0 and sym.v[b] >= 0:
                    line = line.copy()
                    line[:, sym.axis] = 2 * sym.mid - line[:, sym.axis]
                    images.append((int(sym.v[a]), int(sym.v[b]), image.tolist(), line))
        self._trim(out, ways, got)
        return out

    def _trim(self, out, ways, got):
        """Takes back the last edges of slits whose end came to lie on another seam, they would cut a piece out."""
        s, at = self.s, self.at
        degree = np.bincount(s.ev[out].ravel(), minlength=s.nv)
        for vs in ways:
            for v in (vs[0], vs[-1]):
                es = got.get((at[vs[0]], at[vs[-1]]))
                if not self.loose[v] or not es:
                    continue
                es = es if at[v] == at[vs[-1]] else es[::-1]
                x = at[v]
                for e in es[: min(4, len(es) - 1)]:
                    if degree[x] < 2:
                        break
                    if out[e]:
                        out[e] = False
                        degree[s.ev[e]] -= 1
                    x = int(s.ev[e].sum()) - x

    def _route(self, a, b, line, r):
        """Edges from b back to a close to the line, around the runs that are there if possible"""
        s = self.s
        co = s.co
        box = ((co >= line.min(0) - 2.5 * r) & (co <= line.max(0) + 2.5 * r)).all(1)
        idx = np.flatnonzero(box)
        if not len(idx):
            return None
        d = np.concatenate([_off(q, line) for q in np.array_split(co[idx], max(1, len(idx) * len(line) // 400000))])
        k = d < 2.5 * r
        factor = dict(zip(idx[k].tolist(), (1.0 + 4.0 * (d[k] / r) ** 2).tolist()))
        at, total, closed = s.fans
        cost, adj, on_rim, taken = self.cost, s.adj, s.on_rim, self.taken
        for strict in (True, False):
            dist, par, came, done = {a: 0.0}, {}, {}, set()
            heap = [(0.0, a)]
            while heap:
                x, v = heapq.heappop(heap)
                if v in done:
                    continue
                done.add(v)
                if v == b:
                    es = []
                    while v in par:
                        v, e = par[v]
                        es.append(e)
                    return es
                if strict and v != a and (v in taken or on_rim[v]):
                    continue
                last, full = came.get(v, -1), total[v]
                for e, w, h, other in adj[v]:
                    if w in done or (w not in factor and w != b):
                        continue
                    c = cost[e] * factor.get(w, 8.0)
                    y = x + c
                    if last >= 0:
                        t = abs(at[last] - at[h])
                        if closed[v]:
                            t = min(t, full - t) * 2 * PI / full
                        y += c * abs(PI - t) / PI
                    if y < dist.get(w, INF):
                        dist[w] = y
                        par[w] = v, e
                        came[w] = other
                        heapq.heappush(heap, (y, w))
        return None


def _off(points, line):
    """Distance of every point from a broken line"""
    a = line[:-1]
    d = line[1:] - a
    t = np.clip(((points[:, None] - a) * d).sum(2) / np.maximum((d * d).sum(1), 1e-30), 0, 1)
    return np.sqrt(((a + t[..., None] * d - points[:, None]) ** 2).sum(2).min(1))


# ---------------------------------------------------------------------------
# Layout for the dense surface
# ---------------------------------------------------------------------------


class Lender:
    """Gives the corners of a dense surface the places their spots have in the layout uv of the light copy p."""

    def __init__(self, p, lab, uv):
        self.p, self.uv = p, uv
        self.chart = lab[p.tri_f]
        self.points = p.co[p.tri]
        self.centers = _tree(self.points.mean(1), range(len(p.tri)))
        self.grid = math.sqrt(p.total / p.nv)
        self.trees = {}

    def _tree_of(self, layout, q):
        """(search tree, triangles) of the chart of the copy that lies where chart q of the layout is"""
        s, p = layout.s, self.p
        f = np.flatnonzero(layout.lab == q)
        votes = []
        for g in f[np.linspace(0, len(f) - 1, min(len(f), 60)).astype(int)].tolist():
            t = np.searchsorted(s.tri_f, g)
            near = [i for _c, i, _d in self.centers.find_n(s.co[s.tri[t]].mean(0), 6)]
            votes.append(int(self.chart[next((i for i in near if p.tri_n[i] @ s.tri_n[t] > 0), near[0])]))
        name = max(set(votes), key=votes.count)
        if name not in self.trees:
            tris = np.flatnonzero(self.chart == name)
            self.trees[name] = BVHTree.FromPolygons(p.co.tolist(), p.tri[tris].tolist()), tris
        return self.trees[name]

    def lend(self, layout, q):
        """(corners, places) for chart q. Every corner is looked up from inside the faces that share it, so the two
        sides of a slit and the layers of a lip stay apart."""
        s, p = layout.s, self.p
        tree, tris = self._tree_of(layout, q)
        c = np.flatnonzero(layout.lab[s.lf] == q)
        at = np.full(len(s.lv), -1)
        at[c] = np.arange(len(c))
        i = c[~layout.rim[c]]
        first, group = np.unique(components(len(c), at[i], at[s.nxt[s.twin[i]]]), return_inverse=True)
        count = np.maximum(np.bincount(group), 1)[:, None]

        def mean(a):
            return np.stack([np.bincount(group, a[s.lf[c], k]) for k in range(3)], 1) / count

        normal = np.stack([np.bincount(s.tri_f, s.tri_n[:, k], s.nf) for k in range(3)], 1)
        place = s.co[s.lv[c[first]]]
        t = np.empty(len(place), int)
        for i, (x, n) in enumerate(zip(0.6 * place + 0.4 * mean(s.center), mean(normal))):
            _co, _n, k, d = tree.find_nearest(x)
            if p.tri_n[tris[k]] @ n <= 0:
                near = sorted(tree.find_nearest_range(x, 4 * d + self.grid), key=lambda h: h[3])
                k = next((h[2] for h in near if p.tri_n[tris[h[2]]] @ n > 0), k)
            t[i] = tris[k]
        a = self.points[t, 0]
        u, v, d = self.points[t, 1] - a, self.points[t, 2] - a, place - a
        uu, uv_, vv, du, dv = ((x * y).sum(1) for x, y in ((u, u), (u, v), (v, v), (d, u), (d, v)))
        det = np.maximum(uu * vv - uv_ * uv_, 1e-30)
        g, h = ((vv * du - uv_ * dv) / det)[:, None], ((uu * dv - uv_ * du) / det)[:, None]
        q = self.uv[p.tc[t]]
        return c, (q[:, 0] + g * (q[:, 1] - q[:, 0]) + h * (q[:, 2] - q[:, 0]))[group]
