"""Arrays of a mesh for the seam search: faces, edges, angles, the Laplacian, mirror images and copies of the same
part."""

import heapq
import math
from functools import cached_property

import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

PI = math.pi
INF = float("inf")


def components(n, a, b):
    """Smallest member of the connected component of each of n nodes, joined by the pairs a-b."""
    label = np.arange(n)
    while True:
        q = label.copy()
        np.minimum.at(q, a, label[b])
        np.minimum.at(q, b, q[a])
        q = q[q]
        q = q[q]
        if (q == label).all():
            return label
        label = q


def corner_order(ls, lt):
    """Corner numbers of all faces one after the other, given the first corner and the size of every face."""
    return np.repeat(ls - np.cumsum(lt) + lt, lt) + np.arange(int(lt.sum()))


def pair_key(a, b, n):
    """One number for every pair of a and b < n, 64 bits wide: the numpy of Blender 5.0 counts in 32 bits on Windows"""
    return np.multiply(a, n, dtype=np.int64) + b


class Surface:
    """Arrays of a mesh whose edges join at most two faces and whose vertices have a single fan of faces.

    co, ev         position of every vertex, the two vertices of every edge
    ls, lt         first corner and number of corners of every face
    lv, le, lf     vertex, edge towards the next corner and face of every corner
    nxt, prv       next and previous corner around the face
    tri, tc, tri_f vertices, corners and face of every triangle
    el, ef         length and the two faces of every edge (-1 at a rim)
    border         edges on a rim
    tri_area, area, farea   area of every triangle, vertex and face
    tri_ang, angsum         corner angles of every triangle, sum of the angles around every vertex
    """

    def __init__(self, co, ev, ls, lt, lv, le, tri, tri_f, tc):
        self.co = co = np.asarray(co, float)
        self.ev, self.ls, self.lt, self.lv, self.le = ev, ls, lt, lv, le
        self.tri, self.tri_f, self.tc = tri, tri_f, tc
        self.ne, self.nv, self.nf = len(ev), len(co), len(ls)
        self.el = np.maximum(np.linalg.norm(co[ev[:, 1]] - co[ev[:, 0]], axis=1), 1e-12)
        order = corner_order(ls, lt)
        self.lf = np.empty(len(lv), int)
        self.lf[order] = np.repeat(np.arange(self.nf), lt)
        start = np.repeat(ls, lt)
        self.nxt = np.empty(len(lv), int)
        self.nxt[order] = start + (order - start + 1) % np.repeat(lt, lt)
        self.prv = np.empty(len(lv), int)
        self.prv[self.nxt] = np.arange(len(lv))
        self._link_faces()
        self._measure()

    def _link_faces(self):
        self.edge_cnt = cnt = np.bincount(self.le, minlength=self.ne)
        self.ef = np.full((self.ne, 2), -1)
        order = np.argsort(self.le, kind="stable")
        first = np.cumsum(cnt) - cnt
        one, two = cnt >= 1, cnt >= 2
        self.ef[one, 0] = self.lf[order[first[one]]]
        self.ef[two, 1] = self.lf[order[first[two] + 1]]
        self.border = cnt != 2

    def _measure(self):
        p = self.co[self.tri]
        e0, e1, e2 = p[:, 2] - p[:, 1], p[:, 0] - p[:, 2], p[:, 1] - p[:, 0]

        def angle(u, v):
            return np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u * v).sum(1))

        self.tri_n = np.cross(e2, -e1)
        self.tri_ang = np.stack([angle(e2, -e1), angle(e0, -e2), angle(e1, -e0)], 1)
        self.tri_area = 0.5 * np.linalg.norm(self.tri_n, axis=1)
        self.area = np.bincount(self.tri.ravel(), np.repeat(self.tri_area / 3, 3), self.nv)
        self.angsum = np.bincount(self.tri.ravel(), self.tri_ang.ravel(), self.nv)
        self.farea = np.bincount(self.tri_f, self.tri_area, self.nf)
        self.total = max(float(self.farea.sum()), 1e-30)

    @cached_property
    def normals(self):
        """Unit normal of every vertex."""
        v = self.tri.ravel()
        n = np.stack([np.bincount(v, np.repeat(self.tri_n[:, k], 3), self.nv) for k in range(3)], 1)
        return n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]

    # -- shape of the triangles ---------------------------------------------------
    @cached_property
    def frame(self):
        """Every triangle laid flat with corner 1 at the origin: corner 2 at (x2, 0), corner 3 at (x3, y3),
        then the squared edge lengths 12, 13 and 23."""
        p = self.co[self.tri]
        a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        x2 = np.sqrt(np.maximum((a * a).sum(1), 1e-24))
        x3 = (a * b).sum(1) / x2
        y3 = np.maximum(2 * self.tri_area / x2, 1e-4 * x2)
        return x2, x3, y3, x2 * x2, x3 * x3 + y3 * y3, (x3 - x2) ** 2 + y3 * y3

    def jacobian(self, t):
        """Entries a, b, c, d of the linear map [[a, b], [c, d]] that takes every triangle into the layout t."""
        x2, x3, y3 = self.frame[:3]
        d1, d2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        a, c = d1[:, 0] / x2, d1[:, 1] / x2
        return a, (d2[:, 0] - a * x3) / y3, c, (d2[:, 1] - c * x3) / y3

    def measured(self, t, chart):
        """Mean squared log stretch of every triangle in a layout, each chart taken at the size of its surface.
        t: (n, 3, 2) corners in the layout, chart: chart of every triangle. Folded triangles count as lost."""
        a, b, c, d = self.jacobian(t)
        det = a * d - b * c
        full = np.bincount(chart, self.tri_area, self.nf)
        flat = np.bincount(chart, det * self.tri_area, self.nf)
        k = (full / np.maximum(np.abs(flat), 1e-30))[chart]
        good = det * np.sign(flat)[chart] > 0
        h = 0.5 * (a * a + b * b + c * c + d * d) * k
        r = np.sqrt(np.maximum(h * h - (det * k) ** 2, 0.0))
        logs = np.log(np.maximum(h + r, 1e-6)) ** 2 + np.log(np.maximum(h - r, 1e-6)) ** 2
        return np.where(good, 0.125 * logs, 9.0)

    def strain(self, u):
        """Mean squared log stretch of every triangle whose edges are scaled by the conformal factors u per vertex."""
        x2, x3, y3, q12, q13, q23 = self.frame
        e = np.exp(np.clip(u, -3, 3))
        e0, e1, e2 = (np.take(e, self.tri[:, k], -1) for k in range(3))
        q12 = q12 * e0 * e1
        q13 = q13 * e0 * e2
        q23 = q23 * e1 * e2
        a = q12 / (x2 * x2)
        b = (q13 - q23 - (2 * x2 * x3 - x2 * x2) * a) / (2 * x2 * y3)
        c = (q13 - x3 * x3 * a - 2 * x3 * y3 * b) / (y3 * y3)
        h = 0.5 * (a + c)
        d = np.sqrt(np.maximum(h * h - (a * c - b * b), 0.0))
        l1, l2 = np.log(np.maximum(h + d, 1e-3)), np.log(np.maximum(h - d, 1e-3))
        return 0.125 * (l1 * l1 + l2 * l2)

    @cached_property
    def face_normals(self):
        """Unit normal of every face."""
        n = np.stack([np.bincount(self.tri_f, self.tri_n[:, k], self.nf) for k in range(3)], 1)
        length = np.linalg.norm(n, axis=1)
        length[length == 0] = 1
        return n / length[:, None]

    @cached_property
    def folds(self):
        """(angle between the two faces of every edge, edges in a hollow)"""
        n = self.face_normals
        inner = ~self.border
        f0, f1 = self.ef[inner].T
        cos = np.ones(self.ne)
        cos[inner] = np.clip((n[f0] * n[f1]).sum(1), -1, 1)
        angle = np.arccos(cos)
        side = np.zeros(self.ne)
        side[inner] = ((self.center[f1] - self.center[f0]) * n[f0]).sum(1)
        return angle, inner & (side > 0) & (angle > 0.05)

    @cached_property
    def tree(self):
        """Search tree of the triangles."""
        return BVHTree.FromPolygons(self.co.tolist(), self.tri.tolist(), all_triangles=True)

    @cached_property
    def center(self):
        """Mean of the corners of every face."""
        c = np.stack([np.bincount(self.lf, self.co[self.lv, k], self.nf) for k in range(3)], 1)
        return c / np.maximum(self.lt, 1)[:, None]

    # -- Laplacian ----------------------------------------------------------------
    @cached_property
    def laplacian(self):
        """(columns, weights, diagonal, row starts, rows in use), weights limited so that slivers do no harm"""
        t, n = self.tri, self.nv
        w = (np.clip(np.cos(self.tri_ang) / np.maximum(np.sin(self.tri_ang), 1e-6), 0.02, 8.0) * 0.5).T.ravel()
        i = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
        j = np.concatenate([t[:, 2], t[:, 0], t[:, 1]])
        key, inv = np.unique(np.concatenate([pair_key(i, j, n), pair_key(j, i, n)]), return_inverse=True)
        w = np.bincount(inv, np.concatenate([w, w]))
        row = key // n
        diagonal = np.bincount(row, w, n)
        diagonal[diagonal == 0] = 1.0
        size = np.bincount(row, minlength=n)
        used = size > 0
        return key % n, w, diagonal, (np.cumsum(size) - size)[used], used

    def solve(self, curvature, ground, u, tol=1e-2, limit=800):
        """Log scale of the conformal flattening: L u = -curvature with u = 0 on the ``ground`` vertices.
        u: a guess to start from, or None. Conjugate gradients with the diagonal as preconditioner."""
        col, w, diagonal, start, used = self.laplacian
        free = ~ground

        def multiply(x):
            y = diagonal * x
            y[used] -= np.add.reduceat(w * x[col], start)
            return y

        x = np.zeros(self.nv) if u is None else np.where(free, u, 0.0)
        r = np.where(free, -curvature - multiply(x), 0.0)
        stop = tol * tol * (float((curvature * curvature / diagonal)[free].sum()) + 1e-30)
        z = r / diagonal
        p = z.copy()
        rz = float(r @ z)
        for _ in range(limit):
            if rz <= stop:
                break
            q = multiply(p)
            q[ground] = 0.0
            pq = float(p @ q)
            if pq <= 0:
                break
            a = rz / pq
            x += a * p
            r -= a * q
            z = r / diagonal
            new = float(r @ z)
            p = z + (new / rz) * p
            rz = new
        return x

    def solve_many(self, curvature, ground, u, tol=1e-2, limit=800):
        """:meth:`solve` for one curvature and one set of ground vertices per row."""
        col, w, diagonal, start, used = self.laplacian
        free = ~ground
        every = bool(used.all())

        def multiply(x):
            q = np.add.reduceat(w * np.take(x, col, 1), start, axis=1)
            y = diagonal * x
            if every:
                y -= q
            else:
                y[:, used] -= q
            return y

        out = x = np.where(free, u, 0.0)
        r = np.where(free, -curvature - multiply(x), 0.0)
        stop = tol * tol * ((curvature * curvature / diagonal * free).sum(1) + 1e-30)
        z = r / diagonal
        p = z.copy()
        rz = (r * z).sum(1)
        live = np.arange(len(x))
        x = x.copy()
        for _ in range(limit):
            go = rz > stop[live]
            if not go.all():
                out[live[~go]] = x[~go]
                if not go.any():
                    return out
                live, x, r, p, rz, free = live[go], x[go], r[go], p[go], rz[go], free[go]
            q = multiply(p) * free
            a = (rz / np.maximum((p * q).sum(1), 1e-300))[:, None]
            x += a * p
            r -= a * q
            z = r / diagonal
            new = (r * z).sum(1)
            p = z + (new / rz)[:, None] * p
            rz = new
        out[live] = x
        return out

    # -- walks along the edges ------------------------------------------------------
    @cached_property
    def fans(self):
        """(angle of every half-edge around its vertex, total angle, closed fan?) as lists.
        Half-edge 2e leaves ev[e, 0], half-edge 2e + 1 leaves ev[e, 1]."""
        ne, lv, le, prv = self.ne, self.lv, self.le, self.prv
        leaving = 2 * le + (self.ev[le, 0] != lv)
        before = le[prv]
        arriving = 2 * before + (self.ev[before, 0] != lv)
        a, b = self.co[lv[prv]] - self.co[lv], self.co[lv[self.nxt]] - self.co[lv]
        angle = np.zeros(2 * ne)
        angle[leaving] = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1))
        follow = np.full(2 * ne, -1)
        follow[leaving] = arriving
        first = np.ones(2 * ne, bool)
        first[arriving] = False
        vertex = self.ev.ravel().tolist()
        follow, angle = follow.tolist(), angle.tolist()
        at = [None] * (2 * ne)
        total = [0.0] * self.nv
        closed = [False] * self.nv
        for start in np.flatnonzero(first).tolist() + list(range(2 * ne)):
            if at[start] is not None:
                continue
            sum_, h, ring = 0.0, start, False
            while True:
                at[h] = sum_
                sum_ += angle[h]
                h = follow[h]
                if h < 0:
                    break
                if at[h] is not None:
                    ring = h == start
                    break
            total[vertex[start]] = max(sum_, 1e-9)
            closed[vertex[start]] = ring
        return at, total, closed

    @cached_property
    def adj(self):
        """vertex -> [(edge, other vertex, half-edge here, half-edge there)]"""
        adj = [[] for _ in range(self.nv)]
        for e, (i, j) in enumerate(self.ev.tolist()):
            adj[i].append((e, j, 2 * e, 2 * e + 1))
            adj[j].append((e, i, 2 * e + 1, 2 * e))
        return adj

    def spread(self, src, inside=None, most=INF):
        """Distance of every vertex from the vertices ``src`` along the edges and the vertex it is reached from.
        inside: vertices the way may use, most: surface after which the walk stops."""
        adj, el, area = self.adj, self.el.tolist(), self.area.tolist()
        dist = [INF] * self.nv
        par = [-1] * self.nv
        done = [False] * self.nv
        for v in src:
            dist[v] = 0.0
        heap = [(0.0, v) for v in src]
        while heap and most > 0:
            d, v = heapq.heappop(heap)
            if done[v]:
                continue
            done[v] = True
            most -= area[v]
            for e, w, _h, _o in adj[v]:
                x = d + el[e]
                if x < dist[w] and (inside is None or inside[w]):
                    dist[w] = x
                    par[w] = v
                    heapq.heappush(heap, (x, w))
        return np.where(done, dist, INF), par

    def strands(self, es):
        """Edges as strands that hang together: (vertices, both ends of every edge as numbers into them, strand of
        every vertex)"""
        vs, ends = np.unique(self.ev[es], return_inverse=True)
        ends = ends.reshape(-1, 2)
        return vs, ends, components(len(vs), ends[:, 0], ends[:, 1])

    @cached_property
    def on_rim(self):
        """Vertices on a rim."""
        m = np.zeros(self.nv, bool)
        m[self.ev[self.border].ravel()] = True
        return m

    def runs(self, seam):
        """The seams inside the surface as runs between junctions, loose ends and rims:
        ([(edges, vertices) in order], vertices that are loose ends)"""
        es = np.flatnonzero(seam & ~self.border)
        degree = np.bincount(self.ev[es].ravel(), minlength=self.nv)
        node = ((degree != 2) | self.on_rim).tolist()
        ends = self.ev[es].tolist()
        at = {}
        for e, vs in zip(es.tolist(), ends):
            for v in vs:
                at.setdefault(v, []).append((e, vs[0] + vs[1] - v))
        used = set()
        out = []

        def walk(e, v, w):
            edges, vertices = [e], [v, w]
            used.add(e)
            while not node[w]:
                step = next((q for q in at[w] if q[0] not in used), None)
                if step is None:
                    break
                e, w = step
                used.add(e)
                edges.append(e)
                vertices.append(w)
            out.append((edges, vertices))

        for v in at:
            if node[v]:
                for e, w in at[v]:
                    if e not in used:
                        walk(e, v, w)
        for e, (v, w) in zip(es.tolist(), ends):
            if e not in used:
                walk(e, v, w)
        return out, (degree == 1) & ~self.on_rim

    @cached_property
    def near_faces(self):
        """face -> [(face next to it, edge between them)]"""
        near = [[] for _ in range(self.nf)]
        inner = np.flatnonzero(~self.border)
        for e, (a, b) in zip(inner.tolist(), self.ef[inner].tolist()):
            near[a].append((b, e))
            near[b].append((a, e))
        return near

    def fence(self, start, goal, last=False):
        """Shortest walk over the faces from face ``start`` to the first (or last) face it meets that ``goal`` marks:
        (that face or None, set of edges stepped over). A loop that parts the two crosses these edges an odd number of
        times."""
        par = {start: None}
        order = [start]
        found = None
        for f in order:
            if goal[f]:
                found = f
                if not last:
                    break
            for g, e in self.near_faces[f]:
                if g not in par:
                    par[g] = f, e
                    order.append(g)
        edges = set()
        f = found
        while f is not None and par[f]:
            f, e = par[f]
            edges.add(e)
        return found, edges

    # -- sets of faces --------------------------------------------------------------
    def labels(self, seam):
        """Island of every face, named after its first face."""
        e = np.flatnonzero(~seam & ~self.border)
        return components(self.nf, self.ef[e, 0], self.ef[e, 1])

    @cached_property
    def corner_at(self):
        """First corner at every vertex."""
        c = np.full(self.nv, -1)
        c[self.lv[::-1]] = np.arange(len(self.lv))[::-1]
        return c

    def face_at(self, v):
        return int(self.lf[self.corner_at[v]])

    def verts_of(self, faces):
        m = np.zeros(self.nv, bool)
        m[self.lv[faces[self.lf]]] = True
        return m

    def mask(self, es):
        """The edges es as a mask."""
        m = np.zeros(self.ne, bool)
        m[es] = True
        return m

    @cached_property
    def _scratch(self):
        """Number tables for :meth:`sub`, first triangle and number of triangles of every face"""
        n = np.bincount(self.tri_f, minlength=self.nf)
        return np.zeros(self.nv, int), np.zeros(self.ne, int), np.cumsum(n) - n, n

    def sub(self, faces):
        """The surface made of ``faces`` (mask or sorted numbers) with the numbers of its vertices and edges here.
        Its fi, li and ti are the numbers of its faces, corners and triangles here."""
        fi = np.flatnonzero(faces) if faces.dtype == bool else faces
        lt = self.lt[fi]
        ls = np.cumsum(lt) - lt
        li = corner_order(self.ls[fi], lt)
        vi = np.unique(self.lv[li])
        ei = np.unique(self.le[li])
        vm, em, first, count = self._scratch
        vm[vi] = np.arange(len(vi))
        em[ei] = np.arange(len(ei))
        n = count[fi]
        ti = corner_order(first[fi], n)
        tf = np.repeat(np.arange(len(fi)), n)
        tc = self.tc[ti] + (ls - self.ls[fi])[tf][:, None]
        r = Surface(self.co[vi], vm[self.ev[ei]], ls, lt, vm[self.lv[li]], em[self.le[li]], vm[self.tri[ti]], tf, tc)
        r.fi, r.li, r.ti = fi, li, ti
        return r, vi, ei

    def parts(self):
        """(surface, vertices, edges) of every connected piece"""
        lab = self.labels(np.zeros(self.ne, bool))
        order = np.argsort(lab, kind="stable")
        for fi in np.split(order, np.flatnonzero(np.diff(lab[order])) + 1):
            yield self.sub(fi)

    @cached_property
    def twin(self):
        """Corner that runs the other way along the same edge, -1 at a rim."""
        t = np.full(len(self.le), -1)
        order = np.argsort(self.le, kind="stable")
        first = (np.cumsum(self.edge_cnt) - self.edge_cnt)[~self.border]
        a, b = order[first], order[first + 1]
        t[a] = b
        t[b] = a
        return t

    def opened(self, seam):
        """The surface cut open along ``seam``, both sides get vertices and edges of their own:
        (surface, vertices, edges)"""
        n = len(self.lv)
        cut = seam[self.le] | (self.twin < 0)
        c = np.flatnonzero(~cut)
        first, v = np.unique(components(n, c, self.nxt[self.twin[c]]), return_inverse=True)
        vi = self.lv[first]
        me = np.arange(n)
        first, e = np.unique(np.where(cut, me, np.minimum(me, self.twin)), return_inverse=True)
        ev = np.stack([v[first], v[self.nxt[first]]], 1)
        r = Surface(self.co[vi], ev, self.ls, self.lt, v, e, v[self.tc], self.tri_f, self.tc)
        return r, vi, self.le[first]


# ---------------------------------------------------------------------------
# Mirror images
# ---------------------------------------------------------------------------


class Mirror:
    """Mirror image of every vertex v and edge e of a surface, -1 without one.

    axis, mid   the mirror plane
    side        signed distance of every vertex to it
    on, near    vertices that are their own image; those plus, where no line of edges follows the plane, the vertices
                of the faces it runs through
    """

    def __init__(self, v, e, side, near, axis, mid):
        self.v, self.e, self.side, self.near, self.axis, self.mid = v, e, side, near, axis, mid
        self.on = v == np.arange(len(v))

    @classmethod
    def find(cls, s, least=0.9):
        """The mirror image of a surface about one of the planes through the middle of its box, None without one."""
        if s.nv <= 20:
            return None
        lo, hi = s.co.min(0), s.co.max(0)
        tol = 1e-3 * float(np.linalg.norm(hi - lo))
        # the two sides of a slit lie at the same place, the faces around tell them apart
        around = np.stack([np.bincount(s.lv, s.center[s.lf, k], s.nv) for k in range(3)], 1)
        spot = s.co + 0.01 * (around / np.maximum(np.bincount(s.lv, minlength=s.nv), 1)[:, None] - s.co)
        tree = KDTree(s.nv)
        for i, p in enumerate(spot):
            tree.insert(p, i)
        tree.balance()
        best = None
        for axis in np.flatnonzero(hi - lo > 2 * tol).tolist():
            q = spot.copy()
            q[:, axis] = lo[axis] + hi[axis] - q[:, axis]
            hits = [tree.find(p) for p in q]
            image = np.array([j if d < tol else -1 for _c, j, d in hits])
            share = float((image >= 0).mean())
            if best is None or share > best[0] + 0.02:
                best = share, axis, image
        if best is None or best[0] <= least:
            return None
        _share, axis, image = best
        key = pair_key(s.ev.min(1), s.ev.max(1), s.nv)
        order = np.argsort(key)
        a, b = image[s.ev].T
        want = pair_key(np.minimum(a, b), np.maximum(a, b), s.nv)
        k = np.minimum(np.searchsorted(key[order], want), s.ne - 1)
        edges = np.where((a >= 0) & (b >= 0) & (key[order][k] == want), order[k], -1)
        mid = 0.5 * (s.co[:, axis].min() + s.co[:, axis].max())
        side = s.co[:, axis] - mid
        on = image == np.arange(s.nv)
        sign = np.where(on, 0, np.sign(side))[s.lv]
        left, right = np.zeros(s.nf, bool), np.zeros(s.nf, bool)
        left[s.lf[sign < 0]] = True
        right[s.lf[sign > 0]] = True
        return cls(image, edges, side, on | s.verts_of(left & right), axis, mid)

    def sub(self, vi, ei):
        """The mirror image of the part made of the vertices vi and edges ei, None when it is not its own image."""
        vm = np.full(len(self.v), -1)
        vm[vi] = np.arange(len(vi))
        em = np.full(len(self.e), -1)
        em[ei] = np.arange(len(ei))
        v, e = self.v[vi], self.e[ei]
        v = np.where(v >= 0, vm[v], -1)
        e = np.where(e >= 0, em[e], -1)
        if (v >= 0).mean() <= 0.9:
            return None
        return Mirror(v, e, self.side[vi], self.near[vi], self.axis, self.mid)

    def corners(self, s):
        """Image of every corner, -1 without one. An image runs the other way round the face, so it leaves its vertex
        along the edge the original arrives by."""
        key = pair_key(s.lv, s.le, s.ne)
        order = np.argsort(key)
        v, e = self.v[s.lv], self.e[s.le[s.prv]]
        want = pair_key(v, e, s.ne)
        k = np.minimum(np.searchsorted(key[order], want), len(key) - 1)
        return np.where((v >= 0) & (e >= 0) & (key[order][k] == want), order[k], -1)

    def opened(self, s, r, vi):
        """The mirror image of the surface r that is s cut open."""
        image = self.corners(s)
        c = np.flatnonzero(image >= 0)
        v, e = np.full(r.nv, -1), np.full(r.ne, -1)
        v[r.lv[c]] = r.lv[image[c]]
        e[r.le[c]] = r.le[s.prv[image[c]]]
        return Mirror(v, e, self.side[vi], self.near[vi], self.axis, self.mid)


def same_part(a, b):
    """(corner of b for every corner of a, edge of b for every edge of a, mirrored?) when b is a again: moved, turned
    or mirrored. None when it is another shape."""
    sizes = [(s.nv, s.ne, s.nf, len(s.lv)) for s in (a, b)]
    if sizes[0] != sizes[1] or abs(a.total - b.total) > 1e-3 * a.total:
        return None
    tol = 1e-3 * math.sqrt(a.total)
    if (a.ev == b.ev).all() and np.abs(a.el - b.el).max() < tol:
        v = np.arange(a.nv)
    elif np.abs(np.sort(a.el) - np.sort(b.el)).max() < tol:
        v = _mirrored_vertices(a, b, tol)
        if v is None:
            return None
    else:
        return None
    ka, kb = (pair_key(*np.sort(ends, 1).T, a.nv) for ends in (v[a.ev], b.ev))
    order = np.argsort(kb)
    k = np.minimum(np.searchsorted(kb[order], ka), b.ne - 1)
    if (kb[order][k] != ka).any() or len(np.unique(ka)) < a.ne:
        return None
    e = order[k]
    key = pair_key(b.lv, b.le, b.ne)
    order = np.argsort(key)
    # a mirrored corner leaves its vertex along the edge the original arrives by
    for flip in (False, True):
        want = pair_key(v[a.lv], e[a.le[a.prv] if flip else a.le], b.ne)
        k = np.minimum(np.searchsorted(key[order], want), len(key) - 1)
        c = order[k]
        if (key[order][k] == want).all() and (c[a.nxt] == (b.prv if flip else b.nxt)[c]).all():
            return c, e, flip
    return None


def _mirrored_vertices(a, b, tol):
    """Vertex of b for every vertex of a when b is a mirrored along the axis that parts them, else None"""
    ca, cb = a.co.mean(0), b.co.mean(0)
    axis = int(np.argmax(np.abs(ca - cb)))
    p = a.co.copy()
    p[:, axis] = ca[axis] + cb[axis] - p[:, axis]
    order = np.argsort(b.co[:, 0])
    x = b.co[order, 0]
    v = np.full(a.nv, -1)
    for i, (lo, hi) in enumerate(zip(np.searchsorted(x, p[:, 0] - tol), np.searchsorted(x, p[:, 0] + tol))):
        near = order[lo:hi]
        if not len(near):
            return None
        d = np.abs(b.co[near] - p[i]).max(1)
        k = int(np.argmin(d))
        if d[k] >= tol:
            return None
        v[i] = near[k]
    return v if len(np.unique(v)) == a.nv else None


# ---------------------------------------------------------------------------
# From a Blender mesh
# ---------------------------------------------------------------------------


def read(items, name, size, kind):
    """One property of a mesh collection as an array."""
    a = np.empty(len(items) * size, np.float32 if kind is float else np.int32 if kind is int else bool)
    items.foreach_get(name, a)
    a = a.astype(kind, copy=False)
    return a.reshape(-1, size) if size > 1 else a


def from_mesh(me, matrix, faces=None, weld=0.0, sheets=False):
    """The faces of a mesh (all, or those of a mask) as a :class:`Surface` in world space whose edges join at most two
    faces that run the same way round and whose vertices have a single fan of faces. weld: rims not farther apart are
    joined. sheets: doubled faces are left out, both sides of a sheet are apart and where more than two faces meet
    those that go straight on belong together. vi, ei, fi, li: mesh vertex, edge, polygon and loop behind every vertex,
    edge, face and corner."""
    me.calc_loop_triangles()
    m = np.array(matrix)
    co = read(me.vertices, "co", 3, float) @ m[:3, :3].T + m[:3, 3]
    ls, lt = read(me.polygons, "loop_start", 1, int), read(me.polygons, "loop_total", 1, int)
    lv, le = read(me.loops, "vertex_index", 1, int), read(me.loops, "edge_index", 1, int)
    tl, tf = read(me.loop_triangles, "loops", 3, int), read(me.loop_triangles, "polygon_index", 1, int)
    if weld:
        lv, le = _welded(co, read(me.edges, "vertices", 2, int), lv, le, weld)
    group = None
    if sheets and len(ls):
        group, once = _same_corners(ls, lt, lv)
        if not once.all():
            faces = once if faces is None else faces & once
    fi = np.arange(len(ls)) if faces is None else np.flatnonzero(faces)
    loops = corner_order(ls[fi], lt[fi])
    new = np.full(len(lv), -1)
    new[loops] = np.arange(len(loops))
    lt = lt[fi]
    ls = np.cumsum(lt) - lt
    if faces is not None:
        k = faces[tf]
        tl, tf = tl[k], np.searchsorted(fi, tf[k])
    s = clean(co, ls, lt, lv[loops], le[loops], new[tl], tf, None if group is None else group[fi])
    s.fi, s.li = fi, loops[s.li]
    return s


def _same_corners(ls, lt, lv):
    """(number of the corner set of every face, mask without faces that lie on another one the same way round)"""
    code = np.random.default_rng(0).integers(0, 2**63, int(lv.max()) + 1, dtype=np.uint64)
    _key, group, count = np.unique(np.add.reduceat(code[lv], ls), return_inverse=True, return_counts=True)
    once = np.ones(len(ls), bool)
    seen = set()
    for f in np.flatnonzero(count[group] > 1).tolist():
        v = lv[ls[f] : ls[f] + lt[f]].tolist()
        way = int(group[f]), v[(v.index(min(v)) + 1) % len(v)]
        once[f] = way not in seen
        seen.add(way)
    return group, once


def _welded(co, ev, lv, le, dist):
    """Vertex and edge of every corner after rims that lie on each other were joined"""
    rim = np.unique(ev[np.bincount(le, minlength=len(ev)) == 1])
    if not len(rim):
        return lv, le
    tree = KDTree(len(rim))
    for i, p in zip(rim.tolist(), co[rim].tolist()):
        tree.insert(p, i)
    tree.balance()
    n = len(co)
    pairs = [(i, j) for i in rim.tolist() for _p, j, _d in tree.find_range(co[i], dist) if i < j]
    pairs = np.array(pairs, int).reshape(-1, 2)
    # the ends of a very short edge stay apart
    pairs = pairs[~np.isin(pair_key(*pairs.T, n), pair_key(ev.min(1), ev.max(1), n))]
    v = components(n, *pairs.T)
    a, b = v[ev].T
    key = pair_key(np.minimum(a, b), np.maximum(a, b), n)
    _key, first, same = np.unique(key, return_index=True, return_inverse=True)
    return v[lv], first[same][le]


def clean(co, ls, lt, lv, le, tl, tf, group=None):
    """A surface with single fans from faces that lie one after the other in the corner arrays, see :func:`from_mesh`.
    li: corner given behind every corner, faces that ran the wrong way round are turned. group: see :func:`_sheets`"""
    nl, nf = len(lv), len(ls)
    own = np.repeat(np.arange(nf), lt)
    run = np.arange(nl) - ls[own]
    size = lt[own]

    def pairs(le):
        """corners of the two faces along every edge between exactly two"""
        cnt = np.bincount(le)
        order = np.argsort(le, kind="stable")
        first = (np.cumsum(cnt) - cnt)[cnt == 2]
        a, b = order[first], order[first + 1]
        k = own[a] != own[b]
        return a[k], b[k]

    li = np.arange(nl)
    a, b = pairs(le)
    same = lv[a] == lv[b]
    if same.any():
        flip = _turned(nf, own[a], own[b], same)[own]
        li = np.where(flip, ls[own] + (size - run) % size, li)
        le = np.where(flip, le[ls[own] + (size - run - 1) % size], le)
        lv = lv[li]
        tl = np.where(flip[ls[tf]][:, None], tl[:, ::-1], tl)
        a, b = pairs(le)
        k = lv[a] != lv[b]
        a, b = a[k], b[k]
    nxt = ls[own] + (run + 1) % size
    if group is not None:
        a, b = _sheets(co, lv, le, own, nxt, group, a, b)
    fan = components(nl, np.concatenate([a, b]), np.concatenate([nxt[b], nxt[a]]))
    key, v = np.unique(pair_key(lv, fan, nl), return_inverse=True)
    vi = key // nl
    first = np.arange(nl)
    first[b] = a
    key, e = np.unique(pair_key(le, first, nl), return_inverse=True)
    c = key % nl
    where = np.empty(nl, int)
    where[li] = np.arange(nl)
    ev = np.stack([v[c], v[nxt[c]]], 1)
    tc = _halved(where[tl], tf, ls, lt, v, ev)
    s = Surface(co[vi], ev, ls, lt, v, e, v[tc], tf, tc)
    s.vi, s.ei, s.li = vi, key // nl, li
    return s


def _halved(tc, tf, ls, lt, v, ev):
    """The corners of the triangles with quads cut along their other diagonal where the first one joins the ends of an
    edge or of another diagonal: three triangles there would share an edge"""
    four = ls[lt == 4]
    if not len(four):
        return tc
    n = int(v.max()) + 1
    # the corners a diagonal ends at belong to two triangles
    first = np.where(np.bincount(tc.ravel(), minlength=len(v))[four] == 2, four, four + 1)
    ends = np.sort(np.stack([v[first], v[first + 2]], 1), 1)
    key = pair_key(*ends.T, n)
    _key, same, many = np.unique(key, return_inverse=True, return_counts=True)
    bad = (many[same] > 1) | np.isin(key, pair_key(ev.min(1), ev.max(1), n))
    if not bad.any():
        return tc
    row = np.full(len(ls), -1)
    row[np.flatnonzero(lt == 4)[bad]] = np.flatnonzero(bad)
    k = np.flatnonzero(row[tf] >= 0)
    k = k[np.argsort(tf[k], kind="stable")].reshape(-1, 2)
    start, other = four[bad], first[bad] - four[bad] + 1
    tc = tc.copy()
    for i, turn in enumerate(((0, 1, 2), (0, 2, 3))):
        tc[k[:, i]] = start[:, None] + (other[:, None] + np.array(turn)) % 4
    return tc


def _sheets(co, lv, le, own, nxt, group, a, b):
    """Corners a-b of the faces that belong together along every edge, never two sides of a sheet. Of more than two
    faces those that go straight on. group: number of the corner set of every face"""
    k = group[own[a]] != group[own[b]]
    a, b = a[k], b[k]
    many = np.flatnonzero(np.bincount(le)[le] > 2)
    if not len(many):
        return a, b
    p = co[lv]
    normal, middle = np.zeros((2, int(own[-1]) + 1, 3))
    np.add.at(middle, own, p)
    middle /= np.bincount(own)[:, None]
    np.add.at(normal, own, np.cross(p - middle[own], co[lv[nxt]] - middle[own]))
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-30)[:, None]
    # every pair of corners that run opposite ways along the same edge
    up = lv[many] < lv[nxt[many]]
    i, j = many[up], many[~up]
    j = j[np.argsort(le[j], kind="stable")]
    count = np.bincount(le[j], minlength=int(le.max()) + 1)
    j = j[corner_order((np.cumsum(count) - count)[le[i]], count[le[i]])]
    i = np.repeat(i, count[le[i]])
    f, g = own[i], own[j]
    k = group[f] != group[g]
    i, j, f, g = i[k], j[k], f[k], g[k]
    flat = np.round((normal[f] * normal[g]).sum(1), 3)
    # of equal folds the convex one, that keeps bodies that touch apart
    hollow = (normal[f] * (middle[g] - p[i])).sum(1) > 0
    order = np.lexsort((hollow, -flat))
    taken, pairs = bytearray(len(le)), []
    for x, y in zip(i[order].tolist(), j[order].tolist()):
        if not taken[x] and not taken[y]:
            taken[x] = taken[y] = 1
            pairs.append((x, y))
    x, y = np.array(pairs, int).reshape(-1, 2).T
    return np.concatenate([a, x]), np.concatenate([b, y])


def _turned(nf, a, b, same):
    """Faces to turn round so that neighbors a-b agree, the smaller share of every piece. same: pairs that disagree"""
    near = [[] for _ in range(nf)]
    for x, y, q in zip(a.tolist(), b.tolist(), same.tolist()):
        near[x].append((y, q))
        near[y].append((x, q))
    turn = [None] * nf
    for start in range(nf):
        if turn[start] is not None:
            continue
        turn[start] = False
        group = [start]
        for f in group:
            for g, q in near[f]:
                if turn[g] is None:
                    turn[g] = turn[f] ^ q
                    group.append(g)
        if 2 * sum(turn[f] for f in group) > len(group):
            for f in group:
                turn[f] = not turn[f]
    return np.array(turn, bool)
