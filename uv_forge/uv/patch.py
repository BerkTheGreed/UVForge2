"""Looks for the cheapest cuts that let one region of a surface lie flat.

In a conformal flattening whose borders keep their length the log scale u solves L u = -K (L: Laplacian, K: angle
defect) with u = 0 on every open seam. |u| is the stretch, so a cut is judged by opening it and solving again, without
an unwrap.
"""

import heapq
import math
from functools import cached_property

import numpy as np

from .charts import faults
from .surface import INF, PI, components

PAY = 1.5  # a cut has to be worth this many times its cost
HOLE = 0.75  # price for the room lost in rims that stay closed


def penalty(q, area, seen):
    """What the mean squared log stretch q of every triangle costs. Grows with the square, faster beyond 35 %, and
    levels off where the spot is lost anyway. seen: share of the area that counts when the stretch is mild. A spot that
    is lost drags its surroundings along wherever it is, so it counts in full."""
    d = q + 4.0 * np.maximum(np.sqrt(q) - 0.3, 0) ** 2
    d = d / (1.0 + d / 3.0)
    return (seen + (area - seen) * (d / 3.0) ** 2) * d


def weigh(x, area, whole, lam):
    """A change x of the penalty per triangle as one number. It is counted at the size of the spot that changes, so a
    hand is cut like a model of a hand and not like a speck on a body."""
    up = np.maximum(x, 0.0)
    a = up.sum(-1)
    size = a * a / np.maximum((up * up / np.maximum(area, 1e-30)).sum(-1), 1e-300)
    return lam * x.sum(-1) / whole * np.sqrt(whole / np.where(a > 0, np.clip(size, 0.002 * whole, whole), whole))


class Patch:
    """One region that has to lie flat.

    vis, weight   visibility of every vertex (above 1 on a face, below 0 where seams are wanted), price of every edge
    per
                  length
    seam, keep    edges cut so far, edges that stay cut
    sym           mirror image of the region or None, cuts then come in pairs
    area          surface the costs are relative to
    lam           what stretch counts against seams
    ground        vertices on open seams, K: curvature the others have to give up, u: log scale
    back          edge given to the constructor behind every edge
    """

    def __init__(self, s, vis, weight, seam=None, sym=None, area=None, lam=7.0, keep=None):
        self.lam = lam
        self.A = s.total if area is None else area
        self.R = math.sqrt(max(self.A, 1e-30))
        self.back = np.arange(s.ne)
        self.root = None
        self._lay(
            s,
            vis,
            weight,
            s.border.copy() if seam is None else seam | s.border,
            np.zeros(s.ne, bool) if keep is None else keep,
            sym,
        )

    def _lay(self, s, vis, weight, seam, keep, sym):
        """Takes over a surface. Where seams run in loops it is cut open, so both sides of a loop are rims of their
        own."""
        self.__dict__.pop("behind", None)
        es = np.flatnonzero(seam)
        if len(es) and not s.border[es].all():
            rim = np.flatnonzero(s.border)
            if self._loops(s, es) > (self._loops(s, rim) if len(rim) else 0):
                r, vi, ei = s.opened(seam)
                sym = None if sym is None else sym.opened(s, r, vi)
                s, vis, weight, seam, keep = r, vis[vi], weight[ei], r.border.copy(), keep[ei]
                self.back = self.back[ei]
        self.s, self.sym, self.raw, self.weight, self.seam, self.keep = s, sym, vis, weight, seam, keep
        self.face = vis > 1.5
        self.face &= not self.face.all()
        self.seen = s.tri_area * (0.5 + 0.5 * np.clip(vis, 0.0, 1.0)[s.tri].mean(1))
        self.c = s.el * weight / self.R
        self.c[s.border] = 1e-3 * s.el[s.border] / self.R
        self.K0 = 2 * PI - s.angsum
        self.u = None
        # one edge of every rim
        self.first = np.zeros(s.ne)
        rim = np.flatnonzero(s.border)
        if len(rim):
            _vs, ends, strand = s.strands(rim)
            self.first[rim[np.unique(strand[ends[:, 0]], return_index=True)[1]]] = 1.0
        self.adj = s.adj
        price = self.c
        if sym is not None:
            near = sym.near
            off = ~near[s.ev].all(1)
            price = np.where(off & (sym.e >= 0), 2.0 * self.c, self.c)
            # a mirrored cut that comes back to the plane would close a loop with its twin
            near = near.tolist()
            self.adj = [[t for t in a if near[v] or not near[t[1]]] for v, a in enumerate(s.adj)]
        self.price = price.tolist()

    @staticmethod
    def _loops(s, es):
        """number of loops the edges es close"""
        vs, _ends, strand = s.strands(es)
        return len(es) - len(vs) + len(np.unique(strand))

    # -- stretch ------------------------------------------------------------------
    def state(self, seam):
        """(ground, curvature, price of the room lost in holes) for a set of seams. Cuts that hang together with the
        longest rim are open. Every other rim stays closed and carries what a flat cap would lack."""
        s = self.s
        es = np.flatnonzero(seam)
        ground = np.zeros(s.nv, bool)
        if self.root is not None:
            ground[self.root] = True
        if not len(es):
            return ground, self.K0, 0.0
        vs, ends, strand = s.strands(es)
        n = len(vs)
        of = strand[ends[:, 0]]
        if self.root is None:
            top = int(np.argmax(np.bincount(of, s.el[es], n)))
        else:
            k = np.flatnonzero(vs == self.root)
            top = int(strand[k[0]]) if len(k) else -1
        closed = strand != top
        ground[vs[~closed]] = True
        if not closed.any():
            return ground, self.K0, 0.0
        wedges = np.bincount(ends.ravel(), np.repeat(np.where(s.border[es], 0.5, 1.0), 2), n)
        size = np.maximum(np.bincount(strand, minlength=n), 1)
        # rims that a tangle of cuts and rims leaves
        rims = np.bincount(of, 1.0 - self.first[es], n) - size + 2.0
        total = 2 * PI * rims + np.bincount(strand, PI * wedges - s.angsum[vs], n)
        curvature = self.K0.copy()
        curvature[vs[closed]] = (total / size)[strand[closed]]
        length = np.bincount(of, np.where(s.border[es], s.el[es], 0.0), n)
        length = np.where(np.arange(n) == top, 0.0, length)
        return ground, curvature, HOLE * float((length * length).sum()) / (4 * PI * self.A)

    def bad(self, u):
        return penalty(self.s.strain(u), self.s.tri_area, self.seen)

    def relief(self, bad):
        """What a drop from the present stretch to ``bad`` is worth."""
        return weigh(self.bad_now - bad, self.s.tri_area, self.A, self.lam)

    def cost(self, es):
        return float(self.c[es].sum()) if len(es) else 0.0

    def mask(self, es):
        """The seams with the edges es cut as well."""
        m = self.seam.copy()
        m[es] = True
        return m

    def refresh(self):
        self.ground, self.K, self.gap = self.state(self.seam)
        self.u = self.s.solve(self.K, self.ground, self.u, tol=3e-3)
        self.bad_now = self.bad(self.u)
        self.strained = self.relief(0.0)

    def try_cuts(self, cuts):
        """What each of the cuts (lists of edges) is worth."""
        s = self.s
        states = [self._after(es) for es in cuts]
        if s.nv > 1500:
            return np.array(
                [self.relief(self.bad(s.solve(K, g, self.u))) + self.gap - gap for g, K, gap in states]
            )
        out = np.zeros(len(cuts))
        size = max(1, 12000 // s.nv)
        for i in range(0, len(cuts), size):
            ground, K, gap = (np.array(a) for a in zip(*states[i : i + size]))
            out[i : i + size] = self.relief(self.bad(s.solve_many(K, ground, self.u))) + self.gap - gap
        return out

    def _after(self, es):
        """:meth:`state` with the edges es cut as well. Without closed rims a cut that hangs on the open outline only
        grounds its vertices"""
        if self.K is self.K0:
            todo = self.s.ev[es].tolist()
            have = {v for q in todo for v in q if self.ground[v]}
            while todo:
                rest = [q for q in todo if q[0] not in have and q[1] not in have]
                for a, b in todo:
                    if a in have or b in have:
                        have.update((a, b))
                if len(rest) == len(todo):
                    break
                todo = rest
            if not todo:
                ground = self.ground.copy()
                ground[list(have)] = True
                return ground, self.K0, 0.0
        return self.state(self.mask(es))

    # -- routes -------------------------------------------------------------------
    def field(self, src, free=False):
        """Cheapest routes to the vertices ``src``, turns cost extra: (cost, edge towards them, vertex towards them).
        free: routes may touch the mirror plane and leave it again."""
        s, c = self.s, self.price
        adj = s.adj if free else self.adj
        angle, total, closed = s.fans
        n = s.nv
        dist = [INF] * n
        edge = [-1] * n
        par = [-1] * n
        came = [-1] * n
        done = [False] * n
        shut = (self.seam & ~s.border).tolist()
        for v in src:
            dist[v] = 0.0
        heap = [(0.0, v) for v in src]
        pop, push = heapq.heappop, heapq.heappush
        while heap:
            d, v = pop(heap)
            if done[v]:
                continue
            done[v] = True
            last = came[v]
            if last >= 0:
                here, before, full, ring = angle[last], c[edge[v]], total[v], closed[v]
            for e, w, h, other in adj[v]:
                if done[w] or shut[e]:
                    continue
                ce = c[e]
                x = d + ce
                if last >= 0:
                    a = abs(here - angle[h])
                    if ring:
                        a = (a if a < full - a else full - a) * 2 * PI / full
                    x += 1.0 / PI * abs(PI - a) * (before + ce)
                if x < dist[w]:
                    dist[w] = x
                    edge[w] = e
                    par[w] = v
                    came[w] = other
                    push(heap, (x, w))
        return dist, edge, par

    @staticmethod
    def trace(edge, par, v):
        es = []
        while edge[v] >= 0:
            es.append(edge[v])
            v = par[v]
        return es

    def twin(self, es):
        """The edges es and their mirror image, or only es when the image has gaps."""
        if self.sym is None:
            return es
        m = self.sym.e[es]
        return es if (m < 0).any() else list(dict.fromkeys(list(es) + m.tolist()))

    def twin_route(self, es, tip):
        """Mirrors the part of a route (tip first) that has left the plane and ties it to the route."""
        if self.sym is None or self.sym.near[tip]:
            return es
        s, sym = self.s, self.sym
        v, k = tip, 0
        for e in es:
            v = int(s.ev[e].sum()) - v
            k += 1
            if sym.near[v]:
                break
        m = sym.e[es[:k]]
        x = int(sym.v[v])
        if (m < 0).any() or x < 0:
            return es
        out = list(dict.fromkeys(list(es) + m.tolist()))
        if self.ground[x] and k == len(es):
            return out
        have = self.ground.copy()
        have[s.ev[es].ravel()] = True
        # shortest hop from the mirrored end to the route
        dist = {x: 0.0}
        par = {}
        done = set()
        heap = [(0.0, x)]
        while heap:
            d, v = heapq.heappop(heap)
            if v in done:
                continue
            done.add(v)
            if have[v]:
                while v in par:
                    v, e = par[v]
                    out.append(e)
                return list(dict.fromkeys(out))
            for e, w, _h, _o in s.adj[v]:
                y = d + float(self.c[e]) + 1e-9
                if y < dist.get(w, INF):
                    dist[w] = y
                    par[w] = v, e
                    heapq.heappush(heap, (y, w))
        return es

    # -- the search -----------------------------------------------------------------
    def run(self, most=30):
        """Cuts until nothing pays. True when a cut took the region apart."""
        self.root = None
        self.ground, self.K, self.gap = self.state(self.seam)
        if not self.ground.any():
            self._start()
        else:
            self.refresh()
            if self.face.any():
                # the only rims lie on the face: a start of its own behind it
                dist = np.array(self.field(np.flatnonzero(self.ground).tolist(), free=True)[0])
                far = np.median(dist[self.behind])
                if far > 0.7:
                    self._start([p for p in self.tips(dist, 12) if self.behind[p]][:5], far)
        self.refresh()
        self.open_handles()
        for _ in range(most):
            must = not self.seam.any()
            if self.strained + self.gap < 0.02 and not must:
                break
            apart = self.step(must)
            if apart is None:
                break
            if apart:
                return True
        self.prune()
        return False

    def step(self, must):
        """Applies the cut that pays best, with ``must`` the best one in any case. None when nothing pays, else whether
        the cut took the region apart: a cut and its image can close a loop."""
        s = self.s
        ground = np.flatnonzero(self.ground).tolist()
        dist, edge, par = self.field(ground)
        wide = None
        tests = []
        for p in self.tips(dist, 10):
            if dist[p] < INF:
                es = self.trace(edge, par, p)
                es = es and self.twin_route(es, p)
            else:
                # on the mirror plane without a line of seams there
                wide = wide or self.field(ground, free=True)
                es = self.trace(*wide[1:], p)
                es = es and self.twin(es)
            if not es:
                continue
            apart = self.sym is not None and len(np.unique(s.labels(self.mask(es)))) > 1
            c = self.cost([e for e in es if not self.seam[e]])
            if must or c < self.strained + self.gap:
                tests.append((c + 0.1 * apart, apart, es))
        best = None
        for (c, apart, es), gain in zip(tests, self.try_cuts([t[2] for t in tests]) if tests else ()):
            if gain < PAY * c + 0.01 and (apart or not must):
                continue
            rate = (gain - c) / (c + 0.1)
            if best is None or rate > best[0]:
                best = rate, apart, es
        if best is None:
            return None
        self.seam[best[2]] = True
        if not best[1]:
            self.refresh()
        return best[1]

    def tips(self, dist, k):
        """Well spread peaks of the stretch, closed rims first."""
        s, sym = self.s, self.sym
        score = np.abs(self.u)
        out = []
        on_seam = np.zeros(s.nv, bool)
        on_seam[s.ev[self.seam].ravel()] = True
        closed = on_seam & ~self.ground
        if closed.any():
            vs, _ends, strand = s.strands(np.flatnonzero(self.seam))
            left = closed.copy()
            while left.any() and len(out) < 2 * k:
                v = min(np.flatnonzero(left).tolist(), key=lambda q: dist[q])
                rim = vs[strand == strand[np.searchsorted(vs, v)]]
                left[rim] = False
                if sym is not None:
                    # one cut on the mirror plane does for two beside it
                    mid = rim[sym.near[rim]].tolist()
                    if mid:
                        out.append(min(mid, key=lambda q: dist[q]))
                    image = sym.v[rim]
                    left[image[image >= 0]] = False
                if v not in out:
                    out.append(v)
        ban = self.ground | closed
        reach = (0.12 * math.sqrt(s.total)) ** 2
        # half of them where the stretch is worst, half where it is bad and cheap to reach: a deep pocket would take
        # every place
        far = np.array(dist)
        cheap = np.where(np.isfinite(far), np.minimum(score, 2.0) / (far + 0.15), 0.0)
        for rank, n, look in ((score, (k + 1) // 2, 800), (cheap, k // 2, None)):
            for v in np.argsort(-rank)[:look].tolist():
                if not n or score[v] < 0.05:
                    break
                if ban[v]:
                    continue
                out.append(v)
                n -= 1
                ban |= ((s.co - s.co[v]) ** 2).sum(1) < reach
                if sym is not None and sym.v[v] >= 0:
                    ban |= ((s.co - s.co[sym.v[v]]) ** 2).sum(1) < reach
        return out

    @cached_property
    def behind(self):
        """Vertices behind the face: the largest piece of the surface without it, so neither the face nor the pockets of
        mouth and eyes."""
        s = self.s
        e = s.ev[~self.face[s.ev].any(1)]
        lab = components(s.nv, e[:, 0], e[:, 1])
        return lab == int(np.argmax(np.bincount(lab, np.where(self.face, 0.0, s.area), s.nv)))

    def _start(self, tips=None, limit=INF):
        """A closed surface has no rim to start from: starts where the worst spots are cheapest to reach, where seams
        are wanted if that is said and on the mirror plane when there is one. tips, limit: worst spots and what the way
        there costs from the rims that are there, a start of its own then has to be much better"""
        s, sym = self.s, self.sym
        ends = s.ev.ravel()
        w = np.bincount(ends, np.repeat(self.weight * s.el, 2), s.nv)
        w /= np.maximum(np.bincount(ends, np.repeat(s.el, 2), s.nv), 1e-12)
        ok = self.raw < 0 if (self.raw < 0).any() else self.behind
        if sym is not None and (ok & sym.near).any():
            ok = ok & sym.near
        if tips is None:
            self.root = int(np.argmin(np.where(ok, w, INF)))
            self.ground, K, _gap = self.state(self.seam)
            self.u = s.solve(K, self.ground, None, tol=3e-2)
            tips = self.tips([0.0] * s.nv, 5)
        ways = []
        for p in tips:
            q = -1 if sym is None else int(sym.v[p])
            both = [p] if q < 0 or q == p else [p, q]
            d = [np.minimum(np.array(self.field([x], free=True)[0]), 1e3) for x in both]
            ways.append(sum(d) / len(d))
        x = np.where(ok, np.sum(ways, axis=0) + 0.05 * w, INF) if ways else np.where(ok, w, INF)
        k = int(np.argmin(x))
        self.root = k if x[k] < 0.4 * limit * max(len(ways), 1) else None

    # -- clean up -------------------------------------------------------------------
    def euler(self, seam):
        """Euler number with every rim shrunk to a point: 2 when the region can be laid flat, less with handles."""
        s = self.s
        es = np.flatnonzero(seam)
        if not len(es):
            return s.nv - s.ne + s.nf
        vs, _ends, strand = s.strands(es)
        return s.nv - len(vs) + len(np.unique(strand)) - (s.ne - len(es)) + s.nf

    def _without(self, es, euler):
        """Change of the total cost when the slits es are sewn up, None when that would bring a handle back"""
        m = self.seam.copy()
        m[es] = False
        ground, K, gap = self.state(m)
        if not m.any() or not ground.any() or self.euler(m) < euler:
            return None
        return gap - self.gap - self.relief(self.bad(self.s.solve(K, ground, self.u))) - self.cost(es)

    def prune(self):
        """Sews up slits, or their loose ends, that no longer pay."""
        euler = self.euler(self.seam)
        for _ in range(12):
            best = None
            runs, loose = self.s.runs(self.seam)
            for run, vs in runs:
                parts = [run]
                k = len(run)
                a, b = loose[vs[0]], loose[vs[-1]]
                if (a or b) and k > 3:
                    parts += [run[:q] if a else run[-q:] for q in {max(1, k // 6), k // 3, k // 2, 2 * k // 3}]
                for es in parts:
                    both = self.twin(es)
                    if not self.seam[both].all():
                        both = es
                    if self.keep[both].any() or self.cost(both) < 0.004:
                        continue
                    d = self._without(both, euler)
                    if d is not None and d < -0.004 and (best is None or d < best[0]):
                        best = d, both
            if best is None:
                return
            self.seam[best[1]] = False
            self.refresh()

    # -- handles ----------------------------------------------------------------------
    def handles(self, seam):
        """Number of handles the region has with these seams."""
        return sum(g for g, _rims in faults(self.s, seam).values())

    def tunnels(self, src, most=8):
        """Shortest loops through the vertices ``src`` that cannot be drawn together to a point, rims cost nothing:
        [(cost, edges)]"""
        s = self.s
        dist, edge, par = self.field(src, free=True)
        tree = np.zeros(s.ne, bool)
        used = np.array(edge)
        tree[used[used >= 0]] = True
        cand = np.flatnonzero(~self.seam & ~tree)
        d = np.array(dist)
        loop = d[s.ev[cand, 0]] + d[s.ev[cand, 1]] + np.array(self.price)[cand]
        # edges whose loops bound a disk join the faces to a tree, the longest first
        root = list(range(s.nf))

        def find(x):
            while root[x] != x:
                root[x] = root[root[x]]
                x = root[x]
            return x

        left = []
        faces = s.ef[cand].tolist()
        for i in np.argsort(-loop, kind="stable").tolist():
            a, b = find(faces[i][0]), find(faces[i][1])
            if a != b:
                root[a] = b
            else:
                left.append(i)
        out = []
        for i in reversed(left):
            if len(out) == most or not np.isfinite(loop[i]):
                break
            e = int(cand[i])
            v, w = s.ev[e].tolist()
            es, n = np.unique([e] + self.trace(edge, par, v) + self.trace(edge, par, w), return_counts=True)
            es = es[(n == 1) & ~self.seam[es]]
            if len(es):
                out.append((float(loop[i]), es))
        return out

    def open_handles(self):
        """Cuts every handle along its cheapest loop."""
        if self.euler(self.seam) >= 2:
            return
        left = self.handles(self.seam)

        def opens(t):
            return self.handles(self.mask(t[1])) < left

        while left > 0:
            s = self.s
            best = next(filter(opens, self.tunnels(np.flatnonzero(self.ground).tolist())), None)
            if best is None:
                return
            # draw it tight
            for _ in range(3):
                vs = np.unique(s.ev[best[1]])
                vs = vs[np.unique(np.linspace(0, len(vs) - 1, 4).astype(int))].tolist()
                new = sorted((t for v in vs for t in self.tunnels([v], 3)), key=lambda t: t[0])
                new = next((t for t in new if t[0] < 0.98 * best[0] and opens(t)), None)
                if new is None:
                    break
                best = new
            es = best[1]
            both = self.twin(es)
            islands = len(np.unique(s.labels(self.seam)))
            if (
                len(both) == len(es)
                or self.handles(self.mask(both)) >= left
                or len(np.unique(s.labels(self.mask(both)))) > islands
            ):
                both = es
            left = self.handles(self.mask(both))
            self.seam[both] = True
            self._lay(s, self.raw, self.weight, self.seam, self.keep, self.sym)
            self.refresh()
