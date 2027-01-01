"""Flattened charts: where their outlines run, where they lie on themselves and which cuts would split them best."""

import copy
import heapq
import math
from functools import cached_property

import numpy as np

from .surface import INF, PI, components

ISLAND = 0.05  # what one more island costs, in seam lengths relative to the size of the model
SLIVER = 0.12  # what a cut costs that leaves a long thin piece
DIRECTIONS = 32
_ANGLES = np.arange(DIRECTIONS) * (2 * PI / DIRECTIONS)
_RAYS = np.stack([np.cos(_ANGLES), np.sin(_ANGLES)])
SAMPLES = 2500.0  # points an overlap test spreads over the box of a chart
SAME = 1e-5  # UVs this close are one place
FOLDED = 5e-4  # share of a chart that may be folded over
FILL = 0.7  # share of the texture islands usually fill
SHORTER = 0.8  # length of the pieces relative to the whole from which on a cut counts as shortening it


def cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def crossings(p, q):
    """Pairs i < j of the segments p-q that cross properly."""
    n = len(p)
    none = np.zeros((0, 2), int)
    if n < 4:
        return none
    lo, hi = np.minimum(p, q), np.maximum(p, q)
    order = np.argsort(lo[:, 0], kind="stable")
    count = np.maximum(np.searchsorted(lo[order, 0], hi[order, 0], side="right") - np.arange(n) - 1, 0)
    if not count.any():
        return none
    a = np.repeat(np.arange(n), count)
    b = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + a + 1
    i, j = order[a], order[b]
    k = (lo[i, 1] <= hi[j, 1]) & (lo[j, 1] <= hi[i, 1])
    i, j = i[k], j[k]
    pi, qi, pj, qj = p[i], q[i], p[j], q[j]
    eps = 1e-7 * np.maximum(np.abs(qi - pi).max(1), np.abs(qj - pj).max(1)) ** 2
    d1, d2 = cross(qi - pi, pj - pi), cross(qi - pi, qj - pi)
    d3, d4 = cross(qj - pj, pi - pj), cross(qj - pj, qi - pj)
    k = (((d1 > eps) & (d2 < -eps)) | ((d1 < -eps) & (d2 > eps))) & (
        ((d3 > eps) & (d4 < -eps)) | ((d3 < -eps) & (d4 > eps))
    )
    return np.stack([np.minimum(i[k], j[k]), np.maximum(i[k], j[k])], 1)


def room(h):
    """(room on the texture, least side of a square that holds them) of shapes that reach h far in every direction. The
    room is the mean of box and hull area."""
    q, step = DIRECTIONS // 4, 2 * PI / DIRECTIONS
    a = h + np.roll(h, -2 * q, 1)
    w, t = a[:, :q], a[:, q : 2 * q]
    hull = 0.5 * (h * (np.roll(h, 1, 1) + np.roll(h, -1, 1) - 2 * h * math.cos(step))).sum(1) / math.sin(step)
    return 0.5 * ((w * t).min(1) + hull), np.maximum(w, t).min(1)


def grown(m, side):
    """What a texture with sides of that length has to grow to hold shapes that need a square with side m."""
    return np.maximum(m * m - side * side, 0.0)


def room_of(p, side):
    """Room on a texture with sides of that length the outline p takes."""
    r, m = room((p @ _RAYS).max(0)[None])
    return float(r[0] + grown(m, side)[0])


class Outline:
    """Reach of every stretch of a closed outline p in 32 directions."""

    def __init__(self, p):
        h = p @ _RAYS
        self.levels = [np.concatenate([h, h, h])]
        w = 1
        while 2 * w <= len(p) + 1:
            q = self.levels[-1]
            self.levels.append(np.maximum(q[:-w], q[w:]))
            w *= 2

    def reach(self, i, j):
        """Farthest place in every direction between the places i and j, j may run past the end"""
        level = np.maximum(np.floor(np.log2(np.maximum(j - i + 1, 1))).astype(int), 0)
        h = np.empty((len(i), DIRECTIONS))
        for k in np.unique(level):
            m = level == k
            q = self.levels[k]
            h[m] = np.maximum(q[i[m]], q[j[m] - (1 << k) + 1])
        return h


class Layout:
    """The charts a surface falls into along its seams, with their places uv per corner.

    lab     chart of every face, named after its first face
    rim     corners whose edge lies on an outline
    after   next corner of the outline for every outline corner
    wedge   outline corner that starts the wedge every inner corner lies in
    """

    def __init__(self, s, seam, uv=None):
        self.s, self.seam, self.uv = s, seam.copy(), uv
        self._laps = {}
        self.lab = s.labels(seam)
        self.rim = seam[s.le] | (s.twin < 0)
        self.after = np.full(len(s.le), -1)
        self.wedge = np.full(len(s.le), -1)
        i = np.flatnonzero(self.rim)
        j = s.nxt[i]
        passed = []
        while len(i):
            inner = ~self.rim[j]
            self.after[i[~inner]] = j[~inner]
            i, j = i[inner], j[inner]
            if len(i):
                passed.append((i, j))
                j = s.nxt[s.twin[j]]
        for i, j in passed:
            self.wedge[j] = self.after[i]

    @classmethod
    def lying(cls, s, uv):
        """The charts that hang together in the places uv."""
        a = np.flatnonzero(s.twin >= 0)
        b = s.twin[a]
        apart = np.maximum(np.abs(uv[a] - uv[s.nxt[b]]), np.abs(uv[s.nxt[a]] - uv[b])).max(1) > SAME
        return cls(s, s.mask(s.le[a[apart]]), uv)

    def at(self, uv):
        """The same charts with other places."""
        c = copy.copy(self)
        c.uv, c._laps = uv, {}
        return c

    @cached_property
    def on_rim(self):
        """Vertices on an outline."""
        s = self.s
        m = np.zeros(s.nv, bool)
        m[s.lv[self.rim]] = True
        m[s.lv[s.nxt[self.rim]]] = True
        return m

    @cached_property
    def before(self):
        """Previous corner of the outline for every outline corner."""
        b = np.full(len(self.rim), -1)
        i = np.flatnonzero(self.rim)
        b[self.after[i]] = i
        return b

    @cached_property
    def leaving(self):
        """Half-edge that leaves every corner."""
        s = self.s
        return 2 * s.le + (s.ev[s.le, 0] != s.lv)

    @cached_property
    def wedge_at(self):
        """:attr:`wedge` of every inner half-edge"""
        w = np.full(2 * self.s.ne, -1)
        k = self.wedge >= 0
        w[self.leaving[k]] = self.wedge[k]
        return w.tolist()

    @cached_property
    def loops(self):
        """chart -> its outlines as arrays of corners"""
        out = {}
        seen = np.zeros(len(self.rim), bool)
        after = self.after.tolist()
        for i in np.flatnonzero(self.rim).tolist():
            if seen[i]:
                continue
            loop = []
            k = i
            while k >= 0 and not seen[k]:
                seen[k] = True
                loop.append(k)
                k = after[k]
            out.setdefault(int(self.lab[self.s.lf[i]]), []).append(np.array(loop))
        return out

    def outline(self, q):
        """The outer outline of chart q."""
        return max(self.loops[q], key=lambda c: abs(self.signed_area(c)))

    def signed_area(self, c):
        p = self.uv[c]
        q = np.roll(p, -1, 0)
        return 0.5 * float(cross(p, q).sum())

    def scale(self, q):
        """Factor that brings chart q to the size of its surface."""
        s = self.s
        f = self.lab[s.tri_f] == q
        t = self.uv[s.tc[f]]
        flat = 0.5 * np.abs(cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])).sum()
        return math.sqrt(s.tri_area[f].sum() / max(flat, 1e-30))

    def laps(self, on=None):
        """How often the outline of every chart crosses itself, one more if a part of it is folded over or all of it
        lies on one spot. on: faces to look at"""
        s = self.s
        k = np.arange(len(s.tri_f)) if on is None else np.flatnonzero(on[s.tri_f])
        t, lab = self.uv[s.tc[k]], self.lab[s.tri_f[k]]
        side = np.sign(cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
        most = np.sign(np.bincount(lab, side * s.tri_area[k], s.nf))
        folded = np.bincount(lab, np.where((side * most[lab] < 0) | (most[lab] == 0), s.tri_area[k], 0.0), s.nf)
        return self.crossed(on) + (folded > FOLDED * np.bincount(lab, s.tri_area[k], s.nf))

    def crossed(self, on=None):
        """How often the outline of every chart crosses itself. on: faces to look at"""
        s = self.s
        c = np.flatnonzero(self.rim if on is None else self.rim & on[s.lf])
        lab = self.lab[s.lf[c]]
        x = crossings(self.uv[c], self.uv[s.nxt[c]])
        x = x[lab[x[:, 0]] == lab[x[:, 1]]]
        return np.bincount(lab[x[:, 0]], minlength=s.nf)

    def overlap(self, q):
        """(pairs of faces of chart q that lie on each other, area every pair stands for). Pairs are found at points
        spread evenly over the box of the chart and where its outline crosses itself."""
        if q not in self._laps:
            self._laps[q] = self._overlap(q)
        return self._laps[q]

    def _overlap(self, q):
        s = self.s
        k = np.flatnonzero(self.lab[s.tri_f] == q)
        t = self.uv[s.tc[k]]
        lo = t.min((0, 1))
        cell = max(float((t.max((0, 1)) - lo).prod()), 1e-30) / SAMPLES
        t = (t - lo) / math.sqrt(cell)
        a, b = np.ceil(t.min(1) - 0.5).astype(int), np.floor(t.max(1) - 0.5).astype(int)
        w, h = np.maximum(b - a + 1, 0).T
        m = w * h
        i = np.repeat(np.arange(len(k)), m)
        j = np.arange(int(m.sum())) - np.repeat(np.cumsum(m) - m, m)
        x, y = a[i, 0] + j % np.maximum(w[i], 1), a[i, 1] + j // np.maximum(w[i], 1)
        p = np.stack([x + 0.5, y + 0.5], 1)
        c = t[i]
        d = np.stack([cross(c[:, n - 2] - c[:, n], p - c[:, n]) for n in range(3)], 1)
        on = (d > 1e-9).all(1) | (d < -1e-9).all(1)
        place, f = (y * 100000 + x)[on], s.tri_f[k[i[on]]]
        order = np.argsort(place, kind="stable")
        place, f = place[order], f[order]
        two = np.flatnonzero((place[1:] == place[:-1]) & (f[1:] != f[:-1]))
        c = np.flatnonzero(self.rim & (self.lab[s.lf] == q))
        x = c[crossings(self.uv[c], self.uv[s.nxt[c]])]
        return np.concatenate([np.stack([f[two], f[two + 1]], 1), s.lf[x].reshape(-1, 2)]), cell

    def bent(self, q):
        """Polygons of chart q that lie on themselves, a flat star that its neighbors pull out of shape does."""
        s = self.s
        t = np.flatnonzero((self.lab == q)[s.tri_f])
        p = self.uv[s.tc[t]]
        area = cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        up, down = (np.bincount(s.tri_f[t], np.maximum(k * area, 0), s.nf) for k in (1, -1))
        out = np.minimum(up, down) > 1e-3 * np.maximum(up, down)
        lap = self.overlap(q)[0]
        out[lap[lap[:, 0] == lap[:, 1], 0]] = True
        return out

    def peel(self, q):
        """Edges around polygons that lie on themselves, else around the smaller of two places of chart q that lie on
        each other. A place that lies on itself is halved."""
        s = self.s
        e = np.unique(s.le[~self.rim & (self.lab[s.lf] == q)])
        f0, f1 = s.ef[e].T
        bent = self.bent(q)
        if (bent[f0] | bent[f1]).any():
            return e[bent[f0] | bent[f1]]
        lap = self.overlap(q)[0]
        on = np.zeros(s.nf, bool)
        on[lap.ravel()] = True
        k = on[f0] & on[f1]
        part = components(s.nf, f0[k], f1[k])
        size = np.bincount(part, np.where(on, s.farea, 0.0), s.nf)
        near = {}
        for a, b in zip(f0[k].tolist(), f1[k].tolist()):
            near.setdefault(a, []).append(b)
            near.setdefault(b, []).append(a)
        off = np.zeros(s.nf, bool)
        halved = set()
        for f, g in lap.tolist():
            a, b = int(part[f]), int(part[g])
            if off[f] or off[g] or a in halved or b in halved:
                continue
            if a != b:
                off |= on & (part == (a if size[a] < size[b] else b))
                continue
            side = {f: 0, g: 1}
            todo = [f, g]
            halved.add(a)
            for x in todo:
                for y in near.get(x, ()):
                    if y not in side:
                        side[y] = side[x]
                        todo.append(y)
            half = [[x for x in todo if side[x] == i] for i in (0, 1)]
            off[min(half, key=lambda h: s.farea[h].sum())] = True
        return e[off[f0] != off[f1]]


def faults(s, seam):
    """Islands that cannot be laid flat: {island: (handles, rims)}"""
    layout = Layout(s, seam)
    lab = layout.lab
    rims = {q: len(c) for q, c in layout.loops.items()}
    at = np.zeros(s.nv, int)
    at[s.lv] = lab[s.lf]
    inner = ~seam & ~s.border
    euler = (
        np.bincount(at[~layout.on_rim], minlength=s.nf)
        - np.bincount(lab[s.ef[inner, 0]], minlength=s.nf)
        + np.bincount(lab, minlength=s.nf)
    )
    out = {}
    for q in np.unique(lab).tolist():
        b = rims.get(q, 0)
        handles = (2 - b - int(euler[q])) / 2
        if handles != 0 or b == 0:
            out[q] = (handles, b)
    return out


# ---------------------------------------------------------------------------
# Cuts that split a chart
# ---------------------------------------------------------------------------


def splits(layout, q, cost, area, waste, sym=None):
    """Cuts from outline to outline worth a try, the best first: [(score, edges, cost, share of the overlap parted)].

    A cut costs its length, one more island and a penalty for slivers, it saves the room its two pieces take less than
    the whole. In a chart that lies on itself the cuts that part the most overlap for their price and those that take
    off the most surface for their length are returned, in any other chart the one that pays by itself.
    cost: cost of every edge per length, area: surface that shares the texture, waste: what wasted room costs,
    sym: given when the chart is its own mirror image, a cut then comes with its image or runs over the mirror plane."""
    return _Splits(layout, q, cost, area, waste, sym).find() if len(layout.outline(q)) >= 6 else []


class _Splits:
    def __init__(self, layout, q, cost, area, waste, sym):
        s = layout.s
        self.layout, self.s, self.q, self.sym, self.area, self.weight = layout, s, q, sym, area, waste
        self.cost = s.el * cost / math.sqrt(area)
        self.outer = outer = layout.outline(q)
        self.place = {c: i for i, c in enumerate(outer.tolist())}
        self.n = n = len(outer)
        self.vertex = s.lv[outer]
        self.p = p = layout.uv[outer] * layout.scale(q)
        self.shape = Outline(p)
        self.side = math.sqrt(area / FILL)
        self.room, self.long = (float(x[0]) for x in room((p @ _RAYS).max(0)[None]))
        self.twice = np.concatenate([p, p, p[:1]])
        self.swept = np.concatenate([[0.0], np.cumsum(0.5 * cross(self.twice[:-1], self.twice[1:]))])
        self.full = abs(self.swept[n])
        self.lap = layout.overlap(q)[0]
        self.image = None if sym is None else self._mirror()
        if len(self.lap):
            pairs = self._nearest()[self.lap]
            pairs = pairs[np.unique(np.linspace(0, len(pairs) - 1, 200).astype(int))]
            apart = pairs[:, 0] != pairs[:, 1]
            self.pairs = pairs[apart] if apart.any() else pairs

    def _nearest(self):
        """Place on the outline closest to every face of the chart"""
        s = self.s
        at = np.full(s.nf, -1)
        at[s.lf[self.outer[::-1]]] = np.arange(self.n)[::-1]
        e = np.unique(s.le[~self.layout.rim & (self.layout.lab[s.lf] == self.q)])
        a, b = np.concatenate([s.ef[e], s.ef[e, ::-1]]).T
        while True:
            k = (at[a] >= 0) & (at[b] < 0)
            if not k.any():
                return at
            at[b[k]] = at[a[k]]

    def _mirror(self):
        """Place on the outline of the image of every outline corner, -1 without one"""
        s, sym, outer, n = self.s, self.sym, self.outer, self.n
        first = {}
        for i, c in enumerate(outer.tolist()):
            first.setdefault((int(s.lv[c]), int(s.le[c])), i)
        out = np.full(n, -1)
        for i, c in enumerate(outer.tolist()):
            # corner c leaves v along edge e, its image arrives at the image of v along the image of e
            v, e = int(sym.v[s.lv[c]]), int(sym.e[s.le[c]])
            if v < 0 or e < 0:
                continue
            j = first.get((int(s.ev[e].sum()) - v, e))
            if j is not None and s.lv[outer[(j + 1) % n]] == v:
                out[i] = (j + 1) % n
        return out

    # -- prices ------------------------------------------------------------------
    def _taken(self, i, j):
        """Area between the outline from place i to j and the straight way back"""
        return np.abs(self.swept[j] - self.swept[i] + 0.5 * cross(self.twice[j], self.twice[i]))

    def _form(self, i, j):
        """Price for the form of the piece from i to j: a step in the outline and a sliver along it"""
        n = self.n
        length = np.linalg.norm(self.p[j % n] - self.p[i % n], axis=1)
        a = self._taken(i, j)
        small = np.maximum(np.minimum(a, np.abs(self.full - a)), 1e-12)
        step = np.where(self.vertex[i % n] == self.vertex[j % n], 0.0, 0.03)
        return step + SLIVER * np.clip(length * length / small - 1.5, 0.0, 20.0)

    def _neck(self, i, j, d):
        """Cost for the share of the surface that comes off"""
        a = self._taken(i, j) / self.full
        return (d + ISLAND) / np.maximum(np.minimum(a, np.abs(1 - a)), 1e-3)

    def _score(self, price, gone):
        return np.where(price > 0, price / np.maximum(gone, 0.02), price) if len(self.lap) else price

    def _saved(self, *pieces):
        """Room on the texture that is free after the chart falls into pieces, given :func:`room` of each. That they are
        shorter only counts when all are, no sliver is worth cutting off for that."""
        shorter = np.logical_and.reduce([m < SHORTER * self.long for _r, m in pieces])
        less = grown(self.long, self.side) - sum(grown(m, self.side) for _r, m in pieces)
        return self.room - sum(r for r, _m in pieces) + np.where(shorter, less, 0.0)

    def _judge(self, i, span, d, over=False):
        """(price, share of the overlap parted) of cuts from place i to i + span that cost d.
        over: they run over the mirror plane"""
        reach, n = self.shape.reach, self.n
        if self.image is None or over:
            rest = (i + span) % n
            saved = self._saved(room(reach(i, i + span)), room(reach(rest, rest + n - span)))
            price = d + ISLAND + self._form(i, i + span) - self.weight * saved / self.area
            if not len(self.lap):
                return price, np.zeros(len(i))
            a, b = ((self.pairs[:, k, None] - i) % n <= span for k in (0, 1))
            return price, (a != b).mean(0)
        best, gone = np.full(len(i), INF), np.zeros(len(i))
        j = (i + span) % n
        ma, mb = self.image[i], self.image[j]
        fine = (ma >= 0) & (mb >= 0)
        # one side, its image (which runs the other way round) and what is left
        for far in (False, True):
            lo, sp, ms = (j, n - span, ma) if far else (i, span, mb)
            g1, g2 = (ms - lo - sp) % n, (lo - ms - sp) % n
            k = np.flatnonzero(fine & (g1 + g2 + 2 * sp == n))
            if not len(k):
                continue
            lo, sp, ms, g1, g2 = lo[k], sp[k], ms[k], g1[k], g2[k]
            a, b = (lo + sp) % n, (ms + sp) % n
            rest = np.maximum(reach(a, a + g1), reach(b, b + g2))
            one = room(reach(lo, lo + sp))
            saved = self._saved(one, one, room(rest))
            price = 2 * (d[k] + ISLAND + self._form(lo, lo + sp)) - self.weight * saved / self.area
            t = np.zeros(len(k))
            if len(self.lap):
                a, b = (
                    ((x - lo) % n <= sp) + 2 * ((x - ms) % n <= sp)
                    for x in (self.pairs[:, 0, None], self.pairs[:, 1, None])
                )
                t = (a != b).mean(0)
            up = self._score(price, t) < self._score(best[k], gone[k])
            best[k[up]] = price[up]
            gone[k[up]] = t[up]
        return best, gone

    # -- search ------------------------------------------------------------------
    def find(self, starts=12, keep=4):
        spare = self.weight * (self.room + grown(self.long, self.side) - self.full) / self.area
        many = len(self.lap) > 0
        if not many and spare < ISLAND:
            return []
        n, image, outer = self.n, self.image, self.outer
        length = np.linalg.norm(np.roll(self.p, -1, 0) - self.p, axis=1)
        around = length.sum()
        at = np.cumsum(length) - length

        def apart(a, b):
            d = abs(at[a] - at[b])
            return min(d, around - d) / around

        pick = []
        for rough in self._rough(at, around):
            most = len(pick) + starts
            for a in np.argsort(rough).tolist():
                if not rough[a] < (INF if many else 0.0) or len(pick) >= most:
                    break
                if all(apart(a, b) > 0.015 for b in pick):
                    pick.append(a)
        found = []
        for a in pick:
            top = 1.5 if many else min((f[0] for f in found), default=0.0)
            ends, par, plane = self._routes(int(outer[a]), spare - ISLAND + max(top, 0.0))
            corners = [c for c in ends if c in self.place and 1 < (self.place[c] - a) % n < n - 1]
            if corners:
                d = np.array([ends[c][0] for c in corners])
                j = np.array([self.place[c] for c in corners])
                i = np.full(len(corners), a)
                price, gone = self._judge(i, (j - a) % n, d)
                f = self._score(price, gone)
                g = np.where(np.isfinite(f), self._neck(np.minimum(i, j), np.maximum(i, j), d), INF)
                best = np.argsort(f)[:3].tolist() + np.argsort(g)[:2].tolist() if many else [int(np.argmin(f))]
                for m in dict.fromkeys(best):
                    if np.isfinite(f[m]):
                        total = float(d[m]) * (1 if image is None else 2)
                        ranks = float(f[m]), float(g[m]), float(price[m])
                        found.append(ranks + (ends[corners[m]], total, a, int(j[m]), par, 1 if image is None else 2))
            if image is not None and plane is not None and 1 < (int(image[a]) - a) % n < n - 1:
                b = int(image[a])
                d = np.array([2 * plane[0]])
                price, gone = self._judge(np.array([a]), np.array([(b - a) % n]), d, True)
                neck = self._neck(np.array([min(a, b)]), np.array([max(a, b)]), d)
                ranks = float(self._score(price, gone)[0]), float(neck[0]), float(price[0])
                found.append(ranks + (plane, float(d[0]), a, b, par, 1))
        return self._choose(found, apart, keep) if many else self._pays(found)

    def _pays(self, found, most=8):
        """The cut that pays best by the pieces it really leaves, the prices so far take the straight way for the cut"""
        s, best = self.s, []
        corners = np.flatnonzero(self.layout.lab[s.lf] == self.q)
        far = self.layout.uv[corners] * self.layout.scale(self.q) @ _RAYS
        for _f, _g, price, way, d, a, b, par, more in sorted(found, key=lambda f: f[2])[:most]:
            if price > -0.04:
                break
            es = self._edges(way, par)
            piece = self._pieces(es)[s.lf[corners]]
            order = np.argsort(piece, kind="stable")
            first = np.flatnonzero(np.diff(piece[order], prepend=-1))
            pieces = room(np.maximum.reduceat(far[order], first))
            i = np.array([a])
            form = float(self._form(i, i + (b - a) % self.n)[0])
            saved = float(self._saved(*((r, m) for r, m in zip(*pieces))))
            best.append((d + more * (ISLAND + form) - self.weight * saved / self.area, es, d, 1.0))
        return sorted(best, key=lambda o: o[0])[:1]

    def _edges(self, way, par):
        """Edges of a cut and of its mirror image, given its last step and the way back"""
        _d, e, v = way
        es = [] if e < 0 else [e]
        while v in par:
            e, v = par[v]
            es.append(e)
        return es if self.image is None else list(dict.fromkeys(es + self.sym.e[es].tolist()))

    def _choose(self, found, apart, keep):
        """The best cuts by either rank that do not start and end at the same places"""
        lap = self.lap
        out, ends = [], []
        for rank in (0, 1):
            got = 0
            for f in sorted(found, key=lambda f: f[rank]):
                _f, _g, price, way, d, a, b, par, _more = f
                if got == keep:
                    break
                if any(
                    apart(a, i) < 0.02 and apart(b, j) < 0.02 or apart(a, j) < 0.02 and apart(b, i) < 0.02
                    for i, j in ends
                ):
                    continue
                es = self._edges(way, par)
                piece = self._pieces(es)
                gone = float((piece[lap[:, 0]] != piece[lap[:, 1]]).mean())
                out.append((float(self._score(np.float64(price), np.float64(gone))), es, d, gone))
                ends.append((a, b))
                got += 1
        return sorted(out, key=lambda o: o[0])

    def _pieces(self, es):
        """Piece of every face when the chart is cut along es"""
        s = self.s
        m = s.mask(s.le[~self.layout.rim & (self.layout.lab[s.lf] == self.q)])
        m[es] = False
        e = np.flatnonzero(m)
        return components(s.nf, s.ef[e, 0], s.ef[e, 1])

    def _rough(self, at, around):
        """Rough price of the best cut from every place on the outline, a straight line in the layout for the way. In a
        chart that lies on itself also the least cost for the share of the surface that comes off."""
        s, n, p, image, vertex = self.s, self.n, self.p, self.image, self.vertex
        many = len(self.lap) > 0
        ends = s.ev.ravel()
        w = np.bincount(ends, np.repeat(self.cost, 2), s.nv)
        w = (w / np.maximum(np.bincount(ends, np.repeat(s.el, 2), s.nv), 1e-30))[vertex]
        a, b = p - np.roll(p, 1, 0), np.roll(p, -1, 0) - p
        turn = np.sign(self.swept[n]) * np.arctan2(cross(a, b), (a * b).sum(1))
        even = np.searchsorted(at, np.linspace(0, around, min(n, 150), endpoint=False), side="right") - 1
        use = np.unique(np.concatenate([even, np.argsort(turn)[:24]]))
        if image is not None:
            side, on = self.sym.side[vertex], self.sym.on[vertex]
            use = use[(image[use] >= 0) & ((side[use] > 1e-9) | on[use])]
        rough, thin = np.full(n, INF), np.full(n, INF)
        i, j = np.triu_indices(len(use), 1)
        i, j = use[i], use[j]
        if many:
            # both sides of every slit
            order = np.argsort(vertex, kind="stable")
            k = np.flatnonzero(vertex[order[1:]] == vertex[order[:-1]])
            a, b = np.minimum(order[k], order[k + 1]), np.maximum(order[k], order[k + 1])
            if image is not None:
                k = (image[a] >= 0) & (image[b] >= 0) & (side[a] > 1e-9)
                a, b = a[k], b[k]
            i, j = np.concatenate([i, a]), np.concatenate([j, b])
        k = (j - i > 1) & (j - i < n - 1)
        i, j = i[k], j[k]
        if len(i):
            d = np.linalg.norm(p[i] - p[j], axis=1) * 0.5 * (w[i] + w[j])
            x = self._score(*self._judge(i, j - i, d))
            np.minimum.at(rough, i, x)
            np.minimum.at(rough, j, x)
            if many:
                x = np.where(np.isfinite(x), self._neck(i, j, d), INF)
                np.minimum.at(thin, i, x)
                np.minimum.at(thin, j, x)
        if image is not None:
            i = use[~on[use]]
            span = (image[i] - i) % n
            k = (span > 1) & (span < n - 1)
            i, span = i[k], span[k]
            if len(i):
                d = np.linalg.norm(p[i] - p[image[i]], axis=1) * w[i]
                np.minimum.at(rough, i, self._score(*self._judge(i, span, d, True)))
        return (rough, thin) if many else (rough,)

    def _routes(self, start, limit):
        """Cheapest cuts from the outline corner ``start`` to the other outline corners of the chart, turns cost extra:
        ({corner: (cost, last edge, vertex before)}, {vertex: (edge, vertex before)}, way to the mirror plane).
        In a chart that is its own image the cuts stay on the side of the start. The way to the plane is (half the cost
        of the cut with its image, edge over the plane or -1, vertex before)."""
        s, layout, c, sym = self.s, self.layout, self.cost_list, self.sym if self.image is not None else None
        (angle, total, closed), adj, on_rim = s.fans, s.adj, self.on_rim_list
        nxt, twin, wedge_at = s.nxt, s.twin, layout.wedge_at
        dist, par, came, done, ends, heap = {}, {}, {}, set(), {}, []
        plane = None
        v0 = int(s.lv[start])
        if sym is not None:
            side = -1.0 if sym.side[v0] < -1e-9 else 1.0
            near = ((sym.side * side > -1e-9) | sym.on).tolist()
            on, image = sym.on, sym.e

        def reach(d, w, e, v, h):
            if on_rim[w]:
                corner = wedge_at[h]
                if corner >= 0 and d < ends.get(corner, (INF,))[0]:
                    ends[corner] = (d, e, v)
            elif d < dist.get(w, INF):
                dist[w] = d
                par[w] = (e, v)
                came[w] = h
                heapq.heappush(heap, (d, w))

        k = int(nxt[layout.before[start]])
        while k != start and k >= 0 and not layout.rim[k]:
            e, w = int(s.le[k]), int(s.lv[nxt[k]])
            d = c[e]
            if sym is not None and image[e] == e and not on[w]:
                if plane is None or d < plane[0]:
                    plane = (0.5 * d, e, v0)
            elif sym is None or near[w]:
                reach(d, w, e, v0, int(layout.leaving[twin[k]]))
            k = int(nxt[twin[k]])
        while heap:
            d, v = heapq.heappop(heap)
            if v in done or d > limit:
                continue
            done.add(v)
            here = angle[came[v]]
            last = par[v][0]
            before = c[last]
            round_, full = closed[v], total[v]
            if sym is not None and on[v] and image[last] != last:
                # straight on over the plane: the angle to the image of the way in
                a = PI
                for e, _w, h, _o in adj[v]:
                    if e == image[last]:
                        a = abs(here - angle[h])
                        a = min(a, full - a) * 2 * PI / full if round_ else a
                x = d + 1.0 / PI * abs(PI - a) * before
                if plane is None or x < plane[0]:
                    plane = (x, -1, v)
            for e, w, h, other in adj[v]:
                if w in done:
                    continue
                a = abs(here - angle[h])
                if round_:
                    a = (a if a < full - a else full - a) * 2 * PI / full
                x = d + c[e] + 1.0 / PI * abs(PI - a) * (before + c[e])
                if sym is not None:
                    if image[e] == e and not on[w]:
                        x -= 0.5 * c[e]
                        if plane is None or x < plane[0]:
                            plane = (x, e, v)
                        continue
                    if not near[w]:
                        continue
                reach(x, w, e, v, other)
        return ends, par, plane

    @cached_property
    def cost_list(self):
        return self.cost.tolist()

    @cached_property
    def on_rim_list(self):
        return self.layout.on_rim.tolist()
