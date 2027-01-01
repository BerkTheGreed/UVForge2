"""Evens the quads out along the surface. Points on features slide along them, corners stay."""

import math

import numpy as np
from mathutils import Vector

from .fit import fit
from .tris import cross, unit

ROUNDS = 10  # projections onto the surface
STEPS = 16  # moves between two of them
SQUARE = 0.5, 0.3  # share of a square in the goal of every quad, at first and in the end
THIN = 0.2  # sine of the angles below which a corner is moved on its own
SHORT = 0.15  # share of the mean edge of a quad below which its shortest edge counts like such an angle
FIXES = 12  # rounds of that
DIRECTIONS = 12  # it may go
REACH = 0.6, 0.35, 0.18, 0.08  # and how far, in edges
APART = 0.2  # least distance of points along a feature as a share of the mean one


class Relax:
    """p, f: the quads, on: chain of every point or -1, at: its place along the chain in space, rank: which one of the
    chain it is, held: points that stay, chains: polylines (points, lengths from the start), rings: closed chains points
    may slide all the way around, tree: search tree of the surface, seen: places on it, normals there, their areas"""

    def __init__(self, p, f, on, at, rank, held, chains, rings, tree, seen):
        self.p, self.f, self.tree, self.seen = p.copy(), f, tree, seen
        self.free = np.flatnonzero((on < 0) & ~held)
        self.inner = np.append((on < 0) & ~held, False)[f.T][:, :, None]  # corners of the quads away from features
        # all chains behind each other as one line with gaps
        slide = np.flatnonzero((on >= 0) & ~held)
        self.slide = slide[np.lexsort((rank[slide], on[slide]))]
        n = len(p)
        self.count = np.maximum(np.bincount(f.ravel(), minlength=n), 1)[:, None]
        self.of = f.T.ravel()
        if len(self.slide):
            size = np.array([l[-1] for _q, l in chains])
            begin = np.arange(len(chains)) * 2 * (1.0 + size.max())
            self.line = (
                np.concatenate([q for q, _l in chains]),
                np.concatenate([l + b for (_q, l), b in zip(chains, begin)]),
            )
            c = on[self.slide]
            self.low, self.size = begin[c], np.maximum(size[c], 1e-30)
            self.around = np.isin(c, list(rings))
            self.at = at[self.slide]
            many = np.bincount(c, minlength=len(chains))
            self.first = (np.cumsum(many) - many)[c]
            self.gap = APART * self.size / (many[c] + 1)
            self.before = np.arange(len(c)) - self.first
            self.after = many[c] - 1 - self.before

    def _along(self):
        """The place of the sliding points on the line of all chains"""
        return self.low + np.where(self.around, self.at % self.size, self.at)

    def _apart(self, at):
        """Keeps the points of every chain in their order, a little apart from each other and from its ends"""
        start = np.where(self.around, at[self.first], 0.0)
        least = np.where(self.around, 0.0, self.gap)
        by = self.low - self.before * self.gap
        at = np.maximum.accumulate(np.maximum(at - start, least) + by) - by
        by = self.low + self.after * self.gap
        return np.minimum.accumulate((np.minimum(at, self.size - self.gap) + by)[::-1])[::-1] - by + start

    def _between(self, i):
        """The part of its chain the sliding point i has for itself"""
        at, size, around = self.at, self.size[i], self.around[i]
        low = at[i - 1] if self.before[i] else at[i + self.after[i]] - size if around else 0.0
        high = at[i + 1] if self.after[i] else at[i - self.before[i]] + size if around else size
        return low + 0.5 * self.gap[i], high - 0.5 * self.gap[i]

    def _sum(self, x):
        """Sum of one vector per face corner at every point, x: corners after faces"""
        return np.stack([np.bincount(self.of, x[:, k], len(self.p)) for k in range(3)], 1)

    def normals(self):
        p, f = self.p, self.f
        n = cross(p[f[:, 2]] - p[f[:, 0]], p[f[:, 3]] - p[f[:, 1]])
        return unit(self._sum(np.tile(n, (4, 1))))

    def _goals(self, normal, square):
        """Where every quad would have its corners as a rectangle, square: share of a square in it"""
        f = self.f
        p0, p1, p2, p3 = (self.p[f[:, k]] for k in range(4))
        c = 0.25 * (p0 + p1 + p2 + p3)
        u, v = 0.5 * (p1 + p2 - p0 - p3), 0.5 * (p2 + p3 - p0 - p1)
        # the normal of the surface, a quad that lies on its back does not know which side is up. On a feature there are
        # two of them, there the quad counts with its own
        around = normal[f.T]
        every = around.sum(0)
        own = unit(cross(p2 - p0, p3 - p1))
        own = np.where((own * every).sum(1)[:, None] < 0.1, unit(every), own)
        n = unit(np.where(self.inner, around, own).sum(0))
        d = u + cross(v, n)
        d = unit(d - (d * n).sum(1)[:, None] * n)
        e = cross(n, d)
        lu, lv = (u * d).sum(1), (v * e).sum(1)
        least = 0.1 * np.maximum(np.maximum(lu, lv), 0)
        lu, lv = np.maximum(lu, least), np.maximum(lv, least)
        mean = np.sqrt(lu * lv)
        lu, lv = lu + square * (mean - lu), lv + square * (mean - lv)
        a, b = (0.5 * lu)[:, None] * d, (0.5 * lv)[:, None] * e
        return np.concatenate([c - a - b, c + a - b, c + a + b, c - a + b])

    def move(self, square, step=0.8):
        n = self.normals()
        d = self._sum(self._goals(n, square)) / self.count - self.p
        free = self.free
        d[free] -= (d[free] * n[free]).sum(1)[:, None] * n[free]
        self.p[free] += step * d[free]
        if len(self.slide):
            line, l = self.line
            j = np.clip(np.searchsorted(l, self._along(), "right"), 1, len(l) - 1)
            t = unit(line[j] - line[j - 1])
            self.at = self._apart(self.at + step * (d[self.slide] * t).sum(1))
            at = self._along()
            self.p[self.slide] = np.stack([np.interp(at, l, line[:, k]) for k in range(3)], 1)

    def project(self):
        find, near = self.tree.find_nearest, self.tree.find_nearest_range
        n = self.normals()
        p = self.p
        for i, x, m in zip(self.free.tolist(), p[self.free].tolist(), n[self.free].tolist()):
            q, k, _j, d = find(x)
            if q is None:
                continue
            if k[0] * m[0] + k[1] * m[1] + k[2] * m[2] < 0.1:
                # the other side of something thin
                hits = [h for h in near(x, 3 * d + 1e-9) if h[1][0] * m[0] + h[1][1] * m[1] + h[1][2] * m[2] > 0.3]
                if not hits:
                    continue
                q = min(hits, key=lambda h: h[3])[0]
            p[i] = q

    def _put(self, x, m, d=math.inf):
        """The place on the surface next to x that looks the way m"""
        q, k, _j, far = self.tree.find_nearest(x)
        if q is not None and k.dot(m) < 0.1:
            # the other side of something thin
            hits = [h for h in self.tree.find_nearest_range(x, 3 * far + 1e-9) if h[1].dot(m) > 0.3]
            q = min(hits, key=lambda h: h[3])[0] if hits else None
        return q

    def straighten(self):
        """Moves single points until no quad has a corner that is turned round or nearly flat or an edge without length,
        where that is possible"""
        p, f = self.p, self.f
        free = np.zeros(len(p), bool)
        free[self.free] = True
        slide = {v: i for i, v in enumerate(self.slide.tolist())}
        order = np.argsort(f.ravel(), kind="stable")
        first = np.searchsorted(f.ravel()[order], np.arange(len(p) + 1))
        angles = np.arange(DIRECTIONS) * 2 * np.pi / DIRECTIONS
        circle = np.concatenate([r * np.stack([np.cos(angles), np.sin(angles)], 1) for r in REACH])
        line = np.concatenate([[r, -r] for r in REACH])
        stuck = set()
        for _round in range(FIXES):
            normal = self.normals()
            q = p[f]
            own = unit(normal[f].sum(1))
            bad = np.flatnonzero(_corners(q, own).min(1) < THIN)
            todo = [v for v in np.unique(f[bad]).tolist() if (free[v] or v in slide) and v not in stuck]
            moved = 0
            for v in todo:
                at = order[first[v] : first[v + 1]] // 4
                k = order[first[v] : first[v + 1]] % 4
                around, n = p[f[at]], own[at]
                now = _corners(around, n).min()
                if now >= THIN:
                    continue
                size = np.linalg.norm(around[np.arange(len(at)), (k + 1) % 4] - p[v], axis=1).mean()
                if free[v]:
                    m = normal[v]
                    u = unit(np.cross(m, (1.0, 0, 0) if abs(m[0]) < 0.7 else (0, 1.0, 0)))
                    places = p[v] + size * (circle[:, :1] * u + circle[:, 1:] * np.cross(m, u))
                else:
                    i = slide[v]
                    low, high = self._between(i)
                    way = np.clip(self.at[i] + size * line, low, high)
                    row, l = self.line
                    x = self.low[i] + (way % self.size[i] if self.around[i] else way)
                    places = np.stack([np.interp(x, l, row[:, c]) for c in range(3)], 1)
                test = np.repeat(around[None], len(places), 0)
                test[:, np.arange(len(at)), k] = places[:, None]
                worst = _corners(test, n).min((1, 2))
                j = int(np.argmax(np.minimum(worst, THIN)))
                if worst[j] < now + 0.01:
                    stuck.add(v)
                    continue
                x = places[j]
                if free[v]:
                    x = self._put(x.tolist(), Vector(m))
                    if x is None:
                        stuck.add(v)
                        continue
                    around[np.arange(len(at)), k] = x
                    if _corners(around, n).min() < now + 0.005:
                        stuck.add(v)
                        continue
                else:
                    self.at[i] = way[j]
                p[v] = x
                moved += 1
                stuck -= set(f[at].ravel().tolist())
            if not moved:
                break

    def run(self):
        first, last = SQUARE
        for r in range(ROUNDS):
            for _ in range(STEPS):
                self.move(first + (last - first) * r / ROUNDS)
            self.project()
        self.p = fit(self.p, self.f, self.free, *self.seen)
        self.straighten()
        return self.p


def _corners(q, n):
    """How good every corner of quads (..., 4, 3) is: the sine of its angle, below 0 where it is turned round, less
    where an edge is short. n: their normals"""
    a = np.concatenate([q[..., 1:, :], q[..., :1, :]], -2) - q
    b = np.concatenate([q[..., -1:, :], q[..., :-1, :]], -2) - q
    s = np.einsum("...ki,...i->...k", np.cross(a, b), n)
    a, b = np.sqrt((a * a).sum(-1)), np.sqrt((b * b).sum(-1))
    s = s / np.maximum(a * b, 1e-30)
    return np.minimum(s, THIN / SHORT * np.minimum(a, b) / np.maximum(a.mean(-1, keepdims=True), 1e-30))
