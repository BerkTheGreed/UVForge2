"""How long the quads should be where: so short that no facets show, longer on even ground."""

import math

import numpy as np

from .shape import BEND, CUT, GROWTH, LINE, bends, sides, strongest, total

MOST = 200_000  # quads for one object
TURN = math.radians(22.5)  # a surface may turn over one quad before facets show
FAR = 0.0012  # and be that far off a quad, a share of the size, before a round outline has corners
SEEN = 0.01  # facets of the original longer than this share of its size are seen from afar and get finer quads
OWN = 0.85  # length of the quads in facets of the original that are smaller
FINEST = 0.0015  # shortest quads in sizes of the original
ROWS = 12, 60  # quads along a part at least and those the shortest of them would give
SMALL = 0.1  # size of the parts that may be details in sizes of the original
AROUND = 0.3  # share of the surface that details can make up
WORTH = 1.5  # times as many faces as its shape takes in quads and a detail keeps them
LEAST = 24  # quads a part gets at least
SHARE = 0.5  # of the wanted number for parts that only get the least
ROW = 4.0  # a part is at most this times as many quads long as it gets quads, whatever its area
MELT = 40  # rounds of evening the curvature out at most


class Need:
    """Wanted lengths of the quads at every vertex of a mesh with flags on its half-edges, see :mod:`shape`.
    size: of the object, part: number of the part at every vertex

    free    length the shape allows there
    count   quads this takes
    """

    def __init__(self, m, size):
        self.m = m
        self.part = np.unique(m.of, return_inverse=True)[1]
        n = int(self.part.max()) + 1
        area = np.linalg.norm(m.normals(), axis=1)
        self.share = np.bincount(m.a, np.repeat(area / 3, 3), m.nv)
        low, high = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
        np.minimum.at(low, self.part, m.p)
        np.maximum.at(high, self.part, m.p)
        self.size, self.long = size, np.linalg.norm(high - low, axis=1)
        self.far = FAR * np.sqrt(size * self.long)
        self.finest = np.minimum(FINEST * size, self.long / ROWS[1])[self.part]
        free = np.minimum(self._surface(area), self._lines())
        self.free = np.minimum(free, (self.long / ROWS[0])[self.part])
        self.count = np.bincount(self.part, self.share / even(m, self.free) ** 2, n)

    def details(self, faces):
        """Mask of the parts whose own faces hold their shape better than as many quads would: the small ones of
        something larger. faces: number of them in every part"""
        area = np.bincount(self.part, self.share)
        small = (self.long < SMALL * self.size) & (faces < WORTH * self.count)
        return small & (area[small].sum() < AROUND * area.sum())

    def _least(self, facet):
        """Shortest quads worth it next to facets this long"""
        return np.maximum(self.finest, OWN * np.minimum(facet, SEEN * self.size))

    def _surface(self, area):
        """What the bends of the surface allow"""
        m = self.m
        of, normal = sides(m, m.sharp & CUT > 0)
        n = len(normal)
        vert = np.zeros(n, int)
        vert[of] = m.a
        weight = np.repeat(area, 3)
        room = np.maximum(np.bincount(of, weight, n), 1e-300)
        bend = total(of, n, weight, np.repeat(bends(m, normal[of]), 3, 0)) / room[:, None]
        # facets of the original across the bends
        h = np.flatnonzero((m.twin > np.arange(3 * m.nf)) & (m.sharp & CUT == 0))
        f, g = h // 3, m.twin[h] // 3
        flat = m.normals() / np.maximum(area, 1e-300)[:, None]
        long = m.lengths()[h]
        turn = np.arccos(np.clip((flat[f] * flat[g]).sum(1), -1, 1)) * long
        v = np.r_[m.a[h], m.b[h]]
        wide = 2 * np.minimum(area[f], area[g]) / np.maximum(long, 1e-300)
        wide, turn = (np.bincount(v, np.tile(x, 2), m.nv) for x in (turn * wide, turn))
        low = self._least(np.where(turn > 0, wide / np.maximum(turn, 1e-300), np.inf))[vert]
        # what is smaller than the quads evens out
        times = (0.5 * low) ** 2 / np.maximum(room / np.bincount(of), 1e-300)
        rounds = int(min(np.quantile(times, 0.95) + 1, MELT))
        share = np.minimum(times / rounds, 1.0)[:, None]
        for _ in range(rounds if times.max() > 0.3 else 0):
            mean = np.repeat(bend[of].reshape(-1, 3, 6).mean(1), 3, 0)
            bend += share * (total(of, n, weight, mean) / room[:, None] - bend)
        need = np.maximum(longest(strongest(bend), TURN, self.far[self.part[vert]]), low)
        out = np.full(m.nv, np.inf)
        np.minimum.at(out, vert, need)
        return out

    def _lines(self):
        """What the bends of the lines allow that are kept"""
        m = self.m
        h = np.flatnonzero(m.sharp & LINE)
        h = h[(m.twin[h] < 0) | (h < m.twin[h])]
        v, w = np.r_[m.a[h], m.b[h]], np.r_[m.b[h], m.a[h]]
        long = np.tile(m.lengths()[h], 2)
        d = (m.p[w] - m.p[v]) / np.maximum(long, 1e-300)[:, None]
        inner = np.bincount(v, minlength=m.nv) == 2
        d = total(v, m.nv, np.ones(len(v)), d)
        far = 0.5 * np.bincount(v, long, m.nv)
        # a corner is no bend
        inner &= np.linalg.norm(d, axis=1) < 2 * math.sin(0.5 * BEND)
        bend = np.where(inner[:, None], d / np.maximum(far, 1e-300)[:, None], 0)
        # a line that goes to and fro does not bend
        near = total(v, m.nv, np.where(inner[w], 0.5, 0.0), bend[w])
        bend = np.linalg.norm(0.5 * bend + 0.5 * near, axis=1)
        return np.where(inner, np.maximum(longest(bend, TURN, self.far[self.part]), self._least(far)), np.inf)

    def sizes(self, quads, adapt=1.0):
        """Rows of (wanted length for a number of quads, the same before it changes gently) for the vertices, how much
        longer that is than the shape allows in every part. adapt: 0 the same everywhere, 1 follows the shape"""
        m, part, share = self.m, self.part, self.share

        def count(size):
            return float((share / size**2).sum())

        mean = math.exp(float(share @ np.log(self.free) / share.sum()))
        free = self.free**adapt * mean ** (1 - adapt)
        least = min(LEAST, SHARE * quads / len(self.long))
        size = free
        for _ in range(4):
            free = free * math.sqrt(count(size) / quads)
            need = np.bincount(part, share / free**2)
            free = free * np.minimum(np.sqrt(np.maximum(need, 1e-30) / least), 1.0)[part]
            free = np.maximum(free, (self.long / (ROW * np.maximum(need, least)))[part])
            size = even(m, free) if adapt else free
        more = np.bincount(part, share * np.log(free / self.free)) / np.maximum(np.bincount(part, share), 1e-300)
        return np.stack([size, free], 1), np.exp(more)


def longest(bend, angle, far):
    """Length over which a surface with that bend turns by the angle at most and stays as close as far to a quad"""
    bend = np.maximum(bend, 1e-300)
    return np.minimum(angle / bend, np.sqrt(8 * far / bend))


def even(m, size):
    """Lengths that change gently"""
    h = np.flatnonzero((m.twin < 0) | (np.arange(len(m.twin)) < m.twin))
    a, b, reach = m.a[h], m.b[h], GROWTH * m.lengths()[h]
    size = size.copy()
    for _ in range(80):
        old = size.copy()
        np.minimum.at(size, a, old[b] + reach)
        np.minimum.at(size, b, old[a] + reach)
        if np.allclose(old, size, rtol=1e-3):
            break
    return size
