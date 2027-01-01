"""Moves quarter turns between the corners of features.

The angles of the corners rounded to right angles one by one need not fit together: when a rib ends in a bend on one
side and runs straight into the same place on the other, no flat map of right-angled regions gives it a width.
:func:`mend` looks for the smallest change of the roundings with which all regions close up and every line keeps a
length."""

import heapq
import math

import numpy as np

from ..uv.surface import components
from .tris import after

QUARTER = 0.5 * math.pi
AXES = np.array([1, 1j, -1, -1j])
ANGLE = 0.5  # price of a corner a quarter off its angle, a line that vanishes costs 1 per quad of its length
SOFT = 1e-3  # square of the gap, in quads, that costs as much as a line of the same length that vanishes
THIN = 0.3  # share of its length down to which a line may shrink
ROUNDS = 40
MOST = 160  # regions looked at together


class Walk:
    """Ways over the surface that end at features"""

    def __init__(self, fr, cross):
        m = fr.m
        self.fr, self.cross = fr, cross
        order = np.argsort(m.a, kind="stable")
        self.first = np.searchsorted(m.a[order], np.arange(m.nv + 1)).tolist()
        self.order, self.ends, self.twin = order.tolist(), m.b.tolist(), m.twin.tolist()
        self.length, self.on = fr.long.tolist(), m.on_feature().tolist()
        wedge = np.zeros(m.nv, int)
        wedge[m.a] = fr.wedge
        self.wedge = wedge.tolist()

    def around(self, v, reach, q=None):
        """(distance, vertex, its wedge) by distance. q: the wedge to start in"""
        fr, sharp = self.fr, self.fr.m.sharp
        dist, self.way = {v: 0.0}, {}
        heap, done = [(0.0, v, self.wedge[v] if q is None else q)], set()
        while heap:
            d, x, w = heapq.heappop(heap)
            if x in done:
                continue
            done.add(x)
            yield d, x, w
            if self.on[x] and x != v:
                continue
            for h in self.order[self.first[x] : self.first[x + 1]]:
                if self.on[x] and (fr.wedge[h] != q or sharp[h]):
                    continue
                y, far = self.ends[h], d + self.length[h]
                if far < reach and far < dist.get(y, math.inf):
                    dist[y] = far
                    self.way[y] = x, h
                    heapq.heappush(heap, (far, y, int(fr.wedge[self.twin[h]])))

    def move(self, q, v, x, w, step):
        """The wedge q at v gets step quarters more, the wedge w at x, reached last, as many fewer"""
        k, turn = self.cross.k, self.cross.turn
        k[q] += step
        k[w] -= step
        while x != v:
            x, h = self.way[x]
            turn[h] = (turn[h] - step) % 4
            turn[self.twin[h]] = (turn[self.twin[h]] + step) % 4


class _Loop:
    """A closed line of features with a region to its left. chains: numbers of the lines it runs along, wedges: the
    corner each of them starts at, heading: their directions in quarter turns, turn: quarters it turns in total"""

    def __init__(self, chains, wedges, k):
        self.chains, self.wedges = np.array(chains), np.array(wedges)
        turns = 2 - k[self.wedges]
        self.turn = int(turns.sum())
        self.heading = np.cumsum(turns)


def _loops(fr, k):
    """(loops of every region, lengths of the lines in quads, regions whose loops have to close up)"""
    m = fr.m
    h = np.flatnonzero(~m.sharp)
    region = components(m.nf, h // 3, m.twin[h] // 3)
    rim = np.flatnonzero(m.sharp)
    leave = np.zeros(len(k), int)
    leave[fr.wedge[rim]] = rim
    follow = np.zeros(len(m.a), int)
    follow[rim] = leave[fr.wedge[after(rim)]]
    # lines end where features meet and at corners
    one = rim[(m.twin[rim] < 0) | (rim < m.twin[rim])]
    degree = m.on_feature()
    corner = (k != 2) | (np.abs(fr.wide - 2 * QUARTER) > 0.2 * QUARTER)
    end = degree != 2
    end[m.a[rim[corner[fr.wedge[rim]]]]] = True
    edge = np.arange(len(m.a))
    edge[rim] = np.where(m.twin[rim] < 0, rim, np.minimum(rim, m.twin[rim]))
    go = rim[~end[m.b[rim]]]
    chain = components(len(m.a), edge[go], edge[follow[go]])
    _c, chain[rim] = np.unique(chain[edge[rim]], return_inverse=True)
    length = np.bincount(chain[one], fr.long[one])
    loops, seen = {}, set()
    start = np.r_[rim[end[m.a[rim]]], rim]  # loops start at the end of a line when they have one
    follow_, end_ = follow.tolist(), end[m.a].tolist()
    for h0 in start.tolist():
        if h0 in seen:
            continue
        chains, wedges, h = [], [], h0
        while h not in seen:
            seen.add(h)
            if end_[h] or h == h0:
                chains.append(int(chain[h]))
                wedges.append(int(fr.wedge[h]))
            h = follow_[h]
        loops.setdefault(int(region[h0 // 3]), []).append(_Loop(chains, wedges, k))
    poles = np.flatnonzero((degree[m.a] == 0) & (k[fr.wedge] % 4 != 0))
    loose = set(np.unique(region[poles // 3]).tolist())
    # a region with several loops closes up as a whole only when the field does not turn around any of them
    closed = [r for r, ls in loops.items() if r not in loose and all(lp.turn % 4 == 0 for lp in ls)]
    return loops, length, closed


class _System:
    """How well the lines of some regions keep their lengths when all of these close up. A closed region gives two rows:
    the way around it, right and up"""

    def __init__(self, regions, length):
        self.regions = regions
        used = np.unique(np.concatenate([lp.chains for ls in regions for lp in ls]))
        self.used = used
        self.length = length[used]
        self.stiff = np.maximum(self.length, 1.0)
        self.at = [[np.searchsorted(used, lp.chains) for lp in ls] for ls in regions]
        self.rows = np.zeros((2 * len(regions), len(used)))
        for r in range(len(regions)):
            self.fill(r)

    def fill(self, r):
        self.rows[2 * r : 2 * r + 2] = 0
        for lp, at in zip(self.regions[r], self.at[r]):
            z = self.length[at] * np.array([1, 1j, -1, -1j])[lp.heading % 4]
            np.add.at(self.rows[2 * r], at, z.real)
            np.add.at(self.rows[2 * r + 1], at, z.imag)

    def solve(self):
        b = self.rows
        self.inverse = np.linalg.inv((b / self.stiff) @ b.T + SOFT * np.eye(len(b)))
        gap = b.sum(1)
        q = self.inverse @ gap
        self.gap, self.cost = gap, float(gap @ q)
        return 1.0 - (b.T @ q) / self.stiff  # length of the lines in shares of the wanted

    def best(self, r, k, space):
        """(gain, loop, wedge that gives a quarter, wedge that gets it) of the best change in region r"""
        pair = [2 * r, 2 * r + 1]
        side = self.inverse[:, pair]
        rest_gap = self.gap.copy()
        rest_gap[pair] = 0
        cols = np.unique(np.concatenate(self.at[r]))
        near = np.flatnonzero((self.rows[:, cols] != 0).any(1))
        near = near[(near != pair[0]) & (near != pair[1])]
        lean = self.rows[np.ix_(near, cols)] / self.stiff[cols]
        back = np.linalg.inv(self.inverse[np.ix_(pair, pair)])
        inner = self.inverse[np.ix_(near, near)] - side[near] @ back @ side[near].T
        flow = self.inverse @ rest_gap - side @ (back @ (side.T @ rest_gap))
        rest = float(rest_gap @ flow)
        slack = np.diag(1 / self.stiff[cols]) - lean.T @ inner @ lean
        want = 1.0 - lean.T @ flow[near]
        found = (0.0, None, 0, 0)
        whole = self.rows[pair][:, cols]
        whole = whole[0] + 1j * whole[1]
        for number, (lp, at) in enumerate(zip(self.regions[r], self.at[r])):
            quads, wide = k[lp.wedges], space[lp.wedges]
            less = (quads - 1 - wide) ** 2 - (quads - wide) ** 2
            more = (quads + 1 - wide) ** 2 - (quads - wide) ** 2
            give = np.flatnonzero((quads > 1) & (wide - quads < 0.1))
            get = np.flatnonzero((quads < 4) & (wide - quads > -0.1))
            a, b = np.repeat(give, len(get)), np.tile(get, len(give))
            a, b = a[a != b], b[a != b]
            if not len(a):
                continue
            price = ANGLE * (less[a] + more[b])
            order = np.argsort(price)[:400]
            a, b, price = a[order], b[order], price[order]
            j = np.arange(len(at))
            on = np.where((a < b)[:, None], (j >= a[:, None]) & (j < b[:, None]), (j >= a[:, None]) | (j < b[:, None]))
            z = self.length[at] * np.array([1, 1j, -1, -1j])[lp.heading % 4] * (1j - 1)
            into = np.zeros((len(at), len(cols)))
            into[j, np.searchsorted(cols, at)] = 1
            new = whole + (on * z) @ into
            new = np.stack([new.real, new.imag], 1)
            q = new @ slack @ new.transpose(0, 2, 1) + SOFT * np.eye(2)
            u = new @ want
            det = q[:, 0, 0] * q[:, 1, 1] - q[:, 0, 1] ** 2
            cost = (u[:, 0] ** 2 * q[:, 1, 1] - 2 * u[:, 0] * u[:, 1] * q[:, 0, 1] + u[:, 1] ** 2 * q[:, 0, 0]) / det
            gain = self.cost - rest - cost - price
            i = int(np.argmax(gain))
            if gain[i] > found[0]:
                found = float(gain[i]), number, int(a[i]), int(b[i])
        return found


def mend(fr, cross):
    """Changes corners until every line keeps a length, returns whether any had to"""
    k, space = cross.k, fr.wide / QUARTER
    loops, length, closed = _loops(fr, k)
    if not closed:
        return False
    # parts of the surface that depend on each other
    chains = [np.concatenate([lp.chains for lp in loops[r]]) for r in closed]
    count = len(length)
    a = np.repeat(np.arange(len(closed)), [len(c) for c in chains])
    group = components(len(closed) + count, a, len(closed) + np.concatenate(chains))[: len(closed)]
    walk, corner = None, np.zeros(len(k), int)
    corner[fr.wedge] = fr.m.a
    changed = False
    for g in np.unique(group):
        regions = [loops[closed[i]] for i in np.flatnonzero(group == g)]
        if len(regions) > MOST:
            continue
        system = _System(regions, length)
        new = k.copy()
        for _ in range(ROUNDS):
            share = system.solve()
            if share.min() > THIN:
                break
            found = max((system.best(r, new, space) + (r,) for r in range(len(regions))), key=lambda x: x[0])
            if found[0] < 0.02:
                break
            _gain, number, a, b, r = found
            lp = regions[r][number]
            new[lp.wedges[a]] -= 1
            new[lp.wedges[b]] += 1
            n = len(lp.chains)
            lp.heading[(np.arange((b - a) % n) + a) % n] += 1
            system.fill(r)
        for ls in regions:
            for lp in ls:
                off = new[lp.wedges] - k[lp.wedges]
                give, get = lp.wedges[off < 0].tolist(), lp.wedges[off > 0].tolist()
                while give and get:
                    walk = walk or Walk(fr, cross)
                    q = give[0]
                    v = int(corner[q])
                    for _d, x, w in walk.around(v, math.inf, q):
                        if w in get and x != v:
                            walk.move(q, v, x, w, -1)
                            changed = True
                            break
                    else:
                        break
                    give = [w for w in give if new[w] < k[w]]
                    get = [w for w in get if new[w] > k[w]]
    return changed
