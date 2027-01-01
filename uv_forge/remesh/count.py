"""How many quads go along every arc of the layout.

Opposite sides of a rectangle need the same number. That holds for a layout without any quads and stays true when a line
is added that runs through rectangles from side to side until it closes or leaves the surface. So lines are added (or
taken away) as long as that brings the arcs closer to their lengths in quads, then where features or poles would fall
together."""

import functools
import heapq

import numpy as np

from ..uv.surface import components

INF = float("inf")
STEP = 0.02  # price of every arc a line crosses, so that it takes the short way
RIM, LOOP = -1, -2  # ends of a line
LIMIT = 4.0  # how much more than it gains on its arc a line may cost
ROUNDS = 30  # of parting what may not fall together
CLOSED = 4  # quads around a hole or a closed line at least


class Counter:
    """n: quads along every arc, least: how many there have to be, length: how many are wanted"""

    def __init__(self, layout):
        self.layout = layout
        self.n = [0] * len(layout.arcs)
        self.least = [0] * len(layout.arcs)
        self.length = None
        self.over, self.around = {}, {}
        for sides in layout.sides:
            arcs = {h >> 1 for side in sides for h in side}
            for i, side in enumerate(sides):
                for h in side:
                    self.over[h], self.around[h] = sides[(i + 2) % 4], arcs
        self.open = {1: set(), -1: set()}  # arcs through which one more or one less line may help

    # -- lines ------------------------------------------------------------------
    def _price(self, sign):
        """Prices of one more (or one less) quad on every arc"""
        if sign > 0:
            return [2 * (n - x) + 1 for n, x in zip(self.n, self.length)]
        return [2 * (x - n) + 1 if n > low else INF for n, x, low in zip(self.n, self.length, self.least)]

    def _way(self, start, price, rims, limit=INF):
        """Cheapest way of a line that enters a rectangle by the half arc ``start``: (price, arcs, came back to start?),
        None when there is none below the limit. rims: may it leave the surface?"""
        over = self.over
        if start not in over:
            return (0.0, [], False) if rims else None
        dist, came = {start: 0.0}, {}
        heap = [(0.0, start)]
        done = set()
        while heap:
            d, h = heapq.heappop(heap)
            if d > limit:
                return None
            if h < 0:
                arcs, x = [], h
                while True:
                    x, arc = came[x]
                    arcs.append(arc)
                    if x == start:
                        return d, arcs, h == LOOP
            if h in done:
                continue
            done.add(h)
            for y in over[h]:
                p = price[y >> 1]
                if p == INF:
                    continue
                z = y ^ 1
                e = d + (p if p > 0 else 0.0) + STEP
                if z == start:
                    z = LOOP
                elif z not in over:
                    if not rims:
                        continue
                    z = RIM
                if e < dist.get(z, INF):
                    dist[z] = e
                    came[z] = h, y >> 1
                    heapq.heappush(heap, (e, z))
        return None

    def line(self, arc, price, limit=INF):
        """The cheapest line through an arc as a list of arcs, None when there is none below the limit"""
        ahead = self._way(2 * arc, price, True, limit)
        if ahead is None:
            return None
        if ahead[2]:
            return ahead[1]
        back = self._way(2 * arc + 1, price, True, limit)
        if back is not None and not back[2]:
            return ahead[1] + [arc] + back[1]
        if back is not None:
            return back[1]
        loop = self._way(2 * arc, price, False, limit)
        return loop[1] if loop else None

    def _add(self, arcs, sign):
        """Adds a line as often as that helps"""
        times = {}
        for a in arcs:
            times[a] = times.get(a, 0) + sign
        up = sum(k * (self.length[a] - self.n[a]) for a, k in times.items())
        down = sum(k * k for k in times.values())
        m = max(int(up / down + 0.5 - 1e-9), 0)
        if sign < 0:
            m = min([m] + [(self.n[a] - self.least[a]) // -k for a, k in times.items()])
        for a, k in times.items():
            self.n[a] += k * m
        return m

    def _touch(self, arcs):
        """Lines through what lies next to these arcs are worth another try"""
        for a in arcs:
            for h in (2 * a, 2 * a + 1):
                for tries in self.open.values():
                    tries |= self.around.get(h, set())

    def improve(self):
        """Adds and removes lines until no arc gains by it"""
        for _round in range(4):
            moved = 0
            for sign in (1, -1):
                tries, self.open[sign] = self.open[sign], set()
                gap = {a: sign * (self.length[a] - self.n[a]) for a in tries}
                heap = [(-g, a) for a, g in gap.items() if g > 0.5]
                heapq.heapify(heap)
                price = self._price(sign)
                while heap:
                    g, a = heapq.heappop(heap)
                    now = sign * (self.length[a] - self.n[a])
                    if now <= 0.5:
                        continue
                    if now < -g - 1e-9:
                        heapq.heappush(heap, (-now, a))
                        continue
                    # a line that crosses more than this has little hope to help
                    arcs = self.line(a, price, LIMIT * (2 * now - 1) + LIMIT)
                    if arcs is None:
                        continue
                    m = self._add(arcs, sign)
                    if m:
                        moved += 1
                        self._touch(arcs)
                        for b in set(arcs):
                            n, x = self.n[b], self.length[b]
                            price[b] = 2 * (n - x) + 1 if sign > 0 else 2 * (x - n) + 1 if n > self.least[b] else INF
                        now = sign * (self.length[a] - self.n[a])
                        if now > 0.5:
                            heapq.heappush(heap, (-now, a))
            if not moved:
                break

    def force(self, arc):
        """One more line through an arc, whatever it costs"""
        price = self._price(1)
        arcs = self.line(arc, price)
        if arcs is None:
            return False
        for a in arcs:
            self.n[a] += 1
        self._touch(arcs)
        self.least[arc] = self.n[arc]
        return True

    def solve(self, length):
        """Quads for wanted lengths of the arcs. Features stay apart and keep at least one quad between their corners"""
        self.length = [float(x) for x in length]
        self.open = {1: set(range(len(self.n))), -1: set(range(len(self.n)))}
        self.improve()
        n, least = self.n, self.least
        for arcs, need in self._needs:
            for _ in range(need):
                if sum(n[a] for a in arcs) >= need:
                    break
                if not self.force(max(arcs, key=lambda a: self.length[a] - n[a])):
                    break
            # they stay from here on
            short = need - sum(least[a] for a in arcs)
            for a in sorted(arcs, key=lambda a: least[a] - n[a]):
                more = min(max(short, 0), n[a] - least[a])
                least[a] += more
                short -= more
        for _ in range(ROUNDS):
            arcs = [a for a in self._crowded() if self.n[a] == 0 and self.force(a)]
            if not arcs:
                break
            # lines that went in for these may make others needless
            self.improve()
        return np.array(self.n)

    def widen(self, n, arcs):
        """One more line through every one of the arcs, starting from the numbers n"""
        self.n = [int(x) for x in n]
        for a in arcs:
            if self.n[a] == n[a]:
                self.force(a)
        return np.array(self.n)

    def _crowded(self):
        """Arcs without quads between points that may not be one: points of the features and poles that would leave no
        room for quads"""
        layout = self.layout
        nodes = layout.base_node + len(layout.trails)
        feature, k, chain_end = self._nodes
        p = Points(layout, self.n)
        label = p.join(self.length)
        if not len(p.pairs[0]):
            return []
        # points of the features that are one point because no quad lies between them along the feature
        on = np.zeros(p.count, bool)
        on[:nodes] = feature | chain_end
        a, b = [], []
        for x, (kind, _i, _s, _e) in enumerate(layout.arcs):
            if kind == 'c':
                on[p.first[x] : p.first[x] + max(p.n[x] - 1, 0)] = True
                if p.n[x] == 0:
                    u, v = layout.ends[x]
                    a.append(u)
                    b.append(v)
        same = components(p.count, np.array(a, int), np.array(b, int)) if a else np.arange(p.count)
        spots = np.flatnonzero(on)
        spots = spots[np.unique(same[spots], return_index=True)[1]]
        groups, many = np.unique(label[spots], return_counts=True)
        crowded = set(groups[many > 1].tolist())
        # poles
        room = 4 + np.bincount(label[:nodes], k - 4, p.count)
        single = ~np.isin(np.arange(p.count), label[spots])
        crowded |= set(np.flatnonzero(single & (room < 3)).tolist())
        return _between(p, crowded, on, same, k, nodes, self.length) if crowded else []

    @functools.cached_property
    def _needs(self):
        """(arcs, quads they need together): one between two corners, four around every hole and closed line"""
        layout = self.layout
        arcs = [range(layout.first['c', i], layout.last['c', i] + 1) for i in range(len(layout.chains))]
        out = [(row, CLOSED if verts[0] == verts[-1] else 1) for row, (_e, _w, verts, _p) in zip(arcs, layout.chains)]
        rims = {}
        for i, (edges, _w, verts, _p) in enumerate(layout.chains):
            if layout.twin[edges[0]] < 0 and verts[0] != verts[-1]:
                rims.setdefault(verts[0], []).append(i)
                rims.setdefault(verts[-1], []).append(i)
        seen = set()
        for v in rims:
            loop, stack = [], [v]
            while stack:
                for i in rims[stack.pop()]:
                    if i not in seen:
                        seen.add(i)
                        loop.append(i)
                        stack += [layout.chains[i][2][0], layout.chains[i][2][-1]]
            if loop:
                out.append(([a for i in loop for a in arcs[i]], CLOSED))
        return out

    @functools.cached_property
    def _nodes(self):
        """(lies on a corner of the features?, quarters around it, ends on a feature?) for every node"""
        layout = self.layout
        nodes = layout.base_node + len(layout.trails)
        k = np.full(nodes, 4)
        feature, chain_end = np.zeros(nodes, bool), np.zeros(nodes, bool)
        wedge = {v: q for v, _f, _c, _a, q, _n in layout.ports}
        for i, v in enumerate(layout.vertex_nodes):
            if layout.degree[v]:
                feature[i] = True
            elif v in wedge:
                k[i] = layout.flat.cross.k[wedge[v]]
        for (kind, _i), hits in layout.hits.items():
            if kind == 'c':
                chain_end[[layout.base_node + j for _p, _l, j in hits]] = True
        return feature, k, chain_end


class Points:
    """The corners of the quads before arcs without quads fall together.

    count   number of points: the nodes, then the inner points of the arcs
    first   first inner point of every arc
    label   the point each one became, numbered from 0
    """

    def __init__(self, layout, n):
        self.layout = layout
        self.n = n = np.asarray(n, int)
        nodes = layout.base_node + len(layout.trails)
        inner = np.maximum(n - 1, 0)
        self.first = nodes + np.cumsum(inner) - inner
        self.count = nodes + int(inner.sum())
        self.nodes = nodes

    def along(self, half):
        """Points along a half arc, both ends included"""
        a = half >> 1
        u, v = self.layout.ends[a]
        k = int(self.n[a])
        row = [u] + list(range(int(self.first[a]), int(self.first[a]) + k - 1)) + [v] if k else [u]
        return row[::-1] if half & 1 else row

    def side(self, halves):
        out = []
        for h in halves:
            a = h >> 1
            u, v = self.layout.ends[a]
            k = int(self.n[a])
            if not k:
                if not out:
                    out.append(v if h & 1 else u)
                continue
            row = self.along(h)
            if out:
                row = row[1:]
            out += row
        return out

    def join(self, length):
        """Lets points without quads between them fall together. length: wanted quads along every arc"""
        a, b, why = [], [], []
        ends = self.layout.ends
        for i in np.flatnonzero(self.n == 0).tolist():
            u, v = ends[i]
            a.append(u)
            b.append(v)
            why.append(i)
        n = self.n
        for sides in self.layout.sides:
            w = sum(int(n[h >> 1]) for h in sides[0])
            t = sum(int(n[h >> 1]) for h in sides[1])
            if w and t or not w and not t:
                continue
            one, two, thin = (sides[0], sides[2], sides[1]) if w else (sides[1], sides[3], sides[2])
            # the longest arc of the thin side would be the first to get a quad
            arc = max((h >> 1 for h in thin), key=lambda i: length[i])
            p, q = self.side(one), self.side(two)[::-1]
            a += p
            b += q
            why += [arc] * len(p)
        self.pairs = np.array(a, int), np.array(b, int), np.array(why, int)
        self.label = components(self.count, *self.pairs[:2]) if a else np.arange(self.count)
        return self.label


def _between(p, crowded, on, same, k, nodes, length):
    """For every group of points that may not be one: the longest of the empty arcs on the way between two of them"""
    a, b, why = p.pairs
    label = p.label
    inside = np.isin(label[a], list(crowded))
    near = {}
    for x, y, w in zip(a[inside].tolist(), b[inside].tolist(), why[inside].tolist()):
        near.setdefault(x, []).append((y, w))
        near.setdefault(y, []).append((x, w))
    out = []
    seen_group = set()
    marked = on.copy()
    marked[:nodes] |= k < 4
    for start in np.flatnonzero(marked).tolist():
        g = label[start]
        if g not in crowded or g in seen_group:
            continue
        came, queue = {start: None}, [start]
        goal = None
        for x in queue:
            if x != start and marked[x] and (same[x] != same[start]):
                goal = x
                break
            for y, w in near.get(x, ()):
                if y not in came:
                    came[y] = x, w
                    queue.append(y)
        if goal is None:
            continue
        seen_group.add(g)
        way = []
        x = goal
        while came[x] is not None:
            x, w = came[x]
            way.append(w)
        out.append(max(way, key=lambda i: length[i]))
    return out
