"""Cuts the surface into rectangles: from every pole and every corner of the features lines run straight on through the
flat map until they meet another line. No line crosses another, so what lies between them is rectangles of the flat map.

A line (trail) is a chain of chords through triangles. A port is a direction a node sends a line out to. A feature edge
belongs to a chain between two nodes. An arc is a piece of a trail or chain between two nodes that follow each other, a
half arc 2 a runs along arc a, 2 a + 1 back."""

import heapq

import numpy as np

from .field import QUARTER
from .tris import pieces

INF = float("inf")
AXES = (1 + 0j, 1j, -1 + 0j, -1j)
SNAP = 2e-3  # quads a line may miss a node by and still end there
SHIFT = 1e-5  # every line runs up to this far left of its node, so that no two pass through the same point of the mesh


class Layout:
    """flat: param.Flat. After construction

    arcs     (kind, number, from, to) of every arc, from and to along the trail or chain in quads
    ends     nodes at both ends of every arc
    sides    four lists of half arcs for every rectangle
    broken   faces of the layout that are no rectangles: lists of half arcs
    """

    def __init__(self, flat):
        self.flat, self.fr = flat, flat.fr
        m = self.m = flat.fr.m
        cross = flat.cross
        self.w = flat.w.tolist()
        self.twin = m.twin.tolist()
        self.sharp = m.sharp.tolist()
        self.turn = cross.turn.tolist()
        self.start = m.a.tolist()
        self.corner = self._corners()
        self._nodes()
        self._chains()
        self._ports()
        self._run()
        self._arcs()
        self._rectangles()

    def _corners(self):
        """Place of the three corners of every face in its own frame"""
        o = self.flat.w.reshape(-1, 3)
        c = np.zeros((len(o), 3), complex)
        # the closing error is shared out so that both ways round agree
        c[:, 1] = o[:, 0]
        c[:, 2] = -o[:, 2]
        return c.ravel().tolist()

    # -- nodes, chains and ports --------------------------------------------------------
    def _nodes(self):
        m, cross, wedge = self.m, self.flat.cross, self.fr.wedge
        n = len(cross.k)
        at = np.zeros(n, int)
        at[wedge] = m.a
        lead = m.sharp & ((m.twin < 0) | (np.arange(len(m.twin)) < m.twin))
        self.degree = degree = np.bincount(np.r_[m.a[lead], m.b[lead]], minlength=m.nv)
        plain = np.where(degree == 0, 4, 2)
        node = np.zeros(m.nv, bool)
        node[at[cross.k != plain[at]]] = True
        node[(degree != 0) & (degree != 2)] = True
        # a piece without poles and features starts its lines at any vertex
        piece = pieces(m)
        busy = np.zeros(int(piece.max()) + 1, bool)
        busy[piece[np.flatnonzero(m.sharp | node[m.a]) // 3]] = True
        first = np.unique(piece, return_index=True)[1]
        node[m.f[first[~busy], 0]] = True
        # vertices without any face
        node[np.bincount(m.a, minlength=m.nv) == 0] = False
        self.node, self.at = node, at

    def _chains(self):
        """Runs of feature edges from node to node. A closed run without a node gets one"""
        m = self.m
        h = np.flatnonzero(m.sharp)
        out = {}
        a, b = m.a.tolist(), m.b.tolist()
        lead = [i for i in h.tolist() if self.twin[i] < 0 or i < self.twin[i]]
        for i in lead:
            out.setdefault(a[i], []).append((i, b[i], True))
            out.setdefault(b[i], []).append((i, a[i], False))
        node = self.node.tolist()
        length = np.abs(self.flat.w).tolist()
        self.chains = []  # (edges, forward flags, vertices, places along the chain)
        self.chain_of = {}
        self.rings = set()  # closed chains whose node could lie anywhere
        used = set()

        def follow(v, first):
            edges, ways, verts, places = [], [], [v], [0.0]
            i, w, way = first
            while True:
                used.add(i)
                self.chain_of[i] = len(self.chains), len(edges)
                edges.append(i)
                ways.append(way)
                verts.append(w)
                places.append(places[-1] + length[i])
                if node[w]:
                    break
                step = [x for x in out[w] if x[0] != i]
                i, w, way = step[0] if step else (i, v, not way)
                if i in used:
                    break
            self.chains.append((edges, ways, verts, places))

        for v in [v for v in out if node[v]]:
            for first in out[v]:
                if first[0] not in used:
                    follow(v, first)
        for v in out:
            for first in out[v]:
                if first[0] not in used:
                    node[v] = self.node[v] = True
                    self.rings.add(len(self.chains))
                    follow(v, first)

    def _ports(self):
        """Directions the nodes send lines to: (vertex, face, corner, axis, wedge, quarter)"""
        wedge = self.fr.wedge
        w, turn, twin = self.w, self.turn, self.twin
        k = self.flat.cross.k
        corners = {}
        on = self.node[self.at]
        c = np.flatnonzero(on[wedge])
        for i, q in zip(c.tolist(), wedge[c].tolist()):
            corners.setdefault(q, []).append(i)
        self.fan = {}  # wedge -> [(corner, angle its sector starts at, axis of angle 0 in its face)]
        self.base = {}
        self.ports = []
        self.port_of = {}
        sharp = self.sharp
        for q, cs in corners.items():
            v = self.start[cs[0]]
            first = next((i for i in cs if sharp[i]), None)
            inner = first is None
            if inner:
                first = cs[0]
            z = w[first]
            angle0 = np.angle(z)
            axis = round(angle0 / QUARTER) if not inner else 0
            angle = 0.0 if not inner else float(angle0)
            fan, i = [], first
            for _ in range(len(cs)):
                fan.append((i, angle, axis % 4))
                p = i - i % 3 + (i + 2) % 3
                a, b = w[i], -w[p]
                angle += float(np.angle(b * a.conjugate())) if a and b else 0.0
                if sharp[p]:
                    break
                # the frame of the next face: X here = i^turn X there
                axis -= turn[p]
                i = twin[p]
            count = int(k[q])
            self.fan[q] = fan
            if inner:
                goals = range(int(np.ceil(angle0 / QUARTER - 1e-9)), int(np.ceil(angle0 / QUARTER - 1e-9)) + count)
            else:
                goals = range(1, count)
            self.base[q] = goals
            sectors = [s for _i, s, _a in fan] + [angle]
            for quarter in goals:
                goal = quarter * QUARTER
                # the sector the direction lies in, or the closest one when the flat map is folded here
                j = next((j for j in range(len(fan)) if sectors[j] <= goal + 1e-6 < sectors[j + 1]), None)
                if j is None:
                    j = min(range(len(fan)), key=lambda j: max(sectors[j] - goal, goal - sectors[j + 1]))
                i, _s, zero = fan[j]
                self.port_of[q, quarter] = len(self.ports)
                self.ports.append((v, i // 3, i % 3, (zero + quarter) % 4, q, quarter))

    # -- lines ------------------------------------------------------------------------
    def _meetings(self):
        """port -> (length, port there) for lines that run straight into another node, found without looking at other
        lines. Two nodes that see each other would else send two lines along the same way"""
        w, turn = self.flat.w, self.flat.cross.turn
        corner = np.array(self.corner).reshape(-1, 3)
        node = self.node[self.m.f]
        twin, sharp = self.m.twin, self.m.sharp
        axes = np.array(AXES)
        ports = np.array([(f, k, axis) for _v, f, k, axis, _q, _n in self.ports], int).reshape(-1, 3)
        who = np.arange(len(ports))
        f, k, axis = ports.T.copy()
        p = corner[f, k]
        start = True
        found = []
        far = np.zeros(len(ports))
        for _ in range(4000):
            d = axes[axis]
            c = corner[f]
            x = (c - p[:, None]) * np.conj(d)[:, None]
            near = node[f] & (np.abs(x.imag) < SNAP) & (x.real > 1e-9)
            row = np.arange(len(f))
            if start:
                near[row, k] = False
                out = (k + 1) % 3
            else:
                out = np.where(x[row, (k + 2) % 3].imag > 0, k + 1, k + 2) % 3
            hit = near.any(1)
            if hit.any():
                j = np.argmin(np.where(near, x.real, np.inf), 1)
                i = np.flatnonzero(hit)
                found += zip(who[i].tolist(), (3 * f[i] + j[i]).tolist(), axis[i].tolist(),
                             (far[i] + x.real[i, j[i]]).tolist())
            h = 3 * f + out
            go = ~hit & ~sharp[h]
            a, b = x[row, out], x[row, (out + 1) % 3]
            s = np.clip(a.imag / np.where(a.imag != b.imag, a.imag - b.imag, 1.0), 0, 1)
            far = far + a.real + s * (b.real - a.real)
            go &= far < 400
            if not go.any():
                break
            h, s, who, axis, far = h[go], s[go], who[go], axis[go], far[go]
            g = twin[h]
            f, k = g // 3, g % 3
            p = corner[f, k] + (1 - s) * w[g]
            axis = (axis - turn[h]) % 4
            start = False
        pairs = {}
        for i, c, axis, far in sorted(found, key=lambda x: x[3]):
            port = self._arrive(c, axis)
            if port is not None and port != i and i not in pairs and port not in pairs:
                pairs[i] = far, port
                pairs[port] = None
        return pairs

    def _arrive(self, c, axis):
        """The port of a node a line arrives at when it runs along ``axis`` into corner c"""
        q = int(self.fr.wedge[c])
        angle = next(angle for i, angle, _zero in self.fan[q] if i == c)
        n = round((angle + float(np.angle(-AXES[axis] * self.w[c].conjugate()))) / QUARTER)
        goals = self.base[q]
        if n not in goals and not self.sharp[self.fan[q][0][0]]:
            # once around
            n += len(goals) if n < goals.start else -len(goals)
        return self.port_of.get((q, n))

    def _run(self):
        """All lines grow at the same speed, one that meets another ends there"""
        corner, w, twin, turn, sharp, start = self.corner, self.w, self.twin, self.turn, self.sharp, self.start
        chords = {}
        self.trails = trails = [[] for _ in self.ports]  # (face, place in, place out, length before, length after)
        self.stop = stop = [None] * len(self.ports)
        self.hits = {}  # ('t', trail) or ('c', chain) -> [(place along it, came from the left?, trail)]
        pairs = self._meetings()
        heap = [(0.0, i) for i in range(len(self.ports)) if pairs.get(i, 0) is not None]
        partner = {i: x for i, x in pairs.items() if x is not None}
        state = [(f, k, None, corner[3 * f + k], axis) for _v, f, k, axis, _q, _n in self.ports]
        limit = 6 * int(self.m.nf**0.5) + 2000
        while heap:
            time, i = heapq.heappop(heap)
            f, side, key0, p, axis = state[i]
            d = AXES[axis]
            dx, dy = d.real, d.imag
            o = 3 * f
            goal = partner.get(i)
            arrived = False
            if goal is not None and time + 2.0 > goal[0] - 1.0:
                # the node may lie in the face next to the one the line was expected in
                v = self.ports[goal[1]][0]
                for h in (o, o + 1, o + 2):
                    x = (corner[h] - p) * d.conjugate()
                    if start[h] == v and abs(x.imag) < 2 * SNAP and x.real > 0 and abs(time + x.real - goal[0]) < 0.01:
                        arrived, q = True, corner[h]
                        break
            if arrived:
                key1 = h % 3, -2.0
            else:
                if key0 is None:
                    h = o + (side + 1) % 3
                else:
                    x = corner[o + (side + 2) % 3] - p
                    h = o + (side + (1 if dx * x.imag - dy * x.real > 0 else 2)) % 3
                a, e = corner[h], w[h]
                x, y = a - p, a + e - p
                u = dx * x.imag - dy * x.real
                v = dx * y.imag - dy * y.real
                s = u / (u - v) if u != v else 0.5
                if key0 is None and u != v:
                    s += SHIFT * (0.1 + (i * 0.618034) % 1.0) / (v - u)
                s = 0.0 if s < 0 else 1.0 if s > 1 else s
                q = a + s * e
                lead = twin[h] < 0 or h < twin[h]
                share = s if lead else 1.0 - s
                key1 = h % 3, share if lead else -share
            if key0 is None:
                key0 = side, -2.0
            size = max((q.real - p.real) * dx + (q.imag - p.imag) * dy, 0.0)
            level = axis % 2
            here, t0 = (p.real, p.imag) if level else (p.imag, p.real)
            sign = 1 if axis < 2 else -1
            lo, hi = (key0, key1) if key0 < key1 else (key1, key0)
            mine = chords.setdefault(f, [])
            hit = None
            for other in mine:
                if other[0] == level or not other[2] <= here <= other[3]:
                    continue
                a0, a1 = other[4], other[5]
                if (lo < a0 < hi) == (lo < a1 < hi):
                    continue
                # lines that only share a node
                if a0 == key0 and key0[1] == -2.0 or a0 == key1 and key1[1] == -2.0:
                    continue
                if a1 == key0 and key0[1] == -2.0 or a1 == key1 and key1[1] == -2.0:
                    continue
                far = (other[1] - t0) * sign
                if hit is None or far < hit[0]:
                    hit = far, other
            if hit is not None:
                size = min(max(hit[0], 0.0), size)
                q = p + size * d
            # what the line covers of this face: up to its rim unless it starts or ends inside
            ends = [-INF, INF]
            if hit is not None:
                ends[axis < 2] = t0 + sign * size
            mine.append((level, here, ends[0], ends[1], key0, key1, i, len(trails[i]), axis))
            length = trails[i][-1][4] if trails[i] else 0.0
            trails[i].append((f, p, q, length, length + size))
            if hit is not None:
                _level, _c, _lo, _hi, _a, _b, j, n, axis_j = hit[1]
                _f, pj, _q, l0, l1 = trails[j][n]
                dj = AXES[axis_j]
                place = l0 + min(max(((q - pj) * dj.conjugate()).real, 0.0), l1 - l0)
                left = dy * dj.real - dx * dj.imag < 0
                self.hits.setdefault(('t', j), []).append((place, left, i))
                stop[i] = 't', j
                if goal is not None:
                    # the way between the two nodes is blocked: the other one sends its own line
                    heapq.heappush(heap, (time + size, goal[1]))
                continue
            if arrived:
                stop[i] = 'n', goal[1]
                stop[goal[1]] = 'n', i
                continue
            if sharp[h]:
                chain, n = self.chain_of[h if lead else twin[h]]
                _edges, ways, _verts, places = self.chains[chain]
                along = share if ways[n] else 1.0 - share
                self.hits.setdefault(('c', chain), []).append(
                    (places[n] + along * (places[n + 1] - places[n]), lead == ways[n], i))
                stop[i] = 'c', chain
                continue
            if len(trails[i]) > limit:
                stop[i] = 'lost',
                continue
            g = twin[h]
            back = 1.0 - s
            state[i] = g // 3, g % 3, (g % 3, -share if lead else share), corner[g] + back * w[g], (axis - turn[h]) % 4
            heapq.heappush(heap, (time + size, i))

    # -- arcs and rectangles --------------------------------------------------------------
    def _arcs(self):
        number, self.at_hit = {}, {}

        def vertex(v):
            return number.setdefault(v, len(number))

        for v, *_rest in self.ports:
            vertex(v)
        for _e, _w, verts, _p in self.chains:
            vertex(verts[0])
            vertex(verts[-1])
        base = len(number)
        self.vertex_nodes = list(number)
        self.arcs, self.ends = [], []
        first, last = {}, {}
        for i, trail in enumerate(self.trails):
            if not trail or stop_kind(self.stop[i]) == "lost":
                continue
            end = vertex(self.ports[self.stop[i][1]][0]) if self.stop[i][0] == 'n' else base + i
            self._line(('t', i), vertex(self.ports[i][0]), end, trail[-1][4], base, first, last)
        for i, (_e, _w, verts, places) in enumerate(self.chains):
            self._line(('c', i), vertex(verts[0]), vertex(verts[-1]), places[-1], base, first, last)
        self.first, self.last, self.base_node = first, last, base
        after = {}  # half arc that arrives -> (half arc that goes on around the face on its left, quarters in between)
        # where lines end on others
        for (kind, i), hits in self.hits.items():
            for _place, left, j in hits:
                if ('t', j) not in last or (kind, i) not in last:
                    continue
                n = self.at_hit[kind, i, j]
                ahead, behind, side = 2 * n, 2 * (n - 1) + 1, 2 * last['t', j] + 1
                if left:
                    after[side ^ 1] = ahead, 1
                    after[behind ^ 1] = side, 1
                    after[ahead ^ 1] = behind, 2
                else:
                    after[behind ^ 1] = ahead, 2
                    after[side ^ 1] = behind, 1
                    after[ahead ^ 1] = side, 1
        # around vertices
        out = {}
        for i, (edges, ways, verts, _p) in enumerate(self.chains):
            out[edges[0], ways[0]] = 2 * first['c', i]
            out[edges[-1], not ways[-1]] = 2 * last['c', i] + 1
        lead = lambda h: h if self.twin[h] < 0 or h < self.twin[h] else self.twin[h]
        for q, goals in self.base.items():
            fan = self.fan[q]
            row = []
            for n in goals:
                i = self.port_of[q, n]
                if ('t', i) in first:
                    row.append((n, 2 * first['t', i]))
                elif self.stop[i] is not None and self.stop[i][0] == 'n':
                    row.append((n, 2 * last['t', self.stop[i][1]] + 1))
            h = fan[0][0]
            if self.sharp[h]:
                p = fan[-1][0]
                p = p - p % 3 + (p + 2) % 3
                k = int(self.flat.cross.k[q])
                row = [(0, out[lead(h), h == lead(h)])] + row + [(k, out[lead(p), p != lead(p)])]
            elif row:
                row.append((row[0][0] + int(self.flat.cross.k[q]), row[0][1]))
            for (n0, a), (n1, b) in zip(row, row[1:]):
                after[b ^ 1] = a, n1 - n0
        self.after = after

    def _line(self, key, start, end, length, base, first, last):
        hits = sorted(self.hits.get(key, ()))
        nodes = [start] + [base + j for _p, _l, j in hits] + [end]
        places = [0.0] + [p for p, _l, _j in hits] + [length]
        first[key] = len(self.arcs)
        for n, (a, b) in enumerate(zip(nodes, nodes[1:])):
            self.arcs.append((*key, places[n], places[n + 1]))
            self.ends.append((a, b))
            if n:
                self.at_hit[(*key, hits[n - 1][2])] = len(self.arcs) - 1
        last[key] = len(self.arcs) - 1

    def _rectangles(self):
        after = self.after
        # half arcs along a rim have no face on their outer side
        seen = set()
        for i, (edges, ways, _v, _p) in enumerate(self.chains):
            if self.twin[edges[0]] < 0:
                seen.update(2 * a + ways[0] for a in range(self.first['c', i], self.last['c', i] + 1))
        self.sides, self.broken = [], []
        for h in after:
            if h in seen:
                continue
            loop = []
            x = h
            while x is not None and x not in seen:
                seen.add(x)
                go = after.get(x)
                loop.append((x, go[1] if go else 0))
                x = go[0] if go else None
            turns = [t for _x, t in loop]
            if x != h or not loop or turns.count(1) != 4 or turns.count(2) != len(turns) - 4:
                self.broken.append(loop)
                continue
            k = turns.index(1) + 1
            loop = loop[k:] + loop[:k]
            sides, side = [], []
            for x, t in loop:
                side.append(x)
                if t == 1:
                    sides.append(side)
                    side = []
            self.sides.append(sides)

    def lengths(self):
        """Length of every arc in quads"""
        return np.array([b - a for _k, _i, a, b in self.arcs])


def stop_kind(stop):
    return stop[0] if stop else None
