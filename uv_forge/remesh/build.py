"""Fills the rectangles of the layout with quads and puts their corners on the surface."""

import numpy as np

from ..uv.surface import pair_key
from .count import Points
from .layout import AXES


class Quads:
    """p: corners, f: four corners of every quad, piece: rectangle every quad lies in, on: chain every corner lies on or
    -1, at: its place along the chain, rank: which one of the chain it is, held: corners that stay where they are,
    edges: pairs of corners along the features"""

    def __init__(self, layout, n, length):
        """n: quads along every arc, length: how many were wanted"""
        self.layout, self.length = layout, length
        self.m = layout.m
        points = self.points = Points(layout, n)
        points.join(length)
        quads, piece, arcs = [], [], []
        self.rows = []
        extra = points.count
        for i, sides in enumerate(layout.sides):
            low, right, top, left = (points.side(s) for s in sides)
            w, h = len(low) - 1, len(right) - 1
            if not w or not h:
                continue
            grid = np.empty((h + 1, w + 1), int)
            grid[0], grid[:, -1], grid[-1], grid[:, 0] = low, right, top[::-1], left[::-1]
            if w > 1 and h > 1:
                grid[1:-1, 1:-1] = extra + np.arange((w - 1) * (h - 1)).reshape(h - 1, w - 1)
                self.rows.append((sides, grid))
                extra += (w - 1) * (h - 1)
            quads.append(np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]], 2).reshape(-1, 4))
            piece.append(np.full(w * h, i))
            along, up = (np.repeat([x >> 1 for x in s], [points.n[x >> 1] for x in s]) for s in sides[:2])
            arcs.append(np.stack([np.tile(along, h), np.repeat(up, w)], 1))
        self.full = np.r_[points.label, np.arange(points.count, extra)]
        self.f = self.full[np.concatenate(quads)] if quads else np.zeros((0, 4), int)
        self.piece = np.concatenate(piece) if piece else np.zeros(0, int)
        self.arcs = np.concatenate(arcs) if arcs else np.zeros((0, 2), int)

    def clashes(self):
        """Arcs that need one quad more: two edges next to each other or two sheets would become one"""
        f = self.f
        a, b = f.ravel(), f[:, (1, 2, 3, 0)].ravel()
        arc = self.arcs[:, (0, 1, 0, 1)].ravel()
        _k, inv, count = np.unique(pair_key(a, b, len(self.full)), return_inverse=True, return_counts=True)
        bad = np.flatnonzero((count[inv] > 1) | (a == b))
        length = self.length - self.points.n
        best = {}
        for i in bad.tolist():
            k, x = inv[i], int(arc[i])
            if k not in best or length[x] > length[best[k]]:
                best[k] = x
        return sorted(set(best.values()))

    def place(self):
        """Puts the corners on the surface"""
        p = np.zeros((len(self.full), 3))
        self._places()
        p[: self.points.count] = self.p0
        self._inner(p)
        self._finish(self.full, self.f, p)

    # -- places ---------------------------------------------------------------------
    def _places(self):
        """Places of the nodes and of the points along the arcs, on the working mesh"""
        layout, m, points = self.layout, self.m, self.points
        self.p0 = p = np.zeros((points.count, 3))
        corner = np.array(layout.corner).reshape(-1, 3)
        nodes = layout.vertex_nodes
        p[: len(nodes)] = m.p[nodes]
        self.on = np.full(points.count, -1)
        self.at = np.zeros(points.count)
        n = points.n
        base = layout.base_node
        self.free = np.zeros(points.count, bool)  # nodes of features that may slide
        place = {v: i for i, v in enumerate(nodes)}
        for i in layout.rings:
            start = place[layout.chains[i][2][0]]
            self.on[start], self.free[start] = i, True
        self.trail_at = {}
        for i, trail in enumerate(layout.trails):
            if ('t', i) not in layout.first:
                continue
            a, b = layout.first['t', i], layout.last['t', i]
            face = np.array([c[0] for c in trail])
            z = np.array([trail[0][1]] + [c[2] for c in trail])
            l = np.array([trail[0][3]] + [c[4] for c in trail])
            start = np.array([c[1] for c in trail])
            self.trail_at[i] = face, start, l
            want, ids = [], []
            for x in range(a, b + 1):
                _k, _i, l0, l1 = layout.arcs[x]
                k = int(n[x])
                want.append(l0 + (l1 - l0) * np.arange(1, k) / max(k, 1))
                ids.append(points.first[x] + np.arange(max(k - 1, 0)))
            if layout.stop[i][0] != 'n':
                want.append(l[-1:])
                ids.append(np.array([base + i]))
            want, ids = np.concatenate(want), np.concatenate(ids).astype(int)
            j = np.clip(np.searchsorted(l, want, "right") - 1, 0, len(face) - 1)
            d = z[j + 1] - start[j]
            size = np.maximum(l[j + 1] - l[j], 1e-12)
            q = start[j] + d * np.clip((want - l[j]) / size, 0, 1)
            p[ids] = self._lift(corner, face[j], q)
        for i, (_edges, _ways, verts, places) in enumerate(layout.chains):
            line = m.p[verts]
            for x in range(layout.first['c', i], layout.last['c', i] + 1):
                _k, _i, l0, l1 = layout.arcs[x]
                k = int(n[x])
                want = l0 + (l1 - l0) * np.arange(1, k) / max(k, 1)
                ids = points.first[x] + np.arange(max(k - 1, 0))
                self.on[ids], self.at[ids] = i, want
                p[ids] = np.stack([np.interp(want, places, line[:, c]) for c in range(3)], 1)
                end = layout.ends[x][1]
                if end >= base:
                    self.on[end], self.at[end] = i, l1
                    p[end] = [np.interp(l1, places, line[:, c]) for c in range(3)]

    def _lift(self, corner, face, q):
        """Places in the flat frames of faces brought back into space"""
        c = corner[face]
        e, f = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
        d = q - c[:, 0]
        det = (np.conj(e) * f).imag
        det = np.where(np.abs(det) > 1e-14, det, 1e-14)
        u = np.clip((np.conj(d) * f).imag / det, 0, 1)
        v = np.clip((np.conj(e) * d).imag / det, 0, 1 - u)
        x = self.m.p[self.m.f[face]]
        return x[:, 0] + u[:, None] * (x[:, 1] - x[:, 0]) + v[:, None] * (x[:, 2] - x[:, 0])

    def _spots(self, halves):
        """The points along a side of a rectangle but its ends: (kind and number of the line, place along it, runs the
        side against it?). Their distances from the start with both ends, length of the side"""
        out, far, length = [], [0.0], 0.0
        for h in halves:
            kind, i, l0, l1 = self.layout.arcs[h >> 1]
            k = int(self.points.n[h >> 1])
            for j in range(1, k + 1):
                way = (l1 - l0) * j / k
                out.append((kind, i, l1 - way if h & 1 else l0 + way, h & 1))
                far.append(length + way)
            length += l1 - l0
        return out[:-1], np.array(far), length

    def _inner(self, p):
        """Walks along the rows of every rectangle over the surface and drops the inner points on the way"""
        layout, m = self.layout, self.m
        corner = np.array(layout.corner).reshape(-1, 3)
        w = layout.flat.w
        starts, aims, goals, ids = [], [], [], []
        for sides, grid in self.rows:
            (_s, u0, width), (_s, v1, height), (_s, u1, _w), (spots, v0, _h) = map(self._spots, sides)
            if width < 1e-9 or height < 1e-9:
                continue
            u1, v0, spots = width - u1[::-1], height - v0[::-1], spots[::-1]
            for j in range(1, len(grid) - 1):
                b = (v1[j] - v0[j]) / width
                a = (u1 - u0) / height
                u = (u0 + a * v0[j]) / (1 - a * b)
                kind, i, x, back = spots[j - 1]
                starts.append((kind == 't', i, x, back))
                aims.append(1 + 1j * b)
                goals.append(np.clip(u[1:-1], 0, width))
                ids.append(grid[j, 1:-1])
        if not starts:
            return
        r = len(starts)
        f, side, z, g = np.zeros(r, int), np.full(r, -1), np.zeros(r, complex), np.zeros(r, complex)
        twin = m.twin
        for k, (trail, i, x, back) in enumerate(starts):
            if trail:
                face, begin, l = self.trail_at[i]
                j = min(max(int(np.searchsorted(l, x, "right")) - 1, 0), len(face) - 1)
                axis = self._axis(i, j)
                f[k], z[k] = face[j], begin[j] + (x - l[j]) * axis
                g[k] = 1j * (-axis if back else axis)
            else:
                edges, ways, _v, places = layout.chains[i]
                j = min(max(int(np.searchsorted(places, x, "right")) - 1, 0), len(edges) - 1)
                share = min(max((x - places[j]) / max(places[j + 1] - places[j], 1e-12), 0.0), 1.0)
                # the half edge that runs along the side
                h = edges[j] if ways[j] != bool(back) else int(twin[edges[j]])
                f[k], side[k] = h // 3, h % 3
                z[k] = corner[f[k], side[k]] + (1 - share if back else share) * w[h]
                g[k] = 1j * w[h] / abs(w[h])
        g = g * np.array(aims)
        count = np.array([len(x) for x in goals])
        begin = np.cumsum(count) - count
        end = begin + count
        goal, ids = np.concatenate(goals), np.concatenate(ids)
        nxt = begin.copy()
        u = np.zeros(r)
        who = np.arange(r)
        got_f, got_z = np.zeros(len(goal), int), np.zeros(len(goal), complex)
        turn = layout.flat.cross.turn
        sharp = m.sharp
        for _ in range(20000):
            if not len(who):
                break
            c = corner[f]
            x = (c - z[:, None]) * np.conj(g)[:, None]
            row = np.arange(len(f))
            inside = side < 0
            out = np.where(x[row, (side + 2) % 3].imag > 0, side + 1, side + 2) % 3
            if inside.any():
                i = np.flatnonzero(inside)
                y = x[i]
                nx = y[:, (1, 2, 0)]
                # ahead where the line leaves by the edge: it starts right of the line and ends left of it
                s = y.imag / np.where(y.imag != nx.imag, y.imag - nx.imag, 1e-30)
                t = y.real + s * (nx.real - y.real)
                fit = (y.imag <= 0) & (nx.imag >= 0) & (y.imag != nx.imag)
                out[i] = np.argmax(np.where(fit, t, -np.inf), 1)
            a, b = x[row, out], x[row, (out + 1) % 3]
            s = np.clip(a.imag / np.where(a.imag != b.imag, a.imag - b.imag, 1.0), 0, 1)
            size = (g.real**2 + g.imag**2)
            far = np.maximum(a.real + s * (b.real - a.real), 0) / size
            h = 3 * f + out
            stuck = sharp[h]
            while True:
                left = nxt[who] < end[who]
                ready = np.zeros(len(who), bool)
                ready[left] = (goal[nxt[who[left]]] <= u[left] + far[left]) | stuck[left]
                if not ready.any():
                    break
                k = nxt[who[ready]]
                got_f[k] = f[ready]
                got_z[k] = z[ready] + np.minimum(goal[k] - u[ready], far[ready]) * g[ready]
                nxt[who[ready]] += 1
            go = (nxt[who] < end[who]) & ~stuck
            if not go.any():
                break
            h, s, who, u, g = h[go], s[go], who[go], u[go] + far[go], g[go]
            v = twin[h]
            f, side = v // 3, v % 3
            z = corner[f, side] + (1 - s) * w[v]
            g = g * np.array(AXES)[(-turn[h]) % 4]
        p[ids] = self._lift(corner, got_f, got_z)

    def _axis(self, i, j):
        """Direction of a trail in its chord j"""
        c = self.layout.trails[i][j]
        d = c[2] - c[1]
        if abs(d) < 1e-9:
            # too short to tell: from the neighbors
            axis = self._start_axis(i)
            return AXES[(axis - sum(self._turns(i, j))) % 4]
        return AXES[(0 if d.real > 0 else 2) if abs(d.real) >= abs(d.imag) else (1 if d.imag > 0 else 3)]

    def _start_axis(self, i):
        return self.layout.ports[i][3]

    def _turns(self, i, j):
        layout = self.layout
        out = []
        trail = layout.trails[i]
        for k in range(j):
            f, g = trail[k][0], trail[k + 1][0]
            for h in range(3 * f, 3 * f + 3):
                if layout.twin[h] // 3 == g:
                    out.append(layout.turn[h])
                    break
        return out

    # -- result -----------------------------------------------------------------------
    def _finish(self, label, f, p):
        """Numbers the corners in use. A corner that several points became lies where the most important one was"""
        layout = self.layout
        base = layout.base_node
        count = self.points.count
        rank = np.zeros(len(p), int)
        rank[count:] = 1
        rank[:count] = np.where(self.on >= 0, 3, 1)
        degree = layout.degree[layout.vertex_nodes]
        rank[:base] = np.where(self.free[:base], 3, np.where(degree > 0, 4, 2))
        order = np.lexsort([-rank, label])
        first = order[np.unique(label[order], return_index=True)[1]]
        best = np.zeros(len(p), int)
        best[label[first]] = first
        used, g = np.unique(f, return_inverse=True)
        self.f = g.reshape(-1, 4)
        lead = best[used]
        self.p = p[lead]
        on = np.r_[self.on, np.full(len(p) - count, -1)]
        at = np.r_[self.at, np.zeros(len(p) - count)]
        self.on, self.at = on[lead], at[lead]
        held = np.zeros(len(p), bool)
        held[:base] = (degree > 0) & ~self.free[:base]
        self.held = held[lead]
        number = np.full(len(p), -1)
        number[used] = np.arange(len(used))
        pairs = []
        self.rank = np.zeros(len(used), int)
        for i in range(len(layout.chains)):
            arcs = range(layout.first['c', i], layout.last['c', i] + 1)
            rows = [number[label[self.points.along(2 * x)]] for x in arcs]
            pairs += [np.stack([row[:-1], row[1:]], 1) for row in rows if len(row) > 1]
            # backwards, so the point a ring starts and ends at becomes its first
            row = np.concatenate(rows)[::-1]
            own = np.flatnonzero(row >= 0)
            own = own[self.on[row[own]] == i]
            self.rank[row[own]] = -own
        pairs = np.concatenate(pairs) if pairs else np.zeros((0, 2), int)
        self.edges = pairs[(pairs >= 0).all(1)]
