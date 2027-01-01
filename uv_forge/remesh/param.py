"""Lays the surface flat along the cross field without cutting it: every half-edge gets its vector in quads (w), the
vectors of a face close up and the two sides of an edge agree up to a quarter turn. Features lie on the axes."""

import math
from functools import lru_cache
from itertools import combinations

import numpy as np

from .corners import AXES, QUARTER
from .field import Links, cg
from .tris import before, pieces

SPREAD = math.log(2.2)  # how much larger or smaller than wanted quads may get around poles
FLAT = 0.02  # share of its area below which a face counts as folded
ROUNDS = 8  # of making folded faces stiffer
ROUGH, EXACT = 1e-3, 1e-9  # how exactly the faces close in these rounds and in the end
GROUPS = 100  # of faces that move together
FEW = 20  # folded faces of a part that moving single vertices may cure, more of them have a cause that does not go away


def _cot(alpha):
    return np.clip(np.cos(alpha) / np.sin(alpha), 0.1, 5.0)


class Coarse:
    """Groups of faces that move together, solved exactly: carries what plain conjugate gradients take hundreds of steps
    for"""

    def __init__(self, middle, across, unit, count):
        """middle: of every face, across: face across every half-edge, unit: i^k there"""
        nf = len(middle)
        near = across.reshape(-1, 3)
        turns = unit.reshape(-1, 3)
        # seeds spread over the surface along a curve through space
        cells = ((middle - middle.min(0)) / max(np.ptp(middle, 0).max(), 1e-30) * 1023).astype(np.int64)
        code = np.zeros(nf, np.int64)
        for b in range(10):
            for k in range(3):
                code |= ((cells[:, k] >> b) & 1) << (3 * b + k)
        size = max(nf // count, 1)
        seeds = np.argsort(code, kind="stable")[size // 2 :: size]
        label = np.full(nf + 1, -1)
        frame = np.ones(nf + 1, complex)
        label[seeds] = np.arange(len(seeds))
        count = len(seeds)
        while True:
            bare = np.flatnonzero(label[:-1] < 0)
            if not len(bare):
                break
            got = label[near[bare]]
            k = np.argmax(got >= 0, 1)
            row = np.arange(len(bare))
            hit = got[row, k] >= 0
            if not hit.any():
                break
            f, k = bare[hit], k[hit]
            label[f] = got[row[hit], k]
            frame[f] = turns[f, k] * frame[near[f, k]]
        # pieces without a seed are left to the other steps
        frame[label < 0] = 0
        label[:-1][label[:-1] < 0] = 0
        self.n, self.label, self.frame = count, label[:-1], frame[:-1]
        self.order = np.argsort(self.label, kind="stable")
        self.start = np.searchsorted(self.label[self.order], np.arange(count))
        self.pair = label[across]
        self.far = unit * np.append(frame[:-1], 0)[across]

    def factor(self, cu, cv):
        """Prepares the matrix for slacks cu, cv of the half-edges"""
        n = self.n
        near, far = np.repeat(self.frame, 3), self.far
        a, b = np.repeat(self.label, 3), self.pair
        rim = b < 0
        moving = (rim | (a != b) | (np.abs(near - far) > 0.5)) & (near != 0)
        near, far, a, b, cu, cv, rim = (x[moving] for x in (near, far, a, b, cu, cv, rim))
        big = np.zeros(4 * n * n)

        def add(i, j, x, y, cu, cv):
            """x, y: what the unknowns of i and j do to this half-edge"""
            xr, xi, yr, yi = x.real, x.imag, y.real, y.imag
            at = (2 * i) * (2 * n) + 2 * j
            for shift, v in ((0, cu * xr * yr + cv * xi * yi), (1, -cu * xr * yi + cv * xi * yr),
                             (2 * n, -cu * xi * yr + cv * xr * yi), (2 * n + 1, cu * xi * yi + cv * xr * yr)):
                np.add.at(big, at + shift, v)

        add(a, a, near, near, cu, cv)
        k = ~rim
        add(a[k], b[k], near[k], -far[k], cu[k], cv[k])
        big = big.reshape(2 * n, 2 * n)
        big[np.diag_indices(2 * n)] += 1e-9 * np.trace(big) / (2 * n) + 1e-30
        self.inverse = np.linalg.inv(big)

    def __call__(self, r):
        q = (np.conj(self.frame) * r)[self.order]
        x = self.inverse @ np.add.reduceat(q, self.start).view(float)
        return self.frame * x.view(complex)[self.label]


def scales(fr, cross, reach=SPREAD):
    """Log scale of every vertex that makes room for the poles, 0 on average"""
    m = fr.m
    n = m.nv
    h = np.arange(3 * m.nf)
    w = 0.5 * _cot(fr.alpha[before(h)])  # the corner across from every half-edge
    a, b = m.a, m.b
    i, j, v = np.r_[a, b], np.r_[b, a], np.r_[w, w]
    order = np.argsort(i, kind="stable")
    i, j, v = i[order], j[order], v[order]
    size = np.bincount(i, minlength=n)
    diagonal = np.bincount(i, v, n)
    start = np.cumsum(size) - size
    corner = np.zeros(int(fr.wedge.max()) + 1, int)
    corner[fr.wedge] = a
    turn = np.bincount(corner, fr.space - cross.k * QUARTER, n)
    mass = np.bincount(a, np.repeat(fr.area / 3, 3), n)
    ground = 1e-6 * diagonal.mean()

    def multiply(x):
        return (diagonal + ground) * x - np.add.reduceat(v * x[j], start)

    stop = 1e-6 * float((turn**2 / diagonal).sum() + 1e-30)
    x, _steps = cg(multiply, turn.astype(complex), np.zeros(n, complex), 1.0 / (diagonal + ground), stop, 1500)
    u = x.real
    # every connected piece is balanced on its own
    lab = _pieces(m)
    u -= (np.bincount(lab, mass * u) / np.maximum(np.bincount(lab, mass), 1e-30))[lab]
    return reach * np.tanh(u / reach)


def _pieces(m):
    from ..uv.surface import components
    return np.unique(components(m.nv, m.a, m.b), return_inverse=True)[1]


class Flat:
    """w: every half-edge as a complex number in the cross frame of its face, 1 = one quad. ratio: area of every face
    there, 1 = as wanted. axis: quarter turns of the feature edges, unit: i^k across every half-edge"""

    def __init__(self, fr, cross, size):
        """size: wanted length of the quads on every face in those the frames are measured in"""
        m = fr.m
        self.fr, self.cross = fr, cross
        t = m.twin
        self.unit = AXES[cross.turn]
        local = fr.e * np.conj(np.repeat(cross.d, 3))
        sharp = np.flatnonzero(m.sharp)
        self.axis = axis = np.zeros(3 * m.nf, int)
        axis[sharp] = np.round(np.angle(local[sharp]) / QUARTER).astype(int) % 4
        one = sharp[t[sharp] >= 0]
        # both sides of a feature see the same axis
        rest = one[one > t[one]]
        axis[rest] = (axis[t[rest]] + 2 + cross.turn[rest]) % 4
        self.goal = local / np.repeat(size, 3)
        self.cot = _cot(fr.alpha[before(np.arange(3 * m.nf))])
        self.want = 2 * fr.area / size**2
        self.stiff, self.lam = np.ones(m.nf), np.zeros(m.nf, complex)
        # Faces that turn over and those around them get stiffer, each part as long as that helps
        piece = pieces(m)
        n = int(piece.max()) + 1
        best, stale = np.full(n, np.inf), np.zeros(n, int)
        good = self.stiff.copy(), self.lam.copy()
        faces = np.arange(m.nf)
        for _ in range(ROUNDS):
            _w, ratio, back = self._solve(faces, ROUGH)
            low = np.zeros(m.nf + 1)
            low[:-1][faces] = np.where(ratio < 0.15, 1.0, 0.0)
            low[back] = 1.0
            count = np.bincount(piece[faces[ratio < FLAT]], minlength=n) + np.bincount(piece[back], minlength=n)
            stale = np.where(count < 0.95 * best, 0, stale + 1)
            k = faces[(count < best)[piece[faces]]]
            for x, now in zip(good, (self.stiff, self.lam)):
                x[k] = now[k]
            best = np.minimum(best, np.where(np.isin(np.arange(n), piece[faces]), count, np.inf))
            faces = faces[((count > 0) & (stale < 2))[piece[faces]]]
            if not len(faces):
                break
            for _ in range(2):
                low[:-1][faces] = np.maximum(low[faces], 0.6 * low[fr.near.reshape(-1, 3)[faces]].max(1))
                low[-1] = 0
            self.stiff[faces] *= 1.0 + 3.0 * low[faces]
        self.stiff, self.lam = good
        self.w, self.ratio, back = self._solve(np.arange(m.nf), EXACT)
        if len(back) or (self.ratio < FLAT).any():
            self._unfold()

    def _solve(self, faces, eps):
        """Vectors of the half-edges of some faces, whole parts of the mesh, as close to the goal as closed faces allow:
        (vectors, areas of the faces, faces with a feature edge that runs backwards). eps: how exactly the faces
        close"""
        m, fr = self.fr.m, self.fr
        h = (3 * faces[:, None] + np.arange(3)).ravel()
        number = np.full(m.nf + 1, len(faces))
        number[faces] = np.arange(len(faces))
        near, rim = number[fr.near[h]], fr.near[h] == m.nf
        t = 3 * near + m.twin[h] % 3
        t[rim] = 0
        unit, goal = self.unit[h], self.goal[h]
        s = np.flatnonzero(m.sharp[h])
        level, along = self.axis[h[s]] % 2 == 0, AXES[self.axis[h[s]]]
        w = self.cot[h] * np.repeat(self.stiff[faces], 3)
        other = np.where(rim, 0.0, w[t])
        slack = 1.0 / (w + other)
        mean = (w * goal - unit * goal[t] * other) * slack
        cu, cv = slack.copy(), slack.copy()
        part = (mean[s] * np.conj(along)).real
        mean[s] = along * np.maximum(part, 1e-3 * np.minimum(np.abs(goal[s]), np.abs(goal[t[s]])))
        cv[s[level]] = 0.0
        cu[s[~level]] = 0.0
        even = slack.copy()
        even[s] = 0.0
        du, dv = np.maximum(cu.reshape(-1, 3).sum(1), 1e-30), np.maximum(cv.reshape(-1, 3).sum(1), 1e-30)
        links = Links(near.reshape(-1, 3), (even * unit).reshape(-1, 3), even.reshape(-1, 3).sum(1))
        face, there = s // 3, near[s]

        def multiply(x):
            y = links(x)
            d = x[face] - unit[s] * links.table[there]
            y[face] += slack[s] * np.where(level, d.real, 1j * d.imag)
            return y

        coarse = Coarse(m.p[m.f[faces]].mean(1), near, unit, min(GROUPS, len(faces) // 30 + 1))
        coarse.factor(cu, cv)
        typical = float((np.abs(mean.reshape(-1, 3)) ** 2).sum(1) @ (1.0 / np.minimum(du, dv)))
        x, _steps = cg(
            multiply, mean.reshape(-1, 3).sum(1), self.lam[faces], 1.0 / du + 1j / dv, eps * eps * typical, 1500, coarse
        )
        self.lam[faces] = x
        d = np.repeat(x, 3) - unit * np.append(x, 0.0)[near]
        omega = mean - (cu * d.real + 1j * cv * d.imag)
        o = omega.reshape(-1, 3)
        back = (omega[s] * np.conj(along)).real <= 0
        return omega, (np.conj(o[:, 0]) * o[:, 1]).imag / self.want[faces], faces[face[back]]

    def _unfold(self, least=0.1, rounds=30):
        """Moves single vertices, those on a feature along it, so that the smallest of the faces around them gets as
        large as it can. Parts that stay folded all the same are left as they were"""
        m, w, want = self.fr.m, self.w.copy(), self.want
        piece = pieces(m)
        before_ = np.bincount(piece[self.ratio < FLAT], minlength=int(piece.max()) + 1)
        few = ((before_ > 0) & (before_ <= FEW))[piece]
        order = np.argsort(m.a, kind="stable")
        first = np.searchsorted(m.a[order], np.arange(m.nv + 1)).tolist()
        order = order.tolist()
        rings = {}
        for _ in range(rounds):
            o = w.reshape(-1, 3)
            ratio = (np.conj(o[:, 0]) * o[:, 1]).imag / want
            low = np.flatnonzero((ratio < FLAT) & few)
            if not len(low):
                break
            moved = False
            for v in dict.fromkeys(m.f[low[np.argsort(ratio[low])]].ravel().tolist()):
                if v not in rings:
                    rings[v] = self._ring(order[first[v]], first[v + 1] - first[v])
                if rings[v] is None:
                    continue
                h, back, turn, line = rings[v]
                x, y = w[h] * turn, -w[back] * turn
                a = (np.conj(x) * y).imag / want[h // 3]
                if a.min() >= least:
                    continue
                e = (y - x) / want[h // 3]
                d = _best_move(a, e, line)
                now = a - (np.conj(d) * e).imag
                if now.min() <= a.min() + 1e-6:
                    continue
                if now.min() > least:
                    d *= (least - a.min()) / (now.min() - a.min())
                d = d * np.conj(turn)
                w[h] -= d
                w[back] += d
                moved = True
            if not moved:
                break
        o = w.reshape(-1, 3)
        ratio = (np.conj(o[:, 0]) * o[:, 1]).imag / want
        good = (np.bincount(piece[ratio < FLAT], minlength=len(before_)) == 0)[piece]
        self.w = np.where(np.repeat(good, 3), w, self.w)
        self.ratio = np.where(good, ratio, self.ratio)

    def _ring(self, start, size):
        """(half-edges out of the vertex one starts at, those before them, what turns their frames into that of the
        first, direction the vertex may move in or 0 for all). None when it has to stay"""
        m = self.fr.m
        h, turn = [start], [1.0]
        while len(h) <= size:
            x = h[-1] - h[-1] % 3 + (h[-1] + 2) % 3
            t = int(m.twin[x])
            if t < 0:
                break
            if t == start:
                if abs(turn[-1] * self.unit[x] - 1) > 0.5:
                    return None
                break
            h.append(t)
            turn.append(turn[-1] * self.unit[x])
        else:
            return None
        if t < 0:
            while True:
                x = h[0]
                t = int(m.twin[x])
                if t < 0:
                    break
                turn.insert(0, turn[0] * self.unit[x])
                h.insert(0, t - t % 3 + (t + 1) % 3)
        h, turn = np.array(h), np.array(turn)
        back = before(h)
        lines = [turn[i] * AXES[self.axis[h[i]]] for i in np.flatnonzero(m.sharp[h])]
        if m.twin[back[-1]] < 0:
            lines.append(-turn[-1] * AXES[self.axis[back[-1]]])
        if lines and (len(lines) != 2 or abs(lines[0] + lines[1]) > 0.5):
            return None
        return h, back, turn, lines[0] if lines else 0


def _best_move(a, e, line):
    """The move d that makes the smallest of a - Im(conj(d) e) largest, along ``line`` when it is not 0"""
    n = len(a)
    if line:
        s = -(np.conj(line) * e).imag
        i, j = np.triu_indices(n, 1)
        step = s[i] - s[j]
        k = np.abs(step) > 1e-12
        d = ((a[j] - a[i])[k] / step[k]) * line
    else:
        i, j, k = _threes(n)
        # a_i + g_i . d = t for three faces
        g = np.stack([e.imag * -1, e.real], 1)
        u, v = g[i] - g[k], g[j] - g[k]
        p, q = a[k] - a[i], a[k] - a[j]
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        ok = np.abs(det) > 1e-12
        u, v, p, q, det = u[ok], v[ok], p[ok], q[ok], det[ok]
        d = (p * v[:, 1] - q * u[:, 1]) / det + 1j * (u[:, 0] * q - v[:, 0] * p) / det
    if not len(d):
        return 0.0
    low = (a - (np.conj(d)[:, None] * e).imag).min(1)
    return d[np.argmax(low)]


@lru_cache
def _threes(n):
    return tuple(np.array(list(combinations(range(n), 3)), int).reshape(-1, 3).T)
