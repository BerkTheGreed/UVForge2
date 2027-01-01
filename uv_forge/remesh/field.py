"""The directions the quads follow: on every triangle a cross of four directions that runs along the features next to
it, along the main curvature elsewhere and turns as little as possible in between.

A cross is a complex number of length 1 in the frame of its face (x along the first edge), its fourth power z is the
same for all four arms. A vertex the field turns around has K quarters of space around it: 4 is regular, 3 and 5 are the
poles of the quad mesh."""

import math

import numpy as np

from .corners import QUARTER, Walk, mend
from .tris import after, before

REACH = 0.4  # how far crosses reach each other at first, a shorter reach leaves pairs of poles standing
CLOSE = 1.0  # quads between poles that make up for one another
SPARE = 0.35  # share of a quarter by which a corner is so undecided that it may have a quad more or less


class Links:
    """The matrix D x - sum of K x[near] over the three neighbors of every face, x complex. near: nf where there is
    none"""

    def __init__(self, near, k, diagonal):
        self.near, self.k, self.diagonal = near.T.copy(), k.T.copy(), diagonal
        self.table = np.zeros(len(near) + 1, complex)
        self.row = np.empty(len(near), complex)

    def __call__(self, x):
        self.table[:-1] = x
        y = self.diagonal * x
        for near, k in zip(self.near, self.k):
            np.take(self.table, near, out=self.row, mode="clip")
            np.multiply(self.row, k, out=self.row)
            np.subtract(y, self.row, out=y)
        return y


def cg(multiply, b, x, scale, stop, limit, coarse=None):
    """Conjugate gradients on complex unknowns, both parts count as reals. scale: rough inverse of the diagonal, stop:
    square of the weighted rest to stop at, coarse: solves for whole groups of unknowns"""
    r = b - multiply(x)
    split = scale.dtype == complex

    def apart(q):
        if split:
            z = np.empty_like(q)
            np.multiply(q.real, scale.real, out=z.real)
            np.multiply(q.imag, scale.imag, out=z.imag)
        else:
            z = q * scale
        if coarse is not None:
            z += coarse(q)
        return z

    z = apart(r)
    p = z.copy()
    rz = np.vdot(r, z).real
    x = x.copy()
    steps = 0
    while rz > stop and steps < limit:
        q = multiply(p)
        pq = np.vdot(p, q).real
        if pq <= 0:
            break
        a = rz / pq
        x += a * p
        q *= a
        r -= q
        z = apart(r)
        new = np.vdot(r, z).real
        p *= new / rz
        p += z
        rz = new
        steps += 1
    return x, steps


class Cross:
    """The solved field: d the cross of every face, turn the quarter turns i^k that take the frame of the neighbor
    across a half-edge into this one, k quarters around every wedge"""

    def __init__(self, fr, d, delta):
        m = fr.m
        t = m.twin
        self.d = d
        o = np.append(d, 1.0)[fr.near] * fr.rho * np.exp(1j * delta) * np.conj(np.repeat(d, 3))
        k = np.round(np.angle(o) / QUARTER).astype(int)
        rest = np.angle(o) - k * QUARTER - delta
        back = (t >= 0) & (t < np.arange(len(t)))
        k[back] = -k[t[back]]
        rest[back] = -rest[t[back]]
        k[t < 0] = 0
        self.turn = k % 4
        a = before(np.arange(len(t)))
        inner = ~m.sharp[a]
        n = int(fr.wedge.max()) + 1
        total = (fr.space - np.bincount(fr.wedge[inner], rest[a[inner]], n)) / QUARTER
        self.k = np.round(total).astype(int)
        self.delta = delta

    def tidy(self, fr):
        """Poles next to each other that make up for one another disappear, so do those next to a corner that could as
        well have a quad more or less, and features that could take a small step or run straight on do that. Inside the
        surface no vertex keeps fewer than 3 or more than 5 quads"""
        m, k = fr.m, self.k
        on = np.zeros(m.nv, bool)
        on[m.a[m.sharp]] = on[m.b[m.sharp]] = True
        wedge = np.zeros(m.nv, int)
        wedge[m.a] = fr.wedge
        odd = np.flatnonzero(~on & (k[wedge] != 4) & (np.bincount(m.a, minlength=m.nv) > 0))
        spare = fr.wide / QUARTER
        inside = np.zeros(len(k), bool)
        inside[fr.wedge[m.sharp]] = True
        walk = Walk(fr, self)
        around, move = walk.around, walk.move
        twin, length = walk.twin, walk.length
        corner = np.zeros(len(k), int)
        corner[fr.wedge] = m.a
        moved = False

        def rim(q, reach):
            """(distance, wedge) of the corners on the features along both sides of the wedge q"""
            for turn, side in ((after, leave), (before, enter)):
                h, far = int(side[q]), 0.0
                while (far := far + length[h]) < reach:
                    n = turn(h)
                    yield far, int(fr.wedge[h if turn is before else n])
                    while not m.sharp[n]:
                        n = turn(twin[n])
                    h = n

        for v in odd.tolist():
            q = wedge[v]
            step = 1 if k[q] < 4 else -1
            for _d, x, w in around(v, CLOSE):
                if k[q] == 4:
                    break
                if x == v:
                    continue
                if (step * (spare[w] - k[w]) < -SPARE and k[w] - step > 0) if on[x] else step * (k[w] - 4) > 0:
                    move(q, v, x, w, step)
                    moved = True
        for v in odd.tolist():
            q = wedge[v]
            size = m.size[v]
            step = 1 if k[q] < 3 else -1
            taken = [m.p[v]]
            for apart in (1.0, 0.5, 0.0):
                for _d, x, w in around(v, 3.0):
                    if 3 <= k[q] <= 5:
                        break
                    if x == v or on[x] or k[w] != 4 or min(np.linalg.norm(m.p[x] - y) for y in taken) < apart * size:
                        continue
                    move(q, v, x, w, step)
                    taken.append(m.p[x])
                    moved = True
        # bends to either side that belong together become straight
        leave, enter = np.zeros(len(k), int), np.zeros(len(k), int)
        h = np.flatnonzero(m.sharp)
        leave[fr.wedge[h]] = enter[fr.wedge[after(h)]] = h
        slack = inside & ((k == 3) & (spare < 2.5 + SPARE) | (k == 1) & (spare > 1.5 - SPARE))
        pairs = []
        for q in np.flatnonzero(slack & (k == 3)).tolist():
            v = int(corner[q])
            near = [*rim(q, CLOSE), *((d, w) for d, x, w in around(v, CLOSE, q) if on[x] and x != v)]
            pairs += [(d, q, w) for d, w in near if slack[w] and k[w] == 1]
        for _d, q, end in sorted(pairs):
            v = int(corner[q])
            for _d, x, w in around(v, 2 * CLOSE, q) if k[q] - k[end] == 2 else ():
                if w == end:
                    move(q, v, x, w, -1)
                    moved = True
                    break
        return moved


def smooth(fr, goal, pull):
    """(the smoothest field, what :func:`solve` needs to go on). A corner of a feature that is narrower than half a
    right angle gets its own quad. goal: fourth power of the direction every face would like, pull: how much"""
    m = fr.m
    nf = m.nf
    near = fr.near.reshape(-1, 3)
    fixed = m.sharp.reshape(-1, 3).any(1)
    z = np.zeros(nf, complex)
    h = np.flatnonzero(m.sharp)
    z[h // 3] = fr.dir[h] ** 4
    area = np.append(fr.area, 0.0)
    w = np.where(m.sharp, 0.0, 1.5 * fr.long**2 / (np.repeat(fr.area, 3) + area[fr.near])).reshape(-1, 3)
    # the pull may not beat the neighbors on a single face
    pull = np.minimum(pull * fr.area, w.sum(1))
    a = before(np.arange(3 * nf))
    inside = np.zeros(len(fr.wide), bool)
    inside[fr.wedge[m.sharp]] = True
    # next to features angles count as they are in space: what is missing is spread over the edges inside the corners
    c = np.flatnonzero(inside[fr.wedge] & ~m.sharp[a])
    many = np.bincount(fr.wedge[c], minlength=len(inside))
    wide = fr.wide.copy()
    for attempt in range(3):
        lack = ((wide - fr.space) / np.maximum(many, 1))[fr.wedge[c]]
        delta = np.bincount(a[c], lack, 3 * nf) - np.bincount(m.twin[a[c]], lack, 3 * nf)
        rho4 = (fr.rho**4 * np.exp(4j * delta)).reshape(-1, 3)
        z = _relax(fr, z, fixed, w, w * rho4, near, pull, goal, first=attempt == 0)
        cross = Cross(fr, np.exp(0.25j * np.angle(z)), delta)
        low = inside & (cross.k < 1) & (wide < QUARTER)
        if not low.any():
            break
        wide[low] = QUARTER
    return cross, (fixed, w, near, pull, goal)


def solve(fr, goal, pull, repair=False):
    """The field of :func:`smooth` without needless poles, repair: looks for corners that do not fit together"""
    cross, system = smooth(fr, goal, pull)
    moved = cross.tidy(fr)
    cross.mended = repair and mend(fr, cross)
    if moved or cross.mended:
        _settle(fr, cross, *system)
    return cross


def _settle(fr, cross, fixed, w, near, pull, goal):
    """Turns the crosses so that they pass as smoothly as possible between the poles there are"""
    m = fr.m
    d = cross.d
    rest = np.angle(np.append(d, 1.0)[fr.near] * fr.rho * np.exp(1j * cross.delta) * np.conj(np.repeat(d, 3))
                    * np.array([1, -1j, -1, 1j])[cross.turn]).reshape(-1, 3)
    free = ~fixed
    want = np.angle(goal * np.conj(d**4)) / 4
    b = np.where(free, (w * rest).sum(1) + pull * want, 0.0)
    diagonal = np.where(free, w.sum(1) + pull + 1e-9, 1.0)
    loose = w * (np.append(free, False)[near] & free[:, None])
    stop = 1e-6 * float((b * b / diagonal).sum() + 1e-300)
    x, _n = cg(Links(near, loose, diagonal), b.astype(complex), np.zeros(m.nf, complex), 1.0 / diagonal, stop, 400)
    cross.d = d * np.exp(1j * np.where(free, x.real, 0.0))


def _relax(fr, z, fixed, w, wt, near, pull, goal, first):
    """Diffusion of the field with ever shorter times, crosses are made unit crosses in between"""
    free = ~fixed
    held = np.where(fixed, z, 0)
    base = w.sum(1) + pull
    base[base == 0] = 1.0
    mass = fr.area
    # crosses that are fixed go to the right hand side
    loose = np.append(free, False)[near] & free[:, None]
    known = np.where(free, pull * goal + (wt * np.append(held, 0.0)[near]).sum(1), 0)

    def solve(rate, z, tol, limit):
        diagonal = np.where(free, base + rate * mass, 1.0)
        b = known + np.where(free, rate * mass * z, 0)
        stop = tol * tol * float((np.abs(b) ** 2 / diagonal).sum() + 1e-300)
        x, _n = cg(Links(near, wt * loose, diagonal), b, np.where(free, z, 0), 1.0 / diagonal, stop, limit)
        return np.where(free, x, held)

    total = float(mass.sum())
    if first:
        z = solve(1e-3 / total, np.where(pull > 0, goal, 0), 1e-3, 600)
    step = math.sqrt(total / len(mass))
    reach = REACH * math.sqrt(total) if first else 8 * step
    while True:
        size = np.abs(z)
        z = np.where(size > 1e-12, z / np.maximum(size, 1e-30), 1.0)
        if reach < 1.5 * step:
            return z
        z = solve(1.0 / reach**2, z, 1e-3, 200)
        reach *= 0.6
