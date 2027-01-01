"""The islands of a layout: their size and density, how they stand, straight grids and strips."""

import math

import numpy as np
from mathutils.geometry import box_fit_2d, convex_hull_2d

from .charts import cross
from .surface import INF, components

ALIGNED = 0.5  # share of an outline along one direction (or across it) that makes an island stand by it
LONG = 3.0  # times longer than wide a strip is
BENT = math.radians(35)  # turn of an outline that is no corner
CORNER = math.radians(45)  # least turn at a corner


class Islands:
    """All islands of a layout at once.

    uv         places of all corners, changed by the methods
    n          number of islands
    of, corner, tri   island of every face, corner and triangle
    area       surface of every island
    """

    def __init__(self, layout):
        self.s = s = layout.s
        self.uv = layout.uv.copy()
        names, self.of = np.unique(layout.lab, return_inverse=True)
        self.n = len(names)
        self.corner, self.tri = self.of[s.lf], self.of[s.tri_f]
        self.area = np.bincount(self.of, s.farea, self.n)
        self._rim = np.flatnonzero(layout.rim)

    def _groups(self, of):
        """Members of every island, given the island of all of them"""
        return np.split(np.argsort(of, kind="stable"), np.cumsum(np.bincount(of, minlength=self.n))[:-1])

    # -- measures -------------------------------------------------------------------
    def signed(self):
        """UV area of every triangle, below 0 where it runs clockwise."""
        t = self.uv[self.s.tc]
        return 0.5 * cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])

    def room(self):
        """UV area of every island."""
        return np.bincount(self.tri, np.abs(self.signed()), self.n)

    def boxes(self):
        """(lowest, highest corner) of the box around every island"""
        lo, hi = np.full((self.n, 2), INF), np.full((self.n, 2), -INF)
        np.minimum.at(lo, self.corner, self.uv)
        np.maximum.at(hi, self.corner, self.uv)
        return lo, hi

    def mean(self, value):
        """Mean over the surface of every island, given a value per vertex."""
        s = self.s
        return np.bincount(self.tri, s.tri_area * value[s.tri].mean(1), self.n) / np.maximum(self.area, 1e-30)

    def share(self, faces):
        """Share of the surface of every island on the ``faces`` (a mask)."""
        return np.bincount(self.of, self.s.farea * faces, self.n) / np.maximum(self.area, 1e-30)

    def outlines(self):
        """[ends of the segments (count, 2, 2)] of every island. One that reaches over its rim, like a ball projected from
        the view, has its hull"""
        c = self._rim
        ends = np.stack([self.uv[c], self.uv[self.s.nxt[c]]], 1)
        out = [ends[k] for k in self._groups(self.corner[c])]
        rim, whole = np.full((2, self.n, 4), -np.inf)
        both = np.concatenate([self.uv, -self.uv], 1)
        np.maximum.at(whole, self.corner, both)
        np.maximum.at(rim, self.corner[c], both[c])
        size = (whole[:, :2] + whole[:, 2:]).max(1)
        for i in np.flatnonzero((whole - rim).max(1) > 1e-3 * size).tolist():
            p = self.uv[self.corner == i]
            p = p[convex_hull_2d(p.tolist())]
            out[i] = np.stack([p, np.roll(p, -1, 0)], 1)
        return out

    # -- movements ------------------------------------------------------------------
    def turn(self, angle):
        """Turns every island by its angle, counterclockwise."""
        c, s = np.round(np.cos(angle), 12)[self.corner], np.round(np.sin(angle), 12)[self.corner]
        x, y = self.uv.T
        self.uv = np.stack([c * x - s * y, s * x + c * y], 1)

    def quarter(self, k):
        """Turns every island by k quarter turns, exactly."""
        k = np.asarray(k)[self.corner] % 4
        x, y = self.uv.T
        self.uv = np.stack([np.choose(k, [x, -y, -x, y]), np.choose(k, [y, x, -y, -x])], 1)

    def scale(self, factor):
        self.uv = self.uv * factor[self.corner][:, None]

    def move(self, by):
        self.uv = self.uv + by[self.corner]

    def even(self, ratio=1.0, factor=1.0):
        """Brings every island to ``ratio`` UV area per surface, times the square of its factor."""
        room = self.room()
        good = (room > 0) & (self.area > 0)
        self.scale(np.where(good, factor * np.sqrt(ratio * self.area / np.where(good, room, 1.0)), 1.0))

    # -- how they stand ---------------------------------------------------------------
    def orient(self, upright=True):
        """Turns every island so that its sides run along the axes: by the direction most of its outline follows, a
        round one by the tightest box. Then by quarters: ``upright`` with the world's up (+Y on floors) up, else
        lying."""
        self.turn(-self._slant())
        if not upright:
            lo, hi = self.boxes()
            w, h = (hi - lo).T
            self.quarter(h > 1.0001 * w)
            return
        u, v, normal = self.frames()
        level = np.abs(normal[:, 2]) > 0.82 * np.linalg.norm(normal, axis=1)
        up = np.where(level[:, None], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
        rise = np.stack([(d * up).sum(1) / np.maximum(np.linalg.norm(d, axis=1), 1e-30) for d in (v, u, -v, -u)])
        self.quarter(np.argmax(np.round(rise, 5), 0))

    def _slant(self):
        """Angle by which the sides of every island are off the axes"""
        s, c = self.s, self._rim
        d = self.uv[s.nxt[c]] - self.uv[c]
        length = np.linalg.norm(d, axis=1)
        of = self.corner[c]
        # directions modulo a quarter turn, in steps of one degree and three steps taken together
        a = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90
        step = np.minimum(a.astype(int), 89)
        share = np.bincount(of * 90 + step, length, 90 * self.n).reshape(-1, 90)
        off = np.bincount(of * 90 + step, length * (a - step), 90 * self.n).reshape(-1, 90)
        near = share + np.roll(share, 1, 1) + np.roll(share, -1, 1)
        best = np.argmax(near, 1)
        k = np.arange(self.n)
        total = np.maximum(near[k, best], 1e-30)
        mean = sum(off[k, (best + j) % 90] + j * share[k, (best + j) % 90] for j in (-1, 0, 1)) / total
        slant = np.radians(best + mean)
        for i in np.flatnonzero(near[k, best] < ALIGNED * np.maximum(share.sum(1), 1e-30)).tolist():
            p = self.uv[c[of == i]]
            slant[i] = -box_fit_2d(p.tolist()) if len(p) > 2 else 0.0
        return slant

    def frames(self):
        """(world direction of +U, of +V, normal) of every island, summed over its surface"""
        s, t = self.s, self.uv[self.s.tc]
        p = s.co[s.tri]
        a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        d, e = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        turned = np.sign(cross(d, e))[:, None]

        def total(x):
            x = x * (s.tri_area / np.maximum(np.linalg.norm(x, axis=1), 1e-30))[:, None]
            return np.stack([np.bincount(self.tri, x[:, k], self.n) for k in range(3)], 1)

        return (
            total((a * e[:, 1:] - b * d[:, 1:]) * turned),
            total((b * d[:, :1] - a * e[:, :1]) * turned),
            total(s.tri_n),
        )

    def match(self, other):
        """Turns every island, and mirrors it, so that it lies as close to the one in ``other`` as it can."""
        c, n = self.corner, self.n

        def centered(uv):
            z = uv[:, 0] + 1j * uv[:, 1]
            size = np.maximum(np.bincount(c, minlength=n), 1)
            return z - ((np.bincount(c, z.real, n) + 1j * np.bincount(c, z.imag, n)) / size)[c]

        def fit(z, w):
            p = np.conj(z) * w
            return np.bincount(c, p.real, n) + 1j * np.bincount(c, p.imag, n)

        z, w = centered(self.uv), centered(other.uv)
        plain, turned = fit(z, w), fit(np.conj(z), w)
        flip = np.abs(turned) > np.abs(plain)
        z = np.where(flip[c], np.conj(z), z) * np.exp(1j * np.angle(np.where(flip, turned, plain)))[c]
        self.uv = np.stack([z.real, z.imag], 1)

    def stand(self, face, on):
        """Turns the island that holds a face so that the face stands upright, returns its number.
        on: how much every vertex belongs to the face"""
        s = self.s
        w = on[s.lv]
        k = int(np.argmax(np.bincount(self.corner, w, self.n)))
        c = np.flatnonzero((self.corner == k) & (w > 0))
        w, q, h = w[c] / w[c].sum(), self.uv[c], face.local(s.co[s.lv[c]])[1]
        q, h = q - w @ q, h - w @ h
        # slope of the height over the layout
        xx, xy, yy = (w * q[:, 0] ** 2).sum(), (w * q[:, 0] * q[:, 1]).sum(), (w * q[:, 1] ** 2).sum()
        x, y = (w * q[:, 0] * h).sum(), (w * q[:, 1] * h).sum()
        angle = np.zeros(self.n)
        angle[k] = 0.5 * math.pi - math.atan2(xx * y - xy * x, yy * x - xy * y)
        self.turn(angle)
        return k


# ---------------------------------------------------------------------------
# Relaxed and straight layouts
# ---------------------------------------------------------------------------


def _stretch(layout, uv):
    """Mean stretch of every chart in the places uv: 0.07 is 10 % in one direction"""
    s = layout.s
    chart = layout.lab[s.tri_f]
    q = np.bincount(chart, s.tri_area * np.minimum(s.measured(uv[s.tc], chart), 9.0), s.nf)
    return np.sqrt(q / np.maximum(np.bincount(chart, s.tri_area, s.nf), 1e-30))


def relax(layouts, solver, steps, least=0.001):
    """Lays the charts out with the least stretch where that saves some. Returns the layouts with their new places and
    masks of the charts that changed."""
    out, done = [], []
    places = solver.relax([(l.s, l.seam & ~l.s.border) for l in layouts], steps)
    for layout, uv in zip(layouts, places):
        new = layout.at(uv)
        better = (_stretch(layout, uv) < _stretch(layout, layout.uv) - least) & (new.laps() <= layout.laps())
        out.append(layout.at(np.where(better[layout.lab][layout.s.lf][:, None], uv, layout.uv)))
        done.append(better)
    return out, done


def straighten(layouts, solver, least, more=0.02, every=False):
    """Lays curved charts out as straight grids and strips where that stretches them no more than ``least``, or ``more``
    than now. every: flat charts as well. Returns the layouts with their new places and masks of the charts that
    changed."""
    plans = [_Straight(layout, least, more, every) for layout in layouts]
    work = [(p, *strip) for p in plans for strip in p.strips()]
    if work:
        parts = [part for _p, _q, part, _pins in work]
        places = solver.unwrap(parts, 'CONFORMAL', [pins for *_rest, pins in work])
        for p in plans:
            p.take_strips([(q, part[0], uv) for (o, q, part, _pins), uv in zip(work, places) if o is p])
    return [p.layout.at(p.uv) for p in plans], [p.done for p in plans]


class _Straight:
    """A layout whose charts get straight places. uv: the best places so far, done: charts that have new ones"""

    def __init__(self, layout, least, more, every):
        self.layout, self.uv = layout, layout.uv.copy()
        s, lab = layout.s, layout.lab
        n = np.stack([np.bincount(lab[s.tri_f], s.tri_n[:, k], s.nf) for k in range(3)], 1)
        self.curved = every | (np.linalg.norm(n, axis=1) < 0.9995 * 2 * np.bincount(lab, s.farea, s.nf))
        self.limit = np.maximum(_stretch(layout, layout.uv) + more, least)
        self.done = np.zeros(s.nf, bool)
        if self.curved.any():
            grids = _grids(layout, self.curved)
            if grids is not None:
                self._take(*grids)

    def _take(self, uv, charts):
        """Takes over the places of the charts that came out well"""
        layout = self.layout
        good = charts[_stretch(layout, uv)[charts] <= self.limit[charts]]
        self.done[good] = True
        k = np.isin(layout.lab[layout.s.lf], good)
        self.uv[k] = uv[k]

    def strips(self):
        """[(chart, (its surface, its seams), its pins)] of the curved charts that may become a strip"""
        layout = self.layout
        s, lab = layout.s, layout.lab
        out = []
        for q in np.unique(lab[(self.curved & ~self.done)[lab]]).tolist():
            pins = _strip(layout, q)
            if pins:
                r, _vi, ei = s.sub(lab == q)
                at = np.full(len(s.lv), -1)
                at[pins[0]] = np.arange(len(pins[0]))
                at = np.where(layout.wedge >= 0, at[layout.wedge], at)[r.li]
                out.append((q, (r, layout.seam[ei] & ~r.border), (at >= 0, pins[1][at])))
        return out

    def take_strips(self, strips):
        if strips:
            uv = self.uv.copy()
            for _q, r, places in strips:
                uv[r.li] = places
            self._take(uv, np.array([q for q, _r, _p in strips]))


def _grids(layout, which):
    """(places, charts) of the charts that are plain grids of quads, laid out straight. None without any.
    which: charts to look at"""
    s, lab, rim = layout.s, layout.lab, layout.rim
    bad = ~which
    bad[lab[s.lt != 4]] = True
    bad[np.bincount(lab, minlength=s.nf) < 2] = True
    # four quads around every inner vertex, three at most in a corner of the outline
    around = np.bincount(s.lv, minlength=s.nv)[s.lv]
    bad[lab[s.lf[~layout.on_rim[s.lv] & (around != 4)]]] = True
    w = layout.wedge
    inside = np.bincount(w[w >= 0], minlength=len(w))
    bad[lab[s.lf[rim & (inside > 2)]]] = True
    if bad[lab].all():
        return None
    # one length for all edges that lie side by side
    on = ~bad[lab]
    c = np.flatnonzero(on[s.lf])
    inner = c[~rim[c]]
    ring = components(len(s.lv), np.concatenate([c, inner]), np.concatenate([s.nxt[s.nxt[c]], s.twin[inner]]))
    length = (
        np.bincount(ring[c], s.el[s.le[c]], len(ring)) / np.maximum(np.bincount(ring[c], minlength=len(ring)), 1)
    )[ring]
    uv, done = np.zeros((len(s.lv), 2)), np.zeros(s.nf, bool)
    charts = np.unique(lab[on])
    front = s.ls[charts]
    done[charts] = True
    a, b = length[front], length[s.nxt[front]]
    k = s.nxt[front]
    uv[k, 0] = a
    k = s.nxt[k]
    uv[k] = np.stack([a, b], 1)
    uv[s.nxt[k], 1] = b
    front = np.concatenate([front, s.nxt[front], k, s.nxt[k]])
    while len(front):
        c = front[~rim[front]]
        t = s.twin[c]
        _f, first = np.unique(np.where(done[s.lf[t]], -1, s.lf[t]), return_index=True)
        first = first[~done[s.lf[t[first]]]]
        c, t = c[first], t[first]
        done[s.lf[t]] = True
        # the neighbor lies to the right of the edge
        a, b = uv[c], uv[s.nxt[c]]
        d = (b - a) / length[c][:, None]
        out = np.stack([d[:, 1], -d[:, 0]], 1) * length[s.nxt[t]][:, None]
        k = s.nxt[t]
        uv[t], uv[k], uv[s.nxt[k]], uv[s.prv[t]] = b, a, a + out, b + out
        front = np.concatenate([k, s.nxt[k], s.prv[t]])
    # a ring that was not cut does not close, a spiral lies on itself
    c = np.flatnonzero(on[s.lf] & ~rim)
    gap = np.abs(uv[c] - uv[s.nxt[s.twin[c]]]).max(1) > 1e-3 * length[c]
    bad[lab[s.lf[c[gap]]]] = True
    bent = np.unique(lab[s.lf[rim & (inside == 2) & on[s.lf]]])
    placed = layout.at(uv)
    for q in bent[~bad[bent]].tolist():
        bad[q] = len(placed.overlap(q)[0]) > 0
    charts = charts[~bad[charts]]
    return (uv, charts) if len(charts) else None


def _strip(layout, q):
    """(outline corners, places on a rectangle) of chart q when it is a band cut once or a strip with four corners"""
    s = layout.s
    if len(layout.loops.get(q, ())) != 1:
        return None
    c = layout.loops[q][0]
    if len(c) < 6:
        return None
    t = s.twin[c]
    slit = (t >= 0) & (layout.lab[s.lf[t]] == q)
    at = np.flatnonzero(slit != np.roll(slit, 1))
    # a band has the two sides of its cut across from each other, a slit from the rim and back has them side by side
    band = len(at) == 4 and slit[at[0]] != slit[at[1]] and np.isin(np.diff(at)[[0, 2]], np.diff(at)[[0, 2]][::-1]).all()
    if not band:
        d = np.roll(layout.uv[c], -1, 0) - layout.uv[c]
        before = np.roll(d, 1, 0)
        turn = np.arctan2(cross(before, d), (before * d).sum(1))
        order = np.argsort(-turn, kind="stable")
        if turn[order[3]] < CORNER or np.abs(turn[order[4:]]).max(initial=0) > BENT:
            return None
        at = np.sort(order[:4])
    c = np.roll(c, -at[0])
    length = s.el[s.le[c]]
    sides = np.split(length, (at - at[0])[1:])
    a, b, a2, b2 = (float(x.sum()) for x in sides)
    alike = 0.5 if band else 0.6
    if min(a, a2) < alike * max(a, a2) or min(b, b2) < alike * max(b, b2):
        return None
    w, h = 0.5 * (a + a2), 0.5 * (b + b2)
    if not band and max(w, h) < 2.5 * min(w, h):
        return None
    way = [(np.cumsum(x) - x) / x.sum() for x in sides]
    x = np.concatenate([w * way[0], np.full(len(way[1]), w), w - w * way[2], np.zeros(len(way[3]))])
    y = np.concatenate([np.zeros(len(way[0])), h * way[1], np.full(len(way[2]), h), h - h * way[3]])
    return c, np.stack([x, y], 1)


def shorten(layout, side):
    """Cuts straight charts longer than ``side`` (in units of the surface) across into equal pieces, so that they fit
    the texture. Returns the seams."""
    s = layout.s
    islands = Islands(layout)
    islands.even()
    islands.orient(False)
    lo, hi = islands.boxes()
    w, h = (hi - lo).T
    long_ = (w > side) & (w > LONG * h) & (islands.area > 0.6 * w * h)
    if not long_.any():
        return layout.seam
    x = np.bincount(s.lf, islands.uv[:, 0], s.nf) / s.lt
    k = islands.of
    n = np.ceil(w / side)
    piece = np.where(long_[k], np.floor((x - lo[k, 0]) / w[k] * n[k] * (1 - 1e-9)), 0).astype(int)
    seam = layout.seam.copy()
    e = np.flatnonzero(~seam & ~s.border)
    a, b = s.ef[e].T
    seam[e[piece[a] != piece[b]]] = True
    return seam
