"""The surface measured in quads: how far it is from one point to the next when every quad counts as 1 by 1. Quads are
narrow across a bend and longer along it, so the surface looks stretched there. What runs smoothly and evenly over the
surface measured like this follows the shape and gets denser where that is needed.

A tensor of a face is kept as (mean, turn): it gives a vector v, a complex number in the frame of the face, the value
mean |v|^2 + Re(conj(turn) v^2), so half the angle of turn is the direction with the largest value."""

import math

import numpy as np

from ..uv.surface import components
from . import field
from .corners import AXES
from .density import longest
from .shape import GROWTH
from .tris import before, pieces, unit

ASPECT = 3.0  # a quad is at most this many times as long as those around it are wide
BACK = 0.1  # how fast the width of the quads around falls off for that, a share of the way
ALIGN = 0.6  # pull of the main curvature against smoothness
LEAN = 1.0  # and of the direction in which quads are longer
SPREAD = 60  # rounds in which demands reach out over the faces at most
EVEN = 16  # rounds of evening out where and how much longer the quads are
EASE = 6  # rounds of evening the curvature out
CARE = 0.25  # small features carry the outline: power of how much smaller than the average quads there get shorter by
MELTED = 0.25  # square of the width facets of the original are melted into each other over, in facets


class Frames:
    """Every face of a mesh laid flat.

    x, y, normal    frame of the face in space
    real, room      half-edges as complex numbers in it, area of the faces
    over            turns the frame of the neighbor across a half-edge into this one
    near            face across every half-edge, nf where there is none
    wedge           number of the corners around a vertex between two features every half-edge starts in
    wide            angle of every wedge

    and the same measured in quads, in space until :meth:`stretch`:

    e, dir, long    half-edges as complex numbers with that length and with length 1, their length
    alpha           angle of the corner every half-edge starts at
    rho, area       like over and room
    space           like wide
    """

    def __init__(self, m):
        self.m = m
        d = (m.p[m.b] - m.p[m.a]).reshape(-1, 3, 3)
        self.x = x = unit(d[:, 0])
        n = np.cross(d[:, 0], d[:, 1])
        self.room = np.maximum(0.5 * np.linalg.norm(n, axis=1), 1e-300)
        self.normal = n = unit(n)
        self.y = y = np.cross(n, x)
        self.real = (d * x[:, None]).sum(2).ravel() + 1j * (d * y[:, None]).sum(2).ravel()
        t = m.twin
        self.near = np.where(t >= 0, t // 3, m.nf)
        h = np.arange(3 * m.nf)
        c = h[~m.sharp[before(h)]]
        self.wedge = np.unique(components(3 * m.nf, c, t[before(c)]), return_inverse=True)[1]
        self._measure(self.real, self.room)
        self.wide = self.space = np.bincount(self.wedge, self.alpha)
        self.over = self.rho = np.where(t >= 0, self.dir * np.conj(-self.dir[t]), 1.0)

    def _measure(self, e, area):
        self.e, self.area = e, area
        self.long = np.maximum(np.abs(e), 1e-300)
        self.dir = e / self.long
        # slivers are taken as a little fatter than they are
        self.alpha = np.clip(np.angle(-e[before(np.arange(len(e)))] * np.conj(e)), 1e-3, math.pi - 1e-3)

    def stretch(self, cross, arms):
        """Measures the surface with quads as long as arms says along the cross of every face and across it, the frames
        turn along the cross. A direction goes straight on over such a surface when it turns in space just as the
        lengths of the quads change beside it"""
        m, d = self.m, cross.d
        t, inner = m.twin, m.twin >= 0
        # ways to the middles of the neighbors
        a, b, c = self.real.reshape(-1, 3).T
        half = (np.stack([0.5 * a, a + 0.5 * b, -0.5 * c], 1) - ((2 * a + b) / 3)[:, None]).ravel()
        way = np.where(inner, half - self.over * half[t], 0) * np.conj(np.repeat(d, 3))
        rho = self.over * np.append(d, 1.0)[self.near] * np.conj(np.repeat(d, 3))
        ways = way.reshape(-1, 3)
        xx, xy, yy = (ways.real**2).sum(1), (ways.real * ways.imag).sum(1), (ways.imag**2).sum(1)
        room = 1e-3 * (xx + yy) + 1e-300
        xx, yy = xx + room, yy + room
        det = xx * yy - xy * xy

        def slope(change):
            """How fast something changes along the cross and across it. change: from every face to its neighbors"""
            along = (np.where(inner, change, 0.0) * way).reshape(-1, 3).sum(1)
            return (yy * along.real - xy * along.imag) / det, (xx * along.imag - xy * along.real) / det

        log = np.log(arms)
        near = np.append(log, np.zeros((2, 1)), 1)[:, self.near]
        near = np.where(cross.turn % 2 == 1, near[::-1], near) - np.repeat(log, 3, 1)
        turn = slope(np.angle(rho * AXES[-cross.turn % 4]))
        ratio = arms[1] / arms[0]
        bend = ratio * (turn[0] + slope(near[0])[1]) - turn[0] + 1j * ((turn[1] - slope(near[1])[0]) / ratio - turn[1])
        more = (np.conj(np.repeat(bend, 3)) * way).real
        more = np.where(inner, 0.5 * (more - more[t]), 0.0)
        self.rho = rho * np.exp(1j * more)
        last = before(np.arange(3 * m.nf))
        self.space = self.wide + np.bincount(self.wedge, np.where(m.sharp[last], 0.0, more[last]))
        e = self.real * np.conj(np.repeat(d, 3))
        x, y = np.repeat(arms, 3, 1)
        self._measure(e.real / x + 1j * e.imag / y, self.room / (arms[0] * arms[1]))


def _melted(fr, grain, most=100):
    """Normals of the faces with the facets of the original, grain wide, melted into each other. Features stay"""
    m = fr.m
    n = fr.normal
    step = fr.room / 0.433 / 3  # square of the distance between neighbors
    times = MELTED * grain**2 / step
    rounds = int(min(np.quantile(times, 0.9) + 1, most))
    share = np.minimum(times / rounds, 1.0)
    near = np.where(m.sharp, m.nf, fr.near).reshape(-1, 3).T
    count = np.maximum((near < m.nf).sum(0), 1)
    table = np.zeros((3, m.nf + 1))
    table[:, :-1] = n.T
    x = table[:, :-1]
    for _ in range(rounds):
        mean = (np.take(table, near[0], 1) + np.take(table, near[1], 1) + np.take(table, near[2], 1)) / count
        x += share * (mean - x)
    return unit(x.T)


def curvature(fr, grain=None):
    """Tensor (mean, turn) with the curvature in every direction, positive where the surface bends away from its
    normal. grain: size of the facets of the original at every face"""
    m = fr.m
    n = (fr.normal if grain is None else _melted(fr, grain)) * fr.room[:, None]
    # features keep the normals of their two sides apart
    count = int(fr.wedge.max()) + 1
    total = np.stack([np.bincount(fr.wedge, np.repeat(n[:, k], 3), count) for k in range(3)], 1)
    nv = unit(total)[fr.wedge].reshape(-1, 3, 3)
    dn = nv[:, (1, 2, 0)] - nv
    dn = ((dn * fr.x[:, None]).sum(2) + 1j * (dn * fr.y[:, None]).sum(2))
    e = fr.real.reshape(-1, 3)
    s = np.maximum((np.abs(e) ** 2).sum(1), 1e-300)
    turn = np.zeros(m.nf, complex)
    mean = np.zeros(m.nf)
    for _ in range(4):
        mean = ((dn - turn[:, None] * np.conj(e)) * np.conj(e)).real.sum(1) / s
        turn = ((dn - mean[:, None] * e) * e).sum(1) / s
    # smoothed over a few faces
    t2 = np.where(m.sharp, 0, fr.over**2).reshape(-1, 3)
    near = fr.near.reshape(-1, 3)
    share = np.append(fr.room, 0.0)[near] * (t2 != 0)
    share /= np.maximum(share.sum(1), 1e-300)[:, None]
    for _ in range(EASE):
        turn = 0.5 * turn + 0.5 * (share * t2 * np.append(turn, 0.0)[near]).sum(1)
        mean = 0.5 * mean + 0.5 * (share * np.append(mean, 0.0)[near]).sum(1)
    return mean, turn


def _along(fr):
    """Tensor with the square of the bend of the features on the faces next to them"""
    m = fr.m
    h = np.flatnonzero(m.sharp)
    d = unit(m.p[m.b[h]] - m.p[m.a[h]])
    lead = (m.twin[h] < 0) | (h < m.twin[h])
    long = np.abs(fr.real[h])
    # both edges of a feature point away from the vertex between them
    v = np.r_[m.a[h[lead]], m.b[h[lead]]]
    out = np.r_[d[lead], -d[lead]]
    total = np.stack([np.bincount(v, x, m.nv) for x in out.T], 1)
    room = np.bincount(v, np.tile(long[lead], 2), m.nv)
    inner = np.bincount(v, minlength=m.nv) == 2
    turned = np.linalg.norm(total, axis=1)
    bend = np.where(inner & (turned < 0.85), 2 * turned / np.maximum(room, 1e-300), 0.0)
    need = (0.5 * (bend[m.a[h]] + bend[m.b[h]])) ** 2
    mean, turn = np.zeros(m.nf), np.zeros(m.nf, complex)
    way = fr.real[h] / np.maximum(long, 1e-300)
    np.add.at(mean, h // 3, 0.5 * need)
    np.add.at(turn, h // 3, 0.5 * need * way**2)
    return mean, turn


class _Net:
    """Ways between the middles of neighboring faces. odd: mask of the half-edges across which the two arms of the cross
    swap"""

    def __init__(self, fr, turn=None):
        self.near = fr.near.reshape(-1, 3).T
        self.odd = None if turn is None else turn.reshape(-1, 3).T % 2 == 1
        far = np.sqrt(fr.room)
        self.far = 0.66 * (far + np.append(far, 0.0)[self.near])
        self.count = np.maximum((self.near < fr.m.nf).sum(0), 1)

    def across(self, rows, k, none):
        """The rows on the other side of edge k"""
        rows = np.pad(rows, [(0, 0)] * (rows.ndim - 1) + [(0, 1)], constant_values=none)[..., self.near[k]]
        return rows if self.odd is None else np.where(self.odd[k], rows[::-1], rows)

    def least(self, x, slope):
        """x limited to what it is elsewhere plus slope times the way there"""
        for _ in range(SPREAD):
            old = x
            x = np.minimum.reduce([x, *(self.across(old, k, np.inf) + slope * self.far[k] for k in range(3))])
            if (x >= 0.99 * old).all():
                break
        return x

    def most(self, x, slope):
        """x raised to what it is elsewhere minus slope times the way there"""
        for _ in range(SPREAD):
            old = x
            x = np.maximum.reduce([x, *(self.across(old, k, 0.0) - slope * self.far[k] for k in range(3))])
            if (x <= 1.01 * old).all():
                break
        return x


def _needs(fr, bend):
    """Tensor with the square of the bend in every direction whichever way it goes, that of the features included"""
    mean, turn = bend
    size = np.abs(turn)
    big, small = (np.abs(mean) + size) ** 2, (np.abs(mean) - size) ** 2
    way = np.where(mean < 0, -1, 1) * turn / np.maximum(size, 1e-300)
    line_mean, line_turn = _along(fr)
    return 0.5 * (big + small) + line_mean, 0.5 * (big - small) * way + line_turn


def _arms(fr, cross, need, size, angle, far, aspect, most):
    """How long the quads should be along both arms of the cross of every face, two rows. aspect: how many times as long
    as those around are wide at most"""
    mean, turn = need
    part = (np.conj(turn) * cross.d**2).real
    arms = np.minimum(longest(np.sqrt(np.maximum([mean + part, mean - part], 0)), angle, far), most)
    # where facets of the original bend more than quads should nothing says which way they may be longer
    aspect = np.maximum(aspect * np.minimum(arms.min(0) / size, 1.0), min(aspect, 1.2))
    arms = np.maximum(arms, size)
    net = _Net(fr, cross.turn)
    arms = net.least(arms, GROWTH)
    low = arms.min(0)
    arms = np.log(np.minimum(arms, aspect * _Net(fr).most(low, BACK)))
    for _ in range(EVEN):
        arms = 0.5 * arms + 0.5 * sum(net.across(arms, k, 0.0) for k in range(3)) / net.count
    return np.exp(arms)


def measured(m, size, angle, far, adapt=1.0, count=None, grain=None):
    """(:class:`Frames` of a mesh measured in quads, fourth power of the direction the field should have at every face,
    how much). size: wanted width of the quads at every vertex, angle: one may turn there, far: it may lie off the
    surface, adapt: 0 squares, 1 as long as the shape allows, count: number of quads when it is fixed, grain: size of
    the facets of the original at every face"""
    fr = Frames(m)
    mean, turn = bend = curvature(fr, grain)
    # round spots have no direction
    much = np.abs(turn)
    much = ALIGN * (much * np.minimum(2 * much / np.maximum(much + np.abs(mean), 1e-300), 1.0) ** 2) ** 2
    way = np.exp(0.5j * np.angle(turn))
    cross = field.smooth(fr, way**4, much)[0]
    piece = pieces(m)
    most = np.zeros(int(piece.max()) + 1)
    np.maximum.at(most, piece, size[m.f].max(1))
    v = m.f[:, 0]
    arms = _arms(fr, cross, _needs(fr, bend), size[m.f].min(1), angle[v], far[v], ASPECT**adapt, most[piece])
    if adapt:
        area = arms[0] * arms[1]
        many = fr.room / area
        mean = np.bincount(piece, many * np.log(area)) / np.bincount(piece, many)
        arms *= np.exp(CARE * adapt * np.minimum(np.log(area) - mean[piece], 0))
    if count:
        arms *= math.sqrt((fr.room / (arms[0] * arms[1])).sum() / count)
    fr.stretch(cross, arms)
    way = way * np.conj(cross.d)
    way = way.real / arms[0] + 1j * way.imag / arms[1]
    goal = much * fr.room / fr.area * (way / np.maximum(np.abs(way), 1e-300)) ** 4
    goal += LEAN * np.log(arms[0] / arms[1]) ** 2
    pull = np.abs(goal)
    return fr, goal / np.maximum(pull, 1e-300), pull
