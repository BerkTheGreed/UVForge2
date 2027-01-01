"""Places guides by itself: body parts on a character, hero surfaces on a prop, the features of a face."""

import heapq
import math
from functools import cached_property

import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

from . import face, visibility
from .cuts import edge_weight
from .guides import FACE_KINDS, RISE, ear, kind_name
from .surface import INF, components, from_mesh

CELLS = 45.0  # small boxes along the size of a model, its limbs are followed from box to box
FLAT = math.radians(3.0)


class _Model:
    """An object for the search: its surface s and the way back to object space."""

    def __init__(self, obj, side):
        self.s, self.side = from_mesh(obj.data, obj.matrix_world), side
        self.back, self.turned = obj.matrix_world.inverted_safe(), obj.matrix_world.to_3x3().transposed()
        self.guides = []

    @cached_property
    def faces(self):
        """(side it looks to or None, faces on it)"""
        parts = [(self.s, np.ones(self.s.nv))]
        if self.side == 'ALL':
            return face.look_around(parts, visibility.FRONT)
        return self.side, face.look(parts, self.view)

    @cached_property
    def view(self):
        """Looks at its front, the side with the face when that may be any"""
        side = self.faces[0] if self.side == 'ALL' else self.side
        return face.View(visibility.FRONT[side or '-Y'])

    def add(self, kind, hit):
        """A guide where a search in the tree hit the surface, if it did."""
        place, normal = hit[:2]
        if place is not None:
            n = (self.turned @ normal).normalized()
            self.guides.append((kind, tuple(self.back @ place), tuple(n)))

    def near(self, place):
        return self.s.tree.find_nearest(Vector(place))

    def ahead(self, side, up):
        """The foremost place at (side, up)"""
        view = self.view
        far = float((self.s.co @ view.front).max()) + 1.0
        start = side * view.side + up * view.up + far * view.front
        return self.s.tree.ray_cast(Vector(start), Vector(-view.front))


def suggest(obj, front='-Y', hard=False):
    """Guides for an object whose mesh can be read: ([(kind, place, normal)] in object space, what was found).

    Characters (a head on top, two or more limbs reaching out) get Head, Torso, Bottom, Arms, Hands, Legs and Feet,
    other shapes a Part for the core and every long limb. hard: Keep Clean on the biggest flat panels in view instead"""
    m = _Model(obj, front)
    if m.s.nf < 4:
        return [], "nothing to analyze"
    text = (None if hard else _body(m)) or _panels(m)
    return m.guides, text


def suggest_face(obj, front='-Y'):
    """Face guides for an object, see :func:`suggest`."""
    m = _Model(obj, front)
    found = m.faces[1] if m.s.nf >= 8 else []
    if not found:
        return [], "no face found"
    f = found[0]
    h = f.height
    for kind, places in (
        ('EYES', (-0.263, 0.263)),
        ('NOSE', (0.0,)),
        ('MOUTH', (0.0,)),
        ('CHEEKS', (-0.4, 0.4)),
        ('CHIN', (0.0,)),
    ):
        for x in places:
            rises = [RISE[kind]] if kind != 'NOSE' else np.linspace(-0.15, 0.1, 9)
            hits = [m.ahead(f.side + x * h, f.up + y * h) for y in rises]
            hits = [hit for hit in hits if hit[0] is not None]
            if hits:
                m.add(kind, max(hits, key=lambda hit: np.array(hit[0]) @ m.view.front))
    _ears(m, f)
    kinds = sorted({k for k, _p, _n in m.guides}, key=FACE_KINDS.index)
    return m.guides, f"{len(m.guides)} face guides: " + ", ".join(kind_name(k).lower() for k in kinds)


def _ears(m, f):
    """Marks what sticks out on both sides of the head at the height of the eyes, behind the face."""
    s = m.s
    x, y, z = f.local(s.co)
    nose = (np.abs(x) < 0.15) & (np.abs(y) < 0.2)
    if not nose.any():
        return
    band = (y > -0.2) & (y < 0.35) & (np.abs(x) < 1.8) & (z < z[nose].max() - 0.35) & (z > z[nose].max() - 1.6)
    price = edge_weight(s, np.full(s.nv, 0.3)) * s.el
    step = np.zeros(s.ne)
    a, b = s.ef[~s.border].T
    step[~s.border] = np.linalg.norm(s.center[a] - s.center[b], axis=1)
    found = []
    for side in (-1, 1):
        v = np.flatnonzero(band & (side * x > 0.3))
        if len(v):
            v = int(v[np.argmax(side * x[v])])
            if ear(s, price, s.co[v], s.face_at(v), step, f) is not None:
                found.append(v)
    if len(found) == 2:
        for v in found:
            m.add('EARS', m.near(s.co[v]))


# ---------------------------------------------------------------------------
# Hero surfaces
# ---------------------------------------------------------------------------


def _panels(m, limit=3):
    """Keep Clean on the biggest flat panels that face the viewer."""
    s = m.s
    e = ~s.border & (s.folds[0] < FLAT)
    _names, of = np.unique(components(s.nf, *s.ef[e].T), return_inverse=True)
    area = np.bincount(of, s.farea)
    n = np.stack([np.bincount(of, s.farea * s.face_normals[:, k]) for k in range(3)], 1)
    even = np.linalg.norm(n, axis=1) > 0.998 * area
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    front = np.array(visibility.FRONT.get(m.side, visibility.FRONT['-Y']))
    facing = 0.8 * np.maximum(n[:, 2], 0) + np.maximum(n @ front, 0) + 0.25 * np.abs(n @ np.cross([0, 0, 1], front))
    # undersides are never hero surfaces
    worth = np.where(even & (n[:, 2] > -0.5) & (area > 0.03 * s.total), area * (0.3 + facing), 0.0)
    for q in np.argsort(-worth, kind="stable")[:limit].tolist():
        if worth[q] > 0:
            fs = np.flatnonzero(of == q)
            middle = np.average(s.center[fs], 0, s.farea[fs])
            f = fs[np.argmin(np.linalg.norm(s.center[fs] - middle, axis=1))]
            m.add('CLEAN', (Vector(s.center[f]), Vector(s.face_normals[f])))
    k = len(m.guides)
    return f"{k} hero surface{'s' if k != 1 else ''} kept clean"


# ---------------------------------------------------------------------------
# Body parts
# ---------------------------------------------------------------------------


def _body(m):
    """Guides for a character or for a shape with limbs. Returns what it is, None without limbs."""
    s = m.s.sub(~_base(m.s))[0]
    lab = s.labels(np.zeros(s.ne, bool))
    big = np.bincount(lab, s.farea, s.nf) > 0.05 * s.total
    s = s.sub(big[lab])[0] if big[lab].any() else s
    if s.nv < 8:
        return None
    lo, hi = s.co.min(0), s.co.max(0)
    size = max(float(np.linalg.norm(hi - lo)), 1e-9)
    places, near = _boxes(s, size / CELLS)
    if len(places) < 8:
        return None
    middle = s.co.mean(0)
    core = int(np.argmin(np.linalg.norm(places - middle, axis=1)))
    dist, back = _spread(near, core)
    reach = np.array(dist)
    if (reach < INF).mean() < 0.5:
        return None
    # the far ends, each the farthest from the core and from those before it
    tips, left = [], reach.copy()
    left[left == INF] = 0.0
    for _ in range(6):
        t = int(np.argmax(left))
        if left[t] < 0.33 * reach[reach < INF].max():
            break
        tips.append(t)
        left = np.minimum(left, _spread(near, t)[0])
    view = m.view
    height = max(float(hi[2] - lo[2]), 1e-9)
    rise = (places[:, 2] - lo[2]) / height
    side = (places - middle) @ view.side

    def along(tip, share):
        """Place on the surface that share of the way from a tip to the core"""
        way = [tip]
        while back[way[-1]] >= 0:
            way.append(back[way[-1]])
        return m.near(places[way[round(share * (len(way) - 1))]])

    head = max((t for t in tips if rise[t] > 0.72), key=lambda t: places[t, 2] - 0.5 * abs(side[t]), default=None)
    rest = [t for t in tips if t != head]
    feet = sorted((t for t in rest if rise[t] < 0.22), key=lambda t: places[t, 2])[:2]
    hands = [t for t in rest if t not in feet and 0.25 <= rise[t] <= 0.95]
    hands = sorted(hands, key=lambda t: -abs(side[t]))[:2]
    if len(hands) == 2 and side[hands[0]] * side[hands[1]] > 0:
        hands = hands[:1]
    if head is None or not feet or len(feet) + len(hands) < 2:
        m.add('PART', m.near(places[core]))
        for t in tips[:4]:
            m.add('PART', along(t, 0.15))
        return f"{len(m.guides)} parts (shape has no clear head and limbs)"

    def ahead(share):
        hit = m.ahead(float(middle @ view.side), lo[2] + share * height)
        return hit if hit[0] is not None else m.near(middle + [0, 0, lo[2] + share * height - middle[2]])

    found = m.faces[1]
    top = rise[head]
    m.add('HEAD', m.ahead(found[0].side, found[0].up) if found and found[0].score > 0.9 else ahead(top - 0.07))
    m.add('TORSO', ahead(0.66 * top))
    m.add('BOTTOM', ahead(0.46 * top))
    for kind, end, ends, share in (('ARMS', 'HANDS', hands, 0.42), ('LEGS', 'FEET', feet, 0.68)):
        for t in ends:
            m.add(end, along(t, 0.03))
            m.add(kind, along(t, share))

    def count(ends, name):
        return f"{len(ends)} {name}{'s' if len(ends) != 1 else ''}"

    return f"character: head, torso, bottom, {count(hands, 'arm')}, {count(feet, 'leg')}"


def _base(s):
    """Faces of the base a figure stands on: the bottom slab that is clearly wider, both ways, than the slice right
    above it. Two bare feet are about as far apart as the ankles."""
    none = np.zeros(s.nf, bool)
    z = s.co[:, 2]
    low, height = float(z.min()), float(np.ptp(z))
    if s.nf < 50 or height <= 1e-9:
        return none
    best = 0.3, None
    for k in range(1, 29):
        h = low + 0.15 * height * k / 28
        below, above = (z >= h - 0.03 * height) & (z <= h), (z > h) & (z <= h + 0.03 * height)
        if below.sum() < 3 or above.sum() < 3:
            continue
        b, a = np.ptp(s.co[below, :2], 0), np.ptp(s.co[above, :2], 0)
        if b.min() > 1e-9 and (a < 0.75 * b).all() and a.prod() / b.prod() < best[0]:
            best = a.prod() / b.prod(), h
    if best[1] is None:
        return none
    under = np.ones(s.nf, bool)
    under[s.lf[z[s.lv] > best[1] + 0.01 * height]] = False
    if not under.any():
        return none
    part = s.labels(~under[s.ef].all(1))
    fs = np.flatnonzero(under)
    out = under & (part == part[fs[np.argmin(s.center[fs, 2])]])
    return out if s.farea[out].sum() <= 0.45 * s.total else none


def _boxes(s, cell):
    """The surface as a coarse graph: (middle of the vertices in every small box, [[(next box, distance)]])"""
    keys = np.floor(s.co / cell).astype(np.int64)
    _names, of = np.unique(keys, axis=0, return_inverse=True)
    of = of.reshape(-1)
    places = np.stack([np.bincount(of, s.co[:, k]) for k in range(3)], 1) / np.bincount(of)[:, None]
    pairs = np.unique(np.sort(of[s.ev], 1), axis=0)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    near = [[] for _ in places]
    for (i, j), d in zip(pairs.tolist(), np.linalg.norm(places[pairs[:, 0]] - places[pairs[:, 1]], axis=1).tolist()):
        near[i].append((j, d))
        near[j].append((i, d))
    _link(near, places)
    return places, near


def _link(near, places):
    """Links loose parts (separate arms, a head on a neck) over their closest gaps, like a skeleton."""
    tree = KDTree(len(places))
    for i, p in enumerate(places):
        tree.insert(p, i)
    tree.balance()
    for _ in range(12):
        links = np.array([(i, j) for i, js in enumerate(near) for j, _d in js] or [(0, 0)])
        of = components(len(places), *links.T)
        names, size = np.unique(of, return_counts=True)
        if len(names) < 2:
            return
        best = {}
        for q, n in zip(names.tolist(), size.tolist()):
            if q == names[np.argmax(size)]:
                continue
            for i in np.flatnonzero(of == q)[:: max(1, n // 300)].tolist():
                for _p, j, d in tree.find_n(places[i], n + 1):
                    if of[j] != q:
                        if q not in best or d < best[q][0]:
                            best[q] = d, i, j
                        break
        if not best:
            return
        for d, i, j in best.values():
            near[i].append((j, d))
            near[j].append((i, d))


def _spread(near, start):
    """(distance of every box from ``start``, the box it is reached from or -1)"""
    dist, back = [INF] * len(near), [-1] * len(near)
    dist[start] = 0.0
    heap = [(0.0, start)]
    while heap:
        d, i = heapq.heappop(heap)
        if d > dist[i]:
            continue
        for j, w in near[i]:
            if d + w < dist[j]:
                dist[j], back[j] = d + w, i
                heapq.heappush(heap, (d + w, j))
    return dist, back
