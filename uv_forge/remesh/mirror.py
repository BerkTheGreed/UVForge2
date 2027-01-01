"""Symmetric parts of an object: one half is remeshed, the other one is its image. Where the two sides differ by a
fraction of a quad the image is moved onto the real one."""

import math
from collections import namedtuple

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

from ..uv.surface import components, corner_order, from_mesh, pair_key, read
from .engine import Lines, Mesh, search

NEAR = 1.5e-3  # largest distance between a point and its image in sizes of the object
SPOTS = 3000  # taken at random from the faces besides corners and middles
POINTS = 40_000  # compared at most
FIRST = 2000  # of them that rule most parts out
ALIKE = 0.35  # quads that 99 % of a part may lie off its image to be laid out as one half
APART = 1.0  # quads that all of it may
LEAST = 60  # quads of a part from which on that pays
CORNER = 0.7  # cosine of the turn from which on a line has a corner
FLAW = 6.0  # quads around a hole that may be on one side only, a face is missing there


Plane = namedtuple("Plane", "axis mid parts partner fit", defaults=(False,))


def planes(s, marks, part):
    """The planes through the origin or the middle that parts of a surface and the marks on its edges (a mask) are
    symmetric about: [:class:`Plane`], axis, mid: where it lies, parts: mask of the parts, partner: part the image of
    every part lies on, fit: the two sides only match roughly. part: number of the part of every face"""
    low, high = s.co.min(0), s.co.max(0)
    near = NEAR * float(np.linalg.norm(high - low))
    points, own = _spots(s, part)
    n = int(part.max()) + 1
    area = np.bincount(part, s.farea, n)
    lines = _Lines(s, marks, part, 4 * near) if marks.any() else None
    out = []
    for axis in range(3):
        if high[axis] - low[axis] <= 2 * near:
            continue
        best = None
        for mid in dict.fromkeys((0.0, float(low[axis] + high[axis]) / 2)):
            ok = np.ones(n, bool)
            hits = np.full(len(points), -1)
            for some in (slice(FIRST), slice(FIRST, None)):
                at = np.arange(len(points))[some]
                at = at[ok[own[at]]]
                image = points[at]
                image[:, axis] = 2 * mid - image[:, axis]
                found = [s.tree.find_nearest(p, near)[2] for p in image.tolist()]
                hits[at] = [-1 if f is None else part[s.tri_f[f]] for f in found]
                ok[own[at[hits[at] < 0]]] = False
            if lines:
                ok &= lines.alike(axis, mid)
            partner = np.full(n, -1)
            good = np.flatnonzero(hits >= 0)
            pair, many = np.unique(pair_key(own[good], hits[good], n), return_counts=True)
            order = np.argsort(many, kind="stable")
            partner[pair[order] // n] = pair[order] % n
            if best is None or area[ok].sum() > 1.01 * area[best.parts].sum():
                best = Plane(axis, mid, ok, partner)
        out.append(best)
    # what belongs together is symmetric about the same planes
    while True:
        before = [plane.parts.copy() for plane in out]
        for plane in out:
            for other in out:
                other.parts[:] &= ~plane.parts | other.parts[plane.partner]
        if all((a == plane.parts).all() for a, plane in zip(before, out)):
            return [plane for plane in out if plane.parts.any()]


def rough(s, lines, part, size, known):
    """The same for the parts without one of the ``known`` planes whose sides differ by less than a quad. lines: mask of
    the edges both sides must have, size: length of the quads at every vertex"""
    n = int(part.max()) + 1
    many = np.bincount(part[s.tri_f], s.tri_area / size[s.tri].mean(1) ** 2, n)
    free = many > LEAST
    for plane in known:
        free &= ~plane.parts
    found = {}
    for q in np.flatnonzero(free).tolist():
        r, vi, ei = s.sub(part == q)
        at = _nearly(r, lines[ei], size[vi])
        if at:
            found.setdefault(at, []).append(q)
    return [Plane(axis, mid, np.isin(np.arange(n), parts), np.arange(n), True) for (axis, mid), parts in found.items()]


def _nearly(s, lines, size):
    """(axis, position) of the plane a surface nearly mirrors itself in, None without one"""
    rng = np.random.RandomState(1)
    t = rng.choice(len(s.tri), SPOTS, p=s.tri_area / s.tri_area.sum())
    a, b = np.sort(rng.random_sample((2, SPOTS)), 0)[..., None]
    p = s.co[s.tri[t]]
    points, long = p[:, 0] * a + p[:, 1] * (b - a) + p[:, 2] * (1 - b), size[s.tri[t]].mean(1)
    find = s.tree.find_nearest

    def off(axis, mid, some):
        """Distance of the images of some points from the surface in quads, how far the plane should move"""
        image = points[some]
        image[:, axis] = 2 * mid - image[:, axis]
        hits = [find(x) for x in image.tolist()]
        way, normal = np.array([h[0] for h in hits]) - image, np.array([h[1] for h in hits])
        along = normal[:, axis]
        move = float((way * normal).sum(1) @ along) / max(2 * float(along @ along), 1e-30)
        return np.linalg.norm(way, axis=1) / long[some], move

    best = None
    for axis in range(3):
        x = s.co[:, axis]
        middle = 0.5 * float(x.min() + x.max())
        if np.ptp(x) < 2 * float(np.median(size)):
            continue
        for mid in dict.fromkeys((0.0, middle)):
            if abs(mid - middle) > 0.05 * np.ptp(x):
                continue
            for _ in range(4 if mid else 0):
                mid += off(axis, mid, slice(300))[1]
            if np.quantile(off(axis, mid, slice(300))[0], 0.9) > ALIKE:
                continue
            far = off(axis, mid, slice(None))[0]
            worst = float(np.quantile(far, 0.99))
            # a plane through the origin was meant
            if worst < ALIKE and far.max() < APART and (best is None or worst < 0.9 * best[0] - 0.01):
                best = worst, axis, mid
    if best is None:
        return None
    _worst, axis, mid = best
    es = np.flatnonzero(lines)
    if len(es) and _alone(s, es, size, axis, mid).mean() > 0.03:
        return None
    es, rim, alone = _rims(s, size, axis, mid)
    long = np.bincount(rim, s.el[es] / size[s.ev[es]].mean(1), len(alone))
    return None if (long[alone] > FLAW).any() else (axis, mid)


def _alone(s, es, size, axis, mid):
    """Which of some edges have an image that lies on none of them"""
    ends = s.co[s.ev[es]]
    p, long = ends.mean(1), size[s.ev[es]].mean(1)
    p[:, axis] = 2 * mid - p[:, axis]
    return Lines(ends, 0.3 * long).nearest(p)[1] > 0.6 * long


def _rims(s, size, axis, mid):
    """(edges on rims, number of the rim of each, which rims have no image)"""
    es = np.flatnonzero(s.border)
    if not len(es):
        return es, es, np.zeros(0, bool)
    rim = np.unique(components(s.nv, *s.ev[es].T)[s.ev[es, 0]], return_inverse=True)[1]
    return es, rim, np.bincount(rim, _alone(s, es, size, axis, mid)) > 0.1 * np.bincount(rim)


def _spots(s, part):
    """Points all over a surface in random order and the part each belongs to"""
    rng = np.random.RandomState(1)
    a, b = np.sort(rng.random_sample((2, SPOTS)), 0)[..., None]
    t = rng.choice(len(s.tri), SPOTS, p=s.tri_area / s.tri_area.sum())
    p = s.co[s.tri[t]]
    of = np.zeros(s.nv, int)
    of[s.tri] = part[s.tri_f][:, None]
    used = np.unique(s.tri)
    points = np.concatenate([p[:, 0] * a + p[:, 1] * (b - a) + p[:, 2] * (1 - b), s.co[used], s.co[s.tri].mean(1)])
    own = np.concatenate([part[s.tri_f[t]], of[used], part[s.tri_f]])
    order = rng.permutation(len(points))[:POINTS]
    return points[order], own[order]


class _Lines:
    """Marked edges: are they symmetric?"""

    def __init__(self, s, marks, part, near):
        self.p = np.concatenate([s.co[s.ev[marks, 0]], s.co[s.ev[marks, 1]], s.co[s.ev[marks]].mean(1)])
        self.own, self.n, self.near = np.tile(part[s.ef[marks, 0]], 3), int(part.max()) + 1, near
        self.tree = search(self.p)

    def alike(self, axis, mid):
        """Mask of the parts whose lines have an image"""
        p = self.p.copy()
        p[:, axis] = 2 * mid - p[:, axis]
        good = np.array([self.tree.find(x)[2] < self.near for x in p.tolist()])
        return np.bincount(self.own, good, self.n) >= 0.98 * np.bincount(self.own, minlength=self.n)


def units(count, found):
    """Number of the unit every one of ``count`` parts belongs to: those that are images of each other are one"""
    a = [np.flatnonzero(plane.parts) for plane in found]
    b = [plane.partner[i] for i, plane in zip(a, found)]
    none = np.zeros(0, int)
    return np.unique(components(count, np.concatenate([none, *a]), np.concatenate([none, *b])), return_inverse=True)[1]


def half(s, keep, values, plane):
    """(what lies above the plane as a surface, its edges to keep, its values). None when nothing does. values: a row
    for every vertex, the first one is the length of the quads. Holes only this side of a rough plane has are closed"""
    axis, mid = plane.axis, plane.mid
    flaws = np.zeros(s.ne, bool)
    if plane.fit:
        es, rim, alone = _rims(s, values[:, 0], axis, mid)
        flaws[es[alone[rim]]] = True
    me = write(s, keep=keep, flaws=flaws)
    names = [f"value{i}" for i in range(values.shape[1])]
    for name, x in zip(names, values.T):
        me.attributes.new(name, 'FLOAT', 'POINT').data.foreach_set("value", x.astype(np.float32))
    try:
        long = math.sqrt(s.total)
        at, normal = [0.0] * 3, [0.0] * 3
        at[axis], normal[axis] = mid, 1.0
        bm = bmesh.new()
        bm.from_mesh(me)
        _snapped(bm, axis, mid, 2e-3 * long)
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-6 * long, plane_co=at,
                               plane_no=normal, clear_inner=True, use_snap_center=True)
        flat = [f for f in bm.faces if all(abs(v.co[axis] - mid) < 1e-6 * long for v in f.verts)]
        bmesh.ops.delete(bm, geom=flat, context='FACES')
        if flaws.any():
            layer = bm.edges.layers.bool["flaws"]
            rims = [e for e in bm.edges if e[layer] and e.is_boundary]
            for f in bmesh.ops.holes_fill(bm, edges=rims, sides=0)["faces"]:
                if not all(e.is_contiguous for e in f.edges):
                    f.normal_flip()
        bm.to_mesh(me)
        bm.free()
        if not len(me.polygons):
            return None
        r = from_mesh(me, Matrix())
        values = np.stack([read(me.attributes[name].data, "value", 1, float)[r.vi] for name in names], 1)
        return r, read(me.attributes["keep"].data, "value", 1, bool)[r.ei], values
    finally:
        bpy.data.meshes.remove(me)


def _snapped(bm, axis, mid, near):
    """Puts the points next to a plane onto it. Edges that went from one side to the other become points"""
    way = {v: v.co[axis] - mid for v in bm.verts if abs(v.co[axis] - mid) < near}
    gone = []
    for e in {e for v in way for e in v.link_edges}:
        a, b = e.verts
        if a in way and b in way and abs(way[a] - way[b]) > 0.97 * e.calc_length():
            gone.append(e)
    for v in way:
        v.co[axis] = mid
    # the other sides of a triangle on such an edge become one
    for layer in bm.edges.layers.bool.values():
        for e in gone:
            for f in e.link_faces:
                sides = [x for x in f.edges if x is not e]
                if any(x[layer] for x in sides):
                    for x in sides:
                        x[layer] = True
    bmesh.ops.collapse(bm, edges=gone)


def write(s, **masks):
    """A new mesh with the shape of a surface and masks of its edges as attributes"""
    me = bpy.data.meshes.new("uv_forge")
    order = corner_order(s.ls, s.lt)
    me.vertices.add(s.nv)
    me.vertices.foreach_set("co", s.co.astype(np.float32).ravel())
    me.edges.add(s.ne)
    me.edges.foreach_set("vertices", s.ev.astype(np.int32).ravel())
    me.loops.add(len(order))
    me.loops.foreach_set("vertex_index", s.lv[order].astype(np.int32))
    me.loops.foreach_set("edge_index", s.le[order].astype(np.int32))
    me.polygons.add(s.nf)
    me.polygons.foreach_set("loop_start", (np.cumsum(s.lt) - s.lt).astype(np.int32))
    for name, mask in masks.items():
        me.attributes.new(name, 'BOOLEAN', 'EDGE').data.foreach_set("value", mask)
    me.update()
    return me


def whole(mesh, axis, mid, size):
    """A half joined with its image along the plane"""
    p = mesh.p.copy()
    n = len(p)
    sides = np.concatenate([np.roll(mesh.quads, -k, 1)[:, :2] for k in range(4)]
                           + [np.roll(mesh.tris, -k, 1)[:, :2] for k in range(3)])
    rim = ~np.isin(pair_key(sides[:, 1], sides[:, 0], n), pair_key(sides[:, 0], sides[:, 1], n))
    rim &= (np.abs(p[:, axis] - mid) < 1e-4 * size)[sides].all(1)
    on = np.zeros(n, bool)
    on[sides[rim].ravel()] = True
    p[on, axis] = mid
    image = np.where(on, np.arange(n), n + np.cumsum(~on) - 1)
    q = p[~on]
    q[:, axis] = 2 * mid - q[:, axis]
    # an edge in the plane is a rim no more
    lines = [x[~on[x].all(1)] for x in (mesh.edges, mesh.sharp)]
    more = mesh.more + [image[f][::-1].tolist() for f in mesh.more]
    return Mesh(np.concatenate([p, q]), *(np.concatenate([x, image[x][:, ::-1]]) for x in (mesh.quads, mesh.tris)),
                *(np.concatenate([x, image[x]]) for x in lines), more)


def fitted(mesh, first, s, lines):
    """The mesh with its points from ``first`` on, the images of the others, moved onto the surface s, those on lines
    onto its ``lines`` (mask of edges)"""
    p, n = mesh.p.copy(), len(mesh.p)
    f = mesh.quads
    near = s.tree.find_nearest
    move, held = np.zeros((n, 3)), np.arange(n) < first
    normal, long = _normals(p, f), _length(p, f)
    on = np.unique(mesh.edges)
    on = on[on >= first]
    if len(on) and lines.any():
        ours, theirs = _corners(p, np.unique(np.sort(mesh.edges, 1), axis=0)), _corners(s.co, s.ev[lines])
        reach = 0.6 * long[on]
        to, far = Lines(s.co[s.ev[lines]], 0.5 * float(np.median(reach))).nearest(p[on])
        if len(theirs):
            find = search(s.co[theirs]).find
            for i in np.flatnonzero(np.isin(on, ours)).tolist():
                at, _k, d = find(p[on[i]])
                if d < reach[i]:
                    to[i], far[i] = at, 0.0
        good = far < reach
        move[on[good]] = (to - p[on])[good]
        held[on[good]] = True
    # the others follow the lines smoothly
    a, b = f.ravel(), np.roll(f, -1, 1).ravel()
    a, b = np.concatenate([a, b]), np.concatenate([b, a])
    many = np.maximum(np.bincount(a, minlength=n), 1)
    for _ in range(12):
        mean = np.stack([np.bincount(a, move[b, k], n) for k in range(3)], 1) / many[:, None]
        move = np.where(held[:, None], move, mean)
    q = p + move
    for i in np.flatnonzero(~held).tolist():
        at, way, _f, d = near(q[i])
        if at is None or way.dot(normal[i]) < 0.3:
            # another side of a thin place is nearer
            reach = float(long[i])
            hit = [s.tree.ray_cast(q[i], normal[i] * k, reach) for k in (1, -1)]
            hit = [h for h in hit if h[0] is not None and h[1].dot(normal[i]) > 0.3]
            if not hit:
                continue
            at, _way, _f, d = min(hit, key=lambda h: h[3])
        if d < long[i]:
            q[i] = at
    # no quad may fold: its points go back half the way
    before = _turns(p, f, normal)
    for _ in range(4):
        bad = (_turns(q, f, normal) < 0.2 * before).any(1)
        if not bad.any():
            break
        back = np.unique(f[bad])
        q[back] = 0.5 * (q[back] + p[back])
    return Mesh(q, mesh.quads, mesh.tris, mesh.edges, mesh.sharp, mesh.more)


def _corners(p, edges):
    """Points where lines end, meet or turn"""
    a, b = np.concatenate([edges, edges[:, ::-1]]).T
    way = p[b] - p[a]
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-30)
    many = np.bincount(a, minlength=len(p))
    turn = np.stack([np.bincount(a, way[:, k], len(p)) for k in range(3)], 1)
    # two ways of length 1 that go straight on cancel each other
    straight = (turn**2).sum(1) < 2 - 2 * CORNER
    return np.flatnonzero((many > 0) & ((many != 2) | ~straight))


def _length(p, f):
    """Mean length of the edges at every point"""
    way = np.linalg.norm(p[np.roll(f, -1, 1)] - p[f], axis=2)
    way = 0.5 * (way + np.roll(way, 1, 1))
    return np.bincount(f.ravel(), way.ravel(), len(p)) / np.maximum(np.bincount(f.ravel(), minlength=len(p)), 1)


def _normals(p, f):
    cross = np.cross(p[f[:, 2]] - p[f[:, 0]], p[f[:, 3]] - p[f[:, 1]])
    out = np.stack([np.bincount(f.ravel(), np.repeat(cross[:, k], 4), len(p)) for k in range(3)], 1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)


def _turns(p, f, normal):
    """Area every corner of the quads spans, seen along the normals of the points"""
    a, b = p[np.roll(f, -1, 1)] - p[f], p[np.roll(f, 1, 1)] - p[f]
    return (np.cross(a, b) * normal[f]).sum(2)
