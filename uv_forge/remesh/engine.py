"""Lays quads over a surface that follow its edges and its shape."""

import math
from collections import namedtuple

import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from ..uv.surface import pair_key
from . import count, field, metric, param, tris
from .build import Quads
from .layout import Layout
from .relax import Relax

FINE = 0.62  # length of the triangles worked on in quads
MOST = 60000  # triangles worked on at most
TRIES = 6  # to hit the number of quads
ENOUGH = 1.05  # share of the wanted number that is close enough
COARSE = 0.7  # quads get at most 1 / this times longer to make up for what narrow places need
GONE = 0.15  # share of its length below which a line has vanished from the flat map
DUST = 1e-5  # parts smaller than this share of the largest coordinate are not worked on, their shape is rounding
WIRE = 1e-6  # nor those with less area than this share of their length squared
FINER = 0.75
FLAT = 0.87  # cosine of the angle up to which two quads on both sides of a line may become one
STRAY = 1.0  # quads a part without all its edges may lie off its shape
# a part that cannot be laid out is tried again with corners that fit together, then without the lines that vanish, then
# without the edges that many quads around the spots in its way, in the end with smaller quads and all edges first
LADDER = ("corners", "lines", 0.7, FINER, 0.7, 2.0, 6.0, math.inf)


# angle: the surface may turn over a quad in every part, far: it may lie off a quad there, adapt: 0 squares, 1 quads as
# long as the shape allows, exact: as many quads as squares of the wanted size would be
Wish = namedtuple("Wish", "angle far adapt exact")


class Mesh:
    """p: points, quads: four points each, tris: three points each, edges: pairs of points along the features, sharp:
    those along edges known to be sharp, more: lists of the points of faces with more corners"""

    def __init__(self, p, quads, tris_, edges, sharp=np.zeros((0, 2), int), more=()):
        self.p, self.quads, self.tris, self.edges, self.sharp, self.more = p, quads, tris_, edges, sharp, list(more)

    @classmethod
    def join(cls, meshes):
        start = np.cumsum([0] + [len(m.p) for m in meshes])

        def rows(name, n):
            return np.concatenate([np.zeros((0, n), int)] + [getattr(m, name) + a for m, a in zip(meshes, start)])

        p = np.concatenate([np.zeros((0, 3))] + [m.p for m in meshes])
        more = [[i + a for i in f] for m, a in zip(meshes, start.tolist()) for f in m.more]
        return cls(p, rows("quads", 4), rows("tris", 3), rows("edges", 2), rows("sharp", 2), more)

    def merged(self):
        """The mesh without points that only two quads share: they become one, unless the surface folds there"""
        f, p = self.quads, self.p
        held = np.zeros(len(p), bool)
        held[self.tris] = held[self.sharp] = True
        held[[i for f_ in self.more for i in f_]] = True
        line = np.zeros(len(p), bool)
        line[self.edges] = True
        while len(f):
            v, after, before = f.ravel(), np.roll(f, -1, 1).ravel(), np.roll(f, 1, 1).ravel()
            c = np.flatnonzero((np.bincount(v)[v] == 2) & ~held[v])
            a, b = c[np.argsort(v[c], kind="stable")].reshape(-1, 2).T
            k = (after[a] == before[b]) & (before[a] == after[b])
            normal = np.cross(p[f[:, 2]] - p[f[:, 0]], p[f[:, 3]] - p[f[:, 1]])
            x, y = normal[a // 4], normal[b // 4]
            k &= ~line[v[a]] | ((x * y).sum(1) > FLAT * np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
            far = v[b // 4 * 4 + (b + 2) % 4]
            k &= (f[a // 4] != far[:, None]).all(1)
            a, b, far = a[k], b[k], far[k]
            # every quad once in a round
            i, first = np.arange(len(a)), np.full(len(f), len(a))
            np.minimum.at(first, np.concatenate([a // 4, b // 4]), np.tile(i, 2))
            k = (first[a // 4] == i) & (first[b // 4] == i)
            if not k.any():
                break
            f = f.copy()
            f[a[k] // 4, a[k] % 4] = far[k]
            f = np.delete(f, b[k] // 4, 0)
        if len(f) == len(self.quads):
            return self
        left = held.copy()
        left[f] = True
        new = np.cumsum(left) - 1
        lines = [new[e[left[e].all(1)]] for e in (self.edges, self.sharp)]
        return Mesh(p[left], new[f], new[self.tris], *lines, [new[x].tolist() for x in self.more])

    @property
    def faces(self):
        """All faces as lists of points"""
        return self.quads.tolist() + self.tris.tolist() + self.more


def remesh(s, size, hard, part, wish, tree=None, step=None):
    """(:class:`Mesh`, mask of the faces it does not cover) for a surface. size: wanted length of the quads at every
    vertex, hard: mask of the edges to keep, part: number of the part of every vertex in the :class:`Wish`, tree:
    search tree of what the points lie on in the end when it is not the surface, step: told the share that is done. A
    part that cannot be laid out gives up as few edges as possible, in the end it is left out"""
    step = step or (lambda share: None)
    left = _real(s, s.labels(np.zeros(s.ne, bool)))
    flat = ~left
    keep = hard | s.border
    done = []
    spots = gone = None
    whole, finer = keep, False
    for rung in (None, *LADDER) if left.any() else ():
        if rung == FINER:
            size, keep, finer = size * rung, whole, True
        elif rung not in (None, "corners"):
            near = np.flatnonzero(left[s.ef].any(1) & keep & ~s.border)
            if rung == "lines":
                near = np.intersect1d(near, gone)
            elif len(near) and len(spots) and rung < math.inf:
                find = search(spots).find
                ends = s.co[s.ev[near]]
                far = np.array([min(find(x)[2] for x in (a, b, (np.array(a) + b) / 2)) for a, b in ends.tolist()])
                near = near[far < rung * size[s.ev[near]].mean(1)]
            if not len(near):
                continue
            keep = keep.copy()
            keep[near] = False
            if rung == "lines":
                whole = keep
        r, vi, ei = s.sub(left)
        strict = not finer and rung not in (None, "corners", "lines")
        found = _solve(r, size[vi], keep[ei], part[vi], wish, tree or s.tree, step, rung, strict)
        if not found:
            continue
        mesh, ok, spots, gone = found
        gone = ei[gone]
        done.append(mesh)
        left[np.flatnonzero(left)[ok]] = False
        if not left.any():
            break
    return Mesh.join(done), left | flat


def _real(s, part):
    """Mask of the faces in parts that have a shape: neither dust nor as thin as a line"""
    n = int(part.max()) + 1
    low, high = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    of, p = np.repeat(part[s.tri_f], 3), s.co[s.tri.ravel()]
    np.minimum.at(low, of, p)
    np.maximum.at(high, of, p)
    size = np.linalg.norm(high - low, axis=1)
    return ((size > DUST * np.abs(s.co).max()) & (np.bincount(part, s.farea, n) > WIRE * size**2))[part]


def search(points):
    """Search tree of points"""
    tree = KDTree(len(points))
    for i, x in enumerate(points.tolist()):
        tree.insert(x, i)
    tree.balance()
    return tree


class Lines:
    """Search tree of lines. ends: the two ends of every one, gap: how far the places on them that are compared lie
    apart, for all or for every line"""

    def __init__(self, ends, gap):
        self.a, self.way = ends[:, 0], ends[:, 1] - ends[:, 0]
        many = np.minimum(np.ceil(np.linalg.norm(self.way, axis=1) / gap), 200).astype(int) + 1
        self.of = np.repeat(np.arange(len(many)), many)
        x = (np.arange(len(self.of)) - np.repeat(np.cumsum(many) - many, many)) / np.maximum(many - 1, 1)[self.of]
        self.tree = search(self.a[self.of] + self.way[self.of] * x[:, None])

    def nearest(self, points):
        """(the nearest points on the lines, distances from them)"""
        k = self.of[np.array([self.tree.find(x)[1] for x in points.tolist()], int)]
        d, way = points - self.a[k], self.way[k]
        d -= np.clip((d * way).sum(1) / np.maximum((way**2).sum(1), 1e-300), 0, 1)[:, None] * way
        return points - d, np.linalg.norm(d, axis=1)


def own(s, faces, sharp):
    """The faces of the surface as they are with sharp edges (a mask)"""
    r, _vi, ei = s.sub(faces)
    four, three = (r.lv[r.ls[r.lt == n][:, None] + np.arange(n)] for n in (4, 3))
    more = [r.lv[a : a + n].tolist() for a, n in zip(r.ls.tolist(), r.lt.tolist()) if n > 4]
    return Mesh(r.co, four, three, np.zeros((0, 2), int), r.ev[sharp[ei]], more)


def _solve(s, size, hard, part, wish, tree, step, rung=None, strict=False):
    """Quads of about the given size over a surface: (:class:`Mesh`, mask of the faces it covers, spots in the way of
    the others, edges that vanish). rung: step of the ladder, nothing comes back when it changes nothing. strict: parts
    that stray from their shape do not count"""
    wanted = float((s.tri_area / size[s.tri].mean(1) ** 2).sum())
    own = s.labels(np.zeros(s.ne, bool))
    m = tris.refine(tris.of_surface(s, hard, size, own), max(FINE, math.sqrt(wanted / (0.433 * MOST))), s.tree)
    nothing = Mesh.join([]), np.zeros(s.nf, bool), np.zeros((0, 3)), np.zeros(0, int)
    if not m.nf:
        return nothing
    step(0.25)
    find = s.tree.find_nearest
    hits = [find(x) for x in m.p[m.f].mean(1).tolist()]
    near = s.tri_f[np.array([x[2] for x in hits])]
    seen = np.array([x[0] for x in hits]), np.array([x[1] for x in hits]), 0.5 * np.linalg.norm(m.normals(), axis=1)
    of = np.zeros(s.nf, int)
    of[own] = part[s.lv[s.ls]]
    of = of[m.of]
    fr, goal, pull = metric.measured(m, m.size, wish.angle[of], wish.far[of], wish.adapt,
                                     wanted if wish.exact else None, 1.52 * np.sqrt(s.farea[near]))
    wanted = float(fr.area.sum())
    cross = field.solve(fr, goal, pull, rung is not None)
    if rung == "corners" and not cross.mended:
        return None
    step(0.35)
    u = param.scales(fr, cross)
    flat = param.Flat(fr, cross, np.exp(-u[m.f].mean(1)))
    step(0.6)
    layout = Layout(flat)
    if not layout.sides:
        return nothing
    quads = _count(layout, wanted)
    step(0.8)
    quads.place()
    if not len(quads.f):
        return nothing
    p = _relax(quads, layout, tree, seen)
    step(0.95)
    piece = tris.pieces(m)
    good, spots = _check(quads, layout, piece)
    source = np.zeros(len(good), int)  # part of the surface every piece of the working mesh comes from
    source[piece] = m.of[m.f[:, 0]]
    of = piece[_faces(layout)[quads.piece]]
    if strict:
        good &= [not ok or _near(s, own == part, size, p, quads.f[of == i])
                 for i, (ok, part) in enumerate(zip(good, source))]
    f = quads.f[good[of]]
    used, f = np.unique(f, return_inverse=True)
    number = np.full(len(p), -1)
    number[used] = np.arange(len(used))
    edges = number[quads.edges]
    mesh = Mesh(p[used], f.reshape(-1, 4), np.zeros((0, 3), int), edges[(edges >= 0).all(1)])
    return mesh, np.isin(own, source[good]), spots, _gone(s, np.flatnonzero(hard), fr, flat)


def _near(s, faces, size, p, quads):
    """Do the quads stay close to these faces of the surface?"""
    find = BVHTree.FromPolygons(p.tolist(), quads.tolist()).find_nearest
    v = np.unique(s.tri[faces[s.tri_f]])
    return all(find(x)[3] < STRAY * far for x, far in zip(s.co[v].tolist(), size[v].tolist()))


def _gone(s, hard, fr, flat):
    """Edges among hard that have next to no length in the flat map"""
    m = fr.m
    h = np.flatnonzero(m.sharp)
    thin = np.abs(flat.w[h]) < GONE * fr.long[h]
    if not thin.any():
        return np.zeros(0, int)
    a, b = m.p[m.a[h]], m.p[m.b[h]]
    tree = search(np.concatenate([a + t * (b - a) for t in (0.1, 0.3, 0.5, 0.7, 0.9)]))
    middle = s.co[s.ev[hard]].mean(1)
    return hard[[thin[tree.find(x)[1] % len(h)] for x in middle.tolist()]]


def _face(layout, half):
    """A face of the working mesh the half arc runs along"""
    kind, i, _a, _b = layout.arcs[half >> 1]
    return layout.trails[i][0][0] if kind == 't' else layout.chains[i][0][0] // 3


def _faces(layout):
    """A face of the working mesh in the part of every rectangle"""
    return np.array([_face(layout, sides[0][0]) for sides in layout.sides], int)


def _count(layout, wanted):
    """The quads for the wanted number: the lengths shrink until what the layout needs at least fits in"""
    counter = count.Counter(layout)
    length = layout.lengths()
    scale, best = 1.0, None
    for _ in range(TRIES):
        n = counter.solve(length * scale)
        total = sum(sum(n[h >> 1] for h in a) * sum(n[h >> 1] for h in b) for a, b, _c, _d in layout.sides)
        off = abs(math.log(max(total, 1) / wanted))
        if best is None or off < best[0]:
            best = off, n, scale
        if total < ENOUGH * wanted and (scale == 1.0 or total > wanted / ENOUGH) or scale == COARSE:
            break
        scale = max(scale * min(math.sqrt(wanted / max(total, 1)), 1.5), COARSE)
    _off, n, scale = best
    for _ in range(TRIES):
        quads = Quads(layout, n, length * scale)
        more = quads.clashes()
        if not more:
            break
        n = counter.widen(n, more)
    return quads


def _relax(quads, layout, tree, seen):
    chains, at = [], quads.at.copy()
    for i, (_edges, _ways, verts, places) in enumerate(layout.chains):
        line = layout.m.p[verts]
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        chains.append((line, length))
        k = quads.on == i
        at[k] = np.interp(at[k], places, length)
    return Relax(quads.p, quads.f, quads.on, at, quads.rank, quads.held, chains, layout.rings, tree, seen).run()


def _check(quads, layout, piece):
    """(mask of the pieces of the working mesh the quads cover with the same shape: as many rims and handles, places of
    what went wrong in the others)"""
    m, flat = layout.m, layout.flat
    n = int(piece.max()) + 1
    good = np.ones(n, bool)
    spots = [m.p[m.f[flat.ratio < param.FLAT]].mean(1)]
    for loop in layout.broken:
        faces = np.array([_face(layout, h) for h, _turn in loop])
        good[piece[faces]] = False
        spots.append(m.p[m.f[faces]].mean(1))
    of = np.zeros(m.nv, int)
    of[m.f.ravel()] = np.repeat(piece, 3)
    used = np.bincount(m.a, minlength=m.nv) > 0
    faces, rims = np.bincount(piece, minlength=n), np.bincount(piece[np.flatnonzero(m.twin < 0) // 3], minlength=n)
    shape = np.bincount(of[used], minlength=n) - 0.5 * (faces + rims)
    # the same for the quads
    f = quads.f
    face = piece[_faces(layout)[quads.piece]]
    a, b, ne = f.ravel(), f[:, (1, 2, 3, 0)].ravel(), np.repeat(face, 4)
    key = pair_key(a, b, len(quads.p))
    _k, inv, many = np.unique(key, return_inverse=True, return_counts=True)
    twice = (many[inv] > 1) | (a == b)
    good[ne[twice]] = False
    spots.append(quads.p[a[twice]])
    rim = ~np.isin(pair_key(b, a, len(quads.p)), key)
    of = np.full(len(quads.p), -1)
    of[a] = ne
    count_ = np.bincount(face, minlength=n)
    open_ = np.bincount(ne[rim], minlength=n)
    ours = np.bincount(of[of >= 0], minlength=n) - count_ - 0.5 * open_
    good &= (np.abs(ours - shape) < 0.25) & ((open_ > 0) == (rims > 0)) & (count_ > 0)
    # two quads back to back have the same four corners
    good &= (count_ > 2) | (open_ > 0)
    return good, np.concatenate(spots)
