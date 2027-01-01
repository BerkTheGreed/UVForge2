"""How visible is every vertex to a player?

Rays go from every vertex towards typical camera directions: front and 3/4 views weigh most, sides and top less, back
and underside least. A ray that hits the model means the vertex is hidden from there (armpits, between the legs, under a
hat brim, inside a collar). The result, 0 = never seen .. 1 = in full view from the front, makes seams expensive where
they would show."""

import math

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

# Directions for a model that faces -Y
_VIEWS = (
    ((0.0, -1.0, 0.0), 1.00),  # front
    ((0.7071, -0.7071, 0.0), 0.90),
    ((-0.7071, -0.7071, 0.0), 0.90),
    ((0.0, -0.6, 0.8), 0.75),  # front, camera above
    ((0.6, -0.48, 0.64), 0.55),
    ((-0.6, -0.48, 0.64), 0.55),
    ((1.0, 0.0, 0.0), 0.60),  # sides
    ((-1.0, 0.0, 0.0), 0.60),
    ((0.0, 0.0, 1.0), 0.40),  # top
    ((0.0, -0.8, -0.6), 0.30),  # front, camera below
    ((0.7071, 0.7071, 0.0), 0.22),
    ((-0.7071, 0.7071, 0.0), 0.22),
    ((0.0, 0.6, 0.8), 0.18),  # back, camera above
    ((0.0, 1.0, 0.0), 0.10),  # back
    ((0.0, 0.0, -1.0), 0.03),  # underside
)

FRONT = {'-Y': (0.0, -1.0, 0.0), '+Y': (0.0, 1.0, 0.0), '-X': (-1.0, 0.0, 0.0), '+X': (1.0, 0.0, 0.0)}

# Props and vehicles are seen from every side: all level and upper directions count nearly the same, those from behind a
# bit less to have a place for seams, from below counts little
_ALL_AROUND = [((0.0, 0.0, 1.0), 0.9), ((0.0, 0.0, -1.0), 0.05)]
for _k in range(8):
    _c, _s = math.cos(_k * math.pi / 4), math.sin(_k * math.pi / 4)
    _w = 0.9 - 0.1 * _s
    _ALL_AROUND += [
        ((_c, _s, 0.0), _w), ((0.7 * _c, 0.7 * _s, 0.7), 0.9 * _w), ((0.7 * _c, 0.7 * _s, -0.7), 0.25 * _w)
    ]


def views(front='-Y'):
    """(unit directions, weights) of the cameras. front: a key of :data:`FRONT` or 'ALL'"""
    d, w = (np.array(a) for a in zip(*(_ALL_AROUND if front == 'ALL' else _VIEWS)))
    if front != 'ALL':
        x, y, _z = FRONT[front]
        d = d @ [[-y, x, 0.0], [-x, -y, 0.0], [0.0, 0.0, 1.0]]
    return d / np.linalg.norm(d, axis=1)[:, None], w


def compute(meshes, front='-Y'):
    """[visibility of every vertex] of meshes that hide each other.
    meshes: [(places, unit normals, vertices of every edge, vertices of every triangle)]"""
    size = np.array([len(m[0]) for m in meshes])
    first = np.cumsum(size) - size
    p, n = (np.concatenate([m[k] for m in meshes]) for k in (0, 1))
    edges, tris = (np.concatenate([m[k] + o for m, o in zip(meshes, first)]) for k in (2, 3))
    tree = BVHTree.FromPolygons(p.tolist(), tris.tolist(), all_triangles=True)
    d, w = views(front)
    # the best seen of all orientations sets the mark for 1
    best = (np.maximum(d @ d.T, 0) @ w).max()
    off = 2e-4 * max(float(np.linalg.norm(p.max(0) - p.min(0))), 1e-6)
    start = [Vector(q) for q in (p + off * n).tolist()]
    rays = [Vector(q) for q in d.tolist()]
    cos = n @ d.T
    v, k = np.nonzero(cos > 0.05)
    cast = tree.ray_cast
    clear = np.fromiter((cast(start[i], rays[j])[0] is None for i, j in zip(v.tolist(), k.tolist())), bool, len(v))
    seen = np.bincount(v, clear * w[k] * cos[v, k], len(p)) / best
    seen = np.where(np.abs(n).sum(1) > 0, np.minimum(seen, 1.0), 0.5)
    a, b = np.concatenate([edges, edges[:, ::-1]]).T
    count = np.bincount(a, minlength=len(p))
    for _ in range(2):  # evens out what single rays got wrong
        near = np.bincount(a, seen[b], len(p)) / np.maximum(count, 1)
        seen = np.where(count > 0, 0.5 * (seen + near), seen)
    return np.split(seen, first[1:])
