"""Moves the points of quads until their faces lie on a shape as well as they can: onto its ridges, into its folds and a
little outside where it bulges, so that nothing gets thinner."""

import numpy as np
from mathutils.bvhtree import BVHTree

ROUNDS = 3  # times the places the quads should touch are looked up
STEPS = 12  # of the solver in each of them
HOLD = 0.03  # pull towards the place a point has already
FAR = 0.35  # way a point may go in a round at most in edges


def fit(p, f, free, places, normals, weights):
    """Places for the points p of the quads f. free: numbers of those that may move. places, normals, weights: points
    all over the shape, its normals there and how much surface they stand for"""
    p = p.copy()
    move = np.zeros(len(p), bool)
    move[free] = True
    move = move[:, None]
    for _ in range(ROUNDS):
        corner, share, good = _over(p, f, places, normals)
        n, w = normals[good], weights[good]
        corner, share = corner[good], share[good]
        off = ((places[good] - (p[corner] * share[..., None]).sum(1)) * n).sum(1)
        d = _solve(corner.ravel(), share, n, w, off, move, len(p))
        size = _edges(p, f)
        long = np.linalg.norm(d, axis=1)
        p += d * np.minimum(1.0, FAR * size / np.maximum(long, 1e-300))[:, None]
    return p


def _edges(p, f):
    """Mean length of the edges around every point"""
    long = np.linalg.norm(p[np.roll(f, -1, 1)] - p[f], axis=2)
    both = (long + np.roll(long, 1, 1)).ravel()
    return np.bincount(f.ravel(), both, len(p)) / np.maximum(2 * np.bincount(f.ravel(), minlength=len(p)), 1)


def _over(p, f, places, normals):
    """(corners of the quad next to every place, their shares, mask of the places whose quad looks the same way)"""
    tree = BVHTree.FromPolygons(p.tolist(), f.tolist())
    find, near = tree.find_nearest, tree.find_nearest_range
    hit = np.full(len(places), -1)
    for i, (x, n) in enumerate(zip(places.tolist(), normals.tolist())):
        _q, k, j, d = find(x)
        if k[0] * n[0] + k[1] * n[1] + k[2] * n[2] < 0.3:
            # the other side of something thin or around a corner
            hits = [h for h in near(x, 3 * d + 1e-9) if h[1][0] * n[0] + h[1][1] * n[1] + h[1][2] * n[2] > 0.3]
            j = min(hits, key=lambda h: h[3])[2] if hits else -1
        hit[i] = j
    corner = f[hit]
    q = p[corner]
    a, b, c = q[:, 1] - q[:, 0], q[:, 3] - q[:, 0], q[:, 0] - q[:, 1] + q[:, 2] - q[:, 3]
    r = places - q[:, 0]
    u = np.full(len(q), 0.5)
    v = u.copy()
    for _ in range(4):
        du, dv = a + v[:, None] * c, b + u[:, None] * c
        off = r - u[:, None] * a - v[:, None] * b - (u * v)[:, None] * c
        xx, xy, yy = (du * du).sum(1), (du * dv).sum(1), (dv * dv).sum(1)
        x, y = (off * du).sum(1), (off * dv).sum(1)
        det = np.maximum(xx * yy - xy * xy, 1e-6 * (xx + yy) ** 2 + 1e-300)
        u = np.clip(u + (yy * x - xy * y) / det, 0, 1)
        v = np.clip(v + (xx * y - xy * x) / det, 0, 1)
    return corner, np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], 1), hit >= 0


def _solve(corner, share, n, w, off, move, count):
    """Moves of the points that bring the places to their distance off along n"""
    rows = share[..., None] * n[:, None]  # share of every corner in the distance along x, y and z
    flat = rows.reshape(-1, 3)
    heavy = np.repeat(w, 4)

    def back(x):
        x = np.repeat(x * w, 4)
        return np.stack([np.bincount(corner, flat[:, k] * x, count) for k in range(3)], 1) * move

    def forth(d):
        return (d[corner] * flat).sum(1).reshape(-1, 4).sum(1)

    room = np.bincount(corner, share.ravel() ** 2 * heavy, count)
    hold = (HOLD * room + 1e-12 * max(room.max(), 1e-300))[:, None]
    pairs = [flat[:, i] * flat[:, j] * heavy for i in range(3) for j in range(3)]
    block = np.stack([np.bincount(corner, x, count) for x in pairs], 1)
    block = block.reshape(-1, 3, 3) + hold[:, None] * np.eye(3)
    inverse = np.linalg.inv(block)
    x = np.zeros((count, 3))
    r = back(off)
    z = np.einsum("nij,nj->ni", inverse, r) * move
    q, rz = z, float((r * z).sum())
    for _ in range(STEPS if rz > 0 else 0):
        a = back(forth(q)) + hold * q
        step = rz / max(float((q * a).sum()), 1e-300)
        x += step * q
        r = r - step * a
        z = np.einsum("nij,nj->ni", inverse, r) * move
        old, rz = rz, float((r * z).sum())
        q = z + rz / max(old, 1e-300) * q
    return x
