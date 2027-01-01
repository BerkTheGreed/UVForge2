"""The smooth shape a mesh stands for: how strongly it bends where, and the mesh with points in between where it is too
coarse to look round. Lines that are kept may bend as well, edges the surface breaks at part it into sides that bend on
their own.

Flags of the half-edges: LINE along lines that are kept, CUT where the surface breaks, SHARP where the shading does."""

import math

import numpy as np

from ..uv.surface import clean, components, pair_key
from .tris import after, before, cross, unit

LINE, CUT, SHARP = 1, 2, 4
BEND = math.radians(50)  # a line that turns more than this at a point has a corner there
CREASE = math.radians(15)  # two sides that meet at more than this say themselves where their line runs
OFF = 0.04  # quads a facet may lie off the round shape
LONG = 3.0  # an edge this many quads long is halved where quads could get longer in its middle
SPLITS = 12  # times an edge is halved at most
GROWTH = 0.3  # quads get longer by this share of the way at most
STEEP = math.tan(math.radians(25))  # half the angle between an edge and the curve over it at most
# faces of a triangle by the edges that are halved (1, 2, 4), corners 0-2, middles of the edges 3-5
PARTS = (
    ((0, 1, 2),),
    ((0, 3, 2), (3, 1, 2)),
    ((0, 1, 4), (0, 4, 2)),
    ((3, 1, 4), (0, 3, 4), (0, 4, 2)),
    ((0, 1, 5), (1, 2, 5)),
    ((0, 3, 5), (3, 1, 2), (3, 2, 5)),
    ((4, 2, 5), (0, 1, 4), (0, 4, 5)),
    ((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)),
)


def total(of, n, weights, values):
    """Weighted sums of rows of values for every number of ``of``"""
    return np.stack([np.bincount(of, weights * x, n) for x in values.T], 1)


def sides(m, cut):
    """(side every corner of the triangles belongs to, normal of every side). The corners around a vertex that reach
    each other without crossing a half-edge of the mask ``cut`` are one side. Large faces decide its normal: a flat face
    stays flat, the narrow bevel next to it takes the whole turn"""
    h = np.arange(3 * m.nf)
    c = h[~cut[before(h)] & (m.twin[before(h)] >= 0)]
    of = np.unique(components(3 * m.nf, c, m.twin[before(c)]), return_inverse=True)[1]
    n = m.normals()
    area = np.linalg.norm(n, axis=1)
    d = m.p[m.b] - m.p[m.a]
    back = d[before(h)]
    angle = np.arctan2(np.linalg.norm(cross(d, back), axis=1), -(d * back).sum(1))
    w = angle * np.repeat(area / max(float(area.max()), 1e-30), 3)
    return of, unit(total(of, int(of.max()) + 1, w, np.repeat(n, 3, 0)))


def bends(m, normal):
    """Curvature of every triangle as a symmetric matrix in space (xx, yy, zz, xy, xz, yz). normal: at its corners"""
    p, n = m.p[m.f], normal.reshape(-1, 3, 3)
    x = unit(p[:, 1] - p[:, 0])
    y = cross(unit(m.normals()), x)
    e, d = np.roll(p, -1, 1) - p, np.roll(n, -1, 1) - n
    ex, dx, ey, dy = (np.einsum("tki,ti->tk", a, b) for b in (x, y) for a in (e, d))
    # least squares for a, b, c with (dx, dy) = [[a, b], [b, c]] (ex, ey) along the three edges
    xx, xy, yy = (ex * ex).sum(1), (ex * ey).sum(1), (ey * ey).sum(1)
    r0, r1, r2 = (ex * dx).sum(1), (ey * dx + ex * dy).sum(1), (ey * dy).sum(1)
    both = xx + yy
    det = np.maximum(both * (xx * yy - xy * xy), 1e-9 * both**3 + 1e-90)
    a = (r0 * (both * yy - xy * xy) - r1 * xy * yy + r2 * xy * xy) / det
    b = (-r0 * xy * yy + r1 * xx * yy - r2 * xx * xy) / det
    c = (r0 * xy * xy - r1 * xx * xy + r2 * (xx * both - xy * xy)) / det
    return np.stack([a * x[:, i] * x[:, j] + b * (x[:, i] * y[:, j] + y[:, i] * x[:, j]) + c * y[:, i] * y[:, j]
                     for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))], 1)


def strongest(t):
    """Largest curvature in any direction of matrices as :func:`bends` gives them"""
    xx, yy, zz, xy, xz, yz = t.T
    # one of the three eigenvalues is 0
    trace = xx + yy + zz
    square = xx * xx + yy * yy + zz * zz + 2 * (xy * xy + xz * xz + yz * yz)
    return 0.5 * (np.abs(trace) + np.sqrt(np.maximum(2 * square - trace * trace, 0)))


def rounded(m):
    """(points, triangles, flags of their half-edges, wanted length of the quads and part at every point) of a mesh with
    points in between where that rounds it off or lets quads get longer. The sizes of m: wanted length of the quads and
    length the shape alone would allow at every vertex"""
    side, normal = sides(m, m.sharp & CUT > 0)
    normal = normal[side]
    start, end = (x.reshape(-1, 3, 3) for x in _tangents(m, normal))
    p, f, flag, normal = m.p, m.f, m.sharp.reshape(-1, 3), normal.reshape(-1, 3, 3)
    (size, room), of = m.size.T, m.of
    for _ in range(SPLITS):
        n = len(p)
        a, b = f, np.roll(f, -1, 1)
        off, way, middle = _curves(p[b] - p[a], normal, start, end, flag & LINE > 0)
        length = np.linalg.norm(p[b] - p[a], axis=2)
        near, free = np.minimum(size[a], size[b]), 0.5 * (room[a] + room[b])
        long = np.linalg.norm(off, axis=2) > OFF * 0.5 * (size[a] + size[b])
        long |= (length > LONG * near) & (free > 1.3 * near)
        key = pair_key(np.minimum(a, b), np.maximum(a, b), n)
        edges, first = np.unique(np.where(long, key, -1), return_index=True)
        edges, first = edges[edges >= 0], first[edges >= 0]
        if not len(edges):
            break
        i = np.minimum(np.searchsorted(edges, key), len(edges) - 1)
        long = edges[i] == key
        x, y = a.ravel()[first], b.ravel()[first]
        p = np.concatenate([p, 0.5 * (p[x] + p[y]) + off.reshape(-1, 3)[first]])
        free = free.ravel()[first]
        size = np.concatenate([size, np.minimum(free, near.ravel()[first] + 0.5 * GROWTH * length.ravel()[first])])
        room, of = np.concatenate([room, free]), np.concatenate([of, of[x]])
        f, normal, start, end, flag = _parts(np.concatenate([a, n + i], 1), np.concatenate([normal, middle], 1),
                                             start, end, way, flag, long @ np.array([1, 2, 4]))
    return p, f, flag.ravel(), size, of


def _tangents(m, normal):
    """Directions of the curves over the half-edges that are lines at their start and at their end. normal: at every
    corner of the triangles"""
    line = m.sharp & LINE > 0
    h = np.flatnonzero(line)
    e = unit(m.p[m.b] - m.p[m.a])
    size = m.lengths()
    # out of every vertex along the lines
    lead = h[(m.twin[h] < 0) | (h < m.twin[h])]
    v, d, far = np.r_[m.a[lead], m.b[lead]], np.r_[e[lead], -e[lead]], np.tile(size[lead], 2)
    many = np.bincount(v, minlength=m.nv)
    every, heavy = total(v, m.nv, np.ones(len(v)), d), total(v, m.nv, far**2, d)
    t = m.twin[h]
    out = np.zeros((2, 3 * m.nf, 3))
    for k, corner, there in ((0, h, after(t)), (1, after(h), t)):
        # the way out of the vertex along this edge and along the other one of the line
        mine = -e[h] if k else e[h]
        at = m.a[corner]
        other = every[at] - mine
        own = size[h] ** 2
        way = unit(2 * own[:, None] * mine - heavy[at])
        n = normal[corner]
        flat = [unit(x - (x * n).sum(1)[:, None] * n) for x in (mine, -other)]
        smooth = (many[at] == 2) & ((flat[0] * flat[1]).sum(1) > math.cos(BEND))
        way = np.where(smooth[:, None], way, mine)
        # where the surface breaks at the line both sides run along it
        both = cross(n, np.where((t >= 0)[:, None], normal[there], 0))
        size_ = np.linalg.norm(both, axis=1)
        crease = (m.sharp[h] & CUT > 0) & (size_ > math.sin(CREASE))
        both = unit(both) * np.where((both * mine).sum(1) < 0, -1.0, 1.0)[:, None]
        way = np.where(crease[:, None], both, way)
        out[k][h] = -way if k else way
    return out


def _curves(d, normal, start, end, line):
    """(way from the middle of every edge to its curve, direction and normal of the curve there). d: the edges, start,
    end: directions of the lines among them"""
    size = np.linalg.norm(d, axis=2, keepdims=True)
    e = d / np.maximum(size, 1e-30)
    off, ends = 0, []
    for n, t, sign in ((normal, start, 0.25), (np.roll(normal, -1, 1), end, -0.25)):
        t = np.where(line[..., None], t, unit(e - (e * n).sum(2, keepdims=True) * n))
        along = (t * e).sum(2, keepdims=True)
        up = (t - along * e) / np.maximum(1 + along, 1e-3)
        off = off + sign * up * np.minimum(1.0, STEEP / np.maximum(np.linalg.norm(up, axis=2, keepdims=True), 1e-30))
        ends.append(t)
    way = unit(1.5 * e - 0.25 * (ends[0] + ends[1]))
    n = normal + np.roll(normal, -1, 1)
    return off * size, way, unit(n - (n * way).sum(2, keepdims=True) * way)


def _parts(points, normals, start, end, way, flag, case):
    """(faces, normals at their corners, directions at the start and end of their edges, flags) after splitting. points,
    normals: three corners and three middles of the edges of every old face, case: which edges are halved"""
    out = [[] for _ in range(5)]
    for k, parts in enumerate(PARTS):
        row = np.flatnonzero(case == k)
        for part in parts if len(row) else ():
            a, b = np.array(part), np.roll(part, -1)
            # edge of the old face every new one lies on, 3 for one through its inside
            old = np.array([next((j for j in range(3) if {x, y} <= {j, (j + 1) % 3, 3 + j}), 3) for x, y in zip(a, b)])
            on, old = old < 3, old % 3
            s = np.where((a < 3)[None, :, None], start[row][:, old], way[row][:, old])
            t = np.where((b < 3)[None, :, None], end[row][:, old], way[row][:, old])
            values = points[row][:, a], normals[row][:, a], s, t, np.where(on, flag[row][:, old], 0)
            for q, x in zip(out, values):
                q.append(x)
    return map(np.concatenate, out)


def surface(p, f, flag, size, of):
    """(:class:`Surface` of triangles, flags of its edges, wanted length of the quads at its vertices, part of its
    faces) for what :func:`rounded` gives"""
    a, b = f.ravel(), np.roll(f, -1, 1).ravel()
    _key, edge = np.unique(pair_key(np.minimum(a, b), np.maximum(a, b), len(p)), return_inverse=True)
    n = np.arange(len(f))
    s = clean(p, 3 * n, np.full(len(f), 3), a, edge, np.arange(3 * len(f)).reshape(-1, 3), n)
    flags = np.zeros(len(_key), int)
    np.bitwise_or.at(flags, edge, flag)
    return s, flags[s.ei], size[s.vi], of[f[:, 0]]
