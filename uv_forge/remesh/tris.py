"""The working mesh of the remesher: triangles of about one size that keep the feature edges.

A half-edge h = 3 f + k runs along face f from its corner k to the next one, its twin runs the other way in the
neighbor."""

import math

import numpy as np

from ..uv.surface import components, pair_key

CROWD = 4.0  # a piece with this times as many triangles as its area and its features need is given up
ROUNDS = 40  # of halving edges at most


def cross(a, b):
    """Cross product of rows, faster than numpy's"""
    x, y, z = a[..., 0], a[..., 1], a[..., 2]
    u, v, w = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([y * w - z * v, z * u - x * w, x * v - y * u], -1)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1), 1e-30)[..., None]


def after(h):
    """The next half-edge around the face"""
    return h - h % 3 + (h + 1) % 3


def before(h):
    return h - h % 3 + (h + 2) % 3


class Tris:
    """p: places of the vertices, f: vertices of the faces, sharp: which half-edges are features (rims always are),
    size: wanted length of the quads at every vertex, of: part of the surface it lies on, twin: only needed when two
    edges have the same ends"""

    def __init__(self, p, f, sharp, size, of, twin=None):
        self.p, self.f, self.size, self.of = p, f, size, of
        self.nv, self.nf = len(p), len(f)
        self.a = f.ravel()
        self.b = f[:, (1, 2, 0)].ravel()
        if twin is None:
            key, back = pair_key(self.a, self.b, self.nv), pair_key(self.b, self.a, self.nv)
            order = np.argsort(key)
            other = order[np.minimum(np.searchsorted(key[order], back), len(key) - 1)]
            twin = np.where(key[other] == back, other, -1)
        self.twin = twin
        self.sharp = sharp | (twin < 0)
        self.sharp |= np.where(twin < 0, self.sharp, self.sharp[twin])

    def normals(self):
        """Area normals of the faces"""
        p, f = self.p, self.f
        return 0.5 * cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])

    def lengths(self):
        d = self.p[self.b] - self.p[self.a]
        return np.sqrt((d * d).sum(1))

    def on_feature(self):
        """Number of feature edges at every vertex"""
        h = np.flatnonzero(self.sharp & ((self.twin < 0) | (np.arange(len(self.twin)) < self.twin)))
        return np.bincount(np.r_[self.a[h], self.b[h]], minlength=self.nv)


def of_surface(s, hard, size, part):
    """The triangles of a surface, hard: mask of its feature edges or flags, part: number of the part of every face. Of
    edges with the same ends all but one get a point in the middle, so that two vertices are enough to name an edge"""
    a, b = s.tc.ravel(), s.tc[:, (1, 2, 0)].ravel()
    f = np.repeat(s.tri_f, 3)
    rim = b == s.ls[f] + (a - s.ls[f] + 1) % s.lt[f]
    edge = np.where(rim, s.le[a], 0)
    inner = pair_key(np.minimum(a, b), np.maximum(a, b), len(s.lv))[~rim]
    edge[~rim] = s.ne + np.unique(inner, return_inverse=True)[1]
    order = np.argsort(edge, kind="stable")
    i = np.flatnonzero(edge[order][1:] == edge[order][:-1])
    twin = np.full(len(a), -1)
    twin[order[i]], twin[order[i + 1]] = order[i + 1], order[i]
    of = np.zeros(s.nv, int)
    of[s.tri] = part[s.tri_f][:, None]
    sharp = np.append(hard, hard.dtype.type(0))[np.where(rim, edge, s.ne)]
    m = Tris(s.co, s.tri, sharp, size, of, twin)
    _key, i = np.unique(pair_key(np.minimum(m.a, m.b), np.maximum(m.a, m.b), m.nv), return_inverse=True)
    first = np.full(len(_key), len(a) + s.ne)
    np.minimum.at(first, i, edge)
    return split(m, edge > first[i])


def sharp_of(f, keys, n):
    """Mask of the half-edges of faces whose ends are among the pair keys (lower, higher)"""
    a, b = f.ravel(), f[:, (1, 2, 0)].ravel()
    return np.isin(pair_key(np.minimum(a, b), np.maximum(a, b), n), keys)


def split(m, long):
    """Splits the edges of the half-edges ``long`` in the middle, faces with two or three of them along the shorter
    diagonals"""
    mark = long.copy()
    t = m.twin
    mark |= mark[t] & (t >= 0)
    lead = mark & ((t < 0) | (np.arange(len(t)) < t))
    h = np.flatnonzero(lead)
    if not len(h):
        return m
    new = np.full(len(t), -1)
    new[h] = m.nv + np.arange(len(h))
    inner = h[t[h] >= 0]
    new[t[inner]] = new[inner]
    p = np.concatenate([m.p, 0.5 * (m.p[m.a[h]] + m.p[m.b[h]])])
    size = np.concatenate([m.size, 0.5 * (m.size[m.a[h]] + m.size[m.b[h]])])
    of = np.concatenate([m.of, m.of[m.a[h]]])
    f, mid, sharp = m.f, new.reshape(-1, 3), m.sharp.reshape(-1, 3)
    count = (mid >= 0).sum(1)
    faces, flags = [f[count == 0]], [sharp[count == 0]]
    # one: turned so that the split edge is the first
    i = np.flatnonzero(count == 1)
    k = np.argmax(mid[i] >= 0, 1)
    a, b, c = (f[i, (k + j) % 3] for j in range(3))
    s0, s1, s2 = (sharp[i, (k + j) % 3] for j in range(3))
    x = mid[i, k]
    no = np.zeros(len(i), bool)
    faces += [np.stack([a, x, c], 1), np.stack([x, b, c], 1)]
    flags += [np.stack([s0, no, s2], 1), np.stack([s0, s1, no], 1)]
    # two: turned so that the whole edge is the last
    i = np.flatnonzero(count == 2)
    k = (np.argmax(mid[i] < 0, 1) + 1) % 3
    a, b, c = (f[i, (k + j) % 3] for j in range(3))
    s0, s1, s2 = (sharp[i, (k + j) % 3] for j in range(3))
    x, y = mid[i, k], mid[i, (k + 1) % 3]
    no = np.zeros(len(i), bool)
    faces.append(np.stack([x, b, y], 1))
    flags.append(np.stack([s0, s1, no], 1))
    ay, xc = ((p[a] - p[y]) ** 2).sum(1), ((p[x] - p[c]) ** 2).sum(1)
    w = (ay < xc)[:, None]
    faces += [np.where(w, np.stack([a, x, y], 1), np.stack([a, x, c], 1)),
              np.where(w, np.stack([a, y, c], 1), np.stack([x, y, c], 1))]
    flags += [np.where(w, np.stack([s0, no, no], 1), np.stack([s0, no, s2], 1)),
              np.where(w, np.stack([no, s1, s2], 1), np.stack([no, s1, no], 1))]
    # three
    i = np.flatnonzero(count == 3)
    (a, b, c), (x, y, z), (s0, s1, s2) = f[i].T, mid[i].T, sharp[i].T
    no = np.zeros(len(i), bool)
    faces += [np.stack(q, 1) for q in ((a, x, z), (x, b, y), (z, y, c), (x, y, z))]
    flags += [np.stack(q, 1) for q in ((s0, no, s2), (s0, s1, no), (no, s1, s2), (no, no, no))]
    return Tris(p, np.concatenate(faces), np.concatenate(flags).ravel(), size, of)


def flip(m, among=None, flat=0.97):
    """Turns edges whose opposite angles add up to more than half a turn, where the surface is flat enough: (mesh, mask
    of the faces that changed). among: mask of the faces to look at"""
    t = m.twin
    h = np.flatnonzero((t > np.arange(len(t))) & (m.sharp == 0))
    if among is not None:
        h = h[among[h // 3] | among[t[h] // 3]]
    changed = np.zeros(m.nf, bool)
    if not len(h):
        return m, changed
    g = t[h]
    p = m.p
    a, b, c, d = m.a[h], m.b[h], m.b[after(h)], m.b[after(g)]
    pa, pb, pc, pd = p[a], p[b], p[c], p[d]
    ab, ac, ad, cb, db = pb - pa, pc - pa, pd - pa, pb - pc, pb - pd
    n1, n2 = cross(ab, ac), cross(ad, ab)
    s1, s2 = (n1 * n1).sum(1), (n2 * n2).sum(1)
    gain = (ac * cb).sum(1) / np.maximum(np.sqrt(s1), 1e-30) + (ad * db).sum(1) / np.maximum(np.sqrt(s2), 1e-30)
    # slivers have no direction of their own
    thin = np.minimum(s1, s2) < 1e-6 * np.maximum(s1, s2)
    i = np.flatnonzero((gain > 1e-3) & (((unit(n1) * unit(n2)).sum(1) > flat) | thin) & (c != d))
    if not len(i):
        return m, changed
    old, cd = unit(n1[i] + n2[i]), pd[i] - pc[i]
    i = i[((unit(cross(cd, cb[i])) * old).sum(1) > 0.5) & ((unit(cross(cd, ac[i])) * old).sum(1) > 0.5)]
    # an edge that is there already does not come a second time
    want = pair_key(np.minimum(c[i], d[i]), np.maximum(c[i], d[i]), m.nv)
    mark = np.zeros(m.nv, bool)
    mark[c[i]] = mark[d[i]] = True
    k = mark[m.a] & mark[m.b]
    keep = ~np.isin(want, pair_key(np.minimum(m.a[k], m.b[k]), np.maximum(m.a[k], m.b[k]), m.nv))
    i, want = i[keep], want[keep]
    if not len(i):
        return m, changed
    # one flip per face, best first, and no new edge twice
    order = np.argsort(-gain[i], kind="stable")
    i, want = i[order], want[order]
    rank = np.arange(len(i))
    best = np.full(m.nf, len(i))
    np.minimum.at(best, h[i] // 3, rank)
    np.minimum.at(best, g[i] // 3, rank)
    k = np.flatnonzero((best[h[i] // 3] == rank) & (best[g[i] // 3] == rank))
    i = i[k[np.unique(want[k], return_index=True)[1]]]
    h, g, a, b, c, d = h[i], g[i], a[i], b[i], c[i], d[i]
    bc, ca, ad, db = after(h), before(h), after(g), before(g)
    x, y = h - h % 3, g - g % 3
    f, sharp, twin, now = m.f.copy(), m.sharp.copy(), t.copy(), np.arange(len(t))
    f[h // 3], f[g // 3] = np.stack([c, d, b], 1), np.stack([d, c, a], 1)
    now[db], now[bc], now[ca], now[ad] = x + 1, x + 2, y + 1, y + 2
    old = np.concatenate([db, bc, ca, ad])
    sharp[x] = sharp[y] = 0
    sharp[now[old]] = m.sharp[old]
    there = t[old]
    twin[now[old]] = np.where(there >= 0, now[there], -1)
    k = there >= 0
    twin[now[there[k]]] = now[old[k]]
    twin[x], twin[y] = y, x
    changed[h // 3] = changed[g // 3] = True
    return Tris(p, f, sharp, m.size, m.of, twin), changed


def collapse(m, short, corner, limit):
    """Merges the ends of short edges, far enough from each other to be independent. corner: vertices that stay.
    limit: longest edge (per vertex) this may make in faces without a longer one"""
    t = m.twin
    size = m.lengths()
    features = m.on_feature()
    h = np.flatnonzero(short & ((t < 0) | (np.arange(len(t)) < t)))
    if not len(h):
        return m, 0
    # from: the vertex that goes. A feature vertex may only slide along its own feature
    a, b = m.a[h], m.b[h]
    along = m.sharp[h]

    def may(v, w):
        return ~corner[v] & ((features[v] == 0) | (along & (features[v] == 2)))

    ab, ba = may(a, b), may(b, a)
    go = np.where(ab & (~ba | (features[a] <= features[b])), a, b)
    to = np.where(go == a, b, a)
    ok = ab | ba
    # an inner edge between two features would join them
    ok &= along | (features[go] == 0)
    # by length, mixed: in a row of equal edges only the first one would be the shortest around
    mixed = size[h] * (1 + np.random.RandomState(1).random_sample(len(h)))
    order = np.argsort(np.where(ok, mixed, np.inf), kind="stable")
    order = order[: int(ok.sum())]
    h, go, to = h[order], go[order], to[order]
    if not len(h):
        return m, 0
    big = len(h)
    rank = np.arange(big)
    at = np.full(m.nv, big)
    np.minimum.at(at, go, rank)
    np.minimum.at(at, to, rank)
    around = at.copy()
    np.minimum.at(around, m.a, at[m.b])
    np.minimum.at(around, m.b, at[m.a])
    k = (around[go] == rank) & (around[to] == rank)
    h, go, to = h[k], go[k], to[k]
    # neighbors that both ends share: two, or one at a rim
    new = np.arange(m.nv)
    new[go] = to
    who = np.full(m.nv, -1)
    who[go] = np.arange(len(go))
    who[to] = np.arange(len(go))
    ends = np.r_[m.a, m.b], np.r_[m.b, m.a]
    pair = who[ends[0]]
    k = (pair >= 0) & (who[ends[1]] != pair)
    key = np.unique(np.stack([pair[k], ends[0][k], ends[1][k]], 1), axis=0)
    both = pair_key(key[:, 0], key[:, 2], m.nv)
    values, count = np.unique(both, return_counts=True)
    shared = np.bincount(values[count > 1] // m.nv, minlength=len(go))
    ok = shared == np.where(t[h] < 0, 1, 2)
    # faces around the vertex that goes must keep facing the same way and stay small enough
    faces = np.flatnonzero((who[m.f] >= 0).any(1))
    moved = new[m.f[faces]]
    stay = (moved[:, 0] != moved[:, 1]) & (moved[:, 1] != moved[:, 2]) & (moved[:, 2] != moved[:, 0])
    faces, moved = faces[stay], moved[stay]
    of = who[m.f[faces]].max(1)

    def normal(f):
        return cross(m.p[f[:, 1]] - m.p[f[:, 0]], m.p[f[:, 2]] - m.p[f[:, 0]])

    n0, n1 = normal(m.f[faces]), normal(moved)
    l0, l1 = np.linalg.norm(n0, axis=1), np.linalg.norm(n1, axis=1)
    q = m.p[moved]
    e = np.stack([((q[:, i] - q[:, (i + 1) % 3]) ** 2).sum(1) for i in range(3)], 1)
    long = size.reshape(-1, 3)[faces].max(1)
    bad = ((n0 * n1).sum(1) < 0.8 * l0 * l1) & (l0 > 1e-3 * e.max(1))
    bad |= l1 < np.minimum(0.05 * e.max(1), 0.9 * l0)
    bad |= np.sqrt(e.max(1)) > np.maximum(limit[moved].min(1), 1.01 * long)
    ok &= np.bincount(of[bad], minlength=len(go)) == 0
    new = np.arange(m.nv)
    new[go[ok]] = to[ok]
    f = new[m.f]
    keep = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    keys = new[np.stack([m.a[m.sharp], m.b[m.sharp]], 1)]
    keys = keys[keys[:, 0] != keys[:, 1]]
    keys = pair_key(keys.min(1), keys.max(1), m.nv)
    f = f[keep]
    used, inv = np.unique(f, return_inverse=True)
    sharp = sharp_of(f, keys, m.nv)
    return Tris(m.p[used], inv.reshape(-1, 3), sharp, m.size[used], m.of[used]), int(ok.sum())


def corners_of(m, angle=math.radians(35)):
    """Vertices a feature turns at, ends at or where several meet"""
    lead = np.flatnonzero(m.sharp & ((m.twin < 0) | (np.arange(len(m.twin)) < m.twin)))
    a, b = m.a[lead], m.b[lead]
    count = np.bincount(np.r_[a, b], minlength=m.nv)
    d = unit(m.p[b] - m.p[a])
    total = np.stack([np.bincount(np.r_[a, b], np.r_[d[:, k], -d[:, k]], m.nv) for k in range(3)], 1)
    # two unit vectors that run opposite ways add up to nothing
    turn = np.linalg.norm(total, axis=1) > 2 * math.sin(0.5 * angle)
    return (count != 0) & ((count != 2) | turn)


def smooth(m, tree, corner, step=0.6):
    """Moves inner vertices towards the middle of their neighbors and back onto the surface"""
    free = m.on_feature() == 0
    n = m.normals()
    normal = unit(np.stack([np.bincount(m.a, np.repeat(n[:, k], 3), m.nv) for k in range(3)], 1))
    count = np.maximum(np.bincount(m.a, minlength=m.nv), 1)
    q = m.p[m.b]
    mean = np.stack([np.bincount(m.a, q[:, k], m.nv) for k in range(3)], 1) / count[:, None]
    d = mean - m.p
    d -= (d * normal).sum(1)[:, None] * normal
    new = m.p + step * d
    find = tree.find_nearest
    at = np.flatnonzero(free)
    for i, x in zip(at.tolist(), new[at].tolist()):
        hit = find(x)[0]
        if hit is not None:
            new[i] = hit
    # a move that turns a face round is taken back
    out = np.where(free[:, None], new, m.p)
    old = cross(m.p[m.f[:, 1]] - m.p[m.f[:, 0]], m.p[m.f[:, 2]] - m.p[m.f[:, 0]])
    for _ in range(4):
        now = cross(out[m.f[:, 1]] - out[m.f[:, 0]], out[m.f[:, 2]] - out[m.f[:, 0]])
        bad = (old * now).sum(1) < 0.3 * (old * old).sum(1) ** 0.5 * (now * now).sum(1) ** 0.5
        if not bad.any():
            break
        back = np.unique(m.f[bad])
        out[back] = m.p[back]
    return Tris(out, m.f, m.sharp, m.size, m.of)


def _long(m, fine):
    """Mask of the half-edges to split"""
    return m.lengths() > 0.7 * fine * (m.size[m.a] + m.size[m.b])


def _flipped(m, rounds):
    among = None
    for _ in range(rounds):
        m, among = flip(m, among)
        if not among.any():
            break
    return m


def _merged(m, fine):
    """The mesh with next to no edges that are much too short"""
    n = m.nv
    while n > 0.03 * m.nv:
        short = m.lengths() < 0.6 * fine * np.minimum(m.size[m.a], m.size[m.b])
        m, n = collapse(m, short, corners_of(m), 1.4 * fine * m.size)
        m = _flipped(m, 4)
    return m


def _thin_out(m, fine, before):
    """The mesh without the pieces that never end up with short edges, those with faces that have no area. before:
    number of faces the piece of every vertex had at first"""
    piece = pieces(m)
    first = np.full(int(piece.max()) + 1, m.nv)
    np.minimum.at(first, piece, m.f.min(1))
    size = fine * m.size[m.f].mean(1)
    need = np.linalg.norm(m.normals(), axis=1) / size**2 + (m.lengths() * m.sharp).reshape(-1, 3).sum(1) / size
    ok = np.bincount(piece) < CROWD * (3 * np.bincount(piece, need) + before[first])
    if ok.all():
        return m, before
    keep = ok[piece]
    used, f = np.unique(m.f[keep], return_inverse=True)
    m = Tris(m.p[used], f.reshape(-1, 3), m.sharp.reshape(-1, 3)[keep].ravel(), m.size[used], m.of[used])
    return m, before[used[used < len(before)]]


def refine(m, fine, tree, rounds=8):
    """Splits, merges, flips and smooths until the edges are about ``fine`` quads long. Pieces without a real area can
    go missing"""
    n = 1
    while n:
        # points that lie on each other
        size = np.minimum(m.size[m.a], m.size[m.b])
        m, n = collapse(m, m.lengths() < 1e-4 * size, np.zeros(m.nv, bool), np.full(m.nv, np.inf))
    if not m.nf:
        return m
    m = _merged(m, fine)
    # first only the edges that are there, a long narrow face needs no points inside then. 1 marks them, 3 features
    m.sharp = m.sharp * np.int8(2) + np.int8(1)
    for _ in range(ROUNDS):
        long = _long(m, fine) & (m.sharp > 0)
        if not long.any():
            break
        m = _flipped(split(m, long), 3)
    m.sharp = (m.sharp > 1) | (m.twin < 0)
    piece = pieces(m)
    before = np.zeros(m.nv, int)
    before[m.f] = np.bincount(piece)[piece][:, None]
    for _ in range(ROUNDS):
        long = _long(m, fine)
        if not long.any():
            break
        # the longest edge of every face and those that are much too long
        e = m.lengths()
        long &= (e.reshape(-1, 3).max(1).repeat(3) <= e * 1.0001) | (e > 1.4 * fine * (m.size[m.a] + m.size[m.b]))
        m, before = _thin_out(_flipped(split(m, long), 3), fine, before)
        if not m.nf:
            return m
    for r in range(rounds):
        many = m.nv
        m = _merged(m, fine)
        if not m.nf:
            return m
        if r % 2:
            m = smooth(m, tree, corners_of(m))
        if m.nv > 0.998 * many and r > 3:
            break
    return part_features(_flipped(m, 3))


def part_features(m):
    """Splits what lies between features so that every face has at most one, inner edges never join two of them and no
    inner vertex has features all around it"""
    on = m.on_feature() > 0
    m = split(m, ~m.sharp & on[m.a] & on[m.b])
    three = m.sharp.reshape(-1, 3).sum(1) > 1
    if three.any():
        i = np.flatnonzero(three)
        p = np.concatenate([m.p, m.p[m.f[i]].mean(1)])
        size = np.concatenate([m.size, m.size[m.f[i]].mean(1)])
        of = np.concatenate([m.of, m.of[m.f[i, 0]]])
        x = m.nv + np.arange(len(i))
        a, b, c = m.f[i].T
        s = m.sharp.reshape(-1, 3)
        no = np.zeros(len(i), bool)
        faces = [m.f[~three]] + [np.stack([u, v, x], 1) for u, v in ((a, b), (b, c), (c, a))]
        flags = [s[~three]] + [np.stack([s[i, k], no, no], 1) for k in range(3)]
        m = Tris(p, np.concatenate(faces), np.concatenate(flags).ravel(), size, of)
    on = m.on_feature() > 0
    free = np.bincount(m.a[~on[m.b]], minlength=m.nv) == 0
    alone = free & ~on
    return split(m, alone[m.a] | alone[m.b])


def pieces(m):
    """Connected piece of every face, numbered from 0"""
    h = np.flatnonzero(m.twin >= 0)
    lab = components(m.nf, h // 3, m.twin[h] // 3)
    return np.unique(lab, return_inverse=True)[1]
