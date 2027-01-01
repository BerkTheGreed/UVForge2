"""NumPy triangle-mesh helpers for the collision generator: extraction
from Blender, welding, connected components and exact plane splitting."""

import numpy as np


def evaluated_arrays(obj, depsgraph, use_modifiers=True):
    """(V, T) of the object in local space. Works for meshes, curves, text,
    surfaces and metaballs. With ``use_modifiers`` the evaluated geometry
    (mirror, array, bevel, ...) is used."""
    source = obj.evaluated_get(depsgraph) if use_modifiers else obj
    mesh = source.to_mesh()
    try:
        mesh.calc_loop_triangles()
        nv = len(mesh.vertices)
        nt = len(mesh.loop_triangles)
        V = np.empty(nv * 3, np.float32)
        mesh.vertices.foreach_get("co", V)
        T = np.empty(nt * 3, np.int32)
        mesh.loop_triangles.foreach_get("vertices", T)
    finally:
        source.to_mesh_clear()
    return V.reshape(-1, 3).astype(np.float64), T.reshape(-1, 3).astype(np.int64)


def weld(V, T, eps):
    """Merge vertices closer than ~eps and drop degenerate triangles."""
    if len(V) == 0:
        return V, T
    q = np.floor(V / eps + 0.5).astype(np.int64)
    _, first, inverse = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    V2 = V[first]
    T2 = inverse[T] if len(T) else T
    if len(T2):
        keep = (T2[:, 0] != T2[:, 1]) & (T2[:, 1] != T2[:, 2]) & (T2[:, 0] != T2[:, 2])
        T2 = T2[keep]
    return compact(V2, T2)


def compact(V, T):
    """Drop unused vertices and re-index."""
    if len(T) == 0:
        return V[:0], T.reshape(0, 3)
    used = np.unique(T)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[T]


def union_find(n, a, b):
    """Connected component labels (root ids) for an edge list."""
    parent = np.arange(n, dtype=np.int64)
    if len(a) == 0:
        return parent
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    for _ in range(200):
        pa = parent[a]
        pb = parent[b]
        diff = pa != pb
        if not diff.any():
            break
        pa = pa[diff]
        pb = pb[diff]
        lo = np.minimum(pa, pb)
        hi = np.maximum(pa, pb)
        np.minimum.at(parent, hi, lo)
        while True:
            pp = parent[parent]
            if np.array_equal(pp, parent):
                break
            parent = pp
    return parent


def components(V, T):
    """Split a triangle mesh into connected pieces -> list of (V, T)."""
    if len(T) == 0:
        return []
    labels = union_find(len(V), np.concatenate((T[:, 0], T[:, 1])),
                        np.concatenate((T[:, 1], T[:, 2])))
    tri_label = labels[T[:, 0]]
    uniq, inv = np.unique(tri_label, return_inverse=True)
    if len(uniq) == 1:
        return [(V, T)]
    order = np.argsort(inv, kind='stable')
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    out = []
    for k in range(len(uniq)):
        sel = order[bounds[k]:bounds[k + 1]]
        out.append(compact(V, T[sel]))
    return out


def split_plane(V, T, normal, offset, eps):
    """Cut a triangle mesh with the plane ``dot(n, x) = offset``.

    Returns ((V_neg, T_neg), (V_pos, T_pos)); crossing triangles are split
    exactly, cut vertices are shared between neighbouring triangles."""
    s = V @ normal - offset
    s = np.where(np.abs(s) < eps, 0.0, s)
    sg = np.sign(s).astype(np.int8)
    st = sg[T]
    has_pos = (st > 0).any(1)
    has_neg = (st < 0).any(1)
    pos_parts = [T[~has_neg]]
    neg_parts = [T[~has_pos]]
    cross = has_pos & has_neg
    allV = V
    if cross.any():
        Tc = T[cross]
        sc = st[cross]
        nz = (sc == 0).sum(1)
        A = Tc[nz == 0]
        sa = sc[nz == 0]
        B = Tc[nz == 1]
        sb = sc[nz == 1]
        nv = len(V)
        # A: one isolated vertex on one side, two on the other
        k_iso = np.where(sa[:, 0] == sa[:, 1], 2, np.where(sa[:, 0] == sa[:, 2], 1, 0))
        idx = (k_iso[:, None] + np.arange(3)[None, :]) % 3
        RA = np.take_along_axis(A, idx, 1)
        # B: one vertex on the plane, the other two on opposite sides
        z = np.argmax(sb == 0, axis=1)
        idxb = (z[:, None] + np.arange(3)[None, :]) % 3
        RB = np.take_along_axis(B, idxb, 1)
        edges = np.concatenate((RA[:, [0, 1]], RA[:, [0, 2]], RB[:, [1, 2]]))
        es = np.sort(edges, axis=1)
        key = es[:, 0] * nv + es[:, 1]
        ukeys, inv = np.unique(key, return_inverse=True)
        inv = inv.reshape(-1)
        u0 = ukeys // nv
        u1 = ukeys % nv
        t = s[u0] / (s[u0] - s[u1])
        X = V[u0] + (V[u1] - V[u0]) * t[:, None]
        xid = nv + inv
        na = len(RA)
        xab = xid[:na]
        xac = xid[na:2 * na]
        xpq = xid[2 * na:]
        tri_iso = np.stack((RA[:, 0], xab, xac), 1)
        tri_o1 = np.stack((xab, RA[:, 1], RA[:, 2]), 1)
        tri_o2 = np.stack((xab, RA[:, 2], xac), 1)
        iso_pos = sg[RA[:, 0]] > 0
        pos_parts += [tri_iso[iso_pos], tri_o1[~iso_pos], tri_o2[~iso_pos]]
        neg_parts += [tri_iso[~iso_pos], tri_o1[iso_pos], tri_o2[iso_pos]]
        tb1 = np.stack((RB[:, 0], RB[:, 1], xpq), 1)
        tb2 = np.stack((RB[:, 0], xpq, RB[:, 2]), 1)
        p_pos = sg[RB[:, 1]] > 0
        pos_parts += [tb1[p_pos], tb2[~p_pos]]
        neg_parts += [tb1[~p_pos], tb2[p_pos]]
        allV = np.vstack((V, X))
    Tn = np.concatenate([p for p in neg_parts if len(p)]) if any(len(p) for p in neg_parts) else np.zeros((0, 3), np.int64)
    Tp = np.concatenate([p for p in pos_parts if len(p)]) if any(len(p) for p in pos_parts) else np.zeros((0, 3), np.int64)
    return compact(allV, Tn), compact(allV, Tp)


def triangle_normals(V, T):
    """Area weighted (unnormalised) triangle normals."""
    if len(T) == 0:
        return np.zeros((0, 3))
    a = V[T[:, 0]]
    return np.cross(V[T[:, 1]] - a, V[T[:, 2]] - a) * 0.5


def dominant_directions(V, T, count=3, min_angle_deg=15.0, exclude=()):
    """Directions of the largest flat areas (for non axis-aligned cuts)."""
    N = triangle_normals(V, T)
    if len(N) == 0:
        return []
    area = np.linalg.norm(N, axis=1)
    ok = area > 1e-20
    N = N[ok] / area[ok, None]
    area = area[ok]
    order = np.argsort(-area)[:400]
    chosen = []
    cos_lim = np.cos(np.radians(min_angle_deg))
    existing = [np.asarray(e, dtype=np.float64) for e in exclude]
    for i in order:
        n = N[i]
        if any(abs(float(n @ e)) > cos_lim for e in existing + chosen):
            continue
        chosen.append(n)
        if len(chosen) >= count:
            break
    return chosen
