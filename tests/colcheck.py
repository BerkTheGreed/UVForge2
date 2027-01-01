"""Collision validation helpers (run inside Blender)."""

import numpy as np


def world_verts(obj, depsgraph=None, evaluated=True):
    if evaluated:
        depsgraph = depsgraph or __import__("bpy").context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(depsgraph)
        me = ev.to_mesh()
        try:
            co = np.empty(len(me.vertices) * 3, np.float64)
            me.vertices.foreach_get("co", co)
        finally:
            ev.to_mesh_clear()
    else:
        me = obj.data
        co = np.empty(len(me.vertices) * 3, np.float64)
        me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    M = np.array(obj.matrix_world)
    return co @ M[:3, :3].T + M[:3, 3]


def hull_planes(ucx):
    """World-space face planes (n, d) of a collision object."""
    me = ucx.data
    M = np.array(ucx.matrix_world)
    co = np.empty(len(me.vertices) * 3, np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    planes = []
    c = co.mean(0)
    for poly in me.polygons:
        idx = list(poly.vertices)
        p0 = co[idx[0]]
        n = np.zeros(3)
        for i in range(1, len(idx) - 1):
            n += np.cross(co[idx[i]] - p0, co[idx[i + 1]] - p0)
        ln = np.linalg.norm(n)
        if ln < 1e-14:
            continue
        n /= ln
        d = n @ p0
        if n @ c - d > 0:
            n, d = -n, -d
        planes.append((n, d))
    return co, planes


def is_convex(ucx, eps=1e-4):
    co, planes = hull_planes(ucx)
    scale = np.linalg.norm(co.max(0) - co.min(0)) or 1.0
    for n, d in planes:
        if (co @ n - d).max() > eps * scale:
            return False
    return len(planes) >= 4


def coverage(source, ucx_list, tol):
    """Fraction of the source's (evaluated, world) vertices inside some hull
    (within ``tol``), and the worst outside distance."""
    pts = world_verts(source)
    best = np.full(len(pts), np.inf)
    for u in ucx_list:
        _co, planes = hull_planes(u)
        if not planes:
            continue
        N = np.array([p[0] for p in planes])
        D = np.array([p[1] for p in planes])
        outside = (pts @ N.T - D).max(1)
        best = np.minimum(best, outside)
    ok = best <= tol
    return float(ok.mean()), float(best.max())


def has_plane(ucx_list, normal, angle_tol_deg=0.5):
    normal = np.asarray(normal, dtype=np.float64)
    normal /= np.linalg.norm(normal)
    cos = np.cos(np.radians(angle_tol_deg))
    for u in ucx_list:
        _co, planes = hull_planes(u)
        for n, _d in planes:
            if n @ normal >= cos:
                return True
    return False
