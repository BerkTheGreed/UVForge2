"""Convex hull utilities (Blender's Bullet based hull through bmesh)."""

import math

import bmesh
import numpy as np

try:
    from mathutils.geometry import box_fit_2d
except Exception:  # pragma: no cover
    box_fit_2d = None

_DIRS = None


def _directions():
    global _DIRS
    if _DIRS is None:
        d = [(1, 0, 0), (0, 1, 0), (0, 0, 1),
             (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1),
             (1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)]
        a = np.asarray(d, dtype=np.float64)
        _DIRS = a / np.linalg.norm(a, axis=1)[:, None]
    return _DIRS


class Hull:
    __slots__ = ("verts", "planes", "volume", "bmin", "bmax")

    def __init__(self, verts, planes, volume):
        self.verts = verts
        self.planes = planes
        self.volume = volume
        if len(verts):
            self.bmin = verts.min(0)
            self.bmax = verts.max(0)
        else:
            self.bmin = self.bmax = np.zeros(3)

    @property
    def flat(self):
        return self.planes is None or self.volume <= 0.0


def _raw_hull(P):
    """Hull of points -> (verts (k,3), planes (f,4) or None, volume)."""
    bm = bmesh.new()
    try:
        for p in P.tolist():
            bm.verts.new(p)
        try:
            res = bmesh.ops.convex_hull(bm, input=bm.verts[:], use_existing_faces=False)
        except Exception:
            return None, None, 0.0
        drop = list({g for g in res.get("geom_interior", []) + res.get("geom_unused", [])
                     if isinstance(g, bmesh.types.BMVert) and g.is_valid})
        if drop:
            bmesh.ops.delete(bm, geom=drop, context='VERTS')
        verts = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
        if not bm.faces or len(verts) < 4:
            return verts, None, 0.0
        bm.normal_update()
        cx, cy, cz = verts.mean(0).tolist()
        planes = []
        for f in bm.faces:
            nx, ny, nz = f.normal
            if nx * nx + ny * ny + nz * nz < 0.25:
                continue
            px, py, pz = f.verts[0].co
            d = nx * px + ny * py + nz * pz
            if nx * cx + ny * cy + nz * cz - d > 0.0:  # point outwards
                nx, ny, nz, d = -nx, -ny, -nz, -d
            planes.append((nx, ny, nz, d))
        if not planes:
            return verts, None, 0.0
        volume = bm.calc_volume(signed=False)
        return verts, np.asarray(planes, dtype=np.float64), volume
    finally:
        bm.free()


def _unique_rows(P, tol):
    if len(P) == 0:
        return P
    q = np.floor(P / tol + 0.5).astype(np.int64)
    _, idx = np.unique(q, axis=0, return_index=True)
    return P[np.sort(idx)]


def compute_hull(P, scale=None, approx=False):
    """Convex hull of a point cloud as a :class:`Hull` (planes point out).

    ``approx`` uses a subsample for big clouds (only for scoring: the
    result is slightly inside the exact hull)."""
    P = np.asarray(P, dtype=np.float64)
    if len(P) == 0:
        return Hull(P.reshape(0, 3), None, 0.0)
    if scale is None:
        scale = float(np.linalg.norm(P.max(0) - P.min(0))) or 1.0
    tol = max(scale * 1e-7, 1e-9)
    if approx and len(P) > 1500:
        proj = P @ _directions().T
        keep = np.concatenate((proj.argmax(0), proj.argmin(0),
                               np.arange(0, len(P), max(1, len(P) // 1200))))
        P = P[np.unique(keep)]
    P = _unique_rows(P, tol)
    if len(P) < 4:
        return Hull(P, None, 0.0)
    if len(P) > 2500:
        P = _reduce(P, tol)
    verts, planes, volume = _raw_hull(P)
    if verts is None:
        return Hull(P, None, 0.0)
    if planes is None or volume <= (scale ** 3) * 1e-12:
        return Hull(verts, None, 0.0)
    return Hull(verts, planes, volume)


def _reduce(P, tol):
    """Drop points that are certainly inside the hull (exact speed-up)."""
    dirs = _directions()
    proj = P @ dirs.T
    extreme = np.unique(np.concatenate((proj.argmax(0), proj.argmin(0))))
    step = max(1, len(P) // 1500)
    sample = np.unique(np.concatenate((extreme, np.arange(0, len(P), step))))
    verts, planes, _volume = _raw_hull(P[sample])
    if verts is None or planes is None:
        return P
    # points inside the sample hull can never be hull vertices
    candidates = np.arange(len(P))
    outside = np.zeros(len(P), dtype=bool)
    for start in range(0, len(planes), 48):
        chunk = planes[start:start + 48]
        out_here = (P[candidates] @ chunk[:, :3].T - chunk[:, 3] > tol * 10).any(1)
        outside[candidates[out_here]] = True
        candidates = candidates[~out_here]
        if len(candidates) == 0:
            break
    return np.vstack((verts, P[outside]))


def points_inside(points, hull, margin=0.0):
    """Mask of points inside a hull (``margin`` > 0 shrinks the hull)."""
    if hull.planes is None or len(points) == 0:
        return np.zeros(len(points), dtype=bool)
    lo = hull.bmin - 1e-9
    hi = hull.bmax + 1e-9
    box = np.all((points >= lo) & (points <= hi), axis=1)
    out = np.zeros(len(points), dtype=bool)
    idx = np.nonzero(box)[0]
    if len(idx) == 0:
        return out
    planes = hull.planes
    # test plane chunks one after another, dropping rejected points early
    for start in range(0, len(planes), 48):
        chunk = planes[start:start + 48]
        sub = points[idx]
        ok = np.all(sub @ chunk[:, :3].T - chunk[:, 3] <= -margin, axis=1)
        idx = idx[ok]
        if len(idx) == 0:
            return out
    out[idx] = True
    return out


def simplify(points, max_verts, tol):
    """Pick at most ``max_verts`` hull points so the dropped ones are at most
    ``tol`` outside (greedy farthest point; keeps slopes and silhouettes)."""
    P = np.asarray(points, dtype=np.float64)
    if len(P) <= max_verts:
        return P
    dirs = np.asarray(((1, 0, 0), (0, 1, 0), (0, 0, 1)), dtype=np.float64)
    proj = P @ dirs.T
    chosen = list(dict.fromkeys(np.concatenate((proj.argmax(0), proj.argmin(0))).tolist()))
    # make sure we start with a proper tetrahedron
    if len(chosen) < 4:
        far = np.argmax(np.linalg.norm(P - P[chosen[0]], axis=1))
        chosen.append(int(far))
        chosen = list(dict.fromkeys(chosen))
    chosen = chosen[:max_verts]
    while len(chosen) < max_verts:
        h = compute_hull(P[chosen])
        if h.planes is None:
            # degenerate (flat) start: add the farthest point from the set
            d = np.min(np.linalg.norm(P[:, None, :] - P[chosen][None, :, :], axis=2), axis=1)
            i = int(np.argmax(d))
            if d[i] <= tol or i in chosen:
                break
            chosen.append(i)
            continue
        dist = (P @ h.planes[:, :3].T - h.planes[:, 3]).max(1)
        i = int(np.argmax(dist))
        if dist[i] <= tol:
            break
        chosen.append(i)
    return P[chosen]


def thicken(points, min_thickness, surface_normal=None):
    """Give near-flat point sets a minimum thickness (PhysX/Chaos need a
    real volume). Extrudes away from ``surface_normal`` so the visible
    surface stays exactly where it is."""
    P = np.asarray(points, dtype=np.float64)
    if len(P) < 1 or min_thickness <= 0:
        return P
    c = P.mean(0)
    if len(P) >= 3:
        cov = np.cov((P - c).T)
        w, v = np.linalg.eigh(cov)
        axis = v[:, 0]
    else:
        axis = np.array((0.0, 0.0, 1.0))
    width = float((P @ axis).max() - (P @ axis).min())
    if width >= min_thickness:
        return P
    extra = min_thickness - width
    if surface_normal is not None and np.linalg.norm(surface_normal) > 1e-12:
        sn = np.asarray(surface_normal, dtype=np.float64)
        sn = sn / np.linalg.norm(sn)
        if abs(float(sn @ axis)) > 0.3:
            direction = -axis if float(sn @ axis) > 0 else axis
            return np.vstack((P, P + direction * extra))
    return np.vstack((P - axis * extra * 0.5, P + axis * extra * 0.5))


def oriented_box(P):
    """Approximate minimum-volume oriented box -> 8 corner points."""
    P = np.asarray(P, dtype=np.float64)
    h = compute_hull(P)
    H = h.verts if len(h.verts) else P
    candidates = [np.eye(3)]
    c = H.mean(0)
    if len(H) >= 3:
        _w, v = np.linalg.eigh(np.cov((H - c).T))
        candidates.append(v.T)
    if h.planes is not None and box_fit_2d is not None:
        normals = h.planes[:, :3]
        seen = []
        for n in normals:
            if any(abs(float(n @ s)) > 0.999 for s in seen):
                continue
            seen.append(n)
            if len(seen) > 40:
                break
            u = np.cross(n, (1.0, 0.0, 0.0))
            if np.linalg.norm(u) < 0.1:
                u = np.cross(n, (0.0, 1.0, 0.0))
            u /= np.linalg.norm(u)
            w = np.cross(n, u)
            pts2 = [(float(p @ u), float(p @ w)) for p in H]
            try:
                ang = box_fit_2d(pts2)
            except Exception:
                ang = 0.0
            ca, sa = math.cos(ang), math.sin(ang)
            # box_fit_2d rotates points by +ang; the box axes are the inverse
            ax1 = u * ca - w * sa
            ax2 = u * sa + w * ca
            candidates.append(np.stack((ax1, ax2, n)))
    best = None
    for R in candidates:
        proj = H @ R.T
        lo = proj.min(0)
        hi = proj.max(0)
        vol = float(np.prod(np.maximum(hi - lo, 1e-12)))
        if best is None or vol < best[0]:
            best = (vol, R, lo, hi)
    _vol, R, lo, hi = best
    corners = []
    for x in (lo[0], hi[0]):
        for y in (lo[1], hi[1]):
            for z in (lo[2], hi[2]):
                corners.append(np.array((x, y, z)) @ R)
    return np.asarray(corners)
