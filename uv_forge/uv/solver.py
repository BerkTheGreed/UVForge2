"""Runs Blender's UV operators on meshes of its own in a scene of its own, so the user's objects, selection and mode
stay as they are."""

import math
from contextlib import contextmanager

import bpy
import numpy as np

from .surface import Surface, pair_key

TAKEN = 0.6  # share of the room in a hole that a triangle hanging into it takes


class Solver:
    """Used as a context manager. Parts are pairs (surface, seams), places are arrays with a row per corner."""

    def __enter__(self):
        self.scene = scene = bpy.data.scenes.new("UV Forge")
        scene.tool_settings.mesh_select_mode = (False, False, True)
        scene.tool_settings.use_uv_select_sync = True
        return self

    def __exit__(self, *_error):
        bpy.data.scenes.remove(self.scene)

    def unwrap(self, parts, method, pins=None, **kw):
        """[places] of the parts laid flat. pins: [(corners that are held, places of all corners)]"""
        with self._mesh(parts, pins and [uv for _on, uv in pins]) as me:
            if pins:
                layer = me.uv_layers[0]
                layer.pin_ensure()
                layer.pin.foreach_set("value", np.concatenate([on for on, _uv in pins]))
            with self._edit(me):
                bpy.ops.uv.unwrap(method=method, margin=0.0, fill_holes=False, **kw)
            return _places(me, parts)

    def relax(self, parts, steps):
        """[places] of the parts laid flat with the least stretch.
        The operator starts from a round layout in which triangles that hang into a hole have no area and never gets
        rid of that, so it does not see them."""
        opened = [s.opened(seam)[0] for s, seam in parts]
        hung = [_hanging(s) for s in opened]
        work = [_without(s, h) if h else part for s, h, part in zip(opened, hung, parts)]
        places = self.unwrap(work, 'MINIMUM_STRETCH', iterations=steps)
        return [_put_back(s, h, r, uv) if h else uv for s, h, (r, _m), uv in zip(opened, hung, work, places)]

    def project(self, parts):
        """[places] of the parts projected along the main directions of their faces"""
        with self._mesh(parts) as me:
            with self._edit(me):
                bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), rotate_method='AXIS_ALIGNED_Y')
            return _places(me, parts)

    def overlapping(self, parts, places):
        """[faces that lie on other faces] of the parts"""
        with self._mesh(parts, places) as me:
            with self._edit(me):
                bpy.ops.uv.select_overlap()
            on = np.empty(len(me.polygons), bool)
            me.polygons.foreach_get("select", on)
        return np.split(on, np.cumsum([s.nf for s, _m in parts])[:-1])

    # -- meshes ---------------------------------------------------------------------
    @contextmanager
    def _mesh(self, parts, places=None):
        """One mesh of all parts with every face selected."""
        size = np.array([(s.nv, s.ne, len(s.lv)) for s, _m in parts])
        v0, e0, l0 = (np.cumsum(size, 0) - size).T
        me = bpy.data.meshes.new("uv_forge")

        def put(items, name, arrays, kind):
            items.foreach_set(name, np.concatenate(arrays).astype(kind).ravel())

        try:
            me.vertices.add(int(size[:, 0].sum()))
            me.edges.add(int(size[:, 1].sum()))
            me.loops.add(int(size[:, 2].sum()))
            me.polygons.add(sum(s.nf for s, _m in parts))
            put(me.vertices, "co", [s.co for s, _m in parts], np.float32)
            put(me.edges, "vertices", [s.ev + o for (s, _m), o in zip(parts, v0)], np.int32)
            put(me.loops, "vertex_index", [s.lv + o for (s, _m), o in zip(parts, v0)], np.int32)
            put(me.loops, "edge_index", [s.le + o for (s, _m), o in zip(parts, e0)], np.int32)
            put(me.polygons, "loop_start", [s.ls + o for (s, _m), o in zip(parts, l0)], np.int32)
            me.update()
            put(me.edges, "use_seam", [m for _s, m in parts], bool)
            me.polygons.foreach_set("select", np.ones(len(me.polygons), bool))
            me.uv_layers.new(name="UVMap", do_init=False)
            # parts the operator gives up on come back without any size
            put(me.uv_layers[0].uv, "vector", places or [np.zeros((len(s.lv), 2)) for s, _m in parts], np.float32)
            yield me
        finally:
            bpy.data.meshes.remove(me)

    @contextmanager
    def _edit(self, me):
        """The mesh in Edit Mode."""
        ob = bpy.data.objects.new("uv_forge", me)
        scene, layer, one = self.scene, self.scene.view_layers[0], [ob]
        scene.collection.objects.link(ob)
        try:
            layer.objects.active = ob
            ob.select_set(True, view_layer=layer)
            with bpy.context.temp_override(
                scene=scene,
                view_layer=layer,
                active_object=ob,
                object=ob,
                edit_object=ob,
                selected_objects=one,
                selected_editable_objects=one,
            ):
                bpy.ops.object.mode_set(mode='EDIT')
                yield
                bpy.ops.object.mode_set(mode='OBJECT')
        finally:
            bpy.data.objects.remove(ob)


def _hanging(s):
    """Triangles that hang into a hole of a chart by one edge, the outermost first: [(triangle, its loose corner)]"""
    count = np.bincount(s.tri.ravel(), minlength=s.nv)
    if not (count == 1).any():
        return []
    es = np.flatnonzero(s.border)
    _vs, ends, rim = s.strands(es)
    rim = rim[ends[:, 0]]
    size = np.bincount(rim, s.el[es])[rim]
    chart = s.labels(np.zeros(s.ne, bool))[s.ef[es, 0]]
    outer = np.zeros(s.nf)
    np.maximum.at(outer, chart, size)
    hole = np.zeros(s.nv, bool)
    hole[s.ev[es[size < outer[chart]]]] = True
    todo = np.flatnonzero(hole & (count == 1)).tolist()
    if not todo:
        return []
    order, around = np.argsort(s.tri.ravel(), kind="stable") // 3, count.copy()
    start = np.cumsum(around) - around
    out, gone = [], set()
    while todo:
        v = todo.pop()
        t = next((t for t in order[start[v] : start[v] + around[v]].tolist() if t not in gone), None)
        others = [w for w in s.tri[t].tolist() if w != v] if t is not None else []
        if t is None or 1 in count[others]:
            continue
        gone.add(t)
        out.append((t, v))
        count[s.tri[t]] -= 1
        todo += [w for w in others if count[w] == 1]
    return out


def _without(s, hung):
    """(surface made of the triangles of s that do not hang, no seams)"""
    v = np.delete(s.tri, [t for t, _v in hung], 0).ravel()
    c = np.arange(len(v))
    ends = np.sort(np.stack([v, v.reshape(-1, 3)[:, [1, 2, 0]].ravel()], 1), 1)
    first, e = np.unique(pair_key(*ends.T, s.nv), return_index=True, return_inverse=True)[1:]
    n = len(v) // 3
    r = Surface(s.co, ends[first], c[::3], np.full(n, 3), v, e, v.reshape(-1, 3), np.arange(n), c.reshape(-1, 3))
    return r, np.zeros(r.ne, bool)


def _put_back(s, hung, rest, uv):
    """Places of the corners of s from those of the triangles that do not hang, the others are added without stretch
    where the hole has room for them and lower where it has not."""
    p = np.zeros((s.nv, 2))
    p[rest.lv] = uv
    a, b, c = uv[rest.tc].transpose(1, 2, 0)
    side = 1.0 if ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).sum() >= 0 else -1.0
    rim = rest.ev[rest.border]
    for t, v in reversed(hung):
        k = s.tri[t].tolist().index(v)
        a, b = s.tri[t][k - 2], s.tri[t][k - 1]
        along, out = s.co[b] - s.co[a], s.co[v] - s.co[a]
        size = max(float(along @ along), 1e-30)
        x, y = float(out @ along) / size, float(np.linalg.norm(np.cross(along, out))) / size
        u, middle = p[b] - p[a], 0.5 * (p[a] + p[b])
        up = p[a] + x * u + side * y * np.array([-u[1], u[0]]) - middle
        rim = rim[~np.isin(rim, (a, b)).all(1)]
        p[v] = middle + min(max(TAKEN * _room(p[rim] - p[a], u, up), 1e-4), 1.0) * up
        rim = np.concatenate([rim, [(a, v), (v, b)]])
    return p[s.lv]


def _room(lines, u, up):
    """How far the tip of the triangle over the edge u can go up from the middle of the edge before the triangle
    touches one of the lines, 1 is all the way. Lines start at the first end of the edge."""
    det = u[0] * up[1] - u[1] * up[0]
    if not det:
        return 0.0
    x = (lines[..., 0] * up[1] - lines[..., 1] * up[0]) / det
    y = (u[0] * lines[..., 1] - u[1] * lines[..., 0]) / det
    (x0, x1), (y0, y1) = x.T, y.T
    with np.errstate(divide="ignore", invalid="ignore"):
        # where a line passes the middle and where it passes the edge
        s, t = (0.5 - x0) / (x1 - x0), y0 / (y0 - y1)
    s, t = (np.where((k > 0) & (k < 1), k, 0.0) for k in (s, t))
    x = np.concatenate([x0, x1, x0 + s * (x1 - x0), x0 + t * (x1 - x0)])
    y = np.concatenate([y0, y1, y0 + s * (y1 - y0), np.where(t > 0, 0.0, y0)])
    width = 1.0 - np.abs(2.0 * x - 1.0)
    inside = (width > 1e-9) & (y > -1e-9)
    return float((y[inside] / width[inside]).min(initial=1.0 / TAKEN))


def _places(me, parts):
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[0].uv.foreach_get("vector", uv)
    return np.split(uv.reshape(-1, 2).astype(float), np.cumsum([len(s.lv) for s, _m in parts])[:-1])
