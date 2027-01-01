"""The faces of an object that are worked on: reads its mesh, in Edit Mode as well, and writes seams and UVs back."""

from contextlib import contextmanager
from functools import cached_property

import bmesh
import bpy
import numpy as np

from .charts import Layout
from .surface import from_mesh, read

SMOOTH = 0.985  # cosine between two normals that shade alike


def shaded_over(s, n):
    """Edges of a surface the shading runs smoothly over. n: normal the shading uses at every corner"""
    a = np.flatnonzero(s.twin >= 0)
    b = s.twin[a]
    alike = np.minimum((n[a] * n[s.nxt[b]]).sum(1), (n[s.nxt[a]] * n[b]).sum(1)) > SMOOTH
    return np.unique(s.le[a[alike]])


@contextmanager
def reading(objects, selected=False, hidden=False):
    """A :class:`Target` for each of the objects that has faces to work on: all of them, in Edit Mode those that are not
    hidden (or ``hidden`` as well), with ``selected`` only the selected ones if there are any."""
    copies, found = [], []
    try:
        for obj in objects:
            me = obj.data
            shown = np.ones(len(me.polygons), bool)
            if obj.mode == 'EDIT':
                me = bpy.data.meshes.new("uv_forge")
                copies.append(me)
                bmesh.from_edit_mesh(obj.data).to_mesh(me)
                shown = np.ones(len(me.polygons), bool) if hidden else ~read(me.polygons, "hide", 1, bool)
            found.append((obj, me, shown, shown & read(me.polygons, "select", 1, bool)))
        chosen = selected and any(on.any() for *_rest, on in found)
        targets = [Target(obj, me, on if chosen else shown) for obj, me, shown, on in found]
        yield [t for t in targets if t.faces.any()]
    finally:
        for me in copies:
            bpy.data.meshes.remove(me)


class Target:
    """Some faces (a mask) of an object.

    me    mesh to read from: that of the object, in Edit Mode a copy of its present state
    """

    def __init__(self, obj, me, faces):
        self.obj, self.me, self.faces = obj, me, faces

    @cached_property
    def surface(self):
        """The faces in world space, see :func:`surface.from_mesh`."""
        return from_mesh(self.me, self.obj.matrix_world, None if self.faces.all() else self.faces)

    @cached_property
    def shape(self):
        """The whole mesh in world space: places and normals of the vertices, vertices of every edge and triangle"""
        me = self.me
        m = np.array(self.obj.matrix_world)
        co = read(me.vertices, "co", 3, float) @ m[:3, :3].T + m[:3, 3]
        n = read(me.vertex_normals, "vector", 3, float) @ np.array(self.obj.matrix_world.to_3x3().inverted_safe())
        me.calc_loop_triangles()
        return (
            co,
            n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None],
            read(me.edges, "vertices", 2, int),
            read(me.loop_triangles, "vertices", 3, int),
        )

    @property
    def seam(self):
        """Seams of the mesh, one per edge."""
        return read(self.me.edges, "use_seam", 1, bool)

    @property
    def selected_edges(self):
        return read(self.me.edges, "select", 1, bool)

    @property
    def uv(self):
        """Active UVs of the mesh, one row per loop. None without a UV map."""
        layer = self.me.uv_layers.active
        return None if layer is None else read(layer.uv, "vector", 2, float)

    @cached_property
    def material(self):
        """Material of every face of the surface."""
        return read(self.me.polygons, "material_index", 1, int)[self.surface.fi]

    @cached_property
    def sharp(self):
        """Edges marked sharp."""
        a = self.me.attributes.get("sharp_edge")
        return np.zeros(len(self.me.edges), bool) if a is None else read(a.data, "value", 1, bool)

    @cached_property
    def soft(self):
        """Edges the shading runs smoothly over, None when nobody decided how the mesh is shaded: without custom normals
        and without sharp edges on a smooth mesh."""
        me, s = self.me, self.surface
        smooth = read(me.polygons, "use_smooth", 1, bool)
        if not me.has_custom_normals and not (self.sharp.any() and smooth.mean() > 0.8):
            return None
        soft = np.zeros(len(me.edges), bool)
        soft[s.ei[shaded_over(s, read(me.corner_normals, "vector", 3, float)[s.li])]] = True
        return soft

    def layout(self, uv):
        """The islands the faces form in the UVs ``uv`` as a :class:`Layout`."""
        return Layout.lying(self.surface, uv[self.surface.li])

    def write(self, seam=None, uv=None, name=None):
        """Gives the mesh new seams (one per edge) and UVs (one row per corner of the surface), in the active UV map or
        in the one called ``name``."""
        me, s = self.obj.data, self.surface
        if self.me is me:
            if seam is not None:
                me.edges.foreach_set("use_seam", seam)
            if uv is not None:
                layer = me.uv_layers.get(name) if name else me.uv_layers.active
                layer = layer or me.uv_layers.new(name=name or "UVMap", do_init=False)
                rows = read(layer.uv, "vector", 2, float)
                rows[s.li] = uv
                layer.uv.foreach_set("vector", rows.astype(np.float32).ravel())
            me.update()
            return
        bm = bmesh.from_edit_mesh(me)
        if seam is not None:
            bm.edges.ensure_lookup_table()
            for e in np.flatnonzero(seam != self.seam).tolist():
                bm.edges[e].seam = bool(seam[e])
        if uv is not None:
            layers = bm.loops.layers.uv
            layer = layers.verify() if name is None else layers.get(name) or layers.new(name)
            fi = s.fi
            if name is None and self.uv is not None:
                fi = np.unique(fi[s.lf[(uv != self.uv[s.li]).any(1)]])
            rows = np.empty((len(self.me.loops), 2))
            rows[s.li] = uv
            rows, first = rows.tolist(), read(self.me.polygons, "loop_start", 1, int)[fi].tolist()
            bm.faces.ensure_lookup_table()
            for f, start in zip(fi.tolist(), first):
                for i, loop in enumerate(bm.faces[f].loops, start):
                    loop[layer].uv = rows[i]
        bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)

    def select(self, faces):
        """Selects just the ``faces`` (a mask over the mesh)."""
        me = self.obj.data
        if self.me is me:
            verts, edges = np.zeros(len(me.vertices), bool), np.zeros(len(me.edges), bool)
            on = np.repeat(faces, read(me.polygons, "loop_total", 1, int))
            verts[read(me.loops, "vertex_index", 1, int)[on]] = True
            edges[read(me.loops, "edge_index", 1, int)[on]] = True
            for items, chosen in ((me.vertices, verts), (me.edges, edges), (me.polygons, faces)):
                items.foreach_set("select", chosen)
            me.update()
            return
        bm = bmesh.from_edit_mesh(me)
        for items in (bm.verts, bm.edges, bm.faces):
            for x in items:
                x.select = False
        for f, on in zip(bm.faces, faces.tolist()):
            if on:
                f.select_set(True)
        bm.select_flush_mode()
        bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)
