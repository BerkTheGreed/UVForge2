"""Create / find / remove Unreal collision objects (UCX_<Name>_NN)."""

import colorsys
import math
import re

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

PREFIXES = ("UCX", "UBX", "USP", "UCP")
NAME_LIMIT = 63


def palette(i):
    h = (0.36 + i * 0.137) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.65, 1.0)
    return (r, g, b, 1.0)


def collision_name(source_name, index, prefix="UCX"):
    return f"{prefix}_{source_name}_{index:02d}"


def _pattern(source_name):
    return re.compile(r"^(?:UCX|UBX|USP|UCP)_" + re.escape(source_name) + r"(?:_\d+)?$")


def find_collisions(source):
    pat = _pattern(source.name)
    out = []
    for obj in bpy.data.objects:
        if obj == source:
            continue
        if pat.match(obj.name):
            out.append(obj)
        elif obj.get("uvforge_source") == source.name and obj.name.upper().startswith(
                tuple(p + "_" for p in PREFIXES)):
            out.append(obj)
    return out


def source_of(collision_obj):
    """Best guess of the render mesh a collision object belongs to."""
    name = collision_obj.get("uvforge_source")
    if name and name in bpy.data.objects:
        return bpy.data.objects[name]
    m = re.match(r"^(?:UCX|UBX|USP|UCP)_(.+?)(?:_\d+)?$", collision_obj.name)
    if m and m.group(1) in bpy.data.objects:
        return bpy.data.objects[m.group(1)]
    if collision_obj.parent is not None:
        return collision_obj.parent
    return None


def remove_collisions(source):
    removed = 0
    for obj in find_collisions(source):
        mesh = obj.data if obj.type == 'MESH' else None
        bpy.data.objects.remove(obj, do_unlink=True)
        if mesh is not None and mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        removed += 1
    return removed


def build_hull_mesh(mesh, points):
    """Fill ``mesh`` with the convex hull of ``points`` (clean n-gon faces,
    outward normals)."""
    bm = bmesh.new()
    try:
        for p in np.asarray(points, dtype=np.float64).tolist():
            bm.verts.new(p)
        res = bmesh.ops.convex_hull(bm, input=bm.verts[:], use_existing_faces=False)
        drop = list({g for g in res.get("geom_interior", []) + res.get("geom_unused", [])
                     if isinstance(g, bmesh.types.BMVert) and g.is_valid})
        if drop:
            bmesh.ops.delete(bm, geom=drop, context='VERTS')
        if bm.faces:
            bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(0.02),
                                     verts=bm.verts[:], edges=bm.edges[:])
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()


def create_hulls(source, hulls, scale, parent=True, replace=True, prefix="UCX"):
    """Create one collision object per hull.

    ``hulls`` are point arrays in *scaled local* space (local * scale), the
    space the decomposition ran in, so they are divided by ``scale`` here.
    Objects get the source's exact transform, so they line up in Blender
    and in Unreal whatever "Transform Vertex to Absolute" setting is used.
    """
    if replace:
        remove_collisions(source)
    collections = list(source.users_collection) or [bpy.context.scene.collection]
    scale = np.asarray(scale, dtype=np.float64)
    scale = np.where(np.abs(scale) < 1e-12, 1.0, scale)
    created = []
    for i, pts in enumerate(hulls):
        local = np.asarray(pts, dtype=np.float64) / scale
        name = collision_name(source.name, i, prefix)
        mesh = bpy.data.meshes.new(name)
        build_hull_mesh(mesh, local)
        if len(mesh.polygons) < 4:
            bpy.data.meshes.remove(mesh)
            continue
        obj = bpy.data.objects.new(name, mesh)
        for col in collections:
            try:
                col.objects.link(obj)
            except RuntimeError:
                pass
        if parent:
            obj.parent = source
            obj.matrix_parent_inverse = Matrix.Identity(4)
            obj.matrix_basis = Matrix.Identity(4)
        else:
            obj.matrix_world = source.matrix_world.copy()
        obj.display_type = 'WIRE'
        obj.hide_render = True
        obj.color = palette(i)
        obj["uvforge_source"] = source.name
        try:
            obj.visible_shadow = False
            obj.visible_camera = False
        except AttributeError:
            pass
        created.append(obj)
    return created


def name_too_long(source):
    return len(collision_name(source.name, 99)) > NAME_LIMIT
