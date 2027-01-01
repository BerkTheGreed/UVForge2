"""Procedural test meshes for the collision tests (all single connected
meshes unless noted)."""

import math

import bmesh
import bpy


def _obj_from_bm(bm, name):
    me = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def prism(profile, depth, name):
    """Extrude a closed 2D polygon (in XZ) along Y -> closed connected mesh."""
    bm = bmesh.new()
    front = [bm.verts.new((x, 0.0, z)) for x, z in profile]
    back = [bm.verts.new((x, depth, z)) for x, z in profile]
    bm.faces.new(front[::-1])
    bm.faces.new(back)
    n = len(profile)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((front[i], front[j], back[j], back[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return _obj_from_bm(bm, name)


def box(name, size=(2, 2, 2)):
    sx, sy, sz = size
    return prism([(0, 0), (sx, 0), (sx, sz), (0, sz)], sy, name)


def ramp(name, length=4.0, height=1.5, width=2.0):
    return prism([(0, 0), (length, 0), (length, height)], width, name)


def l_shape(name):
    return prism([(0, 0), (3, 0), (3, 0.6), (0.6, 0.6), (0.6, 3), (0, 3)], 1.0, name)


def u_shape(name):
    return prism([(0, 0), (3, 0), (3, 3), (2.2, 3), (2.2, 0.8), (0.8, 0.8), (0.8, 3), (0, 3)], 1.0, name)


def stairs(name, steps=6, run=0.3, rise=0.2, width=1.5):
    pts = [(0.0, 0.0)]
    for i in range(steps):
        pts.append((i * run, (i + 1) * rise))
        pts.append(((i + 1) * run, (i + 1) * rise))
    pts.append((steps * run, 0.0))
    # remove the duplicate first riser point
    cleaned = [pts[0]]
    for p in pts[1:]:
        if p != cleaned[-1]:
            cleaned.append(p)
    return prism(cleaned, width, name)


def wall_with_door(name, w=4.0, h=3.0, t=0.2, door_x=(1.5, 2.5), door_h=2.1):
    x0, x1 = door_x
    return prism([(0, 0), (x0, 0), (x0, door_h), (x1, door_h), (x1, 0), (w, 0), (w, h), (0, h)], t, name)


def wall_with_window(name):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=5, y_subdivisions=4, size=1)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (4.0, 3.0, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    # delete the two middle faces of the second row -> a window hole
    cand = sorted(bm.faces, key=lambda f: (round(f.calc_center_median().y, 3), round(f.calc_center_median().x, 3)))
    rows = {}
    for f in cand:
        rows.setdefault(round(f.calc_center_median().y, 3), []).append(f)
    keys = sorted(rows)
    row = rows[keys[len(keys) // 2]]
    mid = row[len(row) // 2 - 1: len(row) // 2 + 1]
    bmesh.ops.delete(bm, geom=mid, context='FACES')
    bm.to_mesh(obj.data)
    bm.free()
    mod = obj.modifiers.new("solid", 'SOLIDIFY')
    mod.thickness = 0.25
    obj.rotation_euler = (math.radians(90), 0, 0)
    return obj


def frame_panel(name):
    """Flat panel with a window cut out (no thickness): a plane with a hole."""
    bm = bmesh.new()
    cells = {(i, j) for i in range(8) for j in range(6)} - {(i, j) for i in range(3, 5) for j in range(2, 4)}
    _slab_top(bm, cells, 0.25)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    return _obj_from_bm(bm, name)


def _slab_top(bm, cells, cell):
    verts = {}

    def v(i, j):
        if (i, j) not in verts:
            verts[(i, j)] = bm.verts.new((i * cell, j * cell, 0.0))
        return verts[(i, j)]

    for i, j in cells:
        bm.faces.new((v(i, j), v(i + 1, j), v(i + 1, j + 1), v(i, j + 1)))


def table(name):
    """Top + 4 legs as one object made of loose parts."""
    bm = bmesh.new()

    def add_box(x0, y0, z0, x1, y1, z1):
        res = bmesh.ops.create_cube(bm, size=1.0)
        for v in res["verts"]:
            v.co.x = x0 if v.co.x < 0 else x1
            v.co.y = y0 if v.co.y < 0 else y1
            v.co.z = z0 if v.co.z < 0 else z1

    add_box(0, 0, 0.9, 2, 1, 1.0)
    for x, y in ((0, 0), (1.9, 0), (0, 0.9), (1.9, 0.9)):
        add_box(x, y, 0, x + 0.1, y + 0.1, 0.9)
    return _obj_from_bm(bm, name)


def _slab(bm, cells, cell, z0, z1, origin=(0.0, 0.0)):
    """Closed slab over a set of grid cells (i, j) - a 2D shape with holes
    extruded from z0 to z1, every vertex shared."""
    ox, oy = origin
    verts = {}

    def v(i, j, top):
        key = (i, j, top)
        if key not in verts:
            verts[key] = bm.verts.new((ox + i * cell, oy + j * cell, z1 if top else z0))
        return verts[key]

    for i, j in cells:
        bm.faces.new((v(i, j, 1), v(i + 1, j, 1), v(i + 1, j + 1, 1), v(i, j + 1, 1)))
        bm.faces.new((v(i, j + 1, 0), v(i + 1, j + 1, 0), v(i + 1, j, 0), v(i, j, 0)))
        for di, dj, a, b in ((0, -1, (i, j), (i + 1, j)), (1, 0, (i + 1, j), (i + 1, j + 1)),
                             (0, 1, (i + 1, j + 1), (i, j + 1)), (-1, 0, (i, j + 1), (i, j))):
            if (i + di, j + dj) not in cells:
                bm.faces.new((v(*a, 0), v(*b, 0), v(*b, 1), v(*a, 1)))


def _box(bm, x0, y0, z0, x1, y1, z1):
    res = bmesh.ops.create_cube(bm, size=1.0)
    for vert in res["verts"]:
        vert.co.x = x0 if vert.co.x < 0 else x1
        vert.co.y = y0 if vert.co.y < 0 else y1
        vert.co.z = z0 if vert.co.z < 0 else z1


def workbench(name, all_sharp=True, triangulate=True):
    """Workbench like an imported game asset: top with a cut-out, a tray in
    it, lockers, doors and handles. Everything triangulated and every edge
    marked sharp (flat-shaded FBX import)."""
    bm = bmesh.new()
    cell = 0.1
    cells = set()
    for i in range(26):          # 2.6 m along X
        for j in range(6):       # 0.6 m deep
            cells.add((i, j))
    cells -= {(i, j) for i in range(8, 13) for j in range(2, 5)}
    _slab(bm, cells, cell, 0.90, 0.94, origin=(0.0, -0.6))
    # tray: an open box hanging in the cut-out (separate part)
    sx0, sy0 = 0.8 + 0.01, -0.6 + 0.2 + 0.01
    sx1, sy1 = 1.3 - 0.01, -0.6 + 0.5 - 0.01
    res = bmesh.ops.create_cube(bm, size=1.0)
    for vert in res["verts"]:
        vert.co.x = sx0 if vert.co.x < 0 else sx1
        vert.co.y = sy0 if vert.co.y < 0 else sy1
        vert.co.z = 0.72 if vert.co.z < 0 else 0.93
    cube_faces = {f for vt in res["verts"] for f in vt.link_faces}
    top = [f for f in cube_faces if all(abs(vt.co.z - 0.93) < 1e-6 for vt in f.verts)]
    bmesh.ops.delete(bm, geom=top, context='FACES_ONLY')
    # lockers, doors and handles
    for x0 in (0.0, 0.6, 1.2, 1.8):
        _box(bm, x0 + 0.01, -0.55, 0.1, x0 + 0.59, 0.0, 0.88)
        _box(bm, x0 + 0.03, -0.575, 0.12, x0 + 0.57, -0.55, 0.86)
        _box(bm, x0 + 0.45, -0.60, 0.70, x0 + 0.47, -0.575, 0.80)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if triangulate:
        bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method='BEAUTY', ngon_method='BEAUTY')
    if all_sharp:
        for e in bm.edges:
            e.smooth = False
        for f in bm.faces:
            f.smooth = False
    return _obj_from_bm(bm, name)


def primitive(kind, name):
    if kind == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.5, depth=2)
    elif kind == "torus":
        bpy.ops.mesh.primitive_torus_add(major_radius=1.0, minor_radius=0.25)
    elif kind == "monkey":
        bpy.ops.mesh.primitive_monkey_add()
    elif kind == "plane":
        bpy.ops.mesh.primitive_plane_add(size=4)
    elif kind == "sphere":
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3)
    obj = bpy.context.active_object
    obj.name = name
    return obj
