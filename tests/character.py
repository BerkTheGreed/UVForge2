"""A simple organic test character (one closed mesh, faces -Y like a
Blender character) and a seam-visibility metric."""

import math

import bmesh
import bpy
import numpy as np
from mathutils import Quaternion, Vector


def humanoid(name="Character", resolution=0.06, a_pose=False):
    """``a_pose``: arms hanging beside the body, hands below the crotch (the
    usual pose of game base meshes)."""
    mb = bpy.data.metaballs.new(name + "_mb")
    mb.resolution = resolution
    mb.render_resolution = resolution

    def ball(co, r):
        el = mb.elements.new(type='BALL')
        el.co = co
        el.radius = r

    def capsule(a, b, r):
        a, b = Vector(a), Vector(b)
        el = mb.elements.new(type='CAPSULE')
        el.co = (a + b) * 0.5
        el.radius = r
        el.size_x = (b - a).length * 0.5
        el.rotation = Vector((1, 0, 0)).rotation_difference((b - a).normalized())

    def ellipsoid(co, r, sx, sy, sz):
        el = mb.elements.new(type='ELLIPSOID')
        el.co = co
        el.radius = r
        el.size_x, el.size_y, el.size_z = sx, sy, sz

    ellipsoid((0, 0, 1.25), 0.42, 0.85, 0.55, 1.15)        # torso
    ellipsoid((0, 0, 0.92), 0.38, 0.95, 0.65, 0.6)         # hips
    ball((0, 0, 1.95), 0.33)                                # head
    ball((0, -0.3, 1.93), 0.09)                             # nose (front = -Y)
    capsule((0.0, 0, 1.62), (0, 0, 1.78), 0.13)             # neck
    hand = (0.66, 0, 0.74) if a_pose else (0.95, 0, 1.15)
    capsule((0.42, 0, 1.55), hand, 0.12)                    # right arm
    capsule((-0.42, 0, 1.55), (-hand[0], 0, hand[2]), 0.12)  # left arm
    capsule((0.18, 0, 0.85), (0.22, 0, 0.12), 0.15)         # right leg
    capsule((-0.18, 0, 0.85), (-0.22, 0, 0.12), 0.15)       # left leg
    obj = bpy.data.objects.new(name, mb)
    bpy.context.scene.collection.objects.link(obj)
    for o in list(bpy.context.view_layer.objects):
        if o is not None:
            o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.convert(target='MESH')
    mesh_obj = bpy.context.active_object
    mesh_obj.name = name
    # remove the leftover metaball data user (convert keeps the name)
    return mesh_obj


def cartoon(name="Toon", ratio=0.3, ears=False):
    """A low-poly cartoon character facing -Y: big head with a big nose, a
    mouth groove and eye sockets, a hat, decimated so creases are sharp.
    Its nose and mouth creases used to pull the head/torso border (and
    stretch cuts) across the face."""
    mb = bpy.data.metaballs.new(name + "_mb")
    mb.resolution = 0.045
    mb.render_resolution = 0.045

    def el(kind, co, r, neg=False, size=None):
        e = mb.elements.new(type=kind)
        e.co = co
        e.radius = r
        e.use_negative = neg
        if size:
            e.size_x, e.size_y, e.size_z = size
        return e

    def capsule(a, b, r, neg=False):
        a, b = Vector(a), Vector(b)
        e = el('CAPSULE', (a + b) * 0.5, r, neg)
        e.size_x = (b - a).length * 0.5
        e.rotation = Vector((1, 0, 0)).rotation_difference((b - a).normalized())

    el('ELLIPSOID', (0, 0, 1.25), 0.42, size=(0.85, 0.55, 1.15))       # torso
    el('ELLIPSOID', (0, 0, 0.92), 0.38, size=(0.95, 0.65, 0.6))        # hips
    el('BALL', (0, 0, 1.95), 0.36)                                      # big head
    el('BALL', (0, -0.30, 1.88), 0.17)                                  # big nose
    capsule((-0.13, -0.31, 1.75), (0.13, -0.31, 1.75), 0.06, neg=True)  # mouth groove
    el('BALL', (0.12, -0.36, 2.03), 0.045, neg=True)                    # shallow eye sockets
    el('BALL', (-0.12, -0.36, 2.03), 0.045, neg=True)
    if ears:
        el('ELLIPSOID', (0.27, 0.03, 1.95), 0.16, size=(0.35, 0.8, 1.2))  # ears
        el('ELLIPSOID', (-0.27, 0.03, 1.95), 0.16, size=(0.35, 0.8, 1.2))
    el('ELLIPSOID', (0, 0, 2.20), 0.5, size=(1.0, 1.0, 0.07))           # hat brim
    el('ELLIPSOID', (0, 0, 2.38), 0.3, size=(1.0, 1.0, 0.9))            # hat crown
    capsule((0.0, 0, 1.6), (0, 0, 1.75), 0.13)                          # neck
    capsule((0.42, 0, 1.55), (0.95, 0, 1.15), 0.12)                     # arms
    capsule((-0.42, 0, 1.55), (-0.95, 0, 1.15), 0.12)
    capsule((0.18, 0, 0.85), (0.22, 0, 0.12), 0.15)                     # legs
    capsule((-0.18, 0, 0.85), (-0.22, 0, 0.12), 0.15)
    obj = bpy.data.objects.new(name, mb)
    bpy.context.scene.collection.objects.link(obj)
    for o in list(bpy.context.view_layer.objects):
        if o is not None:
            o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.convert(target='MESH')
    mesh_obj = bpy.context.active_object
    mesh_obj.name = name
    dec = mesh_obj.modifiers.new("dec", 'DECIMATE')
    dec.ratio = ratio
    bpy.ops.object.modifier_apply(modifier=dec.name)
    return mesh_obj


def bust(name="Bust", skull=True):
    """A human head on a neck that is open below, facing -Y, its own mirror image with a line of edges on the plane.
    skull: False leaves the back of the head out"""
    around, rings = 64, 56
    wide = [(-1.7, 0.62), (-1.3, 0.4), (-0.75, 0.38), (-0.5, 0.46), (-0.1, 0.56), (0.35, 0.6)]
    deep = [(-1.7, 0.5), (-1.3, 0.4), (-0.75, 0.42), (-0.6, 0.56), (-0.1, 0.68), (0.35, 0.76)]
    lean = [(-1.7, 0.3), (-1.3, 0.22), (-0.75, 0.12), (-0.6, 0.02), (-0.1, 0.0)]
    # side, height, their widths and the height of every bump: nose, lips, chin, brows, eyes, ears
    bumps = [(0.0, -0.14, 0.13, 0.1, 0.2), (0.0, 0.04, 0.09, 0.14, 0.1), (0.0, -0.33, 0.24, 0.035, 0.05),
             (0.0, -0.43, 0.2, 0.04, 0.05), (0.0, -0.38, 0.26, 0.018, -0.05), (0.0, -0.6, 0.25, 0.09, 0.06)]
    for side in (1, -1):
        bumps += [(side * 0.32, 0.2, 0.3, 0.05, 0.05), (side * 0.38, 0.07, 0.16, 0.07, -0.1),
                  (side * 1.75, 0.0, 0.12, 0.17, 0.16)]
    bm = bmesh.new()
    rows = []
    for z in np.linspace(-1.7, 0.95, rings).tolist():
        top = math.sqrt(1 - max((z - 0.35) / 0.6, 0) ** 2 + 0.0025)
        w, d, y = (float(np.interp(z, *zip(*p))) for p in (wide, deep, lean))
        rows.append([])
        for i in range(around):
            a = math.tau * (i if i <= around / 2 else i - around) / around
            a -= 0.35 * math.sin(a)
            r = sum(h * math.exp(-((a - b) / u) ** 2 - ((z - c) / v) ** 2) for b, c, u, v, h in bumps)
            rows[-1].append(bm.verts.new(((w * top + r) * math.sin(a), y - (d * top + r) * math.cos(a), z)))
    for a, b in zip(rows, rows[1:]):
        for i in range(around):
            j = (i + 1) % around
            bm.faces.new((a[i], a[j], b[j], b[i]))
    bm.faces.new(rows[-1])
    if not skull:
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_center_median().z > 0.3
                                   and f.calc_center_median().y > -0.2], context='FACES')
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    return obj


def visible(obj, front='-Y'):
    """Visibility of every vertex as the add-on sees it"""
    from uv_forge.uv import visibility
    from uv_forge.uv.target import Target
    return visibility.compute([Target(obj, obj.data, None).shape], front)[0]


def cartoon_face_seams(obj, front='-Y'):
    """Seam length on the visible face of :func:`cartoon` (chin to hat brim, nose included)."""
    vis = visible(obj, front)
    total = 0.0
    for e in obj.data.edges:
        if e.use_seam:
            i, j = e.vertices
            a, b = obj.data.vertices[i].co, obj.data.vertices[j].co
            mid = (a + b) * 0.5
            if 1.70 < mid.z < 2.12 and mid.y < -0.15 and abs(mid.x) < 0.30 and 0.5 * (vis[i] + vis[j]) > 0.5:
                total += (a - b).length
    return total


def place_guides(obj, guides):
    """Guides by ray from the front: [(kind, (x, z)), ...] (model faces -Y)."""
    from mathutils.bvhtree import BVHTree
    bvh = BVHTree.FromPolygons([v.co for v in obj.data.vertices], [tuple(p.vertices) for p in obj.data.polygons])
    for kind, (x, z) in guides:
        hit = bvh.ray_cast(Vector((x, -3.0, z)), Vector((0.0, 1.0, 0.0)))
        g = obj.uvforge_guides.add()
        g.kind = kind
        g.co = hit[0]
        g.normal = hit[1]


def tire(name="Tire", segments=40):
    """Tyre with tread blocks, sidewall rings and a hub: lots of small and
    some ring shaped islands, like a real vehicle wheel."""
    bpy.ops.mesh.primitive_cylinder_add(vertices=segments, radius=1.0, depth=0.6)
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_euler = (0.0, math.radians(90.0), 0.0)
    bpy.ops.object.transform_apply(rotation=True)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    caps = [f for f in bm.faces if len(f.verts) > 4]
    # sidewall rings + hub on both sides
    res = bmesh.ops.inset_region(bm, faces=caps, thickness=0.25, depth=0.0, use_even_offset=True)
    inner = [f for f in bm.faces if len(f.verts) > 4]
    res2 = bmesh.ops.inset_region(bm, faces=inner, thickness=0.15, depth=-0.08, use_even_offset=True)
    del res, res2
    # tread blocks on every other side face
    side = [f for f in bm.faces if len(f.verts) == 4 and abs(f.normal.x) < 0.2]
    blocks = side[::2]
    out = bmesh.ops.extrude_discrete_faces(bm, faces=blocks)
    for f in out["faces"]:
        n = f.normal.copy()
        for v in f.verts:
            v.co += n * 0.06
    bm.normal_update()
    bm.to_mesh(obj.data)
    bm.free()
    return obj


def seam_report(obj, front='-Y'):
    """Seam length and how visible it is (same model the add-on uses)."""
    vis, m = visible(obj, front), obj.matrix_world
    places = [m @ v.co for v in obj.data.vertices]
    total = weighted = front_len = face_front = 0.0
    for e in obj.data.edges:
        if not e.use_seam:
            continue
        i, j = e.vertices
        length = (places[i] - places[j]).length
        v = 0.5 * (vis[i] + vis[j])
        total += length
        weighted += length * v
        if v > 0.5:
            front_len += length
            mid = (places[i] + places[j]) * 0.5
            # the face of the test humanoid: front of the head ball, nose excluded
            if mid.z > 1.84 and mid.y < -0.12 and (mid - Vector((0.0, -0.3, 1.93))).length > 0.12:
                face_front += length
    return dict(seam_length=total,
                visible_ratio=weighted / total if total else 0.0,
                front_ratio=front_len / total if total else 0.0,
                face_front=face_front)
