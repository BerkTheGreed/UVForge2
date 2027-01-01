"""Unwrap or remesh a model and make a judgement sheet: four views and the UV layout, or the original beside its quads.

    blender -b --factory-startup -P tools/evaluate.py -- <model.fbx|.obj|shape:name> <preset|REMESH> <out.png> [key=value ...]

key=value pairs go to the operator (e.g. pack_quality=BEST, remesh_quads=3000). shape:name is one of tests/shapes.py.
UVF_ROOT=<folder> runs another UV Forge (an extracted zip) for before/after comparisons."""

import ast
import math
import os
import sys
import tempfile
import time

import addon_utils
import bpy
import numpy as np
from mathutils import Euler, Vector

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.environ.get("UVF_ROOT", PROJECT), os.path.join(PROJECT, "tests")]

import shapes  # noqa: E402
import uvcheck  # noqa: E402

SIZE = 720  # pixels of one picture
VIEWS = ((80, 0), (80, 180), (80, -90), (55, 35))  # tilt and turn of the camera


def load(name):
    """The selected mesh objects of a model"""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon_utils.enable("uv_forge", default_set=True)
    if name.startswith("shape:"):
        getattr(shapes, name[6:])("Shape")
    elif name.lower().endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=name)
    else:
        bpy.ops.wm.obj_import(filepath=name)
    objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    return objs


def setting(text):
    try:
        return ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return text


def show(name, co, faces, color):
    """An object of one color"""
    me = bpy.data.meshes.new(name)
    me.from_pydata(co.tolist(), [], faces.tolist())
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*color, 1.0)
    me.materials.append(mat)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def tubes(obj, edges, radius, color):
    """Edges of an object as thin prisms"""
    m = np.array(obj.matrix_world)
    co = np.array([v.co for v in obj.data.vertices]) @ m[:3, :3].T + m[:3, 3]
    a, b = co[edges[:, 0]], co[edges[:, 1]]
    d = (b - a) / np.maximum(np.linalg.norm(b - a, axis=1), 1e-12)[:, None]
    u = np.cross(d, np.where(np.abs(d[:, :1]) < 0.7, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    u /= np.maximum(np.linalg.norm(u, axis=1), 1e-12)[:, None]
    turn = np.arange(4) * math.pi / 2
    ring = radius * (u[:, None] * np.cos(turn)[None, :, None] + np.cross(d, u)[:, None] * np.sin(turn)[None, :, None])
    corners = np.concatenate([a[:, None] + ring, b[:, None] + ring], 1).reshape(-1, 3)
    sides = np.array([(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)])
    return show("Tubes", corners, (np.arange(len(edges))[:, None, None] * 8 + sides).reshape(-1, 4), color)


def checker(objs):
    img = bpy.data.images.new("Checker", 1024, 1024)
    img.generated_type = 'COLOR_GRID'
    mat = bpy.data.materials.new("Checker")
    node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = img
    mat.node_tree.nodes.active = node
    for o in objs:
        o.data.materials.clear()
        o.data.materials.append(mat)


def layout(obj):
    """The islands of an object as flat faces, every one in a color of its own"""
    me, uv, ids = obj.data, uvcheck.uvs(obj), uvcheck.uv_island_ids(obj)
    flat = bpy.data.meshes.new("Layout")
    flat.from_pydata([(*p, 0.0) for p in uv.tolist()], [], [list(p.loop_indices) for p in me.polygons])
    rng = np.random.default_rng(3)
    colors = np.append(0.25 + 0.7 * rng.random((ids.max() + 1, 3)), np.ones((ids.max() + 1, 1)), 1)
    layer = flat.color_attributes.new("Island", 'FLOAT_COLOR', 'CORNER')
    layer.data.foreach_set("color", np.repeat(colors[ids], [p.loop_total for p in me.polygons], 0).ravel())
    out = bpy.data.objects.new("Layout", flat)
    bpy.context.scene.collection.objects.link(out)
    return out


def picture(objs, tilt, turn, center, size, kind='TEXTURE'):
    """Pixels of a view of some objects"""
    scene = bpy.context.scene
    for o in scene.objects:
        o.hide_render = o not in objs
    if scene.camera is None:
        scene.camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        scene.collection.objects.link(scene.camera)
        scene.world = bpy.data.worlds.new("World")
        scene.world.color = (0.06, 0.06, 0.07)
        scene.render.engine = 'BLENDER_WORKBENCH'
        scene.render.resolution_x = scene.render.resolution_y = SIZE
        scene.view_settings.view_transform = 'Standard'
    camera, shading = scene.camera, scene.display.shading
    shading.color_type, shading.light = kind, 'STUDIO' if kind == 'MATERIAL' else 'FLAT'
    camera.rotation_euler = Euler((math.radians(tilt), 0, math.radians(turn)))
    camera.location = Vector(center) + camera.rotation_euler.to_matrix() @ Vector((0, 0, 2 * size))
    camera.data.type, camera.data.ortho_scale = 'ORTHO', size
    camera.data.clip_start, camera.data.clip_end = 0.5 * size, 4 * size
    scene.render.filepath = os.path.join(tempfile.gettempdir(), "uv_forge_view.png")
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(scene.render.filepath)
    out = np.empty(SIZE * SIZE * 4, np.float32)
    img.pixels.foreach_get(out)
    bpy.data.images.remove(img)
    return out.reshape(SIZE, SIZE, 4)


def main(name, preset, path, *extra):
    objs = load(name)
    settings = {k: setting(v) for k, v in (x.split("=", 1) for x in extra)}
    before = [(len(o.data.polygons), o.copy(), o.data.copy()) for o in objs]
    start = time.perf_counter()
    if preset == 'REMESH':
        res = bpy.ops.uvforge.remesh('INVOKE_DEFAULT', keep_original=False, **settings)
    else:
        res = bpy.ops.uvforge.auto_unwrap('INVOKE_DEFAULT', preset=preset, **settings)
    print(f"{os.path.basename(name)} {preset} {settings} {res} {time.perf_counter() - start:.1f} s")
    corners = np.array([o.matrix_world @ Vector(c) for o in objs for c in o.bound_box])
    center, size = (corners.min(0) + corners.max(0)) / 2, 1.05 * float(np.linalg.norm(np.ptp(corners, 0)))
    shown, sides = list(objs), []
    if preset == 'REMESH':
        for o, (faces, old, mesh) in zip(objs, before):
            count = np.bincount([p.loop_total for p in o.data.polygons], minlength=5)
            print(f"  {o.name}: {faces} faces -> {len(o.data.polygons)}, {count[4]} quads, {count[3]} triangles")
            shown.append(tubes(o, np.array([e.vertices for e in o.data.edges]), size / SIZE * 0.45, (0.05, 0.06, 0.09)))
            old.data = mesh
            bpy.context.scene.collection.objects.link(old)
            sides.append(old)
    else:
        for o in objs:
            print("  " + o.name + ": " + ", ".join(f"{k} {v:.4g}" for k, v in uvcheck.report(o).items()))
            seams = np.array([e.vertices for e in o.data.edges if e.use_seam]).reshape(-1, 2)
            if len(seams):
                shown.append(tubes(o, seams, 0.0018 * size, (1.0, 0.05, 0.05)))
        checker(objs)
        sides.append(layout(objs[0]))
    kind = 'MATERIAL' if preset == 'REMESH' else 'TEXTURE'
    tiles = [picture(shown, tilt, turn, center, size, kind) for tilt, turn in VIEWS]
    last = picture(sides, *VIEWS[0], center, size, kind) if preset == 'REMESH' else \
        picture(sides, 0, 0, (0.5, 0.5, 0.0), 1.02, 'VERTEX')
    half = np.zeros((SIZE // 2, SIZE, 4), np.float32)
    half[..., 3] = 1.0
    sheet = np.hstack([np.vstack([tiles[2], tiles[0]]), np.vstack([tiles[3], tiles[1]]), np.vstack([half, last, half])])
    img = bpy.data.images.new("Sheet", sheet.shape[1], sheet.shape[0])
    img.pixels.foreach_set(sheet.ravel())
    img.filepath_raw, img.file_format = os.path.abspath(path), 'PNG'
    img.save()
    print("sheet", img.filepath_raw)


if __name__ == "__main__":
    main(*sys.argv[sys.argv.index("--") + 1:])
