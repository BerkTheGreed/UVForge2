"""Checker material, texel density and lightmap UV helpers."""

import json
import math

import bpy
import numpy as np

from . import engine, pipeline
from .islands import Islands, relax, straighten
from .solver import Solver
from .surface import read
from .target import reading

CHECKER_MAT = "UVForge_Checker"
CHECKER_KEY = "uvforge_checker"
LIGHTMAP_NAME = "UVMap_Lightmap"
STRAIGHT = 0.3  # stretch an island may get when the user asks for a straight one


# ---------------------------------------------------------------------------
# Checker
# ---------------------------------------------------------------------------

def _checker_image(size, pattern):
    name = f"UVForge_{pattern.title().replace('_', '')}_{size}"
    img = bpy.data.images.get(name)
    if img is None:
        img = bpy.data.images.new(name, size, size, alpha=False)
        img.generated_type = pattern
    return img


def checker_material(size=1024, pattern='COLOR_GRID', tiling=1.0):
    img = _checker_image(size, pattern)
    mat = bpy.data.materials.get(CHECKER_MAT)
    if mat is None:
        mat = bpy.data.materials.new(CHECKER_MAT)
    tree = mat.node_tree
    nodes = tree.nodes
    tex = nodes.get("UVForge Image")
    if tex is None:
        nodes.clear()
        out = nodes.new("ShaderNodeOutputMaterial")
        out.location = (420, 0)
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (140, 0)
        tex = nodes.new("ShaderNodeTexImage")
        tex.name = "UVForge Image"
        tex.location = (-200, 0)
        mapping = nodes.new("ShaderNodeMapping")
        mapping.name = "UVForge Mapping"
        mapping.location = (-400, 0)
        coord = nodes.new("ShaderNodeTexCoord")
        coord.location = (-600, 0)
        tree.links.new(coord.outputs["UV"], mapping.inputs["Vector"])
        tree.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
        tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        tree.links.new(bsdf.outputs[0], out.inputs["Surface"])
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = 0.7
    tex.image = img
    mapping = nodes.get("UVForge Mapping")
    if mapping is not None:
        mapping.inputs["Scale"].default_value = (tiling, tiling, 1.0)
    return mat, img


def has_checker(obj):
    return CHECKER_KEY in obj.keys()


def apply_checker(obj, mat):
    if obj.type != 'MESH' or has_checker(obj):
        return False
    added = 0
    if len(obj.material_slots) == 0:
        obj.data.materials.append(None)
        added = 1
    state = []
    for slot in obj.material_slots:
        own = slot.material.name if (slot.link == 'OBJECT' and slot.material) else ""
        state.append((slot.link, own))
        slot.link = 'OBJECT'
        slot.material = mat
    obj[CHECKER_KEY] = json.dumps({"slots": state, "added": added})
    return True


def remove_checker(obj):
    if not has_checker(obj):
        return False
    try:
        data = json.loads(obj[CHECKER_KEY])
    except Exception:
        data = {"slots": [], "added": 0}
    for slot, (link, own) in zip(obj.material_slots, data.get("slots", [])):
        slot.link = 'OBJECT'
        slot.material = bpy.data.materials.get(own) if own else None
        slot.link = link
    if data.get("added") and obj.type == 'MESH' and len(obj.data.materials):
        obj.data.materials.pop(index=len(obj.data.materials) - 1)
    del obj[CHECKER_KEY]
    return True


def set_viewport_checker(context, on, image=None):
    """Show textures in Solid mode (and the checker behind UVs) while the
    checker is on; restore the previous shading afterwards."""
    settings = context.scene.uvforge
    screen = context.screen
    if screen is None:
        return
    for area in screen.areas:
        if area.type == 'VIEW_3D':
            shading = area.spaces.active.shading
            if on:
                if shading.type == 'SOLID' and shading.color_type != 'TEXTURE':
                    if not settings.checker_prev_shading:
                        settings.checker_prev_shading = shading.color_type
                    shading.color_type = 'TEXTURE'
            elif settings.checker_prev_shading and shading.color_type == 'TEXTURE':
                shading.color_type = settings.checker_prev_shading
        elif area.type == 'IMAGE_EDITOR':
            space = area.spaces.active
            if on and image is not None and space.image is None:
                space.image = image
            elif not on and space.image is not None and space.image.name.startswith("UVForge_"):
                space.image = None
    if not on:
        settings.checker_prev_shading = ""


# ---------------------------------------------------------------------------
# Texel density
# ---------------------------------------------------------------------------


def _density(found):
    """UV area per surface of all islands together"""
    return sum(float(i.room().sum()) for _t, i in found) / max(sum(float(i.area.sum()) for _t, i in found), 1e-30)


def _in_place(found, change):
    """Changes the islands of the targets and puts the middle of each back where it was. Returns the number of
    islands."""
    for t, islands in found:
        before = sum(islands.boxes())
        change(islands)
        islands.move(0.5 * (before - sum(islands.boxes())))
        t.write(uv=islands.uv)
    return sum(islands.n for _t, islands in found)


def measure_td(context, objects, use_selection, texture_size):
    """Pixels per meter, 0 without UVs."""
    with reading(objects, use_selection) as targets:
        return math.sqrt(_density(pipeline.with_uvs(targets))) * texture_size


def set_td(context, objects, use_selection, texture_size, target, average_only=False):
    """Scales every island to the target density or to the average of all, returns their number."""
    with reading(objects, use_selection) as targets:
        found = pipeline.with_uvs(targets)
        ratio = _density(found) if average_only else (target / texture_size) ** 2
        return _in_place(found, lambda islands: islands.even(ratio))


# ---------------------------------------------------------------------------
# Straighten, relax and orient: islands keep their size and place
# ---------------------------------------------------------------------------


def _reshape(objects, use_selection, shape, stand):
    """Gives the islands that ``shape`` finds a better form for their new one, returns how many. stand(islands, before)
    turns them. None when no object has a UV map."""
    count = None
    with reading(objects, use_selection) as targets, Solver() as solver:
        for t in targets:
            if t.uv is None:
                continue
            old = t.layout(t.uv)
            (new,), (done,) = shape([old], solver)
            before, islands = Islands(old), Islands(new)
            done = done[np.unique(old.lab)]
            stand(islands, before)
            islands.scale(np.sqrt(before.room() / np.maximum(islands.room(), 1e-30)))
            islands.move(0.5 * (sum(before.boxes()) - sum(islands.boxes())))
            t.write(uv=np.where(done[islands.corner][:, None], islands.uv, before.uv))
            count = (count or 0) + int(done.sum())
    return count


def straighten_islands(context, objects, use_selection, upright):
    """Lays grids and strips out straight, returns how many changed."""

    def shape(layouts, solver):
        return straighten(layouts, solver, STRAIGHT, every=True)

    return _reshape(objects, use_selection, shape, lambda islands, before: islands.orient(upright))


def relax_islands(context, objects, use_selection, steps):
    """Takes the stretch out of the islands, returns how many got better."""
    return _reshape(objects, use_selection, lambda layouts, solver: relax(layouts, solver, steps), Islands.match)


def orient_islands(context, objects, use_selection, upright):
    """Turns the sides of the islands along the axes, returns the number of islands."""
    with reading(objects, use_selection) as targets:
        return _in_place(pipeline.with_uvs(targets), lambda islands: islands.orient(upright))


# ---------------------------------------------------------------------------
# Lightmap UV (second UV channel for Unreal)
# ---------------------------------------------------------------------------


def make_lightmap(context, objects, resolution, padding_px, info=None):
    """Packs the islands of the first UV map, all at one density, into a map of their own. What lies on itself there is
    unwrapped again. Returns the number of objects."""
    opts = pipeline.make_options(texture_size=resolution, padding_px=padding_px, upright=False, fill_gaps=False)
    count = 0
    with reading(objects, hidden=True) as targets:
        for t in targets:
            layers = t.me.uv_layers
            if not layers or layers.get(LIGHTMAP_NAME) is None and len(layers) >= 8:
                continue
            islands = Islands(engine.untangle(t.layout(read(layers[0].uv, "vector", 2, float))))
            islands.even()
            pipeline.pack([pipeline.Item(islands)], opts, info)
            t.write(uv=islands.uv, name=LIGHTMAP_NAME)
            count += 1
    return count
