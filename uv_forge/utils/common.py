"""Shared helpers: preferences and the objects operators work on."""

import bpy

from ..addon import PACKAGE

COLLISION_PREFIXES = ("UCX_", "UBX_", "USP_", "UCP_")


# ---------------------------------------------------------------------------
# Preferences / settings
# ---------------------------------------------------------------------------

class _DefaultPrefs:
    """Fallback used when the add-on is imported without being enabled
    through the add-on manager (e.g. in headless tests)."""
    show_hud = True
    hud_duration = 3.5
    auto_open_uv_editor = False
    ucx_overlay_alpha = 0.18
    show_algorithm = True
    algorithm_speed = 1.0


def get_prefs():
    try:
        return bpy.context.preferences.addons[PACKAGE].preferences
    except (KeyError, AttributeError):
        return _DefaultPrefs()


def settings(context=None):
    context = context or bpy.context
    return context.scene.uvforge


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

def is_collision_name(name):
    return name.upper().startswith(COLLISION_PREFIXES)


def mesh_targets(context):
    """Mesh objects a UV operator should work on (unique mesh data that can be changed)."""
    if context.mode == 'EDIT_MESH':
        candidates = [o for o in context.objects_in_mode if o.type == 'MESH']
    else:
        candidates = [o for o in context.selected_objects if o.type == 'MESH']
        active = context.view_layer.objects.active
        if not candidates and active is not None and active.type == 'MESH' and active.select_get():
            candidates = [active]
    out, seen = [], set()
    for obj in candidates:
        if is_collision_name(obj.name) or not obj.visible_get() or not obj.data.is_editable:
            continue
        key = obj.data.as_pointer()
        if key in seen:
            continue
        seen.add(key)
        out.append(obj)
    return out


def geometry_targets(context):
    """Objects that can produce a collision mesh (meshes, curves, text...)."""
    kinds = {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'}
    objs = context.selected_objects
    if not objs and context.view_layer.objects.active is not None:
        objs = [context.view_layer.objects.active]
    return [o for o in objs if o.type in kinds and not is_collision_name(o.name)]


def uv_poll(context):
    if context.mode == 'EDIT_MESH':
        return any(o.type == 'MESH' for o in context.objects_in_mode)
    if context.mode == 'OBJECT':
        return any(o.type == 'MESH' for o in context.selected_objects)
    return False


def tag_redraw_all(context=None):
    context = context or bpy.context
    wm = getattr(context, "window_manager", None)
    if wm is None:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type in {'VIEW_3D', 'IMAGE_EDITOR'}:
                area.tag_redraw()
