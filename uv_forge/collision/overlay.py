"""Viewport overlay: every UCX/UBX/... object is drawn as a coloured,
translucent shell so collision coverage is obvious at a glance."""

import bpy

try:
    import gpu
    from gpu_extras.batch import batch_for_shader
except Exception:  # pragma: no cover
    gpu = None

from ..utils.common import get_prefs, is_collision_name

_handle = None
_cache = {}


def _key(obj):
    m = obj.matrix_world
    me = obj.data
    return (me.as_pointer(), len(me.vertices), len(me.polygons),
            tuple(round(v, 5) for row in m for v in row))


def _build(obj, tri_shader, line_shader):
    me = obj.data
    m = obj.matrix_world
    verts = [m @ v.co for v in me.vertices]
    if not verts:
        return None
    center = sum(verts, verts[0].copy() * 0.0) / len(verts)
    # inflate a hair so the shell does not z-fight with the render mesh
    size = max((v - center).length for v in verts) or 1.0
    grow = 1.0 + min(0.004, 0.002 / size) if size > 0 else 1.0
    coords = [tuple(center + (v - center) * grow) for v in verts]
    me.calc_loop_triangles()
    tris = [tuple(t.vertices) for t in me.loop_triangles]
    lines = []
    for e in me.edges:
        a, b = e.vertices
        lines.append(coords[a])
        lines.append(coords[b])
    tri_batch = batch_for_shader(tri_shader, 'TRIS', {"pos": coords}, indices=tris)
    line_batch = batch_for_shader(line_shader, 'LINES', {"pos": lines})
    return tri_batch, line_batch


def _draw():
    if gpu is None:
        return
    context = bpy.context
    settings = getattr(context.scene, "uvforge", None)
    if settings is None or not settings.show_ucx_overlay:
        return
    objs = [o for o in context.visible_objects
            if o.type == 'MESH' and is_collision_name(o.name) and o.mode != 'EDIT']
    if not objs:
        return
    region = context.region
    tri_shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    try:
        line_shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
        polyline = True
    except Exception:
        line_shader = tri_shader
        polyline = False
    alpha = getattr(get_prefs(), "ucx_overlay_alpha", 0.18)
    alive = set()
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_test_set('LESS_EQUAL')
    gpu.state.depth_mask_set(False)
    gpu.state.face_culling_set('BACK')
    for obj in objs:
        alive.add(obj.name)
        key = _key(obj)
        cached = _cache.get(obj.name)
        if cached is None or cached[0] != key:
            built = _build(obj, tri_shader, line_shader)
            if built is None:
                continue
            cached = (key, built[0], built[1])
            _cache[obj.name] = cached
        r, g, b, _a = obj.color
        tri_shader.bind()
        tri_shader.uniform_float("color", (r, g, b, alpha))
        cached[1].draw(tri_shader)
        line_shader.bind()
        if polyline:
            line_shader.uniform_float("viewportSize", (region.width, region.height))
            line_shader.uniform_float("lineWidth", 1.6)
        line_shader.uniform_float("color", (r, g, b, 0.9))
        cached[2].draw(line_shader)
    gpu.state.face_culling_set('NONE')
    gpu.state.depth_mask_set(True)
    gpu.state.depth_test_set('NONE')
    gpu.state.blend_set('NONE')
    for name in list(_cache):
        if name not in alive:
            del _cache[name]


def register():
    global _handle
    if bpy.app.background or gpu is None:
        return
    _handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), 'WINDOW', 'POST_VIEW')


def unregister():
    global _handle
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, 'WINDOW')
        _handle = None
    _cache.clear()
