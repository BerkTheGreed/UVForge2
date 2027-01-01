"""Animated toast notifications drawn directly in the 3D viewport and the
UV editor with the ``gpu`` / ``blf`` modules.

``show("Unwrapped 3 objects", "42 islands - 81% coverage", kind='SUCCESS')``
"""

import time

import bpy
import blf

try:
    import gpu
    from gpu_extras.batch import batch_for_shader
except Exception:  # pragma: no cover - gpu is unavailable in some builds
    gpu = None

from .common import get_prefs, tag_redraw_all

_state = {
    "title": "",
    "body": "",
    "kind": "INFO",
    "start": 0.0,
    "duration": 3.5,
}
_handles = []
_timer_running = False

ACCENT = {
    "INFO": (0.30, 0.64, 1.00),
    "SUCCESS": (0.30, 0.85, 0.52),
    "WARNING": (1.00, 0.62, 0.22),
    "ERROR": (1.00, 0.36, 0.36),
}


def show(title, body="", kind="INFO", duration=None):
    prefs = get_prefs()
    if not getattr(prefs, "show_hud", True) or bpy.app.background:
        return
    _state["title"] = str(title)
    _state["body"] = str(body)
    _state["kind"] = kind if kind in ACCENT else "INFO"
    _state["start"] = time.monotonic()
    _state["duration"] = float(duration if duration is not None else getattr(prefs, "hud_duration", 3.5))
    _ensure_timer()
    tag_redraw_all()


def _ensure_timer():
    global _timer_running
    if _timer_running:
        return
    _timer_running = True
    bpy.app.timers.register(_tick, first_interval=0.03)


def _tick():
    global _timer_running
    tag_redraw_all()
    if time.monotonic() - _state["start"] > _state["duration"] + 0.4:
        _timer_running = False
        tag_redraw_all()
        return None
    return 0.03


def _rounded_rect(x, y, w, h, r, segments=6):
    import math
    r = max(0.0, min(r, w * 0.5, h * 0.5))
    pts = []
    corners = (
        (x + w - r, y + h - r, 0.0),
        (x + r, y + h - r, math.pi * 0.5),
        (x + r, y + r, math.pi),
        (x + w - r, y + r, math.pi * 1.5),
    )
    for cx, cy, a0 in corners:
        for i in range(segments + 1):
            a = a0 + (math.pi * 0.5) * i / segments
            pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r))
    center = (x + w * 0.5, y + h * 0.5)
    verts = [center] + pts + [pts[0]]
    indices = [(0, i, i + 1) for i in range(1, len(verts) - 1)]
    return verts, indices


def _draw_rect(shader, x, y, w, h, r, color):
    verts, indices = _rounded_rect(x, y, w, h, r)
    batch = batch_for_shader(shader, 'TRIS', {"pos": verts}, indices=indices)
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


def _draw():
    if gpu is None or not _state["title"]:
        return
    elapsed = time.monotonic() - _state["start"]
    duration = _state["duration"]
    if elapsed > duration + 0.4:
        return
    # ease in (slide + fade) and fade out
    t_in = min(1.0, elapsed / 0.18)
    t_out = 1.0 if elapsed < duration else max(0.0, 1.0 - (elapsed - duration) / 0.4)
    alpha = t_in * t_out
    if alpha <= 0.001:
        return

    region = bpy.context.region
    if region is None:
        return
    ui = bpy.context.preferences.system.ui_scale
    font_id = 0
    title_size = int(15 * ui)
    body_size = int(12 * ui)

    blf.size(font_id, title_size)
    tw, th = blf.dimensions(font_id, _state["title"])
    lines = [s for s in _state["body"].split("\n") if s] if _state["body"] else []
    bw = 0
    blf.size(font_id, body_size)
    bh = blf.dimensions(font_id, "Ag")[1]
    for line in lines:
        bw = max(bw, blf.dimensions(font_id, line)[0])

    pad_x, pad_y = 16 * ui, 12 * ui
    accent_w = 4 * ui
    width = max(tw, bw) + pad_x * 2 + accent_w + 6 * ui
    height = th + pad_y * 2 + len(lines) * (bh + 7 * ui)
    # centre in the part of the region not covered by overlapping sidebars
    left, right = 0.0, float(region.width)
    area = bpy.context.area
    if area is not None and bpy.context.preferences.system.use_region_overlap:
        for r in area.regions:
            if r.width <= 1 or r.height <= 1:
                continue
            if r.type == 'UI' and r.x > region.x + region.width * 0.5:
                right = min(right, r.x - region.x)
            elif r.type == 'TOOLS' and r.x < region.x + region.width * 0.5:
                left = max(left, r.x - region.x + r.width)
    x = left + (right - left - width) * 0.5
    y = region.height - height - (46 * ui) + (1.0 - t_in) * 14 * ui

    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')
    accent = ACCENT[_state["kind"]]
    # soft shadow
    _draw_rect(shader, x + 2 * ui, y - 3 * ui, width, height, 9 * ui, (0, 0, 0, 0.28 * alpha))
    # body
    _draw_rect(shader, x, y, width, height, 9 * ui, (0.085, 0.09, 0.105, 0.94 * alpha))
    # accent pill
    _draw_rect(shader, x + 8 * ui, y + 8 * ui, accent_w, height - 16 * ui, accent_w * 0.5,
               (*accent, 0.95 * alpha))

    text_x = x + 8 * ui + accent_w + pad_x * 0.75
    blf.size(font_id, title_size)
    blf.color(font_id, 0.96, 0.97, 1.0, alpha)
    ty = y + height - pad_y - th
    blf.position(font_id, text_x, ty, 0)
    blf.draw(font_id, _state["title"])
    blf.size(font_id, body_size)
    for k, line in enumerate(lines):
        if k == 0:
            blf.color(font_id, 0.72, 0.75, 0.80, alpha)
        else:   # what the shape analysis found
            blf.color(font_id, 0.55 + 0.4 * accent[0], 0.55 + 0.4 * accent[1], 0.55 + 0.4 * accent[2], alpha)
        blf.position(font_id, text_x, y + pad_y + (len(lines) - 1 - k) * (bh + 7 * ui), 0)
        blf.draw(font_id, line)
    gpu.state.blend_set('NONE')


def register():
    if bpy.app.background or gpu is None:
        return
    _handles.append((bpy.types.SpaceView3D,
                     bpy.types.SpaceView3D.draw_handler_add(_draw, (), 'WINDOW', 'POST_PIXEL')))
    _handles.append((bpy.types.SpaceImageEditor,
                     bpy.types.SpaceImageEditor.draw_handler_add(_draw, (), 'WINDOW', 'POST_PIXEL')))


def unregister():
    global _timer_running
    for space, handle in _handles:
        try:
            space.draw_handler_remove(handle, 'WINDOW')
        except Exception:
            pass
    _handles.clear()
    if _timer_running and bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    _timer_running = False
