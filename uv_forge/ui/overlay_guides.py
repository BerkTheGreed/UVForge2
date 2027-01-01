"""Viewport drawing for guides and for the algorithm playback.

* Guide markers: a stem standing on the surface with a colored name tag.
* While placing guides: live region preview (every face tinted with the region it will belong to, areas and the face in
  colors of their own), a ghost marker under the mouse and a clickable palette of marker kinds.
* Algorithm playback after Auto Unwrap / Auto Seams: the face that was found, regions growing from the guides, seams
  appearing by the reason they are there and islands forming.
"""

import math
import time

import bpy
import blf
import numpy as np
from bpy_extras.view3d_utils import location_3d_to_region_2d, region_2d_to_origin_3d, region_2d_to_vector_3d
from mathutils import Vector

try:
    import gpu
    from gpu_extras.batch import batch_for_shader
except Exception:  # pragma: no cover
    gpu = None

from ..uv import guides as gd
from ..uv.recorder import STAGES
from ..uv.surface import components, read
from ..uv.target import Target
from ..utils import hud
from ..utils.common import get_prefs, tag_redraw_all

_handles = []
session = None        # placement session (uv/guide_ops.py) or None
playback = None       # running Playback or None
_shaders = {}


# ---------------------------------------------------------------------------
# Shaders
# ---------------------------------------------------------------------------

def _builtin(name):
    sh = _shaders.get(name)
    if sh is None:
        try:
            sh = gpu.shader.from_builtin(name)
        except Exception:
            sh = False
        _shaders[name] = sh
    return sh or None


def _stamp_shader():
    """Faces with a reveal time ("stamp"): one batch, animated by a uniform."""
    sh = _shaders.get("stamp")
    if sh is not None:
        return sh or None
    try:
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4', 'viewProj')
        info.push_constant('FLOAT', 'progress')
        info.push_constant('FLOAT', 'fade')
        info.push_constant('FLOAT', 'glow')
        info.vertex_in(0, 'VEC3', 'pos')
        info.vertex_in(1, 'VEC4', 'color')
        info.vertex_in(2, 'FLOAT', 'stamp')
        iface = gpu.types.GPUStageInterfaceInfo("uvforge_stamp_iface")
        iface.smooth('VEC4', 'vColor')
        iface.smooth('FLOAT', 'vStamp')
        info.vertex_out(iface)
        info.fragment_out(0, 'VEC4', 'fragColor')
        info.vertex_source(
            "void main() {\n"
            "  vColor = color;\n"
            "  vStamp = stamp;\n"
            "  gl_Position = viewProj * vec4(pos, 1.0);\n"
            "}\n")
        info.fragment_source(
            "void main() {\n"
            "  if (vStamp > progress) { discard; }\n"
            "  float flash = clamp(1.0 - (progress - vStamp) * glow, 0.0, 1.0);\n"
            "  vec3 c = mix(vColor.rgb, vec3(1.0), flash * 0.6);\n"
            "  fragColor = vec4(c, min(1.0, vColor.a * (1.0 + flash)) * fade);\n"
            "}\n")
        sh = gpu.shader.create_from_info(info)
        _shaders["stamp_info"] = (info, iface)   # keep the descriptions alive
    except Exception as exc:  # old/unsupported backend: per-frame batches
        print("UV Forge: animated overlay shader unavailable:", exc)
        sh = False
    _shaders["stamp"] = sh
    return sh or None


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------

class Skin:
    """The mesh of an object to draw on.

    places        of the vertices in world space, lifted a little off the surface
    edges, tris   their vertices, poly: polygon of every triangle
    count         number of polygons
    """

    def __init__(self, obj):
        co, normal, self.edges, self.tris = Target(obj, obj.data, None).shape
        self.places = co + normal * (0.0012 * gd.object_size(obj) + 1e-5)
        self.poly = read(obj.data.loop_triangles, "polygon_index", 1, int)
        self.count = len(obj.data.polygons)

    def lines(self, edges):
        """The two ends of every one of the edges"""
        return self.places[self.edges[edges]]


class FaceLayer:
    """Tinted polygons with a reveal stamp each (0..1)."""

    def __init__(self, skin, rgba, stamp=None):
        """rgba: color of every polygon, those with alpha 0 are not drawn"""
        rgba = np.asarray(rgba, dtype=np.float32)[skin.poly]
        keep = rgba[:, 3] > 0.0
        rgba = rgba[keep]
        stamp = np.zeros(len(rgba), np.float32) if stamp is None else np.asarray(stamp, np.float32)[skin.poly[keep]]
        self.pos = skin.places[skin.tris[keep].reshape(-1)].astype(np.float32)
        self.col = np.repeat(rgba, 3, axis=0)
        self.stamp = np.repeat(stamp, 3)
        self.batch = None
        self._fallback = None

    def __bool__(self):
        return len(self.pos) > 0

    def draw(self, progress=1.0, fade=1.0, glow=8.0):
        if not len(self.pos) or fade <= 0.001:
            return
        sh = _stamp_shader()
        if sh is not None:
            if self.batch is None:
                self.batch = batch_for_shader(sh, 'TRIS', {"pos": self.pos, "color": self.col,
                                                           "stamp": self.stamp})
            sh.bind()
            sh.uniform_float("viewProj", bpy.context.region_data.perspective_matrix)
            sh.uniform_float("progress", float(progress))
            sh.uniform_float("fade", float(fade))
            sh.uniform_float("glow", float(glow))
            self.batch.draw(sh)
            return
        sh = _builtin('SMOOTH_COLOR')
        if sh is None:
            return
        key = round(min(progress, 1.0), 2)
        if self._fallback is None or self._fallback[0] != key:
            mask = self.stamp <= progress
            col = self.col[mask].copy()
            col[:, 3] *= fade
            self._fallback = (key, batch_for_shader(sh, 'TRIS', {"pos": self.pos[mask], "color": col}))
        sh.bind()
        self._fallback[1].draw(sh)


class LineLayer:
    """Edges drawn progressively (stamp per edge), with a soft dark halo."""

    def __init__(self, segments, rgba, stamps=None, width=3.2):
        self.seg = np.asarray(segments, dtype=np.float32).reshape(-1, 2, 3)
        self.rgba = rgba
        n = len(self.seg)
        self.stamps = np.zeros(n, dtype=np.float32) if stamps is None else np.asarray(stamps, np.float32)
        self._order = np.argsort(self.stamps, kind='stable')
        self._sorted = self.stamps[self._order]
        self.width = width
        self._cache = None

    def __bool__(self):
        return len(self.seg) > 0

    def draw(self, progress=1.0, fade=1.0):
        if not len(self.seg) or fade <= 0.001:
            return
        sh = _builtin('POLYLINE_UNIFORM_COLOR')
        if sh is None:
            return
        count = int(np.searchsorted(self._sorted, progress, side='right'))
        if count <= 0:
            return
        if self._cache is None or self._cache[0] != count:
            pos = self.seg[self._order[:count]].reshape(-1, 3)
            self._cache = (count, batch_for_shader(sh, 'LINES', {"pos": pos}))
        region = bpy.context.region
        sh.bind()
        sh.uniform_float("viewportSize", (region.width, region.height))
        r, g, b, a = self.rgba
        sh.uniform_float("lineWidth", self.width + 3.5)
        sh.uniform_float("color", (0.0, 0.0, 0.0, 0.55 * a * fade))
        self._cache[1].draw(sh)
        sh.uniform_float("lineWidth", self.width)
        sh.uniform_float("color", (r, g, b, a * fade))
        self._cache[1].draw(sh)


def _chain_order(edges_vv):
    """Stamps that make a set of edges appear as if drawn with a pen:
    breadth-first through shared vertices, one connected piece at a time."""
    n = len(edges_vv)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    by_vert = {}
    for i, (a, b) in enumerate(edges_vv):
        by_vert.setdefault(int(a), []).append(i)
        by_vert.setdefault(int(b), []).append(i)
    rank = np.full(n, -1, dtype=np.int64)
    k = 0
    for start in range(n):
        if rank[start] >= 0:
            continue
        queue = [start]
        rank[start] = k
        k += 1
        head = 0
        while head < len(queue):
            i = queue[head]
            head += 1
            for v in edges_vv[i]:
                for j in by_vert.get(int(v), ()):
                    if rank[j] < 0:
                        rank[j] = k
                        k += 1
                        queue.append(j)
    return (rank.astype(np.float32) + 1.0) / float(n)


# ---------------------------------------------------------------------------
# 2D helpers
# ---------------------------------------------------------------------------

def _rounded(x, y, w, h, r, seg=5):
    r = max(0.0, min(r, w * 0.5, h * 0.5))
    pts = []
    for cx, cy, a0 in ((x + w - r, y + h - r, 0.0), (x + r, y + h - r, 0.5 * math.pi),
                       (x + r, y + r, math.pi), (x + w - r, y + r, 1.5 * math.pi)):
        for i in range(seg + 1):
            a = a0 + 0.5 * math.pi * i / seg
            pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r))
    center = (x + w * 0.5, y + h * 0.5)
    verts = [center] + pts + [pts[0]]
    return verts, [(0, i, i + 1) for i in range(1, len(verts) - 1)]


def rect(x, y, w, h, r, color):
    sh = _builtin('UNIFORM_COLOR')
    verts, idx = _rounded(x, y, w, h, r)
    batch = batch_for_shader(sh, 'TRIS', {"pos": verts}, indices=idx)
    sh.bind()
    sh.uniform_float("color", color)
    batch.draw(sh)


def disc(x, y, r, color, seg=20):
    sh = _builtin('UNIFORM_COLOR')
    verts = [(x, y)] + [(x + math.cos(2 * math.pi * i / seg) * r, y + math.sin(2 * math.pi * i / seg) * r)
                        for i in range(seg + 1)]
    batch = batch_for_shader(sh, 'TRIS', {"pos": verts}, indices=[(0, i, i + 1) for i in range(1, seg + 1)])
    sh.bind()
    sh.uniform_float("color", color)
    batch.draw(sh)


def text(x, y, s, size, color, center=False):
    ui = bpy.context.preferences.system.ui_scale
    blf.size(0, int(size * ui))
    if center:
        w, h = blf.dimensions(0, s)
        x -= w * 0.5
        y -= h * 0.5
    blf.color(0, *color)
    blf.position(0, x, y, 0)
    blf.draw(0, s)


def text_size(s, size):
    ui = bpy.context.preferences.system.ui_scale
    blf.size(0, int(size * ui))
    return blf.dimensions(0, s)


def _tangent_circle(center, normal, radius, seg=48):
    n = normal.normalized() if normal.length > 1e-9 else Vector((0.0, 0.0, 1.0))
    a = n.orthogonal().normalized()
    b = n.cross(a)
    pts = []
    for i in range(seg):
        t0 = 2 * math.pi * i / seg
        t1 = 2 * math.pi * (i + 1) / seg
        pts.append(center + (a * math.cos(t0) + b * math.sin(t0)) * radius)
        pts.append(center + (a * math.cos(t1) + b * math.sin(t1)) * radius)
    return pts


# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------

def marker_geometry(obj, g, size):
    """World base point, stem tip and normal of a guide."""
    m = obj.matrix_world
    p = m @ Vector(g.co)
    n = (m.to_3x3().inverted_safe().transposed() @ Vector(g.normal))
    n = n.normalized() if n.length > 1e-9 else Vector((0.0, 0.0, 1.0))
    tip = p + n * (size * 0.045)
    return p, tip, n


def _occluded(placed, region, rv3d, p):
    """True when the surface point ``p`` is hidden behind the model."""
    co2 = location_3d_to_region_2d(region, rv3d, p)
    if co2 is None:
        return True
    origin = region_2d_to_origin_3d(region, rv3d, co2)
    dist = placed.target.surface.tree.ray_cast(origin, region_2d_to_vector_3d(region, rv3d, co2))[3]
    return dist is not None and dist < (p - origin).length - placed.size * 0.01


def draw_markers_3d(objs, hover=None):
    sh = _builtin('POLYLINE_UNIFORM_COLOR')
    if sh is None:
        return
    region = bpy.context.region
    for obj in objs:
        size = gd.object_size(obj)
        for i, g in enumerate(obj.uvforge_guides):
            p, tip, n = marker_geometry(obj, g, size)
            col = gd.kind_color(g.kind)
            hot = hover is not None and hover == (obj.name, i)
            sh.bind()
            sh.uniform_float("viewportSize", (region.width, region.height))
            sh.uniform_float("lineWidth", 3.0 if hot else 2.2)
            sh.uniform_float("color", (*col, 1.0))
            batch_for_shader(sh, 'LINES', {"pos": [p, tip]}).draw(sh)
            pts = _tangent_circle(p, n, size * (0.012 if not hot else 0.016), 20)
            batch_for_shader(sh, 'LINES', {"pos": pts}).draw(sh)
            if gd.is_area(g.kind):
                radius = g.radius if g.radius > 0 else gd.DEFAULT_RADIUS * size
                sh.uniform_float("lineWidth", 1.6)
                sh.uniform_float("color", (*col, 0.75 if hot else 0.45))
                batch_for_shader(sh, 'LINES', {"pos": _tangent_circle(p, n, radius)}).draw(sh)


def draw_markers_2d(objs, hover=None, sess=None):
    region = bpy.context.region
    rv3d = bpy.context.region_data
    if rv3d is None:
        return
    ui = bpy.context.preferences.system.ui_scale
    for obj in objs:
        size = gd.object_size(obj)
        placed = sess.objects.get(obj.name) if sess is not None else None
        for i, g in enumerate(obj.uvforge_guides):
            p, tip, _n = marker_geometry(obj, g, size)
            co2 = location_3d_to_region_2d(region, rv3d, tip)
            if co2 is None:
                continue
            hidden = placed is not None and _occluded(placed, region, rv3d, p)
            alpha = 0.35 if hidden else 1.0
            hot = hover is not None and hover == (obj.name, i)
            label = gd.kind_name(g.kind)
            if g.kind == 'PART':
                label = f"Part {sum(1 for x in list(obj.uvforge_guides)[:i] if x.kind == 'PART') + 1}"
            w, h = text_size(label, 11)
            pad = 6 * ui
            bw = w + pad * 2 + 10 * ui
            bh = h + pad * 1.4
            x = co2.x - bw * 0.5
            y = co2.y + 3 * ui
            col = gd.kind_color(g.kind)
            if hot:
                rect(x - 2 * ui, y - 2 * ui, bw + 4 * ui, bh + 4 * ui, bh * 0.5 + 2 * ui, (1, 1, 1, 0.9 * alpha))
            rect(x, y, bw, bh, bh * 0.5, (0.07, 0.075, 0.09, 0.88 * alpha))
            disc(x + pad + 2 * ui, y + bh * 0.5, 4.5 * ui, (*col, alpha))
            text(x + pad + 10 * ui, y + pad * 0.75, label, 11, (0.95, 0.96, 1.0, alpha))


# ---------------------------------------------------------------------------
# Placement session drawing
# ---------------------------------------------------------------------------

PALETTE_KEYS = ("1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "-")


def palette_layout(region):
    """Screen rectangles of the kind chips (also used for clicks)."""
    ui = bpy.context.preferences.system.ui_scale
    chips = []
    widths = []
    kinds = [k for k in gd.KINDS if k[0] in gd.palette_kinds(bpy.context.scene.uvforge.guide_kind)]
    for k in kinds:
        w, _h = text_size(k[1], 11)
        widths.append(w + 34 * ui)
    gap = 4 * ui
    total = sum(widths) + gap * (len(widths) - 1)
    scale = 1.0
    avail = region.width - 24 * ui
    if total > avail:
        scale = avail / total
    x = (region.width - total * scale) * 0.5
    y = 18 * ui
    h = 26 * ui
    for k, w in zip(kinds, widths):
        chips.append((k[0], x, y, w * scale, h))
        x += (w + gap) * scale
    return chips


def _draw_palette(sess):
    region = bpy.context.region
    ui = bpy.context.preferences.system.ui_scale
    current = bpy.context.scene.uvforge.guide_kind
    chips = palette_layout(region)
    if not chips:
        return
    x0 = chips[0][1] - 8 * ui
    x1 = chips[-1][1] + chips[-1][3] + 8 * ui
    rect(x0, chips[0][2] - 8 * ui, x1 - x0, chips[0][4] + 16 * ui, 12 * ui, (0.06, 0.065, 0.08, 0.86))
    for n, (kind, x, y, w, h) in enumerate(chips):
        col = gd.kind_color(kind)
        on = kind == current
        if on:
            rect(x, y, w, h, h * 0.5, (*col, 0.95))
        else:
            rect(x, y, w, h, h * 0.5, (0.16, 0.17, 0.2, 0.9))
        disc(x + 12 * ui, y + h * 0.5, 5 * ui, (*col, 1.0) if not on else (0.07, 0.07, 0.09, 1.0))
        name = gd.kind_name(kind)
        tc = (0.06, 0.06, 0.08, 1.0) if on else (0.9, 0.92, 0.96, 1.0)
        text(x + 21 * ui, y + h * 0.5 - 4 * ui, name, 11, tc)
        if n < len(PALETTE_KEYS):
            text(x + w - 8 * ui, y + h - 9 * ui, PALETTE_KEYS[n], 8, (tc[0], tc[1], tc[2], 0.6))
    help_text = ("Click: place   ·   Drag: move   ·   Right-click / X: delete   ·   1-0: kind   ·   "
                 "Ctrl+Wheel: area size   ·   A: auto   ·   Ctrl+Z: undo   ·   Enter: done")
    w, _h = text_size(help_text, 10)
    if w > region.width - 20 * ui:
        help_text = "Click place · Drag move · RMB/X delete · 1-0 / - kind · A auto · Enter done"
        w, _h = text_size(help_text, 10)
    y = chips[0][2] + chips[0][4] + 16 * ui
    rect((region.width - w) * 0.5 - 10 * ui, y - 6 * ui, w + 20 * ui, 22 * ui, 8 * ui, (0.06, 0.065, 0.08, 0.7))
    text((region.width - w) * 0.5, y, help_text, 10, (0.8, 0.83, 0.88, 1.0))
    if sess.status:
        w, _h = text_size(sess.status, 12)
        rect((region.width - w) * 0.5 - 12 * ui, y + 26 * ui, w + 24 * ui, 24 * ui, 9 * ui,
             (0.06, 0.065, 0.08, 0.82))
        text((region.width - w) * 0.5, y + 32 * ui, sess.status, 12, (1.0, 1.0, 1.0, 1.0))


def _draw_session_3d(sess):
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_test_set('LESS_EQUAL')
    gpu.state.depth_mask_set(False)
    for placed in sess.objects.values():
        for layer in placed.layers:
            layer.draw()
    gpu.state.depth_test_set('NONE')
    draw_markers_3d([placed.obj for placed in sess.objects.values()], sess.hover)
    # ghost marker under the mouse
    if sess.ghost is not None and sess.hover is None and sess.drag is None:
        p, n, placed = sess.ghost
        kind = bpy.context.scene.uvforge.guide_kind
        col = gd.kind_color(kind)
        sh = _builtin('POLYLINE_UNIFORM_COLOR')
        region = bpy.context.region
        pulse = 0.55 + 0.25 * math.sin(time.monotonic() * 6.0)
        sh.bind()
        sh.uniform_float("viewportSize", (region.width, region.height))
        sh.uniform_float("lineWidth", 2.0)
        sh.uniform_float("color", (*col, pulse))
        batch_for_shader(sh, 'LINES', {"pos": [p, p + n * placed.size * 0.045]}).draw(sh)
        batch_for_shader(sh, 'LINES', {"pos": _tangent_circle(p, n, placed.size * 0.014, 20)}).draw(sh)
        if gd.is_area(kind):
            radius = sess.radius if sess.radius > 0 else gd.DEFAULT_RADIUS * placed.size
            sh.uniform_float("color", (*col, pulse * 0.6))
            batch_for_shader(sh, 'LINES', {"pos": _tangent_circle(p, n, radius)}).draw(sh)
    gpu.state.depth_mask_set(True)
    gpu.state.blend_set('NONE')


def _draw_session_2d(sess):
    gpu.state.blend_set('ALPHA')
    draw_markers_2d([placed.obj for placed in sess.objects.values()], sess.hover, sess)
    if sess.ghost is not None and sess.hover is None and sess.drag is None:
        region = bpy.context.region
        rv3d = bpy.context.region_data
        p, n, placed = sess.ghost
        co2 = location_3d_to_region_2d(region, rv3d, p + n * placed.size * 0.045)
        if co2 is not None:
            kind = bpy.context.scene.uvforge.guide_kind
            text(co2.x + 10, co2.y + 6, gd.kind_name(kind), 11, (*gd.kind_color(kind), 0.9))
    _draw_palette(sess)
    gpu.state.blend_set('NONE')


# ---------------------------------------------------------------------------
# Playback
# ---------------------------------------------------------------------------

def _islands(me):
    """Number of the island of every polygon, parted by the seams"""
    edge = read(me.loops, "edge_index", 1, int)
    poly = np.repeat(np.arange(len(me.polygons)), read(me.polygons, "loop_total", 1, int))
    order = np.argsort(edge, kind='stable')
    count = np.bincount(edge, minlength=len(me.edges))
    joined = (count == 2) & ~read(me.edges, "use_seam", 1, bool)
    first = (np.cumsum(count) - count)[joined]
    return np.unique(components(len(me.polygons), poly[order[first]], poly[order[first + 1]]), return_inverse=True)[1]


def _palette_color(i, sat=0.55, val=0.95):
    import colorsys
    h = (i * 0.618034) % 1.0
    return colorsys.hsv_to_rgb(h, sat, val)


class Playback:
    """Timeline of layers drawn after an Auto Unwrap."""

    def __init__(self, recorder, objects, hud_args=None, speed=1.0):
        self.tracks = []        # (start, duration, end, layer, kind)
        self.captions = []      # (start, text)
        self.hud_args = hud_args
        self.start = time.monotonic()
        self.speed = max(0.1, speed)
        self.total = 0.0
        self._build([(recorder[o.name], o.data, Skin(o)) for o in objects if o.name in recorder])

    def _build(self, shown):
        """shown: [(record, mesh, :class:`Skin`)]"""
        t = self._found(shown, 0.15)
        t = self._regions(shown, t)
        for stage, caption in STAGES.items():
            t = self._stage(shown, stage, caption, t)
        self.total = self._forming(shown, t) + 1.0

    def _found(self, shown, t):
        """The face, revealed from the top down, and the areas of the guides"""
        face, layers = False, []
        for record, _me, skin in shown:
            rgba, stamp = np.zeros((skin.count, 4), np.float32), np.zeros(skin.count, np.float32)
            for kind, on in record.areas:
                rgba[on] = (*gd.area_tint(kind), 0.62 if kind == 'LOW' else 0.42)
            if record.face is not None and record.face.any():
                face = True
                high = np.zeros(skin.count)
                high[skin.poly] = skin.places[skin.tris][:, :, 2].mean(1)
                top, low = high[record.face].max(), high[record.face].min()
                rgba[record.face] = (0.25, 0.9, 1.0, 0.42)
                stamp[record.face] = 0.9 * (top - high[record.face]) / max(top - low, 1e-9)
            layers.append(FaceLayer(skin, rgba, stamp))
        if not any(layers):
            return t
        self.captions.append((t, "Face found  ·  no seam runs across it" if face else "Areas from your guides"))
        self.tracks += [(t, 1.0, t + 1.7, layer, 'faces') for layer in layers]
        return t + 1.4

    def _regions(self, shown, t):
        """Regions growing from the region guides"""
        shown = [(record, skin) for record, _me, skin in shown if record.labels]
        if not shown:
            return t
        for record, skin in shown:
            rgba = np.zeros((skin.count, 4), np.float32)
            on = record.region >= 0
            rgba[on, :3] = np.array(gd.region_names(record.labels)[1])[record.region[on]]
            rgba[on, 3] = 0.5
            self.tracks.append((t, 1.3, t + 2.6, FaceLayer(skin, rgba, record.reach), 'faces'))
        self.captions.append((t, "Regions grow from your guides"))
        return t + 1.6

    def _stage(self, shown, stage, caption, t):
        """Seams with one reason, drawn as if with a pen"""
        found = [(skin, record.stages.get(stage, ())) for record, _me, skin in shown]
        count = sum(len(edges) for _skin, edges in found)
        if not count:
            return t
        d = min(1.2, 0.35 + count / 500.0)
        color = (1.0, 0.95, 0.45, 1.0) if stage == 'regions' else (1.0, 0.33, 0.30, 1.0)
        for skin, edges in found:
            if len(edges):
                layer = LineLayer(skin.lines(edges), color, _chain_order(skin.edges[edges]))
                self.tracks.append((t, d, None, layer, 'lines'))
        self.captions.append((t, f"{caption}  ·  {count} edge{'s' if count != 1 else ''}"))
        return t + d + 0.15

    def _forming(self, shown, t):
        """Every island in a color of its own, big ones first"""
        count = 0
        for _record, me, skin in shown:
            island = _islands(me)
            size = np.bincount(island)
            rank = np.empty(len(size), np.float32)
            rank[np.argsort(-size, kind='stable')] = (np.arange(len(size)) + 1) / len(size)
            colors = np.array([(*_palette_color(count + i), 0.42) for i in range(len(size))], np.float32)
            self.tracks.append((t, 1.0, None, FaceLayer(skin, colors[island], rank[island]), 'islands'))
            count += len(size)
        self.captions.append((t, f"{count} island{'s' if count != 1 else ''}"))
        return t + 1.0

    # -- timing --------------------------------------------------------------
    def now(self):
        return (time.monotonic() - self.start) * self.speed

    def finished(self):
        return self.now() > self.total + 0.6

    def fade(self):
        t = self.now()
        if t < self.total:
            return 1.0
        return max(0.0, 1.0 - (t - self.total) / 0.6)

    # -- drawing -------------------------------------------------------------
    def draw_3d(self):
        t = self.now()
        g = self.fade()
        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('LESS_EQUAL')
        gpu.state.depth_mask_set(False)
        for kind_pass in ('faces', 'islands', 'lines'):
            for start, duration, end, layer, kind in self.tracks:
                if kind != kind_pass or t < start:
                    continue
                p = min(1.0, (t - start) / max(duration, 1e-3))
                fade = g
                if end is not None and t > end:
                    fade *= max(0.0, 1.0 - (t - end) / 0.35)
                if fade <= 0.0:
                    continue
                if kind == 'lines':
                    layer.draw(p, fade)
                else:
                    layer.draw(p, fade, glow=10.0 if kind != 'islands' else 4.0)
        gpu.state.depth_mask_set(True)
        gpu.state.depth_test_set('NONE')
        gpu.state.blend_set('NONE')

    def draw_2d(self):
        t = self.now()
        caption = None
        for start, s in self.captions:
            if t >= start:
                caption = s
        if caption is None:
            return
        region = bpy.context.region
        ui = bpy.context.preferences.system.ui_scale
        alpha = self.fade()
        w, h = text_size(caption, 13)
        bw = w + 40 * ui
        x = (region.width - bw) * 0.5
        y = 34 * ui
        gpu.state.blend_set('ALPHA')
        rect(x, y, bw, 34 * ui, 12 * ui, (0.06, 0.065, 0.08, 0.86 * alpha))
        prog = min(1.0, t / max(self.total, 1e-3))
        rect(x + 12 * ui, y + 5 * ui, (bw - 24 * ui) * prog, 3 * ui, 1.5 * ui, (1.0, 0.58, 0.2, 0.9 * alpha))
        text(x + 20 * ui, y + 14 * ui, caption, 13, (0.96, 0.97, 1.0, alpha))
        gpu.state.blend_set('NONE')


PLAYBACK_TRI_LIMIT = 400000    # heavier meshes skip the playback


def start_playback(recorder, objects, hud_args=None):
    """Start the algorithm playback (returns False when there is nothing
    to show, the caller then shows its result card itself)."""
    global playback
    cancel_playback()
    if gpu is None or bpy.app.background or not recorder:
        return False
    prefs = get_prefs()
    meshes = [obj.data for obj in objects if obj.name in recorder]
    tris = sum(len(me.loops) - 2 * len(me.polygons) for me in meshes)
    if not prefs.show_algorithm or not meshes or tris > PLAYBACK_TRI_LIMIT:
        return False
    try:
        playback = Playback(recorder, objects, hud_args, prefs.algorithm_speed)
    except Exception as exc:
        print("UV Forge: playback skipped:", exc)
        return False
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=0.02)
    tag_redraw_all()
    return True


def stop_playback():
    global playback
    pb = playback
    playback = None
    if pb is not None and pb.hud_args:
        hud.show(*pb.hud_args[0], **pb.hud_args[1])
    tag_redraw_all()


@bpy.app.handlers.persistent
def cancel_playback(*_args):
    """Drop a running playback without its card (new run, undo...)."""
    global playback
    if playback is not None:
        playback = None
        tag_redraw_all()


def _tick():
    if playback is None:
        return None
    if playback.finished():
        stop_playback()
        return None
    tag_redraw_all()
    return 1.0 / 60.0


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

def _guide_objects(context):
    out = []
    for obj in context.visible_objects:
        if obj.type == 'MESH' and len(getattr(obj, "uvforge_guides", ())):
            out.append(obj)
    return out


def _draw_view():
    if gpu is None:
        return
    try:
        if playback is not None:
            playback.draw_3d()
        if session is not None:
            _draw_session_3d(session)
            return
        s = getattr(bpy.context.scene, "uvforge", None)
        if s is not None and s.show_guides:
            objs = _guide_objects(bpy.context)
            if objs:
                gpu.state.blend_set('ALPHA')
                draw_markers_3d(objs)
                gpu.state.blend_set('NONE')
    except Exception as exc:  # never break the viewport
        print("UV Forge overlay:", exc)


def _draw_pixel():
    if gpu is None:
        return
    try:
        if playback is not None:
            playback.draw_2d()
        if session is not None:
            if session.region_ok(bpy.context.region):
                _draw_session_2d(session)
            return
        s = getattr(bpy.context.scene, "uvforge", None)
        if s is not None and s.show_guides:
            objs = _guide_objects(bpy.context)
            if objs:
                gpu.state.blend_set('ALPHA')
                draw_markers_2d(objs)
                gpu.state.blend_set('NONE')
    except Exception as exc:
        print("UV Forge overlay:", exc)


def register():
    if bpy.app.background or gpu is None:
        return
    _handles.append(bpy.types.SpaceView3D.draw_handler_add(_draw_view, (), 'WINDOW', 'POST_VIEW'))
    _handles.append(bpy.types.SpaceView3D.draw_handler_add(_draw_pixel, (), 'WINDOW', 'POST_PIXEL'))
    for handlers in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre, bpy.app.handlers.load_pre):
        if cancel_playback not in handlers:
            handlers.append(cancel_playback)


def unregister():
    global session, playback
    for h in _handles:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(h, 'WINDOW')
        except Exception:
            pass
    _handles.clear()
    for handlers in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre, bpy.app.handlers.load_pre):
        while cancel_playback in handlers:
            handlers.remove(cancel_playback)
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    session = None
    playback = None
    _shaders.clear()
