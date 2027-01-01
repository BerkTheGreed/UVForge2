"""Guide operators: the interactive placement tool, automatic placement and clearing. :mod:`guides` explains the
guides."""

import time

import bpy
import numpy as np
from bpy_extras.view3d_utils import location_3d_to_region_2d, region_2d_to_origin_3d, region_2d_to_vector_3d
from mathutils import Vector

from ..ui import overlay_guides as overlay
from ..utils import hud
from ..utils.common import is_collision_name, tag_redraw_all
from . import autoguide, face, pipeline, visibility
from . import guides as gd
from .target import Target

NAV_EVENTS = {
    'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'WHEELINMOUSE', 'WHEELOUTMOUSE',
    'TRACKPADPAN', 'TRACKPADZOOM', 'MOUSEROTATE', 'MOUSESMARTZOOM',
    'NUMPAD_0', 'NUMPAD_1', 'NUMPAD_2', 'NUMPAD_3', 'NUMPAD_4', 'NUMPAD_5', 'NUMPAD_6',
    'NUMPAD_7', 'NUMPAD_8', 'NUMPAD_9', 'NUMPAD_PERIOD', 'NUMPAD_PLUS', 'NUMPAD_MINUS',
    'NUMPAD_SLASH', 'NUMPAD_ASTERIX', 'HOME', 'NDOF_MOTION', 'NDOF_BUTTON_MENU', 'NDOF_BUTTON_FIT',
}
KIND_KEYS = {'ONE': 0, 'TWO': 1, 'THREE': 2, 'FOUR': 3, 'FIVE': 4, 'SIX': 5, 'SEVEN': 6,
             'EIGHT': 7, 'NINE': 8, 'ZERO': 9, 'MINUS': 10}
VIS_LIMIT = 40000  # vertices from which the preview does without visibility
PAUSE = 0.12  # seconds after the last change before the preview follows
SLOW = 1.2  # seconds a preview may take before its borders stay where the regions met
FACE_TINT = (1.0, 0.78, 0.74)


def guide_targets(context):
    objs = context.objects_in_mode if context.mode == 'EDIT_MESH' else context.selected_objects
    return [o for o in objs
            if o.type == 'MESH' and o.is_editable and not is_collision_name(o.name) and len(o.data.polygons)]


def _snapshot(obj):
    return [(g.kind, tuple(g.co), tuple(g.normal), g.radius) for g in obj.uvforge_guides]


def _restore(obj, guides):
    obj.uvforge_guides.clear()
    for guide in guides:
        _add_guide(obj, *guide)


def _add_guide(obj, kind, co, nrm, radius=0.0):
    g = obj.uvforge_guides.add()
    g.kind = kind
    g.co = co
    g.normal = nrm
    g.radius = radius if gd.is_area(kind) else 0.0
    return len(obj.uvforge_guides) - 1


def apply_auto(context, obj, kind='MODE'):
    """Replaces the guides of ``obj`` with automatic ones, but keeps those on the face. ``kind``: 'BODY' (character
    parts), 'PANELS' (keep the hero panels clean) or 'MODE' (Organic = body, Hard Surface = panels). Returns a
    description."""
    s = context.scene.uvforge
    hard = s.preset == 'HARD_SURFACE' if kind == 'MODE' else kind == 'PANELS'
    guides, found = autoguide.suggest(obj, s.front_axis, hard)
    _restore(obj, guides + [g for g in _snapshot(obj) if gd.is_face(g[0])])
    return found


def apply_auto_face(context, obj):
    """Replaces the face guides of ``obj`` with automatic ones, the others stay. Returns a description."""
    guides, found = autoguide.suggest_face(obj, context.scene.uvforge.front_axis)
    if guides:
        _restore(obj, [g for g in _snapshot(obj) if not gd.is_face(g[0])] + guides)
    return found


# ---------------------------------------------------------------------------
# Placement session (shared with the overlay)
# ---------------------------------------------------------------------------

class Placed:
    """An object while guides are placed on it: its faces in world space, what its guides say and the layers that show
    it."""

    def __init__(self, obj):
        self.obj, self.size = obj, gd.object_size(obj)
        self.target = Target(obj, obj.data, np.ones(len(obj.data.polygons), bool))
        self.skin = overlay.Skin(obj)
        self.vis = np.full(self.target.surface.nv, 0.5)
        self.field = None
        self.dirty, self.changed = True, 0.0
        self.settle = True  # borders move into creases near them
        self.layers, self.text = [], ""

    def mark(self):
        self.dirty, self.changed = True, time.monotonic()

    def to_object(self, place, normal):
        """A place and a normal in world space as a guide stores them"""
        m = self.obj.matrix_world
        return m.inverted_safe() @ place, (m.to_3x3().transposed() @ normal).normalized()

    def preview(self, faces, front):
        """Layers for the regions, the areas and the face, the borders between regions and the rings around marked
        ears."""
        s, field, skin = self.target.surface, self.field, self.skin
        self.layers, self.text = [], ""
        if field is None:
            return
        start = time.perf_counter()
        cuts = field.divide(self.vis, faces, front, self.settle)
        rgba, regions, more = np.zeros((s.nf, 4)), "", []

        def tint(on, color, share, alpha):
            rgba[on, :3] += share * (np.array(color) - rgba[on, :3])
            rgba[on, 3] = alpha

        if field.labels:
            names, colors = gd.region_names(field.labels)
            for k, color in enumerate(colors):
                tint(field.region == k, color, 1.0, 0.38)
            regions = f"{len(names)} regions: " + " · ".join(names)
        elif field.seeds:
            regions = "Add a second region marker to split the model"
        on = face.covered(s, self.vis, faces)
        if on.any():
            tint(on, FACE_TINT, 0.7, 0.45)
            more.append("face kept whole")
        kinds = [kind for kind, _on in field.areas]
        for kind, on in field.areas:
            tint(on, gd.area_tint(kind), *((0.8, 0.62) if kind == 'LOW' else (0.65, 0.5)))
        more += [f"{kinds.count(k)} {gd.kind_name(k)}" for k in dict.fromkeys(kinds)]
        ears = len(field.marks.get('EARS', ()))
        rings = cuts & ~field.border
        if rings.any():
            more.append(f"{ears} ear{'s' if ears != 1 else ''} cut off")
        colors = np.zeros((len(self.target.faces), 4), np.float32)
        colors[s.fi] = rgba
        self.layers = [
            overlay.FaceLayer(skin, colors),
            overlay.LineLayer(skin.lines(s.ei[cuts & field.border]), (1.0, 1.0, 1.0, 0.95), width=2.4),
            overlay.LineLayer(skin.lines(s.ei[rings]), (1.0, 0.78, 0.25, 0.95), width=2.4),
        ]
        self.text = "   |   ".join(t for t in (regions, " · ".join(more)) if t)
        self.settle = self.settle and time.perf_counter() - start < SLOW


class PlaceSession:
    """The objects guides are placed on, the guide under the mouse and what the overlay says."""

    def __init__(self, context, objects):
        self.objects = {obj.name: Placed(obj) for obj in objects}
        self.organic = context.scene.uvforge.preset == 'ORGANIC'
        self.front = context.scene.uvforge.front_axis
        self.side = self.front   # where the face is when it may be on any side
        self.hover = None        # (object name, guide index)
        self.drag = None         # (object name, guide index)
        self.ghost = None        # (place, normal, Placed) under the mouse, in world space
        self.radius = 0.0        # area size for new markers (0 = automatic)
        self.status = "Click on the model to place a guide"
        self.region_ptr = 0
        self.history = []
        self.faces = [], []      # (guides they depend on, faces on the model)
        light = sum(p.target.surface.nv for p in self.objects.values()) <= VIS_LIMIT
        self.visibility = 'TODO' if light else 'DONE'

    def region_ok(self, region):
        return region is not None and region.as_pointer() == self.region_ptr

    def push_history(self):
        self.history.append({name: _snapshot(p.obj) for name, p in self.objects.items()})
        if len(self.history) > 64:
            self.history.pop(0)

    def undo(self):
        if not self.history:
            return False
        for name, guides in self.history.pop().items():
            _restore(self.objects[name].obj, guides)
            self.objects[name].mark()
        return True

    # -- picking -----------------------------------------------------------------
    def raycast(self, region, rv3d, co2):
        """(place, normal, :class:`Placed`) of the surface under the mouse, None without one"""
        origin = region_2d_to_origin_3d(region, rv3d, co2)
        direction = region_2d_to_vector_3d(region, rv3d, co2)
        hits = []
        for p in self.objects.values():
            place, normal, _tri, dist = p.target.surface.tree.ray_cast(origin, direction)
            if place is not None:
                hits.append((dist, place, normal, p))
        return min(hits, key=lambda h: h[0])[1:] if hits else None

    def pick_marker(self, region, rv3d, co2, limit=16.0):
        ui = bpy.context.preferences.system.ui_scale
        best = None
        for name, placed in self.objects.items():
            for i, g in enumerate(placed.obj.uvforge_guides):
                p, tip, _n = overlay.marker_geometry(placed.obj, g, placed.size)
                for point, extra in ((tip, 10.0 * ui), (p, 0.0)):
                    s = location_3d_to_region_2d(region, rv3d, point)
                    if s is None:
                        continue
                    d = (Vector((s.x, s.y + extra)) - Vector(co2)).length
                    if d < limit * ui and (best is None or d < best[0]):
                        best = (d, (name, i))
        return best[1] if best else None

    # -- preview -------------------------------------------------------------
    def tick(self, context):
        """Brings the preview up to date a moment after the last change and finds out, once, which parts are visible.
        Returns whether there is something new to draw."""
        placed = list(self.objects.values())
        if self.drag is not None:
            return False
        if any(p.dirty for p in placed):
            now = time.monotonic()
            late = [p for p in placed if p.dirty and now - p.changed > PAUSE]
            self._preview(late)
            return bool(late)
        guided = [p for p in placed if len(p.obj.uvforge_guides)]
        if self.visibility == 'TODO' and guided:
            self.status, self.visibility = "Reading which parts are visible...", 'NEXT'
            return True
        if self.visibility == 'NEXT':
            self.visibility = 'DONE'
            for p, v in zip(placed, visibility.compute([p.target.shape for p in placed], self.side)):
                p.vis = v[p.target.surface.vi]
            self._preview(guided)
            return True
        return False

    def _preview(self, changed):
        for p in changed:
            p.dirty, p.field = False, gd.field_of(p.target.surface, p.obj)
        placed = list(self.objects.values())
        guides = [self.visibility] + [(name, *g[:2]) for name, p in self.objects.items() for g in _snapshot(p.obj)
                                      if g[0] == 'HEAD' or gd.is_face(g[0])]
        if self.organic and self.faces[0] != guides:
            targets, vis, fields = zip(*((p.target, p.vis, p.field) for p in placed))
            self.side, faces = pipeline.find_faces(targets, vis, fields, self.front)
            self.faces = guides, faces
        front = pipeline.ahead(self.side, self.faces[1])
        for p in changed:
            p.preview(self.faces[1], front)
        self.status = "   |   ".join(p.text for p in placed if p.text)
        if not all(p.settle for p in placed):
            self.status += "   (quick preview)"


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

def _view_under_mouse(context, event):
    """(area, window region, region_3d, inside_ui) of the 3D view under the mouse."""
    screen = context.window.screen if context.window else context.screen
    x, y = event.mouse_x, event.mouse_y
    for area in screen.areas:
        if area.type != 'VIEW_3D':
            continue
        if not (area.x <= x < area.x + area.width and area.y <= y < area.y + area.height):
            continue
        window = None
        for region in area.regions:
            if not (region.x <= x < region.x + region.width and region.y <= y < region.y + region.height):
                continue
            if region.type == 'WINDOW':
                window = region
            elif region.width > 1 and region.height > 1:
                return area, None, None, True   # over a header / sidebar / toolbar
        if window is not None:
            return area, window, area.spaces.active.region_3d, False
    return None, None, None, False


class UVFORGE_OT_guide_place(bpy.types.Operator):
    bl_description = ("Click on the model to place guides: show UV Forge where the head, torso or legs are, which part "
                      "to keep clean or where seams may go. Regions preview live")
    bl_idname = "uvforge.guide_place"
    bl_label = "Place Guides"
    bl_options = {'REGISTER', 'UNDO'}

    group: bpy.props.EnumProperty(
        name="Guides", default='ANY', options={'SKIP_SAVE'},
        items=(('ANY', "Any", "Keep the kind picked in the panel"),
               ('BODY', "Body & Areas", "Body parts, Part, Keep Clean, Seams Here, Barely Seen"),
               ('FACE', "Face", "Eyes, nose, mouth, cheeks, chin, ears")))

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_MESH'} and bool(guide_targets(context))

    def invoke(self, context, event):
        if overlay.session is not None:
            return {'CANCELLED'}
        s = context.scene.uvforge
        if self.group == 'FACE' and not gd.is_face(s.guide_kind):
            s.guide_kind = 'NOSE'
        elif self.group == 'BODY' and gd.is_face(s.guide_kind):
            s.guide_kind = 'HEAD'
        screen = context.window.screen if context.window else context.screen
        if screen is None or not any(a.type == 'VIEW_3D' for a in screen.areas):
            self.report({'WARNING'}, "Needs a 3D viewport")
            return {'CANCELLED'}
        objs = guide_targets(context)
        if not objs:
            self.report({'WARNING'}, "Select one or more mesh objects")
            return {'CANCELLED'}
        for obj in objs:
            if obj.mode == 'EDIT':
                obj.update_from_editmode()
        overlay.session = PlaceSession(context, objs)
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.04, window=context.window)
        wm.modal_handler_add(self)
        try:
            context.workspace.status_text_set(
                "Place Guides:  LMB place / drag   RMB or X delete   1-0 / - kind   Ctrl+Wheel size   "
                "A auto   Ctrl+Z undo   Enter / Esc done")
        except Exception:
            pass
        tag_redraw_all(context)
        return {'RUNNING_MODAL'}

    # -- helpers ---------------------------------------------------------------
    def _finish(self, context):
        sess = overlay.session
        overlay.session = None
        try:
            context.window_manager.event_timer_remove(self._timer)
        except Exception:
            pass
        try:
            context.workspace.status_text_set(None)
        except Exception:
            pass
        n = 0
        names = []
        if sess is not None:
            for name, placed in sess.objects.items():
                k = len(placed.obj.uvforge_guides)
                n += k
                if k:
                    names.append(name)
        if n:
            hud.show(f"{n} guide{'s' if n != 1 else ''} on {', '.join(names[:2])}{'…' if len(names) > 2 else ''}",
                     "Auto Unwrap and Auto Seams now follow them", 'SUCCESS')
        tag_redraw_all(context)
        return {'FINISHED'}

    def _set_kind(self, context, index):
        kinds = gd.palette_kinds(context.scene.uvforge.guide_kind)
        if 0 <= index < len(kinds):
            context.scene.uvforge.guide_kind = kinds[index]

    def _resize(self, sess, factor):
        target = sess.hover or sess.drag
        if target is not None:
            placed = sess.objects[target[0]]
            g = placed.obj.uvforge_guides[target[1]]
            if gd.is_area(g.kind):
                sess.push_history()
                base = g.radius if g.radius > 0 else gd.DEFAULT_RADIUS * placed.size
                g.radius = max(placed.size * 0.01, min(placed.size * 2.0, base * factor))
                placed.mark()
                return
        size = next(iter(sess.objects.values())).size
        base = sess.radius if sess.radius > 0 else gd.DEFAULT_RADIUS * size
        sess.radius = max(size * 0.01, min(size * 2.0, base * factor))

    # -- events ------------------------------------------------------------------
    def modal(self, context, event):
        try:
            return self._modal(context, event)
        except Exception as exc:   # never leave a dead overlay behind
            import traceback
            traceback.print_exc()
            self.report({'WARNING'}, f"Place Guides stopped: {exc}")
            self.cancel(context)
            tag_redraw_all(context)
            return {'CANCELLED'}

    def _valid(self, sess, target):
        if target is None:
            return None
        placed = sess.objects.get(target[0])
        if placed is None or target[1] >= len(placed.obj.uvforge_guides):
            return None
        return target

    def _modal(self, context, event):
        sess = overlay.session
        if sess is None:
            return self._finish(context)
        sess.hover = self._valid(sess, sess.hover)
        sess.drag = self._valid(sess, sess.drag)
        if event.type == 'TIMER':
            if sess.tick(context) or (sess.ghost is not None and sess.hover is None):
                tag_redraw_all(context)
            return {'PASS_THROUGH'}

        area, region, rv3d, over_ui = _view_under_mouse(context, event)
        if event.type in {'ESC', 'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            return self._finish(context)
        if region is None:
            if sess.ghost is not None or sess.hover is not None:
                sess.ghost = None
                sess.hover = None
                tag_redraw_all(context)
            return {'PASS_THROUGH'}
        if sess.region_ptr != region.as_pointer():
            sess.region_ptr = region.as_pointer()
            tag_redraw_all(context)
        co2 = (event.mouse_x - region.x, event.mouse_y - region.y)
        kind = context.scene.uvforge.guide_kind

        # resize areas
        if event.ctrl and event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            self._resize(sess, 1.15 if event.type == 'WHEELUPMOUSE' else 1 / 1.15)
            tag_redraw_all(context)
            return {'RUNNING_MODAL'}
        if event.type in {'LEFT_BRACKET', 'RIGHT_BRACKET'} and event.value == 'PRESS':
            self._resize(sess, 1.15 if event.type == 'RIGHT_BRACKET' else 1 / 1.15)
            tag_redraw_all(context)
            return {'RUNNING_MODAL'}
        if event.type in NAV_EVENTS:
            return {'PASS_THROUGH'}

        if event.type == 'MOUSEMOVE' or event.type == 'INBETWEEN_MOUSEMOVE':
            if sess.drag is not None:
                hit = sess.raycast(region, rv3d, co2)
                name, i = sess.drag
                if hit is not None and hit[2] is sess.objects[name]:
                    g = hit[2].obj.uvforge_guides[i]
                    g.co, g.normal = hit[2].to_object(*hit[:2])
                    sess.ghost = None
            else:
                sess.hover = sess.pick_marker(region, rv3d, co2)
                sess.ghost = None if sess.hover else sess.raycast(region, rv3d, co2)
            tag_redraw_all(context)
            return {'RUNNING_MODAL'}

        if event.type == 'LEFTMOUSE':
            if event.value == 'PRESS':
                chip = self._palette_hit(region, co2)
                if chip is not None:
                    context.scene.uvforge.guide_kind = chip
                    tag_redraw_all(context)
                    return {'RUNNING_MODAL'}
                target = sess.pick_marker(region, rv3d, co2)
                if target is not None:
                    sess.push_history()
                    sess.drag = target
                    return {'RUNNING_MODAL'}
                hit = sess.raycast(region, rv3d, co2)
                if hit is None:
                    return {'RUNNING_MODAL'}
                placed = hit[2]
                sess.push_history()
                i = _add_guide(placed.obj, kind, *placed.to_object(*hit[:2]), sess.radius)
                sess.drag = sess.hover = (placed.obj.name, i)
                placed.mark()
                tag_redraw_all(context)
                return {'RUNNING_MODAL'}
            if event.value == 'RELEASE' and sess.drag is not None:
                sess.objects[sess.drag[0]].mark()
                sess.drag = None
                tag_redraw_all(context)
                return {'RUNNING_MODAL'}
            return {'RUNNING_MODAL'}

        if event.value == 'PRESS' and event.type in {'RIGHTMOUSE', 'X', 'DEL', 'BACK_SPACE'}:
            target = sess.pick_marker(region, rv3d, co2)
            if target is not None:
                sess.push_history()
                sess.objects[target[0]].obj.uvforge_guides.remove(target[1])
                sess.objects[target[0]].mark()
                sess.hover = None
                tag_redraw_all(context)
                return {'RUNNING_MODAL'}
            if event.type == 'RIGHTMOUSE':
                return self._finish(context)
            return {'RUNNING_MODAL'}

        if event.value == 'PRESS' and event.type in KIND_KEYS and not (event.ctrl or event.alt):
            self._set_kind(context, KIND_KEYS[event.type])
            tag_redraw_all(context)
            return {'RUNNING_MODAL'}

        if event.value == 'PRESS' and event.type == 'Z' and (event.ctrl or event.oskey):
            if sess.undo():
                tag_redraw_all(context)
            return {'RUNNING_MODAL'}

        if event.value == 'PRESS' and event.type == 'A' and not (event.ctrl or event.alt or event.shift):
            sess.push_history()
            texts = []
            for placed in sess.objects.values():
                texts.append(apply_auto(context, placed.obj))
                placed.mark()
            sess.status = "Auto: " + " | ".join(texts)
            tag_redraw_all(context)
            return {'RUNNING_MODAL'}

        if event.type in {'LEFT_CTRL', 'RIGHT_CTRL', 'LEFT_SHIFT', 'RIGHT_SHIFT', 'LEFT_ALT', 'RIGHT_ALT'}:
            return {'PASS_THROUGH'}
        if event.type.startswith('NDOF') or event.type.startswith('TRACKPAD'):
            return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}

    def _palette_hit(self, region, co2):
        x, y = co2
        for kind, cx, cy, w, h in overlay.palette_layout(region):
            if cx <= x <= cx + w and cy <= y <= cy + h:
                return kind
        return None

    def cancel(self, context):
        overlay.session = None
        try:
            context.window_manager.event_timer_remove(self._timer)
        except Exception:
            pass
        try:
            context.workspace.status_text_set(None)
        except Exception:
            pass


class UVFORGE_OT_guide_auto(bpy.types.Operator):
    bl_description = ("Place guides automatically. Organic: Head, Torso, Bottom, Arms, Hands, Legs and Feet on "
                      "characters. Hard Surface: Keep Clean on the biggest visible panels")
    bl_idname = "uvforge.guide_auto"
    bl_label = "Auto Guides"
    bl_options = {'REGISTER', 'UNDO'}

    kind: bpy.props.EnumProperty(
        name="Guess", default='MODE',
        items=(('MODE', "From Mode", "Organic: body parts, Hard Surface: hero panels"),
               ('BODY', "Character", "Head, torso, bottom, arms, hands, legs, feet"),
               ('PANELS', "Hero Panels", "Keep the biggest visible flat panels clean")))

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_MESH'} and bool(guide_targets(context))

    def execute(self, context):
        objs = guide_targets(context)
        if not objs:
            return {'CANCELLED'}
        texts = []
        for obj in objs:
            if obj.mode == 'EDIT':
                obj.update_from_editmode()
            texts.append(f"{obj.name}: {apply_auto(context, obj, self.kind)}")
        context.scene.uvforge.show_guides = True
        n = sum(len(o.uvforge_guides) for o in objs)
        hud.show(f"{n} guide{'s' if n != 1 else ''} placed", "  ·  ".join(texts)[:140], 'SUCCESS', duration=5.0)
        tag_redraw_all(context)
        return {'FINISHED'}


class UVFORGE_OT_face_auto(bpy.types.Operator):
    bl_description = ("Place face guides automatically: nose, eyes, mouth, chin, cheeks and ears, snapped onto the "
                      "head (drag any that miss)")
    bl_idname = "uvforge.face_auto"
    bl_label = "Auto Face Guides"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_MESH'} and bool(guide_targets(context))

    def execute(self, context):
        objs = guide_targets(context)
        if not objs:
            return {'CANCELLED'}
        texts = []
        for obj in objs:
            if obj.mode == 'EDIT':
                obj.update_from_editmode()
            texts.append(f"{obj.name}: {apply_auto_face(context, obj)}")
        s = context.scene.uvforge
        s.show_guides = True
        if not gd.is_face(s.guide_kind):
            s.guide_kind = 'NOSE'
        n = sum(1 for o in objs for g in o.uvforge_guides if gd.is_face(g.kind))
        hud.show(f"{n} face guide{'s' if n != 1 else ''} placed", "  ·  ".join(texts)[:140],
                 'SUCCESS' if n else 'WARNING', duration=5.0)
        tag_redraw_all(context)
        return {'FINISHED'}


class UVFORGE_OT_guide_clear(bpy.types.Operator):
    """Remove all guides from the selected objects"""
    bl_idname = "uvforge.guide_clear"
    bl_label = "Clear Guides"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return any(len(getattr(o, "uvforge_guides", ())) for o in guide_targets(context))

    def execute(self, context):
        n = 0
        for obj in guide_targets(context):
            n += len(obj.uvforge_guides)
            obj.uvforge_guides.clear()
        hud.show("Guides cleared", f"{n} removed", 'INFO')
        tag_redraw_all(context)
        return {'FINISHED'}


classes = (UVFORGE_OT_guide_place, UVFORGE_OT_guide_auto, UVFORGE_OT_face_auto, UVFORGE_OT_guide_clear)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    overlay.session = None
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
