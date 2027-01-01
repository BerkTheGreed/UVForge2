"""UV operators (buttons in the UV Forge panels, pie menu and menus)."""

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty

from ..properties import PRESETS
from ..utils import hud
from ..utils.common import get_prefs, mesh_targets
from ..utils.tool import Tool, count, panel_settings
from . import pipeline, tools


class _Played(Tool):
    """One that plays back in the viewport what it did, when it is started by a click and not by the redo panel."""

    _play = False

    def invoke(self, context, event):
        self._play = True
        return self.execute(context)


def _uv_editor_open(context):
    screen = context.screen
    return screen is None or any(a.type == 'IMAGE_EDITOR' and a.ui_type == 'UV' for a in screen.areas)


def _recorder(op, context):
    """Notes for the playback of the algorithm when this run was started by a click (not by the redo panel) and the
    playback is switched on."""
    play, op._play = op._play, False
    if bpy.app.background:
        return None
    from ..ui import overlay_guides
    from .recorder import Recorder

    overlay_guides.cancel_playback()  # an older one would show stale seams
    screen = context.screen
    seen = screen is not None and any(a.type == 'VIEW_3D' for a in screen.areas)
    return Recorder() if play and seen and get_prefs().show_algorithm else None


def _finish_card(recorder, objs, title, body):
    """Result card, after the playback when there is one."""
    if recorder:
        from ..ui import overlay_guides

        for obj in objs:
            if obj.mode == 'EDIT':
                obj.update_from_editmode()
        if overlay_guides.start_playback(recorder, objs, ((title, body, 'SUCCESS'), {})):
            return
    hud.show(title, body, 'SUCCESS')


@panel_settings("preset", "balance", "seam_angle", "use_sharp", "use_material", "keep_existing", "hide_seams",
                "front_axis", "auto_parts", "straighten", "upright", "texture_size", "padding_px", "pack_mode",
                "pack_quality", "td_mode", "td_target", "fill_gaps", "visible_priority", "max_grow", "use_guides",
                "low_density", "face_density")
class UVFORGE_OT_auto_unwrap(_Played, bpy.types.Operator):
    bl_description = ("One click: finds the seams, lays every part flat with little stretch and no overlap, evens out "
                      "the texel density and packs")
    bl_idname = "uvforge.auto_unwrap"
    bl_label = "Auto Unwrap"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(self, "preset")
        col = layout.column(heading="Seams")
        if self.preset != 'QUICK':
            if self.preset != 'KEEP_SEAMS':
                col.prop(self, "balance", slider=True)
            if self.preset == 'HARD_SURFACE':
                col.prop(self, "seam_angle")
                col.prop(self, "use_sharp")
            if self.preset == 'ORGANIC':
                col.prop(self, "auto_parts")
            if self.preset != 'KEEP_SEAMS':
                col.prop(self, "use_material")
                col.prop(self, "keep_existing")
            col.prop(self, "hide_seams")
            col.prop(self, "front_axis")
        guides = {g.kind for o in mesh_targets(context) for g in o.uvforge_guides}
        if guides:
            col.prop(self, "use_guides")
            if 'LOW' in guides:
                col.prop(self, "low_density")
        col = layout.column(heading="Islands")
        if self.preset != 'QUICK':
            col.prop(self, "straighten")
        col.prop(self, "upright")
        if self.preset == 'ORGANIC':
            col.prop(self, "face_density")
        col = layout.column(heading="Pack")
        for name in ("texture_size", "padding_px", "pack_mode", "pack_quality", "td_mode"):
            col.prop(self, name)
        if self.td_mode == 'FIXED':
            col.prop(self, "td_target")
        else:
            col.prop(self, "fill_gaps")
            sub = col.column()
            sub.enabled = self.fill_gaps
            sub.prop(self, "visible_priority", slider=True)
            sub.prop(self, "max_grow")

    def run(self, context, objs, selected):
        recorder = _recorder(self, context)
        stats = pipeline.auto_unwrap(
            context,
            objs,
            pipeline.options_from(self),
            selected,
            lambda share: context.window_manager.progress_update(int(100 * share)),
            recorder,
        )
        if not stats['objects']:
            self.report({'WARNING'}, "No faces to unwrap")
            return False
        body = "  ·  ".join((count(stats['islands'], 'island'), f"{stats['coverage']:.0%} UV coverage",
                             f"{stats['seconds']:.1f} s"))
        found = pipeline.describe(stats['analysis'])
        title = f"Unwrapped {count(stats['objects'], 'object')}"
        self.report({'INFO'}, f"{title}: {body}" + (f" ({found})" if found else ""))
        _finish_card(recorder, objs, title, f"{body}\n{found}")
        if get_prefs().auto_open_uv_editor and not _uv_editor_open(context):
            bpy.ops.uvforge.toggle_uv_editor('INVOKE_DEFAULT')


@panel_settings("balance", "seam_angle", "use_sharp", "use_material", "keep_existing", "hide_seams", "front_axis",
                "auto_parts", "use_guides")
class UVFORGE_OT_auto_seams(_Played, bpy.types.Operator):
    """Mark the seams Auto Unwrap would cut, without touching the UVs"""
    bl_idname = "uvforge.auto_seams"
    bl_label = "Auto Seams"

    preset: EnumProperty(name="Mode", items=[p[:3] for p in PRESETS[:2]], default='HARD_SURFACE')

    def execute(self, context):
        if not self.properties.is_property_set("preset") and context.scene.uvforge.preset == 'ORGANIC':
            self.preset = 'ORGANIC'
        return super().execute(context)

    def run(self, context, objs, selected):
        recorder = _recorder(self, context)
        info = {}
        opts = pipeline.options_from(context.scene.uvforge, self)
        n = pipeline.seams_only(context, objs, opts, selected, info, recorder)
        found = pipeline.describe(info)
        self.report({'INFO'}, f"Marked {count(n, 'seam edge')}" + (f" ({found})" if found else ""))
        _finish_card(recorder, objs, "Seams marked", f"{count(n, 'edge')} on {count(len(objs), 'object')}\n{found}")


class UVFORGE_OT_clear_seams(Tool, bpy.types.Operator):
    """Remove all seams from the selection"""
    bl_idname = "uvforge.clear_seams"
    bl_label = "Clear Seams"

    def run(self, context, objs, selected):
        hud.show("Seams cleared", count(pipeline.clear_seams(context, objs, selected), "edge"), 'INFO')


@panel_settings("straighten", "upright")
class UVFORGE_OT_unwrap(Tool, bpy.types.Operator):
    bl_description = ("Unwrap with your current seams (parts that can't be laid flat get the smallest extra cut), then "
                      "even out and pack")
    bl_idname = "uvforge.unwrap"
    bl_label = "Unwrap"

    pack: BoolProperty(name="Pack", default=True)

    def run(self, context, objs, selected):
        opts = pipeline.options_from(context.scene.uvforge, self, preset='KEEP_SEAMS')
        stats = pipeline.auto_unwrap(context, objs, opts, selected)
        hud.show("Unwrapped", f"{count(stats['islands'], 'island')}  ·  {stats['coverage']:.0%} UV coverage", 'SUCCESS')


@panel_settings("upright")
class UVFORGE_OT_straighten(Tool, bpy.types.Operator):
    """Lay out grids of quads, rings and strips as straight rectangles (they keep their size and place)"""
    bl_idname = "uvforge.straighten"
    bl_label = "Straighten"

    def run(self, context, objs, selected):
        n = tools.straighten_islands(context, objs, selected, self.upright)
        if n:
            hud.show("Straightened", count(n, "island"), 'SUCCESS')
        else:
            hud.show("Nothing straightened", "Only grids of quads and strips can be straightened", 'WARNING')


@panel_settings("upright")
class UVFORGE_OT_orient(Tool, bpy.types.Operator):
    """Turn the sides of the islands along the axes (upright: world up becomes texture up)"""
    bl_idname = "uvforge.orient"
    bl_label = "Orient Islands"

    def run(self, context, objs, selected):
        n = tools.orient_islands(context, objs, selected, self.upright)
        hud.show("Oriented", count(n, "island"), 'SUCCESS')


class UVFORGE_OT_relax(Tool, bpy.types.Operator):
    """Take the stretch out of the islands, their outlines included (they keep their size and place)"""
    bl_idname = "uvforge.relax"
    bl_label = "Relax"

    iterations: IntProperty(name="Iterations", default=30, min=1, max=500)

    def run(self, context, objs, selected):
        n = tools.relax_islands(context, objs, selected, self.iterations)
        if n is None:
            self.report({'WARNING'}, "Unwrap first: objects need a UV map")
            return False
        if n:
            hud.show("Relaxed", count(n, "island"), 'SUCCESS')
        else:
            hud.show("Nothing to relax", "The islands already have the least stretch for their seams", 'INFO')


@panel_settings("texture_size", "padding_px", "pack_mode", "pack_quality", "upright", "td_mode", "td_target",
                "fill_gaps", "visible_priority", "max_grow", "front_axis", "use_guides")
class UVFORGE_OT_pack(Tool, bpy.types.Operator):
    """Pack islands into the 0-1 square with UV Forge's exact-shape packer"""
    bl_idname = "uvforge.pack"
    bl_label = "Pack"

    def run(self, context, objs, selected):
        info = {}
        coverage, n = pipeline.pack_only(context, objs, pipeline.options_from(self), selected, info)
        self.report({'INFO'}, f"Packed {count(n, 'island')}, {coverage:.1%} coverage")
        hud.show("Packed", f"{count(n, 'island')}  ·  {coverage:.0%} UV coverage\n{pipeline.describe(info)}", 'SUCCESS')


class UVFORGE_OT_texel_get(Tool, bpy.types.Operator):
    """Measure the texel density of the selection (pixels per meter)"""
    bl_idname = "uvforge.texel_get"
    bl_label = "Get Texel Density"

    def run(self, context, objs, selected):
        s = context.scene.uvforge
        td = tools.measure_td(context, objs, selected, int(s.texture_size))
        s.td_measured = td
        s.td_target = round(td, 2) if td > 0 else s.td_target
        hud.show("Texel density", f"{td:.1f} px/m at {s.texture_size}px", 'INFO')
        self.report({'INFO'}, f"Texel density: {td:.2f} px/m")


class UVFORGE_OT_texel_set(Tool, bpy.types.Operator):
    """Scale every selected island to the texel density (pixels per meter)"""
    bl_idname = "uvforge.texel_set"
    bl_label = "Set Texel Density"

    average: BoolProperty(name="Average Only", default=False,
                          description="Make all islands share the same density without changing the overall size")

    def run(self, context, objs, selected):
        s = context.scene.uvforge
        n = tools.set_td(context, objs, selected, int(s.texture_size), s.td_target, self.average)
        if self.average:
            hud.show("Texel density evened out", count(n, "island"), 'SUCCESS')
        else:
            hud.show("Texel density set", f"{s.td_target:.0f} px/m on {count(n, 'island')}", 'SUCCESS')


class UVFORGE_OT_check(Tool, bpy.types.Operator):
    """Check UVs: flipped, overlapping and out-of-bounds faces get selected"""
    bl_idname = "uvforge.check"
    bl_label = "Check UVs"

    def run(self, context, objs, selected):
        r = pipeline.analyse(context, objs, selected, int(context.scene.uvforge.texture_size))
        good = not (r['flipped'] or r['overlapping'] or r['out_of_bounds'])
        body = (f"{count(r['islands'], 'island')}  ·  {r['overlapping']} overlapping  ·  {r['flipped']} flipped  ·  "
                f"{r['out_of_bounds']} outside 0-1")
        if r['td_max'] > 0:
            body += f"  ·  {r['td_min']:.0f}-{r['td_max']:.0f} px/m"
        self.report({'INFO' if good else 'WARNING'}, body)
        title, kind = ("UVs look clean", 'SUCCESS') if good else ("UV problems found (selected)", 'WARNING')
        hud.show(title, body, kind, 5.0)


class UVFORGE_OT_checker_toggle(bpy.types.Operator):
    """Show / hide a checker texture on the selected objects (your materials are kept)"""
    bl_idname = "uvforge.checker_toggle"
    bl_label = "Checker"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return any(o.type == 'MESH' for o in context.selected_objects) or context.mode == 'EDIT_MESH'

    def execute(self, context):
        s = context.scene.uvforge
        objs = [o for o in (context.objects_in_mode if context.mode == 'EDIT_MESH' else context.selected_objects)
                if o.type == 'MESH']
        if any(tools.has_checker(o) for o in objs):
            n = sum(1 for o in objs if tools.remove_checker(o))
            if not any(tools.has_checker(o) for o in context.scene.objects):
                tools.set_viewport_checker(context, False)
            hud.show("Checker off", f"{n} object(s) restored", 'INFO')
        else:
            size = min(int(s.texture_size), 2048)
            mat, img = tools.checker_material(size, s.checker_pattern, s.checker_tiling)
            n = sum(1 for o in objs if tools.apply_checker(o, mat))
            tools.set_viewport_checker(context, True, img)
            hud.show("Checker on", f"{n} object(s)", 'INFO')
        return {'FINISHED'}


class UVFORGE_OT_checker_update(bpy.types.Operator):
    """Apply the checker pattern / tiling settings"""
    bl_idname = "uvforge.checker_update"
    bl_label = "Update Checker"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = context.scene.uvforge
        tools.checker_material(min(int(s.texture_size), 2048), s.checker_pattern, s.checker_tiling)
        return {'FINISHED'}


class UVFORGE_OT_lightmap(Tool, bpy.types.Operator):
    """Create a second UV channel (UVMap_Lightmap) with no overlaps for Unreal lightmaps"""
    bl_idname = "uvforge.lightmap"
    bl_label = "Lightmap UV"

    def run(self, context, objs, selected):
        s = context.scene.uvforge
        info = {}
        n = tools.make_lightmap(context, objs, int(s.lightmap_res), s.lightmap_padding, info)
        if not n:
            self.report({'WARNING'}, "Unwrap first: objects need a UV map")
            hud.show("No UV map", "Unwrap the objects first", 'WARNING')
            return False
        body = f"UV channel 1 on {count(n, 'object')}  ·  set Light Map Coordinate Index = 1"
        hud.show("Lightmap UVs ready", f"{body}\n{pipeline.describe(info)}", 'SUCCESS', 5.0)


class UVFORGE_OT_toggle_uv_editor(bpy.types.Operator):
    """Open a UV Editor next to the 3D view (or close it again)"""
    bl_idname = "uvforge.toggle_uv_editor"
    bl_label = "UV Editor"

    @classmethod
    def poll(cls, context):
        return context.screen is not None

    def execute(self, context):
        screen = context.screen
        for area in screen.areas:
            if area.type == 'IMAGE_EDITOR' and area.ui_type == 'UV':
                with context.temp_override(area=area):
                    bpy.ops.screen.area_close()
                return {'FINISHED'}
        view = context.area if context.area and context.area.type == 'VIEW_3D' else None
        if view is None:
            views = [a for a in screen.areas if a.type == 'VIEW_3D']
            if not views:
                return {'CANCELLED'}
            view = max(views, key=lambda a: a.width * a.height)
        before = {a.as_pointer() for a in screen.areas}
        with context.temp_override(area=view):
            bpy.ops.screen.area_split(direction='VERTICAL', factor=0.5)
        new = [a for a in screen.areas if a.as_pointer() not in before]
        if not new:
            return {'CANCELLED'}
        area = new[0]
        # keep the 3D view on the right, UVs on the left
        if area.x > view.x:
            area, view = view, area
        area.type = 'IMAGE_EDITOR'
        area.ui_type = 'UV'
        img = next((i for i in bpy.data.images if i.name.startswith("UVForge_")), None)
        if img is not None and any(tools.has_checker(o) for o in context.scene.objects):
            area.spaces.active.image = img
        bpy.app.timers.register(lambda: _frame_uv_area(area), first_interval=0.05)
        return {'FINISHED'}


def _frame_uv_area(area):
    """Frame the 0-1 space in a freshly opened UV editor."""
    try:
        region = next(r for r in area.regions if r.type == 'WINDOW')
        with bpy.context.temp_override(area=area, region=region):
            bpy.ops.image.view_all(fit_view=True)
    except Exception:
        pass
    return None


classes = (
    UVFORGE_OT_auto_unwrap,
    UVFORGE_OT_auto_seams,
    UVFORGE_OT_clear_seams,
    UVFORGE_OT_unwrap,
    UVFORGE_OT_straighten,
    UVFORGE_OT_orient,
    UVFORGE_OT_relax,
    UVFORGE_OT_pack,
    UVFORGE_OT_texel_get,
    UVFORGE_OT_texel_set,
    UVFORGE_OT_check,
    UVFORGE_OT_checker_toggle,
    UVFORGE_OT_checker_update,
    UVFORGE_OT_lightmap,
    UVFORGE_OT_toggle_uv_editor,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
