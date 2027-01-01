"""UV Forge sidebar panels (3D View + UV Editor), popup and pie menu."""

import bpy

from ..addon import PACKAGE, VERSION_STR
from ..utils.common import is_collision_name, mesh_targets
from ..uv import guides as gd
from . import icons

I = icons.icon

PRESET_HINT = {
    'HARD_SURFACE': "Seams on hard edges, straight strips",
    'ORGANIC': "Few hidden seams, none on the face",
    'KEEP_SEAMS': "Unwraps along the seams you marked",
    'QUICK': "Fast projection for blockouts",
}
COLLISION_HINT = {
    'AUTO': "Exact pieces: slopes, steps, doors",
    'SINGLE': "One hull (stairs become a ramp)",
    'BOX': "One tight box (cheapest)",
    'PARTS': "One hull per loose part",
}


def _s(context):
    return context.scene.uvforge


def _split(layout, **kw):
    """A column with the names of the settings on the left, as in Blender's own panels"""
    col = layout.column(**kw)
    col.use_property_split = True
    col.use_property_decorate = False
    return col


def _note(layout, text, icon='INFO'):
    row = layout.row()
    row.scale_y = 0.8
    row.enabled = False
    if isinstance(icon, int):
        row.label(text=text, icon_value=icon)
    else:
        row.label(text=text, icon=icon)


def _count(n, name):
    return f"{n} {name}{'s' if n != 1 else ''}"


# ---------------------------------------------------------------------------
# Section drawers (shared by sidebar, popup and UV editor)
# ---------------------------------------------------------------------------

def _enum_grid(layout, data, prop, scale_y=1.15):
    """Enum as a 2-column grid of toggle buttons (keeps the item icons)."""
    grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, even_rows=True, align=True)
    grid.scale_y = scale_y
    grid.prop(data, prop, expand=True)


def _guides(context):
    """Kinds of the guides on the selection"""
    objs = context.objects_in_mode if context.mode == 'EDIT_MESH' else context.selected_objects
    return [g.kind for o in objs if o.type == 'MESH' for g in o.uvforge_guides]


def draw_hero(layout, context):
    s = _s(context)
    finds = s.preset in ('HARD_SURFACE', 'ORGANIC')
    col = layout.column(align=True)
    _enum_grid(col, s, "preset")
    guides = _guides(context)
    if context.mode == 'EDIT_MESH':
        faces = sum(o.data.total_face_sel for o in context.objects_in_mode if o.type == 'MESH')
        _note(col, f"{_count(faces, 'selected face')} only" if faces else "Nothing selected: the whole mesh")
    elif not mesh_targets(context):
        _note(col, "Select mesh objects")
    elif guides and s.use_guides and finds:
        _note(col, f"Follows {_count(len(guides), 'guide')} on the model", I("guides"))
    else:
        _note(col, PRESET_HINT[s.preset])

    col = layout.column(align=True)
    row = col.row(align=True)
    row.scale_y = 2.1
    row.operator("uvforge.auto_unwrap", text="Auto Unwrap", icon_value=I("auto_unwrap"))
    row = col.row(align=True)
    row.scale_y = 1.2
    row.operator("uvforge.auto_seams", text="Seams", icon_value=I("seams"))
    row.operator("uvforge.unwrap", text="Unwrap", icon_value=I("unwrap"))
    row.operator("uvforge.pack", text="Pack", icon_value=I("pack"))

    if finds:
        col = layout.column(align=True)
        ends = col.row()
        ends.scale_y = 0.8
        ends.label(text="Fewer Seams")
        right = ends.row()
        right.alignment = 'RIGHT'
        right.label(text="Less Stretch")
        col.prop(s, "balance", text="", slider=True)
    col = _split(layout)
    col.prop(s, "texture_size")
    col.prop(s, "padding_px")
    if s.preset != 'QUICK':
        col.prop(s, "front_axis")


def _guide_tools(col, context, face):
    """Buttons to place guides and the kinds to choose from"""
    s = _s(context)
    row = col.row(align=True)
    row.scale_y = 1.4
    row.operator("uvforge.guide_place", text="Place on Model",
                 icon_value=I("g_nose" if face else "guides")).group = 'FACE' if face else 'BODY'
    row.operator("uvforge.face_auto" if face else "uvforge.guide_auto", text="Auto", icon_value=I("guide_auto"))
    col.separator(factor=0.6)
    grid = col.grid_flow(row_major=True, columns=2, even_columns=True, even_rows=True, align=True)
    for kind in gd.KIND_IDS:
        if gd.is_face(kind) == face:
            grid.prop_enum(s, "guide_kind", kind)
    if gd.is_face(s.guide_kind) == face:
        _note(col, gd.SHORT_HINT[s.guide_kind])


def draw_guides(layout, context):
    s = _s(context)
    kinds = _guides(context)
    col = layout.column(align=True)
    _guide_tools(col, context, False)
    row = layout.row(align=True)
    row.prop(s, "use_guides", toggle=True, text=f"Use {_count(len(kinds), 'Guide')}" if kinds else "Use Guides",
             icon='CHECKBOX_HLT' if s.use_guides else 'CHECKBOX_DEHLT')
    row.prop(s, "show_guides", toggle=True, text="", icon='HIDE_OFF' if s.show_guides else 'HIDE_ON')
    row.operator("uvforge.guide_clear", text="", icon='TRASH')
    if s.guide_kind == 'LOW' or 'LOW' in kinds:
        _split(layout).prop(s, "low_density", slider=True)


def draw_face_guides(layout, context):
    """Face guides (Organic): eyes, nose, mouth, cheeks, chin, ears."""
    col = layout.column(align=True)
    _note(col, "Only if the face isn't found by itself")
    _guide_tools(col, context, True)
    _split(layout).prop(_s(context), "face_density", slider=True)


def draw_seams(layout, context):
    s = _s(context)
    if s.preset != 'QUICK':
        col = _split(layout)
        if s.preset == 'HARD_SURFACE':
            col.prop(s, "seam_angle", slider=True)
        if s.preset != 'KEEP_SEAMS':
            sub = col.column(heading="Cut At")
            if s.preset == 'HARD_SURFACE':
                sub.prop(s, "use_sharp")
            else:
                sub.prop(s, "auto_parts")
            sub.prop(s, "use_material")
        sub = col.column(heading="Seams")
        sub.prop(s, "hide_seams")
        if s.preset != 'KEEP_SEAMS':
            sub.prop(s, "keep_existing")
        col.column(heading="Islands").prop(s, "straighten")
    # your own seam edits: only the islands they touch are unwrapped again
    col = layout.column(align=True)
    row = col.row(align=True)
    row.prop(s, "live_seams", toggle=True, icon='UV_SYNC_SELECT')
    row.operator("uvforge.update_seams", text="Update", icon='FILE_REFRESH')
    row.operator("uvforge.clear_seams", text="", icon='TRASH')
    col.separator()
    grid = col.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
    grid.operator("uvforge.straighten", icon_value=I("straighten"))
    grid.operator("uvforge.orient", text="Orient", icon_value=I("orient"))
    grid.operator("uvforge.relax", icon_value=I("relax"))
    grid.operator("uvforge.check", text="Check", icon_value=I("check"))


def draw_pack(layout, context):
    s = _s(context)
    fixed = s.td_mode == 'FIXED'
    col = _split(layout)
    col.prop(s, "pack_mode")
    col.prop(s, "pack_quality")
    col.prop(s, "td_mode")
    sub = col.column(heading="Islands")
    sub.prop(s, "upright")
    if not fixed:
        sub.prop(s, "fill_gaps")
        if s.fill_gaps:
            col.prop(s, "visible_priority", slider=True)
            col.prop(s, "max_grow")

    col = layout.column(align=True)
    head = col.row()
    head.label(text="Texel Density", icon_value=I("texel"))
    if s.td_measured > 0:
        right = head.row()
        right.alignment = 'RIGHT'
        right.label(text=f"{s.td_measured:.0f} px/m")
    row = col.row(align=True)
    row.operator("uvforge.texel_get", text="", icon='EYEDROPPER')
    row.prop(s, "td_target", text="px/m")
    row = col.row(align=True)
    row.operator("uvforge.texel_set", text="Set")
    row.operator("uvforge.texel_set", text="Even Out").average = True


def draw_checker(layout, context):
    s = _s(context)
    from ..uv import tools
    active = any(tools.has_checker(o) for o in context.selected_objects)
    col = layout.column(align=True)
    row = col.row(align=True)
    row.scale_y = 1.4
    row.operator("uvforge.checker_toggle", text="Hide Checker" if active else "Show Checker",
                 icon_value=I("checker"), depress=active)
    row.operator("uvforge.toggle_uv_editor", text="", icon_value=I("uv_editor"))
    row = col.row(align=True)
    row.prop(s, "checker_pattern", text="")
    row.prop(s, "checker_tiling", text="Tiling")
    row.operator("uvforge.checker_update", text="", icon='FILE_REFRESH')


def draw_collision(layout, context):
    s = _s(context)
    col = layout.column(align=True)
    _enum_grid(col, s, "col_mode")
    sub = col.row()
    sub.scale_y = 0.75
    sub.label(text=COLLISION_HINT.get(s.col_mode, ""), icon='INFO')
    col.separator(factor=0.5)
    if s.col_mode == 'AUTO':
        row = col.row(align=True)
        row.prop(s, "col_quality", expand=True)
        row = col.row(align=True)
        row.prop(s, "col_max_hulls")
        row.prop(s, "col_max_verts", text="Verts")
    else:
        col.prop(s, "col_max_verts")
    col.separator()
    big = col.row(align=True)
    big.scale_y = 2.0
    big.operator("uvforge.generate_collision", text="Generate UCX", icon_value=I("collision"))
    col.separator(factor=0.4)
    row = col.row(align=True)
    row.operator("uvforge.select_collision", text="Select", icon='RESTRICT_SELECT_OFF')
    row.operator("uvforge.toggle_collision", text="Show/Hide", icon='HIDE_OFF')
    row.operator("uvforge.delete_collision", text="", icon='TRASH')
    row = col.row(align=True)
    row.prop(s, "show_ucx_overlay", text="Colored Overlay", toggle=True,
             icon='OVERLAY' if s.show_ucx_overlay else 'HIDE_ON')

    hulls = 0
    for obj in context.selected_objects:
        if not is_collision_name(obj.name):
            hulls += sum(1 for c in obj.children if is_collision_name(c.name))
    if hulls:
        info = col.row()
        info.scale_y = 0.8
        info.enabled = False
        info.label(text=f"{hulls} hull{'s' if hulls != 1 else ''} on the selection")


def draw_collision_options(layout, context):
    s = _s(context)
    col = _split(layout)
    col.prop(s, "col_min_thickness")
    col.prop(s, "col_parent")
    col.prop(s, "col_use_modifiers")
    col.prop(s, "col_drop_small")


def draw_lightmap(layout, context):
    s = _s(context)
    col = layout.column(align=True)
    row = col.row(align=True)
    row.prop(s, "lightmap_res", text="")
    row.prop(s, "lightmap_padding", text="Padding")
    row = col.row(align=True)
    row.scale_y = 1.3
    row.operator("uvforge.lightmap", text="Make Lightmap UV", icon_value=I("lightmap"))


KIND_ICON = {'TRANSLUCENT': 'MOD_OPACITY', 'MASKED': 'IMAGE_ALPHA'}
MAX_MATERIAL_ROWS = 12
_mat_cache = {"key": None, "time": 0.0, "data": None}


def _materials_preview(objs, s):
    """Per job: (label, rows, slots) for the panel, cached for a moment
    (changes to picks, slots and meshes refresh it at once)."""
    import time
    from ..materials import atlas
    key = (s.atlas_slots, s.atlas_mode, s.atlas_size,
           tuple((o.name, len(o.data.polygons),
                  tuple((sl.material.name, sl.material.uvforge_slot) if sl.material else ("", "")
                        for sl in o.material_slots)) for o in objs))
    now = time.monotonic()
    if _mat_cache["key"] == key and now - _mat_cache["time"] < 2.0:
        return _mat_cache["data"]
    shared = s.atlas_mode == 'SHARED'
    jobs = [list(objs)] if shared else [[o] for o in objs]
    size = int(s.atlas_size)
    data = []
    for job in jobs:
        uses = atlas.collect(job)
        groups = atlas.assign_groups(uses, int(s.atlas_slots))
        total = sum(u.area for u in uses) or 1.0
        rows = [(u.name, u.material is not None, 100.0 * u.area / total, u.look.kind, u.look.emits, u.group)
                for u in sorted(uses, key=lambda u: (u.group if u.group is not None else 99, -u.area))
                if u.faces > 0]
        slots = [(len(g), atlas.density(sum(u.area for u in g), size)) for g in groups]
        label = f"{len(job)} objects (shared)" if shared and len(job) > 1 else job[0].name
        data.append((label, rows, slots))
    _mat_cache.update(key=key, time=now, data=data)
    return data


def _columns(layout, fractions):
    """Sub-layouts at fixed fractions of the row width (lists line up)."""
    cols = []
    rest = 1.0
    cur = layout
    for f in fractions[:-1]:
        sp = cur.split(factor=min(max(f / rest, 0.01), 0.99), align=True)
        cols.append(sp.row(align=True))
        cur = sp.row(align=True)
        rest -= f
    cols.append(cur)
    return cols


class UVFORGE_MT_slot_pick(bpy.types.Menu):
    """Which output material this material is baked into"""
    bl_idname = "UVFORGE_MT_slot_pick"
    bl_label = "Bake Into"

    def draw(self, context):
        mat = getattr(context, "material", None)
        if mat is not None:
            self.layout.props_enum(mat, "uvforge_slot")


def draw_materials(layout, context):
    s = _s(context)
    objs = [o for o in mesh_targets(context)]
    col = layout.column(align=True)
    if not objs:
        col.label(text="Select mesh objects", icon='INFO')
        return
    try:
        jobs = _materials_preview(objs, s)
    except Exception as exc:     # never break the panel
        col.label(text=f"Can't read the materials ({exc.__class__.__name__})", icon='ERROR')
        return
    n_in = sum(len(rows) for _l, rows, _s in jobs)
    n_out = sum(len(slots) for _l, _r, slots in jobs)
    head = col.row(align=True)
    head.label(text=f"{n_in} material{'s' if n_in != 1 else ''}  →  {n_out}", icon_value=I("materials"))
    head.operator("uvforge.material_picks_reset", text="", icon='LOOP_BACK')
    box = col.box()
    lst = box.column(align=True)
    # narrow sidebar: name + slot only; wide: also a kind badge and the area share
    region = getattr(context, "region", None)
    scale = max(getattr(context.preferences.view, "ui_scale", 1.0), 0.5)
    compact = region is not None and region.width / scale < 230
    fractions = (0.48, 0.52) if compact else (0.32, 0.08, 0.19, 0.41)
    titles = ("Material", "Slot") if compact else ("Material", "", "Area", "Slot")
    for c, text in zip(_columns(lst.row(align=True), fractions), titles):
        c.enabled = False
        c.label(text=text)
    shown = 0
    for label, rows, slots in jobs:
        if len(jobs) > 1:
            lst.label(text=label, icon='OBJECT_DATA')
        for name, has_mat, pct, kind, emits, group in rows:
            if shown >= MAX_MATERIAL_ROWS:
                break
            shown += 1
            mat = bpy.data.materials.get(name) if has_mat else None
            cells = _columns(lst.row(align=True), fractions)
            c_name, c_pick = cells[0], cells[-1]
            if mat is not None:
                c_name.label(text=name, icon_value=layout.icon(mat))
            else:
                c_name.label(text=name, icon='MATERIAL')
            if not compact:
                badge = KIND_ICON.get(kind) or ('LIGHT' if emits else None)
                cells[1].label(text="", icon=badge or 'BLANK1')
                cells[2].alignment = 'RIGHT'
                cells[2].label(text=f"{pct:.0f}%" if pct >= 1.0 else "<1%")
            if mat is not None:
                pinned = getattr(mat, "uvforge_slot", 'AUTO') != 'AUTO'
                c_pick.context_pointer_set("material", mat)
                c_pick.menu("UVFORGE_MT_slot_pick", text=f"Slot {group + 1}" if pinned else f"Auto → {group + 1}",
                            icon='PINNED' if pinned else 'NONE')
            else:
                c_pick.label(text=f"Auto → {group + 1}")
    left = n_in - shown
    if left > 0:
        lst.label(text=f"+ {left} more", icon='BLANK1')
    info = box.column(align=True)
    info.scale_y = 0.8
    info.enabled = False
    for label, rows, slots in jobs[:3]:
        for i, (n, td) in enumerate(slots):
            td_text = f"{td / 1000:.1f}k" if td >= 10000 else f"{td:.0f}"
            if compact:
                text = f"{i + 1}: {n} mat · ≈{td_text} px/m"
            else:
                text = f"Slot {i + 1}: {n} material{'s' if n != 1 else ''}  ·  ≈ {td_text} px/m"
            info.label(text=text, icon='BLANK1' if i else 'TEXTURE')
    # (a label + expanded row breaks the aligned rows after it: own column)
    top = layout.column(align=True)
    split = top.split(factor=0.25, align=True)
    split.label(text="Slots")
    split.row(align=True).prop(s, "atlas_slots", expand=True)
    col = layout.column(align=True)
    row = col.row(align=True)
    row.prop(s, "atlas_size", text="")
    row.prop(s, "atlas_padding", text="Pad")
    row = col.row(align=True)
    if compact:
        row.prop_enum(s, "atlas_uvs", 'REPACK', text="My UVs")
        row.prop_enum(s, "atlas_uvs", 'UNWRAP', text="Unwrap")
    else:
        row.prop(s, "atlas_uvs", expand=True)
    col.separator(factor=0.4)
    grid = col.grid_flow(row_major=True, columns=2 if compact else 3, even_columns=True, align=True)
    grid.prop(s, "bake_color", toggle=True)
    grid.prop(s, "bake_orm", toggle=True)
    grid.prop(s, "bake_normal", toggle=True)
    grid.prop(s, "bake_emission", toggle=True)
    grid.prop(s, "bake_alpha", toggle=True)
    grid.prop(s, "bake_ao", toggle=True, text="AO")
    col.separator(factor=0.6)
    big = col.row(align=True)
    big.scale_y = 2.0
    big.operator("uvforge.combine_materials", text="Combine Materials", icon_value=I("atlas"))
    foot = col.row()
    foot.scale_y = 0.8
    foot.enabled = False
    where = s.texture_folder if (bpy.data.filepath or not s.texture_folder.startswith("//")) else \
        "packed in the .blend"
    foot.label(text=f"Textures → {where}")
    if bpy.ops.uvforge.restore_original.poll():
        row = col.row(align=True)
        row.operator("uvforge.restore_original", text="Restore Original", icon='LOOP_BACK')


def draw_materials_options(layout, context):
    s = _s(context)
    col = _split(layout)
    col.prop(s, "atlas_mode", expand=True)
    col.prop(s, "normal_format")
    col.prop(s, "bake_quality")
    col.prop(s, "texture_format")
    col.prop(s, "texture_folder")
    col.prop(s, "atlas_name", placeholder="From the object")
    col.prop(s, "keep_original")
    col.prop(s, "keep_old_uvs")


def draw_remesh_settings(layout, s):
    """What shapes the new mesh. s: the settings of the panel or the operator in the redo panel"""
    col = layout.column()
    col.row().prop(s, "remesh_mode", expand=True)
    col.prop(s, {'AUTO': "remesh_detail", 'COUNT': "remesh_quads", 'SIZE': "remesh_size"}[s.remesh_mode])
    col.prop(s, "remesh_adapt", slider=True)
    col.prop(s, "remesh_symmetry")
    col.prop(s, "remesh_small")
    col = layout.column()
    col.prop(s, "remesh_angle")
    col = layout.column(heading="Also Keep")
    col.prop(s, "remesh_sharp")
    col.prop(s, "remesh_materials")
    col.prop(s, "remesh_seams")
    col = layout.column(heading="Result")
    col.prop(s, "remesh_modifiers")
    col.prop(s, "remesh_unwrap")
    col.prop(s, "keep_original")


def draw_remesh(layout, context):
    s = _s(context)
    objs = mesh_targets(context)
    col = layout.column(align=True)
    if objs:
        faces = sum(len(o.data.polygons) for o in objs)
        name = objs[0].name if len(objs) == 1 else _count(len(objs), 'object')
        _note(col, f"{name}: {_count(faces, 'face')}", 'MESH_DATA')
    else:
        _note(col, "Select mesh objects")
    row = col.row(align=True)
    row.scale_y = 2.1
    row.operator("uvforge.remesh", text="Remesh", icon_value=I("remesh"))
    if bpy.ops.uvforge.restore_original.poll():
        col.operator("uvforge.restore_original", icon='LOOP_BACK')
    draw_remesh_settings(_split(layout), s)


def draw_export(layout, context):
    s = _s(context)
    col = layout.column(align=True)
    col.prop(s, "export_dir", text="")
    row = col.row(align=True)
    row.prop(s, "export_mode", text="")
    row = col.row(align=True)
    row.prop(s, "export_center", toggle=True)
    row.prop(s, "export_collision", toggle=True)
    col.separator()
    row = col.row(align=True)
    row.scale_y = 1.5
    row.operator("uvforge.export_ue", text="Export to Unreal", icon_value=I("export"))


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------

class _Base:
    bl_region_type = 'UI'
    bl_category = "UV Forge"


class _Main(_Base):
    bl_label = "UV Forge"

    def draw_header(self, context):
        self.layout.label(text="", icon_value=I("logo"))

    def draw_header_preset(self, context):
        row = self.layout.row(align=True)
        row.operator("uvforge.toggle_uv_editor", text="", icon_value=I("uv_editor"), emboss=False)
        row.operator("preferences.addon_show", text="", icon='PREFERENCES', emboss=False).module = PACKAGE

    def draw(self, context):
        draw_hero(self.layout, context)


class _Sub(_Base):
    bl_options = {'DEFAULT_CLOSED'}
    _icon = ""

    def draw_header(self, context):
        self.layout.label(text="", icon_value=I(self._icon))


class UVFORGE_PT_main_3d(_Main, bpy.types.Panel):
    bl_idname = "UVFORGE_PT_main_3d"
    bl_space_type = 'VIEW_3D'


class UVFORGE_PT_guides_3d(_Sub, bpy.types.Panel):
    """Guides: tell UV Forge what is what (head, torso, keep clean...)"""
    bl_idname = "UVFORGE_PT_guides_3d"
    bl_space_type = 'VIEW_3D'
    bl_parent_id = "UVFORGE_PT_main_3d"
    bl_label = "Guides"
    _icon = "guides"

    def draw(self, context):
        draw_guides(self.layout, context)


class UVFORGE_PT_face_3d(_Sub, bpy.types.Panel):
    """Face guides: eyes, nose, mouth, cheeks, chin, ears (Organic)"""
    bl_idname = "UVFORGE_PT_face_3d"
    bl_space_type = 'VIEW_3D'
    bl_parent_id = "UVFORGE_PT_guides_3d"
    bl_label = "Face"
    _icon = "g_nose"

    @classmethod
    def poll(cls, context):
        return context.scene.uvforge.preset == 'ORGANIC'

    def draw(self, context):
        draw_face_guides(self.layout, context)


class UVFORGE_PT_seams_3d(_Sub, bpy.types.Panel):
    bl_idname = "UVFORGE_PT_seams_3d"
    bl_space_type = 'VIEW_3D'
    bl_parent_id = "UVFORGE_PT_main_3d"
    bl_label = "Seams & Islands"
    _icon = "seams"

    def draw(self, context):
        draw_seams(self.layout, context)


class UVFORGE_PT_pack_3d(_Sub, bpy.types.Panel):
    bl_idname = "UVFORGE_PT_pack_3d"
    bl_space_type = 'VIEW_3D'
    bl_parent_id = "UVFORGE_PT_main_3d"
    bl_label = "Pack & Texel Density"
    _icon = "pack"

    def draw(self, context):
        draw_pack(self.layout, context)


class UVFORGE_PT_checker_3d(_Sub, bpy.types.Panel):
    bl_idname = "UVFORGE_PT_checker_3d"
    bl_space_type = 'VIEW_3D'
    bl_parent_id = "UVFORGE_PT_main_3d"
    bl_label = "Checker"
    _icon = "checker"

    def draw(self, context):
        draw_checker(self.layout, context)


class UVFORGE_PT_remesh_3d(_Base, bpy.types.Panel):
    bl_idname = "UVFORGE_PT_remesh_3d"
    bl_space_type = 'VIEW_3D'
    bl_label = "Remesh"

    def draw_header(self, context):
        self.layout.label(text="", icon_value=I("remesh"))

    def draw(self, context):
        draw_remesh(self.layout, context)


class UVFORGE_PT_collision_3d(_Base, bpy.types.Panel):
    bl_idname = "UVFORGE_PT_collision_3d"
    bl_space_type = 'VIEW_3D'
    bl_label = "UE5 Collision"

    def draw_header(self, context):
        self.layout.label(text="", icon_value=I("collision"))

    def draw(self, context):
        draw_collision(self.layout, context)


class UVFORGE_PT_collision_opts_3d(_Sub, bpy.types.Panel):
    bl_idname = "UVFORGE_PT_collision_opts_3d"
    bl_space_type = 'VIEW_3D'
    bl_parent_id = "UVFORGE_PT_collision_3d"
    bl_label = "Options"
    _icon = "settings"

    def draw(self, context):
        draw_collision_options(self.layout, context)


class UVFORGE_PT_materials_3d(_Base, bpy.types.Panel):
    """Combine Materials: bake many materials into 1-5 atlas materials"""
    bl_idname = "UVFORGE_PT_materials_3d"
    bl_space_type = 'VIEW_3D'
    bl_label = "Materials"

    def draw_header(self, context):
        self.layout.label(text="", icon_value=I("materials"))

    def draw(self, context):
        draw_materials(self.layout, context)


class UVFORGE_PT_materials_opts_3d(_Sub, bpy.types.Panel):
    bl_idname = "UVFORGE_PT_materials_opts_3d"
    bl_space_type = 'VIEW_3D'
    bl_parent_id = "UVFORGE_PT_materials_3d"
    bl_label = "Options"
    _icon = "settings"

    def draw(self, context):
        draw_materials_options(self.layout, context)


class UVFORGE_PT_export_3d(_Base, bpy.types.Panel):
    bl_idname = "UVFORGE_PT_export_3d"
    bl_space_type = 'VIEW_3D'
    bl_label = "Lightmap & Export"
    bl_options = {'DEFAULT_CLOSED'}

    def draw_header(self, context):
        self.layout.label(text="", icon_value=I("export"))

    def draw(self, context):
        layout = self.layout
        layout.label(text="Lightmap UV (channel 1)", icon_value=I("lightmap"))
        draw_lightmap(layout, context)
        layout.separator()
        layout.label(text="FBX for Unreal", icon_value=I("export"))
        draw_export(layout, context)


# UV editor -----------------------------------------------------------------

class UVFORGE_PT_main_uv(_Main, bpy.types.Panel):
    bl_idname = "UVFORGE_PT_main_uv"
    bl_space_type = 'IMAGE_EDITOR'

    @classmethod
    def poll(cls, context):
        return context.space_data is not None and context.space_data.mode == 'UV'


class UVFORGE_PT_seams_uv(_Sub, bpy.types.Panel):
    bl_idname = "UVFORGE_PT_seams_uv"
    bl_space_type = 'IMAGE_EDITOR'
    bl_parent_id = "UVFORGE_PT_main_uv"
    bl_label = "Seams & Islands"
    _icon = "seams"

    def draw(self, context):
        draw_seams(self.layout, context)


class UVFORGE_PT_pack_uv(_Sub, bpy.types.Panel):
    bl_idname = "UVFORGE_PT_pack_uv"
    bl_space_type = 'IMAGE_EDITOR'
    bl_parent_id = "UVFORGE_PT_main_uv"
    bl_label = "Pack & Texel Density"
    _icon = "pack"

    def draw(self, context):
        draw_pack(self.layout, context)


class UVFORGE_PT_checker_uv(_Sub, bpy.types.Panel):
    bl_idname = "UVFORGE_PT_checker_uv"
    bl_space_type = 'IMAGE_EDITOR'
    bl_parent_id = "UVFORGE_PT_main_uv"
    bl_label = "Checker & Lightmap"
    _icon = "checker"

    def draw(self, context):
        draw_checker(self.layout, context)
        self.layout.separator()
        draw_lightmap(self.layout, context)


# Popup (Alt+Shift+U pie -> "Everything") ------------------------------------

def _section(layout, ident, title, icon_name, closed=True):
    """Collapsible section of the popup, None while it is closed"""
    header, body = layout.panel(ident, default_closed=closed)
    header.label(text=title, icon_value=I(icon_name))
    return body


class UVFORGE_PT_popup(bpy.types.Panel):
    bl_idname = "UVFORGE_PT_popup"
    bl_label = "UV Forge"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'WINDOW'
    bl_options = {'INSTANCED'}
    bl_ui_units_x = 15

    def draw(self, context):
        layout = self.layout
        head = layout.row()
        head.label(text=f"UV Forge {VERSION_STR}", icon_value=I("logo"))
        head.operator("uvforge.toggle_uv_editor", text="", icon_value=I("uv_editor"))
        draw_hero(layout, context)
        for ident, title, icon_name, draw in (
            ("guides", "Guides", "guides", draw_guides),
            ("face", "Face Guides", "g_nose", draw_face_guides),
            ("seams", "Seams & Islands", "seams", draw_seams),
            ("pack", "Pack & Texel Density", "pack", draw_pack),
            ("checker", "Checker", "checker", draw_checker),
            ("remesh", "Remesh", "remesh", draw_remesh),
            ("col", "UE5 Collision", "collision", draw_collision),
            ("mat", "Materials", "materials", draw_materials),
        ):
            if ident != "face" or context.scene.uvforge.preset == 'ORGANIC':
                body = _section(layout, "uvforge_pop_" + ident, title, icon_name)
                if body:
                    draw(body, context)


class UVFORGE_MT_pie(bpy.types.Menu):
    bl_idname = "UVFORGE_MT_pie"
    bl_label = "UV Forge"

    def draw(self, context):
        pie = self.layout.menu_pie()
        # order: W, E, S, N, NW, NE, SW, SE
        pie.operator("uvforge.auto_seams", text="Auto Seams", icon_value=I("seams"))
        pie.operator("uvforge.auto_unwrap", text="Auto Unwrap", icon_value=I("auto_unwrap"))
        pie.operator("uvforge.pack", text="Pack", icon_value=I("pack"))
        pie.operator("uvforge.generate_collision", text="Generate UCX", icon_value=I("collision"))
        pie.operator("uvforge.unwrap", text="Unwrap (My Seams)", icon_value=I("unwrap"))
        pie.operator("uvforge.straighten", text="Straighten", icon_value=I("straighten"))
        pie.operator("uvforge.checker_toggle", text="Checker", icon_value=I("checker"))
        pie.operator("wm.call_panel", text="All Tools…", icon_value=I("logo")).name = "UVFORGE_PT_popup"


def _menu_uv(self, context):
    layout = self.layout
    layout.separator()
    layout.operator("uvforge.auto_unwrap", text="UV Forge: Auto Unwrap", icon_value=I("auto_unwrap"))
    layout.operator("uvforge.auto_seams", text="UV Forge: Auto Seams", icon_value=I("seams"))
    layout.operator("uvforge.guide_place", text="UV Forge: Place Guides", icon_value=I("guides"))
    layout.operator("uvforge.pack", text="UV Forge: Pack", icon_value=I("pack"))


def _menu_uv_editor(self, context):
    layout = self.layout
    layout.separator()
    layout.operator("uvforge.auto_unwrap", text="UV Forge: Auto Unwrap", icon_value=I("auto_unwrap"))
    layout.operator("uvforge.pack", text="UV Forge: Pack", icon_value=I("pack"))
    layout.operator("uvforge.straighten", text="UV Forge: Straighten", icon_value=I("straighten"))
    layout.operator("uvforge.orient", text="UV Forge: Orient", icon_value=I("orient"))
    layout.operator("uvforge.check", text="UV Forge: Check UVs", icon_value=I("check"))


def _menu_object(self, context):
    layout = self.layout
    layout.separator()
    layout.operator("uvforge.auto_unwrap", text="Auto Unwrap", icon_value=I("auto_unwrap"))
    layout.operator("uvforge.guide_place", text="Place UV Guides", icon_value=I("guides"))
    layout.operator("uvforge.remesh", text="Remesh to Quads", icon_value=I("remesh"))
    layout.operator("uvforge.generate_collision", text="Generate UCX Collision", icon_value=I("collision"))
    layout.operator("uvforge.combine_materials", text="Combine Materials", icon_value=I("atlas"))


classes = (
    UVFORGE_PT_main_3d,
    UVFORGE_PT_guides_3d,
    UVFORGE_PT_face_3d,
    UVFORGE_PT_seams_3d,
    UVFORGE_PT_pack_3d,
    UVFORGE_PT_checker_3d,
    UVFORGE_PT_remesh_3d,
    UVFORGE_PT_collision_3d,
    UVFORGE_PT_collision_opts_3d,
    UVFORGE_PT_materials_3d,
    UVFORGE_PT_materials_opts_3d,
    UVFORGE_PT_export_3d,
    UVFORGE_PT_main_uv,
    UVFORGE_PT_seams_uv,
    UVFORGE_PT_pack_uv,
    UVFORGE_PT_checker_uv,
    UVFORGE_PT_popup,
    UVFORGE_MT_pie,
    UVFORGE_MT_slot_pick,
)

_menus = (
    ("VIEW3D_MT_uv_map", _menu_uv),
    ("IMAGE_MT_uvs", _menu_uv_editor),
    ("VIEW3D_MT_object_context_menu", _menu_object),
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    for name, fn in _menus:
        menu = getattr(bpy.types, name, None)
        if menu is not None:
            menu.append(fn)


def unregister():
    for name, fn in _menus:
        menu = getattr(bpy.types, name, None)
        if menu is not None:
            try:
                menu.remove(fn)
            except Exception:
                pass
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
