"""Collision (UCX) and Unreal export operators."""

import os
import re
import time

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty

from ..utils import hud
from ..utils.common import geometry_targets, is_collision_name, tag_redraw_all
from . import decompose as dc
from . import geometry as geo
from . import ucx

MODES = (
    ('AUTO', "Auto (Accurate)", "Convex decomposition that follows slopes, steps and openings"),
    ('SINGLE', "Single Hull", "One convex hull (stairs become a smooth ramp)"),
    ('BOX', "Box", "One tight oriented box"),
    ('PARTS', "Per Part", "One hull per loose part"),
)
QUALITY = (('LOW', "Low", ""), ('MEDIUM', "Medium", ""), ('HIGH', "High", ""))


class UVFORGE_OT_generate_collision(bpy.types.Operator):
    """Build Unreal Engine collision (UCX_<Name>_00, _01...) for the selected objects"""
    bl_idname = "uvforge.generate_collision"
    bl_label = "Generate UCX"
    bl_options = {'REGISTER', 'UNDO'}

    mode: EnumProperty(name="Shape", items=MODES, default='AUTO')
    quality: EnumProperty(name="Accuracy", items=QUALITY, default='MEDIUM')
    max_hulls: IntProperty(name="Max Hulls", default=12, min=1, max=64)
    max_verts: IntProperty(name="Max Verts per Hull", default=32, min=8, max=255)
    min_thickness: FloatProperty(name="Min Thickness", default=0.02, min=0.0, max=10.0,
                                 subtype='DISTANCE', unit='LENGTH')
    parent: BoolProperty(name="Parent to Mesh", default=True)
    use_modifiers: BoolProperty(name="Use Modifiers", default=True)
    drop_small: BoolProperty(name="Ignore Tiny Parts", default=True)

    _sync = {"mode": "col_mode", "quality": "col_quality", "max_hulls": "col_max_hulls",
             "max_verts": "col_max_verts", "min_thickness": "col_min_thickness",
             "parent": "col_parent", "use_modifiers": "col_use_modifiers",
             "drop_small": "col_drop_small"}

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_MESH'} and bool(geometry_targets(context))

    def invoke(self, context, event):
        s = context.scene.uvforge
        for prop, setting in self._sync.items():
            if not self.properties.is_property_set(prop):
                setattr(self, prop, getattr(s, setting))
        return self.execute(context)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(self, "mode")
        if self.mode == 'AUTO':
            layout.prop(self, "quality")
            layout.prop(self, "max_hulls")
        layout.prop(self, "max_verts")
        layout.prop(self, "min_thickness")
        col = layout.column(heading="Options")
        col.prop(self, "parent")
        col.prop(self, "use_modifiers")
        col.prop(self, "drop_small")

    def execute(self, context):
        was_edit = context.mode == 'EDIT_MESH'
        if was_edit:
            bpy.ops.object.mode_set(mode='OBJECT')
        targets = geometry_targets(context)
        if not targets:
            self.report({'WARNING'}, "Select one or more objects")
            return {'CANCELLED'}
        s = context.scene.uvforge
        for prop, setting in self._sync.items():
            setattr(s, setting, getattr(self, prop))
        params = dc.Params(mode=self.mode, quality=self.quality, max_hulls=self.max_hulls,
                           max_verts=self.max_verts, min_thickness=self.min_thickness,
                           drop_small=self.drop_small)
        depsgraph = context.evaluated_depsgraph_get()
        wm = context.window_manager
        wm.progress_begin(0, 100)
        t0 = time.perf_counter()
        total = 0
        done = 0
        warnings = []
        try:
            for i, obj in enumerate(targets):
                base = i / len(targets)
                V, T = geo.evaluated_arrays(obj, depsgraph, self.use_modifiers)
                if len(T) == 0:
                    warnings.append(f"{obj.name}: no faces")
                    continue
                scale = np.array(obj.matrix_world.to_scale(), dtype=np.float64)
                if np.any(np.abs(scale) < 1e-9):
                    warnings.append(f"{obj.name}: zero scale")
                    continue
                if ucx.name_too_long(obj):
                    warnings.append(f"{obj.name}: name too long for UCX naming")
                hulls = dc.decompose(V * scale, T, params,
                                     progress=lambda f, b=base: wm.progress_update(
                                         int((b + f / len(targets)) * 100)))
                created = ucx.create_hulls(obj, hulls, scale, parent=self.parent, replace=True)
                total += len(created)
                done += 1
        finally:
            wm.progress_end()
        # keep the render meshes selected, not the new hulls
        for obj in targets:
            obj.select_set(True)
        if was_edit:
            bpy.ops.object.mode_set(mode='EDIT')
        dt = time.perf_counter() - t0
        msg = f"{total} hull{'s' if total != 1 else ''} for {done} object{'s' if done != 1 else ''}  ·  {dt:.1f}s"
        if warnings:
            self.report({'WARNING'}, "; ".join(warnings))
        self.report({'INFO'}, f"UCX: {msg}")
        hud.show("Collision ready" if total else "No collision created", msg,
                 'SUCCESS' if total else 'WARNING')
        tag_redraw_all(context)
        return {'FINISHED'} if total else {'CANCELLED'}


def _collision_sets(context):
    """Collision objects related to the selection (the hulls themselves or
    the hulls of the selected meshes)."""
    out = []
    for obj in context.selected_objects:
        if is_collision_name(obj.name):
            out.append(obj)
        else:
            out.extend(ucx.find_collisions(obj))
    seen = set()
    unique = []
    for obj in out:
        if obj.name not in seen:
            seen.add(obj.name)
            unique.append(obj)
    return unique


class UVFORGE_OT_delete_collision(bpy.types.Operator):
    """Delete the UCX hulls of the selected objects"""
    bl_idname = "uvforge.delete_collision"
    bl_label = "Delete UCX"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and bool(context.selected_objects)

    def execute(self, context):
        objs = _collision_sets(context)
        n = 0
        for obj in objs:
            mesh = obj.data if obj.type == 'MESH' else None
            bpy.data.objects.remove(obj, do_unlink=True)
            if mesh is not None and mesh.users == 0:
                bpy.data.meshes.remove(mesh)
            n += 1
        hud.show("Collision removed", f"{n} hull(s)", 'INFO')
        return {'FINISHED'}


class UVFORGE_OT_select_collision(bpy.types.Operator):
    """Select the UCX hulls of the selected objects (or the meshes of selected hulls)"""
    bl_idname = "uvforge.select_collision"
    bl_label = "Select UCX"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and bool(context.selected_objects)

    def execute(self, context):
        sel = list(context.selected_objects)
        if sel and all(is_collision_name(o.name) for o in sel):
            targets = [s for s in (ucx.source_of(o) for o in sel) if s is not None]
        else:
            targets = _collision_sets(context)
        if not targets:
            hud.show("No collision found", "Generate UCX first", 'WARNING')
            return {'CANCELLED'}
        for obj in sel:
            obj.select_set(False)
        for obj in targets:
            obj.hide_set(False)
            obj.select_set(True)
        context.view_layer.objects.active = targets[0]
        return {'FINISHED'}


class UVFORGE_OT_toggle_collision(bpy.types.Operator):
    """Show / hide all collision hulls in the scene"""
    bl_idname = "uvforge.toggle_collision"
    bl_label = "Show / Hide UCX"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        objs = [o for o in context.view_layer.objects if is_collision_name(o.name)]
        if not objs:
            return {'CANCELLED'}
        hide = any(not o.hide_get() for o in objs)
        for obj in objs:
            obj.hide_set(hide)
        hud.show("Collision hidden" if hide else "Collision visible", f"{len(objs)} hull(s)", 'INFO')
        return {'FINISHED'}


def _safe_name(name):
    return re.sub(r'[<>:"/\\|?*]', "_", name).strip() or "mesh"


class UVFORGE_OT_export_ue(bpy.types.Operator):
    """Export the selected objects (with their UCX hulls) as Unreal-ready FBX"""
    bl_idname = "uvforge.export_ue"
    bl_label = "Export to Unreal"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and any(
            not is_collision_name(o.name) and o.type in {'MESH', 'CURVE', 'FONT', 'SURFACE', 'META'}
            for o in context.selected_objects)

    def execute(self, context):
        if not hasattr(bpy.ops.export_scene, "fbx"):
            self.report({'ERROR'}, "The FBX exporter add-on is disabled")
            return {'CANCELLED'}
        s = context.scene.uvforge
        raw = s.export_dir or "//"
        if raw.startswith("//") and not bpy.data.filepath:
            self.report({'ERROR'}, "Save the .blend file first, or choose an absolute export folder")
            hud.show("Choose an export folder", "Save the .blend file or pick an absolute folder", 'WARNING')
            return {'CANCELLED'}
        folder = os.path.normpath(bpy.path.abspath(raw))
        os.makedirs(folder, exist_ok=True)
        sources = [o for o in context.selected_objects
                   if not is_collision_name(o.name) and o.type in {'MESH', 'CURVE', 'FONT', 'SURFACE', 'META'}]
        prev_sel = list(context.selected_objects)
        prev_active = context.view_layer.objects.active
        written = []
        try:
            if s.export_mode == 'PER_OBJECT':
                for src in sources:
                    cols = ucx.find_collisions(src) if s.export_collision else []
                    path = os.path.join(folder, _safe_name(src.name) + ".fbx")
                    self._export(context, [src], cols, path, s.export_center)
                    written.append(path)
            else:
                cols = []
                if s.export_collision:
                    for src in sources:
                        cols.extend(ucx.find_collisions(src))
                name = _safe_name(bpy.path.basename(bpy.data.filepath).rsplit(".", 1)[0] or "export")
                path = os.path.join(folder, name + ".fbx")
                self._export(context, sources, cols, path, False)
                written.append(path)
        finally:
            for obj in context.selected_objects:
                obj.select_set(False)
            for obj in prev_sel:
                try:
                    obj.select_set(True)
                except ReferenceError:
                    pass
            context.view_layer.objects.active = prev_active
        self.report({'INFO'}, f"Exported {len(written)} file(s) to {folder}")
        hud.show("Exported to Unreal", f"{len(written)} FBX file(s) in {folder}", 'SUCCESS', duration=5.0)
        return {'FINISHED'}

    @staticmethod
    def _export(context, sources, collisions, path, center):
        for obj in context.selected_objects:
            obj.select_set(False)
        hidden = []
        for obj in list(sources) + list(collisions):
            if obj.hide_get():
                hidden.append(obj)
                obj.hide_set(False)
            obj.select_set(True)
        moved = []
        if center:
            for src in sources:
                offset = src.matrix_world.translation.copy()
                if offset.length < 1e-9:
                    continue
                for obj in [src] + [c for c in collisions if c.parent != src]:
                    original = obj.matrix_world.copy()
                    moved.append((obj, original))
                    shifted = original.copy()
                    shifted.translation -= offset
                    obj.matrix_world = shifted
            context.view_layer.update()
        try:
            bpy.ops.export_scene.fbx(
                filepath=path, use_selection=True, object_types={'MESH', 'OTHER'},
                use_mesh_modifiers=True, mesh_smooth_type='FACE', use_tspace=False,
                apply_scale_options='FBX_SCALE_ALL', axis_forward='-Z', axis_up='Y',
                add_leaf_bones=False, bake_anim=False, use_custom_props=False,
                path_mode='AUTO', embed_textures=False)
        finally:
            for obj, matrix in reversed(moved):
                obj.matrix_world = matrix
            for obj in hidden:
                obj.hide_set(True)
            context.view_layer.update()


classes = (
    UVFORGE_OT_generate_collision,
    UVFORGE_OT_delete_collision,
    UVFORGE_OT_select_collision,
    UVFORGE_OT_toggle_collision,
    UVFORGE_OT_export_ue,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
