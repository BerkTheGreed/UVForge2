"""Materials operators: Combine Materials, Restore Original, Reset Picks."""

import bpy

from ..utils import hud, originals
from ..utils.common import mesh_targets
from ..uv import pipeline
from . import atlas


def config_from_scene(context):
    """Combine settings from the Materials panel."""
    s = context.scene.uvforge
    unwrap = pipeline.options_from(
        s, use_material=True, texture_size=s.atlas_size, padding_px=s.atlas_padding, pack=False
    )
    maps = tuple(kind for kind, on in (('COLOR', s.bake_color), ('ORM', s.bake_orm),
                                       ('NORMAL', s.bake_normal), ('EMISSION', s.bake_emission),
                                       ('ALPHA', s.bake_alpha)) if on)
    return atlas.make_config(
        slots=int(s.atlas_slots), size=int(s.atlas_size), padding=s.atlas_padding, uvs=s.atlas_uvs,
        maps=maps, ao=s.bake_ao, normal_format=s.normal_format, quality=s.bake_quality,
        file_format=s.texture_format, folder=s.texture_folder, keep_original=s.keep_original,
        keep_old_uvs=s.keep_old_uvs, shared=s.atlas_mode == 'SHARED', name=s.atlas_name,
        pack_quality=s.pack_quality if s.pack_quality != 'FAST' else 'GOOD',
        fill_gaps=s.fill_gaps, unwrap=unwrap)


def _editable(objs):
    return [o for o in objs if o.library is None and o.data.library is None
            and getattr(o, "override_library", None) is None]


def _plural(n, word):
    return f"{n} {word}{'s' if n != 1 else ''}"


class UVFORGE_OT_combine_materials(bpy.types.Operator):
    bl_description = ("Bake every material of the selected objects into 1-5 atlas materials (Base Color, ORM, Normal, "
                      "Emissive) - the object looks the same, with one material per slot")
    bl_idname = "uvforge.combine_materials"
    bl_label = "Combine Materials"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        if context.mode == 'EDIT_MESH':
            return any(o.type == 'MESH' for o in context.objects_in_mode)
        return context.mode == 'OBJECT' and any(o.type == 'MESH' for o in context.selected_objects)

    def execute(self, context):
        objs = _editable(mesh_targets(context))
        if not objs:
            self.report({'WARNING'}, "Select one or more (editable) mesh objects")
            hud.show("Nothing to combine", "Select one or more mesh objects", 'WARNING')
            return {'CANCELLED'}
        if not hasattr(context.scene, "cycles"):
            self.report({'ERROR'}, "Combine Materials bakes with Cycles: enable the Cycles add-on")
            return {'CANCELLED'}
        cfg = config_from_scene(context)
        wm = context.window_manager
        wm.progress_begin(0, 100)
        try:
            report = atlas.combine(context, objs, cfg, lambda f: wm.progress_update(int(f * 100)))
        except RuntimeError as exc:
            self.report({'ERROR'}, f"Combine Materials: {exc}")
            hud.show("Combine failed", str(exc), 'ERROR', duration=6.0)
            return {'CANCELLED'}
        finally:
            wm.progress_end()
        if not report['objects']:
            msg = "; ".join(report['warnings']) or "Nothing to bake"
            self.report({'WARNING'}, msg)
            hud.show("Nothing combined", msg, 'WARNING')
            return {'CANCELLED'}
        maps = ", ".join(atlas.MAP_NAMES[m] for m in report['maps'] if m not in ('ALPHA', 'AO'))
        extras = [atlas.MAP_NAMES[m] for m in report['maps'] if m in ('ALPHA', 'AO')]
        if extras:
            maps += " (+" + ", ".join(extras).lower() + ")"
        where = "packed into the .blend" if report['packed'] else (report['folder'] or "")
        title = (f"{_plural(report['materials_in'], 'material')} → {report['materials_out']}"
                 f" on {_plural(report['objects'], 'object')}")
        body = f"{cfg.size} px · {maps} · {report['seconds']:.1f}s\nTextures: {where}"
        missing = report.get('missing') or []
        if missing:
            names = ", ".join(missing[:3]) + (f" +{len(missing) - 3}" if len(missing) > 3 else "")
            body += f"\nMissing image files (baked pink, as they render): {names}"
            self.report({'WARNING'}, f"Combine Materials: missing image files: {', '.join(missing)}")
        self.report({'INFO'}, f"Combine Materials: {title}. {body.replace(chr(10), '. ')}")
        hud.show(title, body, 'WARNING' if missing else 'SUCCESS', duration=8.0 if missing else 6.0)
        return {'FINISHED'}


class UVFORGE_OT_restore_original(bpy.types.Operator):
    """Put the untouched original back that Combine Materials or Remesh kept"""
    bl_idname = "uvforge.restore_original"
    bl_label = "Restore Original"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and any(originals.of(o) for o in context.selected_objects)

    def execute(self, context):
        done = [originals.restore(context, o) for o in list(context.selected_objects) if originals.of(o)]
        hud.show("Original restored", _plural(len(done), "object"), 'SUCCESS')
        return {'FINISHED'} if done else {'CANCELLED'}


class UVFORGE_OT_material_picks_reset(bpy.types.Operator):
    """Let UV Forge pick the slot of every material on the selection again"""
    bl_idname = "uvforge.material_picks_reset"
    bl_label = "Auto Slots"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        n = 0
        for obj in context.selected_objects:
            for slot in getattr(obj, "material_slots", ()):
                mat = slot.material
                if mat is not None and getattr(mat, "uvforge_slot", 'AUTO') != 'AUTO':
                    mat.uvforge_slot = 'AUTO'
                    n += 1
        hud.show("Slots back on Auto", _plural(n, "material"), 'INFO')
        return {'FINISHED'}


classes = (
    UVFORGE_OT_combine_materials,
    UVFORGE_OT_restore_original,
    UVFORGE_OT_material_picks_reset,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
