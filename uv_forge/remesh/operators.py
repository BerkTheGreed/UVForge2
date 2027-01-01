"""The Remesh button."""

import bpy

from ..utils import hud
from ..utils.tool import Tool, count, panel_settings
from ..uv.pipeline import auto_unwrap
from ..uv.pipeline import options_from as uv_options
from . import pipeline

MANY = 1.3  # times the wanted number of quads from which the result says why


@panel_settings("remesh_mode", "remesh_detail", "remesh_quads", "remesh_size", "remesh_adapt", "remesh_small",
                "remesh_angle", "remesh_sharp",
                "remesh_materials", "remesh_seams", "remesh_symmetry", "remesh_modifiers", "remesh_unwrap",
                "keep_original")
class UVFORGE_OT_remesh(Tool, bpy.types.Operator):
    """Clean quads in one click: finds the edges that matter and lays rows of quads along them and along the shape. \
Materials, shading, vertex groups, colors and shape keys come along"""
    bl_idname = "uvforge.remesh"
    bl_label = "Remesh"

    @classmethod
    def poll(cls, context):
        return context.mode == 'SCULPT' or super().poll(context)

    def draw(self, context):
        from ..ui.panels import draw_remesh_settings

        self.layout.use_property_split = True
        self.layout.use_property_decorate = False
        draw_remesh_settings(self.layout, self)

    def execute(self, context):
        mode = context.mode
        if mode == 'OBJECT':
            return super().execute(context)
        bpy.ops.object.mode_set(mode='OBJECT')
        try:
            return super().execute(context)
        finally:
            bpy.ops.object.mode_set(mode='SCULPT' if mode == 'SCULPT' else 'EDIT')

    def run(self, context, objs, selected):
        part = 0.7 if self.remesh_unwrap else 1.0
        progress = context.window_manager.progress_update
        found = pipeline.remesh(context, objs, pipeline.options_from(self), lambda x: progress(int(100 * part * x)))
        done = [(o, info) for o, info in found if info]
        if not done:
            self.report({'WARNING'}, "No faces to remesh")
            return False
        if self.remesh_unwrap:
            auto_unwrap(context, [o for o, _info in done], uv_options(context.scene.uvforge), False,
                        lambda x: progress(int(100 * (part + (1 - part) * x))))
        infos = [info for _o, info in done]
        before, quads, kept = (sum(i[k] for i in infos) for k in ("before", "quads", "kept"))
        title = f"{count(quads, 'quad')} from {count(before, 'face')}"
        body = f"{count(len(done), 'object')}  ·  {sum(i['seconds'] for i in infos):.1f} s"
        axes = "".join(sorted({a for i in infos for a in i["symmetry"]}))
        if axes:
            body += f"  ·  symmetric in {axes}"
        if self.remesh_mode == 'COUNT' and quads > MANY * self.remesh_quads * len(done):
            body += "\nIts edges and small parts need more quads than you asked for"
        if kept:
            whose = "its" if kept == 1 else "their"
            body += f"\n{count(kept, 'part')} could not be laid out and kept {whose} own faces"
        self.report({'WARNING' if kept else 'INFO'}, f"Remeshed: {title}, {body}".replace("\n", ", "))
        hud.show(title, body, 'WARNING' if kept else 'SUCCESS')


def register():
    bpy.utils.register_class(UVFORGE_OT_remesh)


def unregister():
    bpy.utils.unregister_class(UVFORGE_OT_remesh)
