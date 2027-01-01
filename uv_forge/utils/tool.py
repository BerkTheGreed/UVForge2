"""What the operators on the selected meshes have in common."""

from ..properties import UVForgeSettings
from . import hud
from .common import mesh_targets, uv_poll


def panel_settings(*names):
    """Gives an operator the panel settings ``names`` as properties of its own, see :class:`Tool`."""

    def add(cls):
        cls.__annotations__.update((n, UVForgeSettings.__annotations__[n]) for n in names)
        cls._sync = names
        return cls

    return add


class Tool:
    """An operator on the selected meshes. Settings it is not given are those of the panel. What is changed in the redo
    panel goes back there, so the panel always shows what was used."""

    bl_options = {'REGISTER', 'UNDO'}
    _sync = ()

    @classmethod
    def poll(cls, context):
        return uv_poll(context)

    def execute(self, context):
        panel = context.scene.uvforge
        for name in self._sync:
            if not self.properties.is_property_set(name):
                setattr(self, name, getattr(panel, name))
        objs = mesh_targets(context)
        if not objs:
            text = "Select one or more mesh objects (linked ones have to be made local first)"
            self.report({'WARNING'}, text)
            hud.show("Nothing to do", text, 'WARNING')
            return {'CANCELLED'}
        wm = context.window_manager
        wm.progress_begin(0, 100)
        try:
            done = self.run(context, objs, context.mode == 'EDIT_MESH')
        finally:
            wm.progress_end()
        for name in self._sync:
            setattr(panel, name, getattr(self, name))
        return {'CANCELLED'} if done is False else {'FINISHED'}


def count(n, name):
    return f"{n:,} {name}{'s' if n != 1 else ''}"
