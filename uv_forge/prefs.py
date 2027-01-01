"""Add-on preferences and keymaps."""

import bpy
from bpy.props import BoolProperty, FloatProperty

from .addon import PACKAGE, VERSION_STR
from .ui import icons

_keymaps = []

# (keymap name, space type, operator, key, modifiers, properties)
KEYMAP_ITEMS = (
    ("3D View", 'VIEW_3D', "wm.call_menu_pie", 'U', dict(alt=True, shift=True), dict(name="UVFORGE_MT_pie")),
    ("Image", 'IMAGE_EDITOR', "wm.call_menu_pie", 'U', dict(alt=True, shift=True), dict(name="UVFORGE_MT_pie")),
)


class UVForgePreferences(bpy.types.AddonPreferences):
    bl_idname = PACKAGE

    show_hud: BoolProperty(name="On-screen Notifications", default=True,
                           description="Show the animated result card in the viewport after each action")
    hud_duration: FloatProperty(name="Duration", default=3.5, min=1.0, max=15.0, subtype='TIME_ABSOLUTE')
    auto_open_uv_editor: BoolProperty(name="Open UV Editor after Auto Unwrap", default=False,
                                      description="Split the 3D view and show the UVs when Auto Unwrap finishes")
    ucx_overlay_alpha: FloatProperty(name="Collision Overlay Opacity", default=0.18, min=0.0, max=1.0,
                                     subtype='FACTOR')
    show_algorithm: BoolProperty(
        name="Show the Algorithm", default=True,
        description="After Auto Unwrap / Auto Seams, play what the algorithm did in the viewport: "
                    "the face it found, regions growing from your guides, seams appearing stage by "
                    "stage, islands forming")
    algorithm_speed: FloatProperty(name="Playback Speed", default=1.0, min=0.25, max=4.0,
                                   description="Speed of the algorithm playback (2 = twice as fast)")

    def draw(self, context):
        layout = self.layout
        row = layout.row()
        row.label(text=f"UV Forge {VERSION_STR}", icon_value=icons.icon("logo"))
        col = layout.column()
        col.use_property_split = True
        col.prop(self, "show_hud")
        sub = col.row()
        sub.enabled = self.show_hud
        sub.prop(self, "hud_duration")
        col.prop(self, "auto_open_uv_editor")
        col.prop(self, "ucx_overlay_alpha", slider=True)
        col.prop(self, "show_algorithm")
        sub = col.row()
        sub.enabled = self.show_algorithm
        sub.prop(self, "algorithm_speed")

        layout.separator()
        layout.label(text="Hotkeys", icon='KEYINGSET')
        self._draw_keymaps(context, layout.box())

    @staticmethod
    def _draw_keymaps(context, layout):
        import rna_keymap_ui
        kc = context.window_manager.keyconfigs.user
        if kc is None:
            return
        for km_name, _space, idname, _key, _mods, props in KEYMAP_ITEMS:
            km = kc.keymaps.get(km_name)
            if km is None:
                continue
            for kmi in km.keymap_items:
                if kmi.idname != idname:
                    continue
                if all(getattr(kmi.properties, k, None) == v for k, v in props.items()):
                    layout.label(text=f"Pie menu ({km_name})")
                    rna_keymap_ui.draw_kmi([], kc, km, kmi, layout, 0)
                    break


def register_keymaps():
    wm = bpy.context.window_manager
    kc = wm.keyconfigs.addon if wm else None
    if kc is None:
        return
    for km_name, space, idname, key, mods, props in KEYMAP_ITEMS:
        km = kc.keymaps.new(name=km_name, space_type=space)
        kmi = km.keymap_items.new(idname, key, 'PRESS', **mods)
        for k, v in props.items():
            setattr(kmi.properties, k, v)
        _keymaps.append((km, kmi))


def unregister_keymaps():
    for km, kmi in _keymaps:
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    _keymaps.clear()


def register():
    bpy.utils.register_class(UVForgePreferences)
    register_keymaps()


def unregister():
    unregister_keymaps()
    bpy.utils.unregister_class(UVForgePreferences)
