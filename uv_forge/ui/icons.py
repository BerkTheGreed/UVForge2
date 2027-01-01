"""Custom icon previews (PNG files in ``uv_forge/icons``)."""

import os

import bpy

ICON_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "icons")
_pcoll = None


def icon(name):
    """icon_value for a custom icon (0 = none, so layouts never fail)."""
    if _pcoll is None:
        return 0
    item = _pcoll.get(name)
    return item.icon_id if item is not None else 0


def register():
    global _pcoll
    import bpy.utils.previews
    _pcoll = bpy.utils.previews.new()
    if os.path.isdir(ICON_DIR):
        for fname in sorted(os.listdir(ICON_DIR)):
            if fname.lower().endswith(".png"):
                try:
                    preview = _pcoll.load(os.path.splitext(fname)[0], os.path.join(ICON_DIR, fname), 'IMAGE')
                    # Previews load lazily (a spinner is drawn until then);
                    # reading the sizes loads them right away.
                    preview.icon_size[:]
                    preview.image_size[:]
                except Exception:
                    pass


def unregister():
    global _pcoll
    if _pcoll is not None:
        import bpy.utils.previews
        bpy.utils.previews.remove(_pcoll)
        _pcoll = None
