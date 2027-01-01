# PolyForm Internal Use License 1.0.0, see LICENSE
"""UV Forge - one-click UV unwrapping, quad remeshing, packing, texel density, material atlases and
Unreal Engine (UCX) collision for Blender."""

bl_info = {
    "name": "UV Forge",
    "author": "berk",
    "version": (2, 0, 0),
    "blender": (5, 0, 0),
    "location": "3D View / UV Editor > Sidebar (N) > UV Forge  |  Alt+Shift+U pie",
    "description": "One-click unwrapping, quad remeshing, packing, texel density, material atlases and UE5 collision",
    "category": "UV",
}

from . import properties, prefs  # noqa: E402
from .ui import icons, panels, overlay_guides  # noqa: E402
from .uv import operators as uv_operators, guide_ops, live_ops  # noqa: E402
from .remesh import operators as remesh_operators  # noqa: E402
from .collision import operators as collision_operators, overlay  # noqa: E402
from .materials import operators as material_operators  # noqa: E402
from .utils import hud  # noqa: E402

_modules = (icons, properties, uv_operators, guide_ops, live_ops, remesh_operators, collision_operators,
            material_operators, panels, prefs, overlay, overlay_guides, hud)


def register():
    for module in _modules:
        module.register()


def unregister():
    for module in reversed(_modules):
        try:
            module.unregister()
        except Exception as exc:  # keep unregistering the rest
            print(f"UV Forge: unregister {module.__name__} failed: {exc}")
