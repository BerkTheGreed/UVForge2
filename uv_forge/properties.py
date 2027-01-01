"""Scene settings shown in the UV Forge panels (``scene.uvforge``)."""

import math

import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty,
                       FloatVectorProperty, IntProperty, PointerProperty, StringProperty)

from .ui import icons
from .uv.guides import KINDS as GUIDE_KINDS

TEXTURE_SIZES = [(str(s), f"{s}", f"{s} x {s} texture") for s in (256, 512, 1024, 2048, 4096, 8192)]
LIGHTMAP_SIZES = [(str(s), f"{s}", f"{s} x {s} lightmap") for s in (32, 64, 128, 256, 512, 1024)]
ATLAS_SIZES = [(str(s), f"{s}", f"{s} x {s} atlas textures") for s in (512, 1024, 2048, 4096, 8192)]
SLOT_COUNTS = [(str(n), str(n), f"End up with {n} material{'s' if n > 1 else ''} per object") for n in range(1, 6)]
SLOT_PICKS = [('AUTO', "Auto", "UV Forge picks the slot (glass / cut-outs apart, the rest balanced by area)")] + \
    [(str(n), f"Slot {n}", f"Always bake this material into output material {n}") for n in range(1, 6)]

PRESETS = (
    ('HARD_SURFACE', "Hard Surface", "Props, weapons, buildings: seams on hard edges, straight strips, upright "
                                     "islands", 'hard_surface'),
    ('ORGANIC', "Organic", "Characters, creatures, cloth, rocks: few hidden seams, none across a face, limbs come off "
                           "where they meet the body", 'organic'),
    ('KEEP_SEAMS', "My Seams", "Use your own seams (only parts that can't be laid flat get another cut)", 'my_seams'),
    ('QUICK', "Quick", "Fast projection, good for blockouts", 'quick'),
)
_COLL_DATA = (
    ('AUTO', "Auto", "Accurate convex decomposition: follows slopes, steps and openings", 'col_auto'),
    ('SINGLE', "Single", "One convex hull around everything (stairs become a ramp)", 'col_single'),
    ('BOX', "Box", "One tight oriented box", 'col_box'),
    ('PARTS', "Parts", "One convex hull per loose part", 'col_parts'),
)
_GUIDE_DATA = tuple((k[0], k[1], k[2], "g_" + k[0].lower()) for k in GUIDE_KINDS)
_cache = {}


def _items(data, key):
    def fn(self, context):
        items = [(ident, name, desc, icons.icon(icon_name), i)
                 for i, (ident, name, desc, icon_name) in enumerate(data)]
        _cache[key] = items  # keep a Python reference (Blender requirement)
        return items
    return fn


def _sync_overlay(self, context):
    from .utils.common import tag_redraw_all
    tag_redraw_all(context)


def _preset_changed(self, context):
    """Each mode brings its recommended island orientation.  Hard Surface
    keeps islands upright (tiling wood or brushed metal need a texture
    "up"); Organic lets the packer turn them (baked character textures
    have no up, and turned islands pack 3-8% tighter).  The toggle stays
    the user's to change afterwards."""
    if self.preset == 'ORGANIC':
        self.upright = False
    elif self.preset == 'HARD_SURFACE':
        self.upright = True


class UVForgeGuide(bpy.types.PropertyGroup):
    """One guide marker on an object (object space)."""
    kind: EnumProperty(name="Kind", items=[(k[0], k[1], k[2]) for k in GUIDE_KINDS], default='PART')
    co: FloatVectorProperty(name="Position", size=3, subtype='XYZ')
    normal: FloatVectorProperty(name="Normal", size=3, subtype='XYZ', default=(0.0, 0.0, 1.0))
    radius: FloatProperty(name="Radius", default=0.0, min=0.0, subtype='DISTANCE', unit='LENGTH',
                          description="Size of a Keep Clean / Seams Here area (0 = automatic)")


class UVForgeSettings(bpy.types.PropertyGroup):
    # --- unwrap --------------------------------------------------------------
    preset: EnumProperty(name="Mode", items=_items(PRESETS, "preset"), default=0,
                         update=_preset_changed)
    balance: FloatProperty(
        name="Less Stretch", default=0.5, min=0.0, max=1.0, subtype='FACTOR',
        description="What matters more: 0 = as few seams as possible, 1 = as little stretch as possible")
    seam_angle: FloatProperty(
        name="Edge Angle", subtype='ANGLE', default=math.radians(45.0),
        min=math.radians(5.0), max=math.radians(180.0),
        description="Hard Surface: edges that turn by more than this become seams, unless they are shaded smooth")
    use_sharp: BoolProperty(name="Sharp Edges", default=True,
                            description="Edges marked sharp always become seams (needed for clean normal-map bakes)")
    use_material: BoolProperty(name="Material Borders", default=True,
                               description="Put seams where the material changes")
    keep_existing: BoolProperty(name="Keep My Seams", default=False,
                                description="Keep seams you already marked and add the automatic ones")
    live_seams: BoolProperty(
        name="Live Seams", default=True,
        description="Mark or clear seams by hand in Edit Mode (Ctrl+E, the UV editor, Select Shortest Path) "
                    "and only the islands they touch are unwrapped again and fitted back - the rest of the "
                    "layout stays where it is")
    hide_seams: BoolProperty(
        name="Hide Seams", default=True,
        description="Route seams to the back, the inside and the underside of the model "
                    "(under arms, between legs, back of the head)")
    front_axis: EnumProperty(
        name="Front", default='-Y',
        items=(('-Y', "-Y", "The model faces -Y (Blender's Front view) - characters"),
               ('+Y', "+Y", "The model faces +Y"),
               ('-X', "-X", "The model faces -X"),
               ('+X', "+X", "The model faces +X"),
               ('ALL', "Auto", "The side with the face. Props, vehicles and wheels are seen from every "
                               "side: only covered spots and the underside count as hidden")),
        description="Which way the model looks: the face is searched on this side and seams are kept away from it")
    fill_gaps: BoolProperty(
        name="Fill Gaps", default=True,
        description="After packing, islands grow into the space that is left and move into empty "
                    "holes (visible islands first). Texel density then varies a little between islands")
    visible_priority: FloatProperty(
        name="Visible Priority", default=0.5, min=0.0, max=1.0, subtype='FACTOR',
        description="How much of the leftover space goes to visible islands "
                    "(0 = shared evenly, 1 = hidden islands don't grow)")
    max_grow: FloatProperty(
        name="Max Grow", default=2.0, min=1.0, max=3.0,
        description="Largest size increase for one island while filling gaps (2.0 = twice as wide)")
    straighten: BoolProperty(name="Straighten", default=True,
                             description="Lay out grids of quads, rings and strips as straight rectangles where that "
                                         "hardly stretches them")
    upright: BoolProperty(name="Upright", default=True,
                          description="Keep islands upright (world up = texture up) and don't rotate them while "
                                      "packing")

    # --- guides ---------------------------------------------------------------
    guide_kind: EnumProperty(name="Guide", items=_items(_GUIDE_DATA, "guide"), default=0,
                             description="What the next guide marker means")
    show_guides: BoolProperty(name="Show Guides", default=True, update=_sync_overlay,
                              description="Draw the guide markers in the viewport")
    use_guides: BoolProperty(name="Use Guides", default=True,
                             description="Auto Unwrap and Auto Seams follow the guide markers on the objects")
    low_density: FloatProperty(
        name="Barely Seen Density", default=0.35, min=0.05, max=1.0, subtype='FACTOR',
        description="Texel density of Barely Seen areas compared to the rest "
                    "(0.35 = a bit over a third: they take about an eighth of the space)")
    face_density: FloatProperty(
        name="Face Density", default=1.5, min=1.0, max=3.0,
        description="Organic: texel density of the island that holds the face compared to the rest "
                    "(1.5 = half again as sharp)")
    auto_parts: BoolProperty(
        name="Auto Body Parts", default=True,
        description="Organic: the head comes off under the jaw, arms, legs, horns and other limbs where they meet "
                    "the body (region guides replace this)")

    # --- texture / pack --------------------------------------------------
    texture_size: EnumProperty(name="Texture", items=TEXTURE_SIZES, default='2048',
                               description="Texture resolution used for padding and texel density")
    padding_px: IntProperty(name="Padding", default=8, min=0, max=256, subtype='PIXEL',
                            description="Space between islands in pixels")
    pack_mode: EnumProperty(
        name="Pack", default='PER_OBJECT',
        items=(('PER_OBJECT', "Per Object", "Every object fills its own 0-1 space"),
               ('SHARED', "Shared Atlas", "All selected objects share one 0-1 space")))
    pack_quality: EnumProperty(
        name="Quality", default='GOOD',
        items=(('FAST', "Fast", "Bounding boxes, instant"),
               ('GOOD', "Good", "Exact island shapes (islands nest into each other)"),
               ('BEST', "Best", "Exact shapes, finer grid, more rotations and tries")))
    td_mode: EnumProperty(
        name="Scale", default='FIT',
        items=(('FIT', "Fill 0-1", "Even texel density, scaled to fill the texture"),
               ('FIXED', "Fixed Density", "Use the exact texel density below")))
    td_target: FloatProperty(name="Texel Density", default=1024.0, min=1.0, max=65536.0,
                             description="Pixels per meter")
    td_measured: FloatProperty(name="Measured", default=0.0)

    # --- checker / lightmap ------------------------------------------------
    checker_pattern: EnumProperty(
        name="Pattern", default='COLOR_GRID',
        items=(('COLOR_GRID', "Color Grid", "Colored numbered grid"),
               ('UV_GRID', "UV Grid", "Classic black and white grid")))
    checker_tiling: FloatProperty(name="Tiling", default=1.0, min=0.05, max=64.0)
    checker_prev_shading: StringProperty(default="")
    lightmap_res: EnumProperty(name="Lightmap", items=LIGHTMAP_SIZES, default='64',
                               description="Lightmap resolution in Unreal (padding is computed from it)")
    lightmap_padding: IntProperty(name="Padding", default=2, min=1, max=16, subtype='PIXEL')

    # --- remesh --------------------------------------------------------------
    remesh_mode: EnumProperty(
        name="Density", default='AUTO',
        items=(('AUTO', "Auto", "As many quads as it takes to hold the shape without visible facets"),
               ('COUNT', "Count", "Give every object about this many quads"),
               ('SIZE', "Size", "Make the edges about this long, the same on all objects")))
    remesh_detail: FloatProperty(name="Detail", default=1.0, min=0.05, max=20.0, soft_min=0.25, soft_max=4.0, step=10,
                                 description="Times the number of quads the shape needs")
    remesh_quads: IntProperty(name="Quads", default=5000, min=10, max=200_000, soft_max=50_000, step=100,
                              description="About how many quads every object ends up with")
    remesh_size: FloatProperty(name="Edge Length", default=0.05, min=1e-5, soft_max=10.0, precision=3,
                               subtype='DISTANCE', unit='LENGTH',
                               description="About how long the edges of the quads are")
    remesh_adapt: FloatProperty(
        name="Adapt to Shape", default=1.0, min=0.0, max=1.0, subtype='FACTOR',
        description="Smaller quads where the surface curves, larger ones where it is flat (0 = all the same size)")
    remesh_small: BoolProperty(
        name="Keep Small Parts", default=True,
        description="Buttons, eyes, teeth, laces and other small parts keep their own faces when these hold their shape "
                    "better than as many quads would")
    remesh_angle: FloatProperty(
        name="Edge Angle", subtype='ANGLE', default=math.radians(35.0), min=math.radians(5.0),
        max=math.radians(180.0),
        description="Edges that turn by more than this and stand out from the surface around them are kept, unless "
                    "they are shaded smooth")
    remesh_sharp: BoolProperty(name="Sharp Edges", default=True, description="Keep the edges you marked sharp")
    remesh_materials: BoolProperty(name="Material Borders", default=True,
                                   description="Keep the lines where the material changes")
    remesh_seams: BoolProperty(name="Seams", default=False,
                               description="Let the quads follow your UV seams as well")
    remesh_symmetry: EnumProperty(
        name="Symmetry", default='AUTO',
        items=(('AUTO', "Auto", "Objects that are symmetric stay exactly symmetric, along every axis they are"),
               ('NONE', "Off", "Never mirror"),
               ('X', "X", "The +X half is remeshed and mirrored at the origin of the object"),
               ('Y', "Y", "The +Y half is remeshed and mirrored at the origin of the object"),
               ('Z', "Z", "The +Z half is remeshed and mirrored at the origin of the object")))
    remesh_modifiers: BoolProperty(
        name="Apply Modifiers", default=True,
        description="Remesh what you see: Mirror, Boolean, Subdivision and the like become part of the new mesh. "
                    "Armature and other modifiers that only move it stay. Objects with shape keys keep all of them")
    remesh_unwrap: BoolProperty(name="Unwrap", default=False,
                                description="Run Auto Unwrap on the result, with the settings of the UV Forge panel")

    # --- collision -----------------------------------------------------------
    col_mode: EnumProperty(name="Shape", items=_items(_COLL_DATA, "col"), default=0)
    col_quality: EnumProperty(
        name="Accuracy", default='MEDIUM',
        items=(('LOW', "Low", "Fewer, looser hulls"),
               ('MEDIUM', "Medium", "Balanced"),
               ('HIGH', "High", "Tight fit, more hulls")))
    col_max_hulls: IntProperty(name="Max Hulls", default=12, min=1, max=64,
                               description="Upper limit of convex pieces per object")
    col_max_verts: IntProperty(name="Max Verts", default=32, min=8, max=255,
                               description="Vertex limit per hull (Unreal/PhysX hard limit is 255)")
    col_min_thickness: FloatProperty(name="Min Thickness", default=0.02, min=0.0, max=10.0,
                                     subtype='DISTANCE', unit='LENGTH',
                                     description="Flat parts (floors, walls without depth) get at least this thickness")
    col_parent: BoolProperty(name="Parent to Mesh", default=True,
                             description="Parent the UCX objects to their mesh so they move with it")
    col_use_modifiers: BoolProperty(name="Use Modifiers", default=True,
                                    description="Build collision from the final mesh (mirror, array, bevel...)")
    col_drop_small: BoolProperty(name="Ignore Tiny Parts", default=True,
                                 description="Skip bolts, decals and other tiny loose bits")
    show_ucx_overlay: BoolProperty(name="Show Collision Overlay", default=True, update=_sync_overlay)

    # --- materials / atlas ----------------------------------------------------
    atlas_slots: EnumProperty(
        name="Slots", items=SLOT_COUNTS, default='1',
        description="How many materials each object ends up with. Glass and cut-out materials get "
                    "a slot of their own when there is one to spare")
    atlas_size: EnumProperty(name="Atlas Size", items=ATLAS_SIZES, default='2048',
                             description="Resolution of the baked atlas textures")
    atlas_padding: IntProperty(name="Padding", default=8, min=2, max=64, subtype='PIXEL',
                               description="Pixels between islands in the atlas (also the bake margin)")
    atlas_uvs: EnumProperty(
        name="UVs", default='REPACK',
        items=(('REPACK', "Repack My UVs", "Keep your UV islands and pack them into the atlas "
                                           "(objects without UVs are unwrapped)"),
               ('UNWRAP', "Auto Unwrap", "A fresh UV Forge unwrap (current mode) for the atlas")))
    atlas_mode: EnumProperty(
        name="Atlas", default='PER_OBJECT',
        items=(('PER_OBJECT', "Per Object", "Every object gets its own atlas and materials"),
               ('SHARED', "Shared", "All selected objects share one atlas and the same materials")))
    bake_color: BoolProperty(name="Base Color", default=True, description="Bake the base colour")
    bake_orm: BoolProperty(name="ORM", default=True,
                           description="Occlusion / Roughness / Metallic packed into R / G / B (Unreal's standard)")
    bake_normal: BoolProperty(name="Normal", default=True,
                              description="Normal maps and bumps (only baked when a material has them)")
    bake_emission: BoolProperty(name="Emissive", default=True,
                                description="Glow (only baked when a material gives off light)")
    bake_alpha: BoolProperty(name="Opacity", default=True,
                             description="Cut-outs and glass go into the Base Color alpha "
                                         "(only when a material is see-through)")
    bake_ao: BoolProperty(name="Bake AO", default=False,
                          description="Bake ambient occlusion of the object into the ORM red channel (slower)")
    normal_format: EnumProperty(
        name="Normal Map", default='DIRECTX',
        items=(('DIRECTX', "DirectX (Unreal)", "Green channel down - what Unreal Engine expects"),
               ('OPENGL', "OpenGL (Blender, Unity)", "Green channel up")))
    bake_quality: EnumProperty(
        name="Quality", default='GOOD',
        items=(('DRAFT', "Draft", "1 sample: fastest, jagged texture edges"),
               ('GOOD', "Good", "8 samples: smooth edges"),
               ('BEST', "Best", "32 samples: cleanest, slower")))
    texture_format: EnumProperty(name="Format", default='PNG',
                                 items=(('PNG', "PNG", "8-bit PNG"), ('TARGA', "TGA", "8-bit Targa")))
    texture_folder: StringProperty(
        name="Folder", subtype='DIR_PATH', default="//textures/",
        description="Where the atlas textures are saved (// = next to the .blend). "
                    "In an unsaved file they are packed into the .blend")
    keep_original: BoolProperty(
        name="Keep Original", default=True,
        description="Keep a hidden, untouched copy of every object (collection 'UV Forge Originals'); "
                    "Restore Original brings it back")
    keep_old_uvs: BoolProperty(name="Keep Old UVs", default=False,
                               description="Keep the previous UVs as an extra UV map")
    atlas_name: StringProperty(
        name="Name", default="",
        description="Base name of the results: M_<Name>, T_<Name>_BC / _ORM / _N / _E "
                    "(empty = from the object, SM_ removed)")

    # --- export -------------------------------------------------------------------
    export_dir: StringProperty(name="Folder", subtype='DIR_PATH', default="//export/")
    export_mode: EnumProperty(
        name="Files", default='PER_OBJECT',
        items=(('PER_OBJECT', "One File per Object", "SM_Chair.fbx, SM_Table.fbx ..."),
               ('SINGLE', "Single File", "Everything in one FBX")))
    export_center: BoolProperty(name="Pivot at Origin", default=True,
                                description="Move each object to the world origin while exporting so the Unreal pivot is the object origin")
    export_collision: BoolProperty(name="Include UCX", default=True)


def register():
    bpy.utils.register_class(UVForgeGuide)
    bpy.utils.register_class(UVForgeSettings)
    bpy.types.Scene.uvforge = PointerProperty(type=UVForgeSettings)
    bpy.types.Object.uvforge_guides = CollectionProperty(type=UVForgeGuide)
    bpy.types.Material.uvforge_slot = EnumProperty(
        name="Slot", items=SLOT_PICKS, default='AUTO',
        description="Which output material Combine Materials bakes this material into")


def unregister():
    del bpy.types.Material.uvforge_slot
    del bpy.types.Object.uvforge_guides
    del bpy.types.Scene.uvforge
    bpy.utils.unregister_class(UVForgeSettings)
    bpy.utils.unregister_class(UVForgeGuide)
