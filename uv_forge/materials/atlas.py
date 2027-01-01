"""Combine Materials: bake every material of an object into 1-5 atlas
materials without changing how it looks.

One job is one object (or every selected object for a shared atlas):

1. the materials are spread over the requested number of output slots -
   your own picks first, glass and cut-out materials get a slot of their
   own when there is one to spare, the rest is balanced by surface area
   so every slot gets about the same texel density;
2. an atlas UV map is laid out - your UV islands repacked, or a fresh UV
   Forge unwrap - every slot filling its own 0-1 square;
3. Cycles bakes each channel from private copies of the original
   materials (sampling them through their own UVs) into the atlas: Base
   Color (+ opacity in alpha), ORM (occlusion / roughness / metallic, the
   Unreal packing), Normal (DirectX or OpenGL) and Emissive;
4. the object gets one new material per slot, the atlas becomes its
   first UV map, the textures are saved next to the .blend (or packed
   into it) and a hidden copy of the untouched object is kept.
"""

import math
import os
import re
import time
from types import SimpleNamespace

import bpy
import numpy as np

from ..uv import pipeline
from ..uv.charts import Layout
from ..uv.islands import Islands
from ..uv.solver import Solver
from ..uv.target import Target
from ..utils import originals
from . import shading

ATLAS_UV = "UVF_Atlas"
TMP = "UVF_tmp_"
MAP_ORDER = ('ALPHA', 'COLOR', 'ORM', 'EMISSION', 'NORMAL', 'AO')
SAMPLES = {'DRAFT': 1, 'GOOD': 8, 'BEST': 32}
AO_SAMPLES = {'DRAFT': 16, 'GOOD': 64, 'BEST': 256}
SUFFIX = {'COLOR': "BC", 'ORM': "ORM", 'NORMAL': "N", 'EMISSION': "E"}
MAP_NAMES = {'COLOR': "Base Color", 'ORM': "ORM", 'NORMAL': "Normal", 'EMISSION': "Emissive",
             'ALPHA': "Opacity", 'AO': "AO"}
EXT = {'PNG': ".png", 'TARGA': ".tga"}
BACKGROUND = {
    'COLOR': (0.5, 0.5, 0.5, 1.0), 'ORM': (1.0, 0.5, 0.0, 1.0), 'NORMAL': (0.5, 0.5, 1.0, 1.0),
    'EMISSION': (0.0, 0.0, 0.0, 1.0), 'ALPHA': (1.0, 1.0, 1.0, 1.0), 'AO': (1.0, 1.0, 1.0, 1.0),
}
DATA_MAPS = ('ORM', 'NORMAL', 'ALPHA', 'AO')
BAKE_TYPE = {'COLOR': 'EMIT', 'ORM': 'EMIT', 'ALPHA': 'EMIT', 'EMISSION': 'EMIT', 'NORMAL': 'NORMAL', 'AO': 'AO'}


def make_config(**kw):
    cfg = dict(
        slots=1,                    # output materials (1-5)
        size=2048,                  # atlas resolution (pixels)
        padding=8,                  # pixels between islands
        uvs='REPACK',               # REPACK: your UV islands packed / UNWRAP: fresh UV Forge unwrap
        maps=('COLOR', 'ORM', 'NORMAL', 'EMISSION', 'ALPHA'),
        ao=False,                   # bake ambient occlusion into ORM red
        normal_format='DIRECTX',    # Unreal: DirectX (green down); Blender / Unity: OpenGL
        quality='GOOD',             # bake samples (anti-aliasing)
        file_format='PNG',
        folder="//textures/",
        keep_original=True,         # hidden copy of the untouched object
        keep_old_uvs=False,         # keep the old UVs as an extra UV map
        shared=False,               # one atlas for all selected objects
        name="",                    # base name (default: from the object)
        pack_quality='GOOD',
        fill_gaps=True,
        unwrap=None,                # pipeline options for UNWRAP
    )
    cfg.update(kw)
    return SimpleNamespace(**cfg)


# ---------------------------------------------------------------------------
# Materials on the objects
# ---------------------------------------------------------------------------

class Use:
    """One material (or an empty slot) on the objects of a job."""

    def __init__(self, material):
        self.material = material
        self.look = shading.describe(material)
        self.area = 0.0
        self.faces = 0
        self.slots = []             # (object, slot index)
        self.group = None
        pick = getattr(material, "uvforge_slot", 'AUTO') if material is not None else 'AUTO'
        self.manual = int(pick) if pick and pick != 'AUTO' else 0

    @property
    def name(self):
        return self.material.name if self.material is not None else "(no material)"


def face_data(obj):
    """World-space face areas and material indices (NumPy)."""
    me = obj.data
    n = len(me.polygons)
    area = np.empty(n, np.float32)
    mi = np.empty(n, np.int32)
    if n:
        me.polygons.foreach_get("area", area)
        me.polygons.foreach_get("material_index", mi)
    m3 = np.array(obj.matrix_world.to_3x3(), dtype=np.float64)
    s = abs(float(np.linalg.det(m3))) ** (1.0 / 3.0)
    return area.astype(np.float64) * s * s, mi


def collect(objs):
    """Every material slot of ``objs`` as :class:`Use` entries (one per
    distinct material; empty slots share one)."""
    uses = {}
    order = []
    for obj in objs:
        area, mi = face_data(obj)
        n_slots = len(obj.material_slots)
        k = max(n_slots, 1)
        mi = np.clip(mi, 0, k - 1)
        per_area = np.bincount(mi, weights=area, minlength=k) if len(mi) else np.zeros(k)
        per_count = np.bincount(mi, minlength=k) if len(mi) else np.zeros(k, np.int64)
        for s in range(k):
            mat = obj.material_slots[s].material if n_slots else None
            key = mat.as_pointer() if mat is not None else 0
            use = uses.get(key)
            if use is None:
                use = uses[key] = Use(mat)
                order.append(use)
            use.slots.append((obj, s))
            use.area += float(per_area[s])
            use.faces += int(per_count[s])
    return order


_KIND_RANK = {None: 0, 'OPAQUE': 1, 'MASKED': 2, 'TRANSLUCENT': 3}
# where a material may go, best first: solid materials balance over solid and
# empty slots, see-through ones keep to their own kind
_SLOT_TIERS = {
    'TRANSLUCENT': ({'TRANSLUCENT'}, {None}, {'MASKED'}, {'OPAQUE'}),
    'MASKED': ({'MASKED'}, {None}, {'OPAQUE'}, {'TRANSLUCENT'}),
    'OPAQUE': ({'OPAQUE', None}, {'MASKED'}, {'TRANSLUCENT'}),
}


def assign_groups(uses, slots):
    """Spread the materials over ``slots`` output materials.

    Your own picks (Material > UV Forge slot) come first; glass and
    cut-out materials get a slot of their own when one is left over (so
    Unreal can keep solid parts opaque); the rest is balanced by surface
    area, biggest first, so every output material gets about the same
    texel density.  Returns the groups (lists of uses, empty ones
    dropped); ``use.group`` is set."""
    for use in uses:
        use.group = None
    live = [u for u in uses if u.faces > 0]
    if not live:
        return []
    k = max(1, min(int(slots), len(live)))
    groups = [[] for _ in range(k)]
    load = [0.0] * k
    kind = [None] * k           # what a slot holds: None (empty) / OPAQUE / MASKED / TRANSLUCENT

    def put(use, i):
        groups[i].append(use)
        load[i] += use.area
        kind[i] = max(kind[i], use.look.kind, key=lambda x: _KIND_RANK[x])

    for use in live:
        if 1 <= use.manual <= k:
            put(use, use.manual - 1)
    free = [u for u in live if not (1 <= u.manual <= k)]
    # glass / cut-outs get an empty slot of their own when one is spare
    # (one stays free for solid materials if they have none yet)
    open_slots = [i for i in range(k) if kind[i] is None]
    want_opaque = any(u.look.kind == 'OPAQUE' for u in free) and 'OPAQUE' not in kind
    for special in ('TRANSLUCENT', 'MASKED'):
        if (any(u.look.kind == special for u in free) and special not in kind
                and len(open_slots) > (1 if want_opaque else 0)):
            kind[open_slots.pop()] = special
    # see-through materials first (they claim their slots), then the rest;
    # biggest first into the least loaded slot of the best matching kind
    order = {'TRANSLUCENT': 0, 'MASKED': 1, 'OPAQUE': 2}
    solid_left = any(u.look.kind == 'OPAQUE' for u in free)
    for use in sorted(free, key=lambda u: (order[u.look.kind], -u.area, u.name)):
        cands = list(range(k))
        tiers = _SLOT_TIERS[use.look.kind]
        if not solid_left and use.look.kind != 'OPAQUE':
            # nothing solid waits for the empty slots: spread out like solids do
            tiers = ({use.look.kind, None},) + tiers[2:]
        for tier in tiers:
            found = [i for i in range(k) if kind[i] in tier]
            if found:
                cands = found
                break
        put(use, min(cands, key=lambda j: (load[j], j)))
    out = [g for g in groups if g]
    for gi, group in enumerate(out):
        for use in group:
            use.group = gi
    return out


def group_kind(group):
    kinds = {u.look.kind for u in group}
    if 'TRANSLUCENT' in kinds:
        return 'TRANSLUCENT'
    if 'MASKED' in kinds:
        return 'MASKED'
    return 'OPAQUE'


def base_name(name):
    """Unreal-style base name: SM_Chair -> Chair."""
    for prefix in ("SM_", "SK_", "S_", "MI_", "M_"):
        if name.upper().startswith(prefix) and len(name) > len(prefix):
            name = name[len(prefix):]
            break
    return re.sub(r"[^\w\-]+", "_", name).strip("_") or "Atlas"


def density(area, size, coverage=0.7):
    """Texel density (px/m) a slot of ``area`` square meters will get."""
    if area <= 1e-12:
        return 0.0
    return size * math.sqrt(coverage / area)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _render_uv(me):
    for layer in me.uv_layers:
        if layer.active_render:
            return layer.name
    return me.uv_layers[0].name if len(me.uv_layers) else None


def _copy_uv(me, src, dst):
    # look layers up by name every time: adding a layer invalidates older
    # Python references on Blender 5
    buf = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[src].data.foreach_get("uv", buf)
    me.uv_layers[dst].data.foreach_set("uv", buf)


def _unique(name, existing):
    if name not in existing:
        return name
    i = 2
    while f"{name}_{i}" in existing:
        i += 1
    return f"{name}_{i}"


def _texture_folder(folder):
    """Absolute output folder, or None when the images get packed (a
    relative folder needs a saved .blend)."""
    folder = (folder or "").strip()
    if not folder:
        return None
    if folder.startswith("//"):
        if not bpy.data.filepath:
            return None
        return os.path.normpath(bpy.path.abspath(folder))
    return os.path.normpath(folder)


class _RenderState:
    """Render settings changed for baking, restored afterwards."""

    def __init__(self, scene):
        self.items = []
        self.scene = scene
        self._save(scene.render, "engine")
        cycles = getattr(scene, "cycles", None)
        if cycles is not None:
            for attr in ("samples", "use_denoising", "time_limit", "use_adaptive_sampling"):
                if hasattr(cycles, attr):
                    self._save(cycles, attr)
        bake = scene.render.bake
        for attr in ("margin", "use_clear", "target", "use_selected_to_active"):
            self._save(bake, attr)

    def _save(self, owner, attr):
        self.items.append((owner, attr, getattr(owner, attr)))

    def restore(self):
        for owner, attr, value in reversed(self.items):
            try:
                setattr(owner, attr, value)
            except (TypeError, AttributeError, ValueError):
                pass


# ---------------------------------------------------------------------------
# Atlas UVs
# ---------------------------------------------------------------------------

def _add_atlas_uv(obj):
    me = obj.data
    for layer in list(me.uv_layers):
        if layer.name.startswith(ATLAS_UV):            # left over from an interrupted run
            me.uv_layers.remove(layer)
    if len(me.uv_layers) >= 8:
        raise RuntimeError(f"'{obj.name}' already has 8 UV maps (Blender's limit)")
    src = _render_uv(me)
    me.uv_layers.new(name=ATLAS_UV, do_init=False)
    if src is not None:
        _copy_uv(me, src, ATLAS_UV)
    me.uv_layers.active = me.uv_layers[ATLAS_UV]
    if src is not None:
        me.uv_layers[src].active_render = True
    return src


def _remove_atlas_uv(obj, src):
    me = obj.data
    layer = me.uv_layers.get(ATLAS_UV)
    if layer is not None:
        me.uv_layers.remove(layer)
    if src is not None and me.uv_layers.get(src) is not None:
        me.uv_layers.active = me.uv_layers[src]
        me.uv_layers[src].active_render = True


def _faces_by_group(objs, uses, n_groups):
    """For every group: [(object, mask of its faces), ...]."""
    out = [[] for _ in range(n_groups)]
    for obj in objs:
        k = max(len(obj.material_slots), 1)
        slot_group = np.full(k, -1, np.int64)
        for use in uses:
            if use.group is None:
                continue
            for o, s in use.slots:
                if o == obj:
                    slot_group[s] = use.group
        _area, mi = face_data(obj)
        fg = slot_group[np.clip(mi, 0, k - 1)] if len(mi) else np.zeros(0, np.int64)
        for g in range(n_groups):
            if (fg == g).any():
                out[g].append((obj, fg == g))
    return out


def layout_uvs(faces_by_group, cfg):
    """Pack every group's islands into its own 0-1 square (atlas UV map is
    the active one).  Returns the UV coverage per group."""
    opts = pipeline.make_options(texture_size=int(cfg.size), padding_px=int(cfg.padding),
                                 pack_quality=cfg.pack_quality, upright=False,
                                 fill_gaps=cfg.fill_gaps, max_grow=1.5)
    coverage = []
    for members in faces_by_group:
        targets = [Target(obj, obj.data, faces) for obj, faces in members]
        items = [pipeline.Item(_islands(t)) for t in targets]
        for item in items:
            item.islands.even()
        coverage.append(pipeline.pack(items, opts) if items else 0.0)
        for t, item in zip(targets, items):
            t.write(uv=item.islands.uv)
    return coverage


def _islands(target):
    """Islands of the faces of a target.  Faces whose UVs are collapsed
    get a quick projection first."""
    s = target.surface
    uv = target.uv[s.li]
    islands = Islands(Layout.lying(s, uv))
    flat = (np.bincount(s.tri_f, np.abs(islands.signed()), s.nf) < 1e-12) & (s.farea > 1e-14)
    if not flat.any():
        return islands
    r = s.sub(flat)[0]
    with Solver() as solver:
        uv[r.li] = solver.project([(r, np.zeros(r.ne, bool))])[0] + 10.0      # away from the others
    return Islands(Layout.lying(s, uv))


# ---------------------------------------------------------------------------
# Baking
# ---------------------------------------------------------------------------

class _Images:
    """Atlas images per group and map, created on demand."""

    def __init__(self, size):
        self.size = int(size)
        self.maps = {}
        self.dummy = None

    def get(self, g, kind, alpha=False):
        key = (g, kind)
        img = self.maps.get(key)
        if img is None:
            img = bpy.data.images.new(f"{TMP}{kind}_{g}", self.size, self.size, alpha=alpha,
                                      float_buffer=False, is_data=kind in DATA_MAPS)
            if kind in DATA_MAPS:
                img.colorspace_settings.name = 'Non-Color'
            img.generated_color = BACKGROUND[kind]     # filled in C, stored as given
            self.maps[key] = img
        return img

    def spare(self):
        """Tiny image for materials that have nothing to bake in a pass."""
        if self.dummy is None:
            self.dummy = bpy.data.images.new(TMP + "spare", 8, 8, alpha=False)
        return self.dummy

    def temporary(self):
        out = [img for (g, kind), img in self.maps.items() if kind in ('ALPHA', 'AO')]
        if self.dummy is not None:
            out.append(self.dummy)
        return out

    def free_all(self):
        for img in list(self.maps.values()) + ([self.dummy] if self.dummy is not None else []):
            try:
                bpy.data.images.remove(img)
            except (ReferenceError, RuntimeError):
                pass
        self.maps = {}
        self.dummy = None


def _select_for_bake(context, objs):
    for obj in list(context.selected_objects):
        obj.select_set(False)
    for obj in objs:
        obj.select_set(True)
    context.view_layer.objects.active = objs[0]


def _bake_op(context, kind, cfg):
    bake_type = BAKE_TYPE[kind]
    scene = context.scene
    scene.cycles.samples = (AO_SAMPLES if kind == 'AO' else SAMPLES).get(cfg.quality, 8)
    kw = dict(type=bake_type, margin=max(2, int(cfg.padding)), margin_type='ADJACENT_FACES',
              use_clear=False, uv_layer=ATLAS_UV, target='IMAGE_TEXTURES', save_mode='INTERNAL',
              use_selected_to_active=False, use_cage=False)
    if bake_type == 'NORMAL':
        kw.update(normal_space='TANGENT', normal_r='POS_X', normal_b='POS_Z',
                  normal_g='NEG_Y' if cfg.normal_format == 'DIRECTX' else 'POS_Y')
    result = bpy.ops.object.bake(**kw)
    if 'FINISHED' not in result:
        raise RuntimeError(f"Cycles could not bake {MAP_NAMES.get(kind, kind)}")


def _pass_value(conv, use, kind, scale):
    """Build the pass network on a converted copy; returns True when the
    material has something (not the default) to say in this pass."""
    if kind == 'COLOR':
        conv.emit(conv.channel('base_color'), shading.DEFAULTS['base_color'])
        return True
    if kind == 'ORM':
        val = conv.graph.rgb(conv.channel_or_default('ao'), conv.channel_or_default('roughness'),
                             conv.channel_or_default('metallic'))
        conv.emit(val, (1.0, 0.5, 0.0, 1.0))
        return True
    if kind == 'ALPHA':
        val = conv.channel_or_default('alpha')
        conv.emit(val, 1.0)
        return not shading.is_const(val, 1.0)
    if kind == 'EMISSION':
        val = conv.channel_or_default('emission')
        conv.emit(val, shading.DEFAULTS['emission'], strength=1.0 / max(scale, 1e-6))
        return not shading.is_const(val, shading.DEFAULTS['emission'])
    return True


def bake_pass(context, objs, uses, kind, cfg, images, scales, alpha_groups, default_mat):
    """One Cycles bake of ``kind`` for every material of the job at once:
    each material bakes through a private copy into its group's image.
    Returns the groups that got baked (a channel every material of a
    group leaves at its default is skipped)."""
    copies = []
    need = set()
    try:
        for use in uses:
            src = use.material if use.material is not None else default_mat
            copy = shading.bake_copy(src, f"{TMP}{kind}_{use.name}")
            conv = None
            meaningful = True
            if BAKE_TYPE[kind] == 'EMIT':
                conv = shading.Converter(copy)
                scale = scales.get(use.group, 1.0)
                meaningful = _pass_value(conv, use, kind, scale)
            elif kind == 'NORMAL':
                meaningful = use.look.normal
            copies.append((use, copy, conv))
            if meaningful and use.group is not None:
                need.add(use.group)
        if not need:
            return need
        for use, copy, conv in copies:
            if use.group in need:
                img = images.get(use.group, kind, alpha=(kind == 'COLOR' and use.group in alpha_groups))
            else:
                img = images.spare()
            shading.add_target(copy, img)
        saved = []
        try:
            for use, copy, conv in copies:
                for obj, s in use.slots:
                    slot = obj.material_slots[s]
                    saved.append((slot, slot.material))
                    slot.material = copy
            _select_for_bake(context, objs)
            _bake_op(context, kind, cfg)
        finally:
            for slot, mat in reversed(saved):
                try:
                    slot.material = mat
                except ReferenceError:
                    pass
    finally:
        for use, copy, conv in copies:
            if conv is not None:
                conv.free()
            try:
                bpy.data.materials.remove(copy)
            except (ReferenceError, RuntimeError):
                pass
    return need


def _pixels(img):
    px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(-1, 4)


def _merge_alpha(images, groups_with_alpha):
    for g in groups_with_alpha:
        bc = images.maps.get((g, 'COLOR'))
        al = images.maps.get((g, 'ALPHA'))
        if bc is None or al is None:
            continue
        px = _pixels(bc)
        px[:, 3] = _pixels(al)[:, 0]
        bc.pixels.foreach_set(px.ravel())


def _merge_ao(images, groups):
    for g in groups:
        orm = images.maps.get((g, 'ORM'))
        ao = images.maps.get((g, 'AO'))
        if orm is None or ao is None:
            continue
        px = _pixels(orm)
        px[:, 0] *= _pixels(ao)[:, 0]
        orm.pixels.foreach_set(px.ravel())


def _ao_scene(context, objs):
    """AO sees only the objects being baked, within a radius that suits
    their size.  Returns an undo function."""
    scene = context.scene
    undo = []
    keep = set(objs)
    for obj in context.view_layer.objects:
        if obj not in keep and obj.type in {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'} and not obj.hide_render:
            obj.hide_render = True
            undo.append(lambda o=obj: setattr(o, "hide_render", False))
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new(TMP + "world")
        scene.world = world
        undo.append(lambda: (setattr(scene, "world", None), bpy.data.worlds.remove(world)))
    size = max((max(o.dimensions) for o in objs), default=1.0)
    old = world.light_settings.distance
    world.light_settings.distance = max(0.05, 0.35 * size)
    undo.append(lambda: setattr(world.light_settings, "distance", old))

    def restore():
        for fn in reversed(undo):
            try:
                fn()
            except (ReferenceError, RuntimeError, AttributeError):
                pass
    return restore


# ---------------------------------------------------------------------------
# Result materials
# ---------------------------------------------------------------------------

def build_material(name, maps, alpha, strength, normal_format, kind):
    """The combined material: atlas textures into one Principled BSDF."""
    mat = bpy.data.materials.new(name)
    tree = mat.node_tree
    nodes, links = tree.nodes, tree.links
    nodes.clear()
    out = nodes.new('ShaderNodeOutputMaterial')
    out.location = (420.0, 0.0)
    bsdf = nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.location = (0.0, 0.0)
    links.new(bsdf.outputs[0], out.inputs['Surface'])
    rows = iter((300.0, 0.0, -300.0, -600.0))

    def texture(img, label):
        node = nodes.new('ShaderNodeTexImage')
        node.image = img
        node.label = label
        node.location = (-820.0, next(rows))
        return node

    img = maps.get('COLOR')
    if img is not None:
        tex = texture(img, "Base Color")
        links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
        if alpha:
            links.new(tex.outputs['Alpha'], bsdf.inputs['Alpha'])
        if img.size[0] * img.size[1] <= 2048 * 2048:     # viewport colour (Solid mode)
            px = _pixels(img)[::61]
            mean = px[:, :3].mean(axis=0) if len(px) else (0.5, 0.5, 0.5)
            mat.diffuse_color = (float(mean[0]), float(mean[1]), float(mean[2]), 1.0)
    img = maps.get('ORM')
    if img is not None:
        tex = texture(img, "ORM (AO / Roughness / Metallic)")
        sep = nodes.new('ShaderNodeSeparateColor')
        sep.location = (-480.0, tex.location.y)
        links.new(tex.outputs['Color'], sep.inputs[0])
        links.new(sep.outputs[1], bsdf.inputs['Roughness'])
        links.new(sep.outputs[2], bsdf.inputs['Metallic'])
    img = maps.get('NORMAL')
    if img is not None:
        tex = texture(img, "Normal (DirectX)" if normal_format == 'DIRECTX' else "Normal (OpenGL)")
        nmap = nodes.new('ShaderNodeNormalMap')
        nmap.location = (-220.0, tex.location.y)
        color = tex.outputs['Color']
        if normal_format == 'DIRECTX':
            # the texture is green-down for Unreal; flip it back for Blender
            sep = nodes.new('ShaderNodeSeparateColor')
            inv = nodes.new('ShaderNodeMath')
            comb = nodes.new('ShaderNodeCombineColor')
            sep.location = (-560.0, tex.location.y - 160.0)
            inv.location = (-400.0, tex.location.y - 200.0)
            comb.location = (-400.0, tex.location.y - 40.0)
            inv.operation = 'SUBTRACT'
            inv.inputs[0].default_value = 1.0
            links.new(color, sep.inputs[0])
            links.new(sep.outputs[0], comb.inputs[0])
            links.new(sep.outputs[1], inv.inputs[1])
            links.new(inv.outputs[0], comb.inputs[1])
            links.new(sep.outputs[2], comb.inputs[2])
            color = comb.outputs[0]
        links.new(color, nmap.inputs['Color'])
        links.new(nmap.outputs['Normal'], bsdf.inputs['Normal'])
    img = maps.get('EMISSION')
    if img is not None:
        tex = texture(img, "Emissive")
        links.new(tex.outputs['Color'], bsdf.inputs['Emission Color'])
        bsdf.inputs['Emission Strength'].default_value = float(strength)
    if alpha:
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = 'BLENDED' if kind == 'TRANSLUCENT' else 'DITHERED'
        else:
            mat.blend_method = 'BLEND' if kind == 'TRANSLUCENT' else 'HASHED'
            if hasattr(mat, "shadow_method"):
                mat.shadow_method = 'HASHED'
    mat["uvforge_atlas"] = 1
    return mat


def _save_image(img, name, folder, fmt):
    """Save ``img`` as ``folder/name.ext`` - or pack it into the .blend when
    there is no folder.  Returns the path (or None when packed)."""
    img.file_format = fmt
    ext = EXT.get(fmt, ".png")
    if folder is None:
        img.filepath_raw = "//textures/" + name + ext
        img.pack()
        return None
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name + ext)
    img.filepath_raw = path
    img.save()
    if bpy.data.filepath:
        try:
            img.filepath_raw = bpy.path.relpath(path)
        except ValueError:      # another drive on Windows
            pass
    return path


# ---------------------------------------------------------------------------
# The job
# ---------------------------------------------------------------------------

def combine(context, objects, cfg, progress=None):
    """Combine the materials of ``objects``.  Returns a report dict."""
    t0 = time.perf_counter()
    report = dict(objects=0, materials_in=0, materials_out=0, maps=[], seconds=0.0, files=[],
                  packed=False, folder=None, coverage=[], unwrapped=0, backups=0, warnings=[])
    objects = [o for o in objects if o.type == 'MESH']
    if not objects:
        return report
    view_layer = context.view_layer
    prev_mode = context.mode
    prev_active = view_layer.objects.active
    prev_selected = list(context.selected_objects)
    if prev_mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    from ..uv import tools
    for obj in objects:
        tools.remove_checker(obj)
    jobs = [list(objects)] if cfg.shared else [[o] for o in objects]
    try:
        for i, job in enumerate(jobs):
            def step(f, i=i):
                if progress is not None:
                    progress((i + min(max(f, 0.0), 1.0)) / len(jobs))
            _job(context, job, cfg, report, step)
    finally:
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        for obj in list(context.selected_objects):
            obj.select_set(False)
        for obj in prev_selected:
            try:
                obj.select_set(True)
            except (ReferenceError, RuntimeError):
                pass
        try:
            view_layer.objects.active = prev_active
        except ReferenceError:
            pass
        if prev_mode == 'EDIT_MESH' and view_layer.objects.active is not None:
            bpy.ops.object.mode_set(mode='EDIT')
    report['seconds'] = time.perf_counter() - t0
    report['maps'] = [m for m in MAP_ORDER if m in report['maps']]
    return report


def _job(context, objs, cfg, report, step):
    uses = collect(objs)
    groups = assign_groups(uses, cfg.slots)
    if not groups:
        report['warnings'].append("No faces to bake on " + ", ".join(o.name for o in objs))
        return
    missing = shading.missing_images([u.material for u in uses if u.material is not None])
    if missing:
        report.setdefault('missing', [])
        report['missing'] += [m for m in missing if m not in report['missing']]
    active = context.view_layer.objects.active
    lead = active if (cfg.shared and active in objs) else objs[0]
    base = base_name(cfg.name.strip() or lead.name)
    backups = []
    if cfg.keep_original:
        backups = [originals.keep(context, obj) for obj in objs]
    added_slots = []
    sources = {}
    images = _Images(cfg.size)
    default_mat = None
    render = _RenderState(context.scene)
    hidden = []
    materials = []
    done = False
    try:
        for obj in objs:
            if len(obj.material_slots) == 0:
                obj.data.materials.append(None)
                added_slots.append(obj)
            if obj.hide_render:
                obj.hide_render = False
                hidden.append(obj)
            sources[obj] = _add_atlas_uv(obj)
        step(0.03)
        unwrap = list(objs) if cfg.uvs == 'UNWRAP' else [o for o in objs if sources[o] is None]
        if unwrap:
            opts = cfg.unwrap if cfg.unwrap is not None else pipeline.make_options(pack=False)
            pipeline.auto_unwrap(context, unwrap, opts, False)
            report['unwrapped'] += len(unwrap)
        step(0.12)
        report['coverage'] += layout_uvs(_faces_by_group(objs, uses, len(groups)), cfg)
        step(0.25)

        context.scene.render.engine = 'CYCLES'
        if hasattr(context.scene.cycles, "time_limit"):
            context.scene.cycles.time_limit = 0.0        # a render time limit would cut bakes short
        default_mat = shading.default_material(TMP + "default")
        scales = {gi: max([1.0] + [u.look.strength for u in g if u.look.emits]) for gi, g in enumerate(groups)}
        passes = [m for m in MAP_ORDER if (m in cfg.maps or (m == 'AO' and cfg.ao and 'ORM' in cfg.maps))
                  and not (m == 'ALPHA' and 'COLOR' not in cfg.maps)]
        baked = {}
        for n, kind in enumerate(passes):
            restore_ao = _ao_scene(context, objs) if kind == 'AO' else None
            try:
                baked[kind] = bake_pass(context, objs, uses, kind, cfg, images, scales,
                                        baked.get('ALPHA', set()), default_mat)
            finally:
                if restore_ao is not None:
                    restore_ao()
            step(0.25 + 0.65 * (n + 1) / len(passes))
        _merge_alpha(images, baked.get('ALPHA', set()))
        _merge_ao(images, baked.get('AO', set()))

        # -- the combined materials, put on the objects -------------------------
        group_maps = []
        for gi, group in enumerate(groups):
            maps = {kind: images.maps[(gi, kind)] for kind in ('COLOR', 'ORM', 'NORMAL', 'EMISSION')
                    if (gi, kind) in images.maps and gi in baked.get(kind, ())}
            mat = build_material(f"{TMP}result_{gi}", maps, gi in baked.get('ALPHA', ()),
                                 scales.get(gi, 1.0), cfg.normal_format, group_kind(group))
            materials.append(mat)
            group_maps.append(maps)
        for obj in objs:
            _assign(obj, uses, materials, sources[obj], cfg)
        done = True
        # an earlier result this replaces goes first, so the names (and the
        # files Unreal re-imports) stay the same run after run
        _tidy_old_results(uses)
        folder = _texture_folder(cfg.folder)
        multi = len(groups) > 1
        tags = [f"{base}_{gi + 1}" if multi else base for gi in range(len(groups))]
        # orphaned results of an earlier run (Restore Original, deleted
        # objects) give their names back: materials first, then images
        _free_names(bpy.data.materials, [f"M_{t}" for t in tags])
        _free_names(bpy.data.images, [f"T_{t}_{s}" for t in tags for s in SUFFIX.values()])
        names_m = set(bpy.data.materials.keys())
        names_i = set(bpy.data.images.keys())
        for gi, (mat, maps) in enumerate(zip(materials, group_maps)):
            tag = tags[gi]
            mat.name = _unique(f"M_{tag}", names_m)
            names_m.add(mat.name)
            for kind, img in maps.items():
                img.name = _unique(f"T_{tag}_{SUFFIX[kind]}", names_i)
                names_i.add(img.name)
                img["uvforge_atlas"] = 1
                path = _save_image(img, img.name, folder, cfg.file_format)
                if path is None:
                    report['packed'] = True
                else:
                    report['files'].append(path)
        report['folder'] = folder
        for kind in passes:
            if baked.get(kind):
                report['maps'].append(kind)
        report['objects'] += len(objs)
        report['materials_in'] += sum(1 for u in uses if u.faces > 0)
        report['materials_out'] += len(groups)
        report['backups'] += len(backups)
        report.setdefault('results', []).extend(m.name for m in materials)
        step(1.0)
    finally:
        render.restore()
        for obj in hidden:
            obj.hide_render = True
        for img in images.temporary():
            try:
                bpy.data.images.remove(img)
            except (ReferenceError, RuntimeError):
                pass
        if default_mat is not None:
            bpy.data.materials.remove(default_mat)
        if not done:
            # nothing changed: the atlas map, the extra slots, the copies and
            # the half-made images and materials go again
            for mat in materials:
                try:
                    bpy.data.materials.remove(mat)
                except (ReferenceError, RuntimeError):
                    pass
            for img in images.maps.values():
                try:
                    bpy.data.images.remove(img)
                except (ReferenceError, RuntimeError):
                    pass
            for obj in objs:
                try:
                    _remove_atlas_uv(obj, sources.get(obj))
                except (ReferenceError, RuntimeError, KeyError):
                    pass
            for obj in added_slots:
                if len(obj.data.materials):
                    obj.data.materials.pop(index=len(obj.data.materials) - 1)
            for copy in backups:
                mesh = copy.data
                bpy.data.objects.remove(copy)
                if mesh.users == 0:
                    bpy.data.meshes.remove(mesh)


def _assign(obj, uses, materials, src, cfg):
    """One slot per output material used by ``obj``; the atlas becomes the
    UV map textures are read through."""
    me = obj.data
    k = max(len(obj.material_slots), 1)
    slot_group = np.zeros(k, np.int64)
    for use in uses:
        for o, s in use.slots:
            if o == obj and use.group is not None:
                slot_group[s] = use.group
    _area, mi = face_data(obj)
    fg = slot_group[np.clip(mi, 0, k - 1)] if len(mi) else np.zeros(0, np.int64)
    used = sorted(set(fg.tolist())) or [0]
    lut = np.zeros(max(used) + 1, np.int32)
    for i, g in enumerate(used):
        lut[g] = i
    me.materials.clear()
    for g in used:
        me.materials.append(materials[g])
    for slot in obj.material_slots:
        if slot.link != 'DATA':
            slot.link = 'DATA'
    if len(fg):
        me.polygons.foreach_set("material_index", lut[fg].astype(np.int32))

    layers = me.uv_layers
    buf = np.empty(len(me.loops) * 2, np.float32)
    layers[ATLAS_UV].data.foreach_get("uv", buf)
    layers.remove(layers[ATLAS_UV])
    if src is None:
        layer = layers.new(name="UVMap", do_init=False)
        final = layer.name
    else:
        final = src
        if cfg.keep_old_uvs and len(layers) < 8:
            old = layers.new(name=src + "_old", do_init=False).name
            _copy_uv(me, src, old)
    layers[final].data.foreach_set("uv", buf)
    layers.active = layers[final]
    layers[final].active_render = True
    me.update()


def _referenced(ids):
    """IDs something really points at.  (Blender 4.0 over-counts ``users``
    after a material copy is removed, so the user map is asked instead.)"""
    ids = [i for i in ids if i is not None]
    if not ids:
        return set()
    return {key for key, users in bpy.data.user_map(subset=set(ids)).items() if users}


def _free_names(collection, names):
    """Remove earlier UV Forge results called ``names`` that nothing uses."""
    old = [collection.get(n) for n in names]
    old = [d for d in old if d is not None and d.get("uvforge_atlas")]
    used = _referenced(old)
    for d in old:
        if d not in used:
            collection.remove(d)


def _tidy_old_results(uses):
    """Earlier combine results nothing uses any more go (with their images)."""
    old = []
    for use in uses:
        try:
            if use.material is not None and use.material.get("uvforge_atlas"):
                old.append(use.material)
        except ReferenceError:
            pass
    used = _referenced(old)
    images = set()
    for mat in old:
        if mat in used:
            continue
        if mat.node_tree is not None:
            images.update(n.image for n in mat.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image is not None)
        bpy.data.materials.remove(mat)
    used = _referenced(images)
    for img in images:
        if img not in used and img.get("uvforge_atlas"):
            bpy.data.images.remove(img)


# ---------------------------------------------------------------------------
# Panel preview (read only)
# ---------------------------------------------------------------------------

def preview(objects, slots, shared, size):
    """What Combine would do, for the panel: list of
    (use, group, texel density of its group) and the number of groups."""
    jobs = [list(objects)] if shared else [[o] for o in objects]
    rows = []
    n_out = 0
    for job in jobs:
        uses = collect(job)
        groups = assign_groups(uses, slots)
        n_out += len(groups)
        areas = [sum(u.area for u in g) for g in groups]
        for use in uses:
            if use.group is None:
                continue
            rows.append((use, use.group, density(areas[use.group], size)))
    return rows, n_out
