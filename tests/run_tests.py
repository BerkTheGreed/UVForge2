"""UV Forge headless test suite.

    blender --background --factory-startup --python tests/run_tests.py [-- group ...]

Registers the add-on from this repository, then drives every operator the way the UI does and validates the results (UV
overlap, coverage and stretch, seams on faces, collision convexity and coverage, export, mode handling). Without groups
all of them run, see the functions called ``test_...``.
"""

import math
import os
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import addon_utils  # noqa: E402
import bmesh  # noqa: E402
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402
from mathutils.kdtree import KDTree  # noqa: E402

import character  # noqa: E402
import colcheck  # noqa: E402
import shapes  # noqa: E402
import uvcheck  # noqa: E402

RESULTS = []
DONE = {'FINISHED'}


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not hasattr(bpy.types.Scene, "uvforge"):
        addon_utils.enable("uv_forge", default_set=True, handle_error=None)


def select_only(objs):
    if bpy.context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]


def mesh_object(name, bm):
    """A new selected object from a bmesh, which is freed."""
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    select_only([obj])
    return obj


def modify(obj, kind, **settings):
    """Applies a modifier."""
    mod = obj.modifiers.new("mod", kind)
    for name, value in settings.items():
        setattr(mod, name, value)
    bpy.ops.object.modifier_apply(modifier=mod.name)


def monkey(levels=1):
    bpy.ops.mesh.primitive_monkey_add()
    obj = bpy.context.active_object
    if levels:
        modify(obj, 'SUBSURF', levels=levels)
    return obj


def unwrap(obj, preset, **settings):
    """Auto Unwrap as a click does it. Returns (worked and clean, report of uvcheck)"""
    select_only([obj])
    res = bpy.ops.uvforge.auto_unwrap('INVOKE_DEFAULT', preset=preset, **settings)
    r = uvcheck.report(obj)
    return res == DONE and r['overlap'] < 0.001 and r['pack_overlap'] == 0.0 and r['in_bounds'], r


def seams(obj):
    return {e.index for e in obj.data.edges if e.use_seam}


def raw_uvs(me):
    out = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.uv.foreach_get("vector", out)
    return out.reshape(-1, 2)


def summary(r):
    return (f"{r['islands']} islands, coverage {r['coverage']:.0%}, overlap {r['overlap']:.2%}, "
            f"area stretch {r['distortion']:.2f}")


# ---------------------------------------------------------------------------
# Unwrap
# ---------------------------------------------------------------------------

def test_addon():
    check("addon registered", hasattr(bpy.types.Scene, "uvforge") and hasattr(bpy.ops.uvforge, "auto_unwrap"))
    ops = [n for n in dir(bpy.ops.uvforge) if not n.startswith("_")]
    check("all operators present", len(ops) >= 20, f"{len(ops)} operators")
    check("pie menu registered", hasattr(bpy.types, "UVFORGE_MT_pie"))
    check("panels registered", hasattr(bpy.types, "UVFORGE_PT_main_3d") and hasattr(bpy.types, "UVFORGE_PT_main_uv"))
    from uv_forge.ui import icons
    check("custom icons loaded", icons.icon("logo") != 0 or bpy.app.background,
          f"logo icon id {icons.icon('logo')}")

    # each mode brings its island orientation: Organic turns islands, Hard Surface keeps them upright
    s = bpy.context.scene.uvforge
    s.preset = 'ORGANIC'
    free = not s.upright
    s.preset = 'HARD_SURFACE'
    check("mode sets the island orientation", free and s.upright)

    # settings an operator is not given come from the panel, those it is given go there
    bpy.ops.mesh.primitive_cube_add()
    s.texture_size, s.padding_px, s.front_axis = '1024', 4, 'ALL'
    bpy.ops.uvforge.auto_unwrap(padding_px=6)
    check("operators use the settings of the panel",
          (s.texture_size, s.padding_px, s.front_axis) == ('1024', 6, 'ALL'))


def test_presets():
    kinds = dict(
        cube=lambda: bpy.ops.mesh.primitive_cube_add(size=2),
        cylinder=lambda: bpy.ops.mesh.primitive_cylinder_add(vertices=24, depth=3),
        sphere=bpy.ops.mesh.primitive_uv_sphere_add,
        monkey=bpy.ops.mesh.primitive_monkey_add,
        torus=lambda: bpy.ops.mesh.primitive_torus_add(major_segments=48, minor_segments=16),
        plane=bpy.ops.mesh.primitive_plane_add,
    )
    for preset in ('HARD_SURFACE', 'ORGANIC', 'KEEP_SEAMS', 'QUICK'):
        for kind, add in kinds.items():
            reset()
            add()
            t = time.perf_counter()
            ok, r = unwrap(bpy.context.active_object, preset)
            check(f"auto unwrap {preset:12s} {kind:9s}",
                  ok and r['coverage'] > 0.15 and r['flipped'] == 0 and bpy.context.mode == 'OBJECT',
                  f"{summary(r)}, {time.perf_counter() - t:.2f} s")


def test_atlas():
    reset()
    bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, 0))
    a = bpy.context.active_object
    bpy.ops.mesh.primitive_cylinder_add(location=(4, 0, 0))
    b = bpy.context.active_object
    bpy.ops.mesh.primitive_uv_sphere_add(location=(8, 0, 0))
    c = bpy.context.active_object
    select_only([a, b, c])
    res = bpy.ops.uvforge.auto_unwrap('INVOKE_DEFAULT', preset='HARD_SURFACE', pack_mode='SHARED')
    over, cov = uvcheck.overlap_ratio(np.concatenate([uvcheck.uv_triangles(o)[0] for o in (a, b, c)]))
    check("shared atlas: 3 objects, no overlap", res == DONE and over < 0.001, f"coverage {cov:.0%} overlap {over:.2%}")
    check("selection restored after op", set(bpy.context.selected_objects) == {a, b, c})
    res = bpy.ops.uvforge.auto_unwrap('INVOKE_DEFAULT', preset='HARD_SURFACE', pack_mode='PER_OBJECT')
    each = [uvcheck.report(o)['coverage'] for o in (a, b, c)]
    check("per object: each fills its own 0-1", res == DONE and min(each) > 0.3, " / ".join(f"{x:.0%}" for x in each))


def test_edit_mode():
    """Only the faces that are worked on change, their seams and UVs, and the mode and the selection stay."""
    for hide in (False, True):
        reset()
        obj = monkey(0)
        me = obj.data
        before, polygon = raw_uvs(me), np.repeat(np.arange(len(me.polygons)), [p.loop_total for p in me.polygons])
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_mode(type='FACE')
        bm = bmesh.from_edit_mesh(me)
        chosen = {f.index for f in bm.faces if f.calc_center_median().z > 0.2}
        for f in bm.faces:
            f.select_set(False)
            if hide:
                f.hide_set(f.index not in chosen)
            else:
                f.select_set(f.index in chosen)
        bmesh.update_edit_mesh(me)
        res = bpy.ops.uvforge.auto_unwrap('INVOKE_DEFAULT', preset='ORGANIC')
        mode, bm = bpy.context.mode, bmesh.from_edit_mesh(me)
        kept = hide or {f.index for f in bm.faces if f.select} == chosen
        bpy.ops.object.mode_set(mode='OBJECT')
        other = ~np.isin(polygon, list(chosen))
        after = raw_uvs(me)
        same = (before == after).all(1)
        near = {me.loops[i].edge_index for f in chosen for i in me.polygons[f].loop_indices}
        check(f"edit mode: only {'visible' if hide else 'selected'} faces change",
              res == DONE and mode == 'EDIT_MESH' and kept and same[other].all() and not same[~other].all()
              and seams(obj) and seams(obj) <= near)


def test_tools():
    reset()
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=5, size=3)
    obj = bpy.context.active_object
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.transform.vertex_random(offset=0.02, seed=3)
    bpy.ops.uv.unwrap(method='CONFORMAL', margin=0.0)
    bpy.ops.object.mode_set(mode='OBJECT')
    res = bpy.ops.uvforge.straighten('INVOKE_DEFAULT')
    # a straight grid has every UV edge either horizontal or vertical
    uv = raw_uvs(obj.data).astype(float)
    side = np.concatenate([np.roll(uv[p.loop_start:p.loop_start + p.loop_total], -1, 0)
                           - uv[p.loop_start:p.loop_start + p.loop_total] for p in obj.data.polygons])
    check("straighten: grid becomes axis aligned",
          res == DONE and (np.abs(side).min(1) <= 1e-5 * np.abs(side).max(1)).all())
    for name in ("orient", "relax", "check", "pack", "texel_get"):
        try:
            check(f"operator {name}", getattr(bpy.ops.uvforge, name)('INVOKE_DEFAULT') == DONE)
        except Exception as exc:
            check(f"operator {name}", False, str(exc))
    s = bpy.context.scene.uvforge
    s.td_target = 512.0
    bpy.ops.uvforge.texel_set('INVOKE_DEFAULT')
    bpy.ops.uvforge.texel_get('INVOKE_DEFAULT')
    check("texel density set/get round trip", abs(s.td_measured - 512.0) < 1.0, f"{s.td_measured:.2f} px/m")

    # relaxing takes stretch out of a bent layout without folding it
    uv = raw_uvs(obj.data)
    uv[:, 0] += 0.25 * np.sin(4 * uv[:, 1]) + 0.6 * (uv[:, 0] - uv[:, 0].mean()) ** 2
    obj.data.uv_layers.active.uv.foreach_set("vector", uv.ravel())
    bent = uvcheck.report(obj)
    bpy.ops.uvforge.relax('INVOKE_DEFAULT', iterations=60)
    r = uvcheck.report(obj)
    check("relax takes the stretch out", r['distortion'] < 0.2 * bent['distortion'] and r['flipped'] in (0, 1),
          f"{bent['distortion']:.3f} -> {r['distortion']:.3f}")

    # the check selects what overlaps
    obj.data.uv_layers.active.uv.foreach_set("vector", np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (40, 1)).ravel())
    from uv_forge.uv import pipeline
    found = pipeline.analyse(bpy.context, [obj], False, 1024)
    check("check finds overlapping faces", found['overlapping'] == 40 and all(p.select for p in obj.data.polygons),
          f"{found['overlapping']} of 40")

    # islands without a size and without a rim: all UVs at one place and a ball projected from the view
    for name, flat in (("at one place", (0, 0)), ("from the view", (1, 1))):
        reset()
        bpy.ops.mesh.primitive_uv_sphere_add()
        obj = bpy.context.active_object
        corner = np.array([obj.data.vertices[l.vertex_index].co for l in obj.data.loops])
        obj.data.uv_layers.active.uv.foreach_set("vector", (0.5 + 0.5 * corner[:, (0, 2)] * flat).ravel())
        names = ("pack", "orient", "straighten", "relax", "texel_set", "check", "lightmap")
        done = [getattr(bpy.ops.uvforge, op)('INVOKE_DEFAULT') == DONE for op in names]
        good = np.isfinite(raw_uvs(obj.data)).all()
        obj.data.uv_layers.active = obj.data.uv_layers["UVMap_Lightmap"]
        r = uvcheck.report(obj)
        check(f"tools on UVs {name}", all(done) and good and r['overlap'] < 0.002 and r['in_bounds'], summary(r))

    # seams
    reset()
    bpy.ops.mesh.primitive_cylinder_add(vertices=16)
    obj = bpy.context.active_object
    before = raw_uvs(obj.data)
    res = bpy.ops.uvforge.auto_seams('INVOKE_DEFAULT')
    n = len(seams(obj))
    check("auto seams marks seams and leaves the UVs", res == DONE and n > 0 and (raw_uvs(obj.data) == before).all(),
          f"{n} seams")
    bpy.ops.uvforge.clear_seams('INVOKE_DEFAULT')
    check("clear seams", not seams(obj))

    # checker toggle keeps materials
    reset()
    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.active_object
    mat = bpy.data.materials.new("MyMat")
    obj.data.materials.append(mat)
    bpy.ops.uvforge.checker_toggle('INVOKE_DEFAULT')
    on = obj.material_slots[0].material.name == "UVForge_Checker"
    bpy.ops.uvforge.checker_toggle('INVOKE_DEFAULT')
    off = obj.material_slots[0].material == mat and obj.material_slots[0].link == 'DATA'
    check("checker on/off restores material", on and off)
    reset()
    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.active_object
    bpy.ops.uvforge.checker_toggle('INVOKE_DEFAULT')
    bpy.ops.uvforge.checker_toggle('INVOKE_DEFAULT')
    check("checker on object without materials cleans up", len(obj.data.materials) == 0)

    # lightmap: overlapping UVs (everything stacked) become a second channel without overlap
    reset()
    obj = monkey(0)
    unwrap(obj, 'QUICK')
    uv = raw_uvs(obj.data)
    uv[:, 0] = np.abs(uv[:, 0] - 0.5)
    obj.data.uv_layers.active.uv.foreach_set("vector", uv.ravel())
    res = bpy.ops.uvforge.lightmap('INVOKE_DEFAULT')
    layers = obj.data.uv_layers
    ok = res == DONE and layers.active_index == 0 and layers.get("UVMap_Lightmap") is not None
    layers.active = layers["UVMap_Lightmap"]
    r = uvcheck.report(obj)
    check("lightmap UV: channel 1, no overlaps", ok and r['overlap'] < 0.002 and r['in_bounds'], summary(r))


def test_hidden_seams():
    def organic(kind, hide, front='-Y', turn=0.0):
        reset()
        obj = character.humanoid() if kind == "humanoid" else monkey()
        obj.rotation_euler.z = turn
        bpy.context.view_layer.update()
        ok, r = unwrap(obj, 'ORGANIC', hide_seams=hide, front_axis=front)
        return ok, r, character.seam_report(obj, front)

    for kind in ("humanoid", "monkey"):
        _ok, _r, s0 = organic(kind, False, 'ALL')
        ok, r, s1 = organic(kind, True)
        check(f"hidden seams {kind}",
              ok and s1['visible_ratio'] < s0['visible_ratio'] and s1['front_ratio'] < 0.30,
              f"seam in view {s0['visible_ratio']:.0%} -> {s1['visible_ratio']:.0%}, "
              f"front-facing {s0['front_ratio']:.0%} -> {s1['front_ratio']:.0%}, {summary(r)}")
    ok, _r, s2 = organic("monkey", True, '+X', math.pi / 2)
    check("hidden seams follow the Front axis (+X)", ok and s2['front_ratio'] < 0.30,
          f"front-facing {s2['front_ratio']:.0%}")


def test_fill_gaps():
    for kind, front in (("humanoid", '-Y'), ("tire", 'ALL')):
        found = []
        for fill in (False, True):
            reset()
            obj = character.humanoid() if kind == "humanoid" else character.tire()
            ok, r = unwrap(obj, 'ORGANIC', fill_gaps=fill, front_axis=front, upright=False)
            found.append((ok, r['coverage'], uvcheck.padding(obj, 8 / 2048) >= 0.99 * 8 / 2048))
        check(
            f"fill gaps {kind} ({front})",
            all(ok and apart for ok, _c, apart in found) and found[1][1] > found[0][1],
            f"coverage {found[0][1]:.1%} -> {found[1][1]:.1%}, padding kept: {[a for *_x, a in found]}",
        )


# ---------------------------------------------------------------------------
# Faces of characters
# ---------------------------------------------------------------------------

def seams_on_face(obj, front='-Y'):
    """Length of the seams on the found face, relative to the height of the face. None without a face"""
    from uv_forge.uv import face, visibility
    from uv_forge.uv.target import Target
    t = Target(obj, obj.data, np.ones(len(obj.data.polygons), bool))
    s, vis = t.surface, character.visible(obj, front)
    vis = vis[s.vi]
    found = face.look([(s, vis)], face.View(visibility.FRONT[front]))
    if not found:
        return None
    on = (face.guard(s, vis, found[0]) > 0.5)[s.ev].all(1) & t.seam[s.ei]
    return float(s.el[on].sum() / found[0].height)


def test_faces():
    """A face is found and no seam runs across it."""
    makers = dict(
        suzanne=monkey,
        toon=lambda: character.cartoon("Toon", 0.3),
        coarse=lambda: character.cartoon("Toon", 0.15),
        ears=lambda: character.cartoon("Toon", 0.3, ears=True),
    )
    for name, make in makers.items():
        reset()
        obj = make()
        ok, r = unwrap(obj, 'ORGANIC')
        length = seams_on_face(obj)
        check(f"no seam on the face: {name}", ok and length is not None and length < 0.05,
              f"{length} x its height, {summary(r)}")
    reset()
    obj = character.cartoon("Toon", 0.3)
    obj.rotation_euler.z = math.pi / 2
    bpy.context.view_layer.update()
    ok, _r = unwrap(obj, 'ORGANIC', front_axis='+X')
    length = seams_on_face(obj, '+X')
    check(
        "no seam on the face: turned, Front +X", ok and length is not None and length < 0.05, f"{length} x its height"
    )

    for name, add in (("ball", bpy.ops.mesh.primitive_uv_sphere_add), ("box", bpy.ops.mesh.primitive_cube_add),
                      ("ring", bpy.ops.mesh.primitive_torus_add)):
        reset()
        add()
        check(f"no face on a {name}", seams_on_face(bpy.context.active_object) is None)

    # markers put the face where the artist wants it, on a head the search knows nothing about
    reset()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24)
    obj = bpy.context.active_object
    character.place_guides(
        obj, [('NOSE', (0.0, 0.0)), ('CHIN', (0.0, -0.5)), ('EYES', (0.25, 0.25)), ('EYES', (-0.25, 0.25))]
    )
    ok, _r = unwrap(obj, 'ORGANIC')
    front = [e.index for e in obj.data.edges
             if all(obj.data.vertices[v].co.y < -0.8 and abs(obj.data.vertices[v].co.z) < 0.4 for v in e.vertices)]
    check("face markers keep their place free of seams", ok and front and not seams(obj) & set(front),
          f"{len(seams(obj) & set(front))} seams on {len(front)} edges")


def _uneven(obj):
    """The object with its two sides a little apart"""
    co = points(obj)
    x, y, z = co.T
    co += 0.006 * (x < -0.05)[:, None] * np.stack([np.sin(5 * z), np.sin(4 * z + 1), np.sin(6 * y)], 1)
    obj.data.vertices.foreach_set("co", co.ravel())
    obj.data.update()
    return obj


def test_heads():
    """A head gets one straight seam from the crown down its back to the end of the neck and nothing else."""
    def line(obj, wide=0.02):
        """(share of the seams beside the middle line, their highest and their lowest point, the one furthest ahead)"""
        co = np.array([v.co for v in obj.data.vertices])
        ends = co[[tuple(obj.data.edges[e].vertices) for e in seams(obj)]]
        size = np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
        beside = np.abs(ends[..., 0]).max(1) > wide
        return size[beside].sum() / size.sum(), ends[..., 2].max(), ends[..., 2].min(), ends[..., 1].min()

    def judged(name, obj, islands=1, wide=0.02, top=0.8, **settings):
        ok, r = unwrap(obj, 'ORGANIC', **settings)
        beside, high, low, ahead = line(obj, wide)
        check(f"one seam down the back of the head: {name}",
              ok and r['islands'] <= islands and beside < 0.05 and high > top and low < -1.6 and ahead > -0.35,
              f"{beside:.1%} beside it, from {high:.2f} to {low:.2f}, {ahead:.2f} ahead, {summary(r)}")

    reset()
    obj = character.bust()
    judged("bust", obj)
    judged("bust, Front Auto", obj, front_axis='ALL')
    for turn, name in ((1, "right"), (2, "back"), (3, "left")):
        obj.rotation_euler.z = turn * math.pi / 2
        bpy.context.view_layer.update()
        judged(f"turned to the {name}, Front Auto", obj, front_axis='ALL')
    reset()
    judged("open skull", character.bust(skull=False), top=0.2)
    reset()
    obj = character.bust()
    remesh(obj)
    judged("remeshed", obj)
    # both sides differ a little, like on a sculpted head: there still is a line of edges for the seam
    reset()
    obj = _uneven(character.bust())
    remesh(obj, remesh_mode='AUTO')
    judged("remeshed, sides not quite alike", obj)


# ---------------------------------------------------------------------------
# Shapes: stand-ins for the problems found on imported game assets
# ---------------------------------------------------------------------------

def test_flat_shapes():
    reset()
    obj = shapes.workbench("SM_Bench")
    ok, r = unwrap(obj, 'HARD_SURFACE')
    ids = uvcheck.uv_island_ids(obj)
    top = {ids[p.index] for p in obj.data.polygons if p.normal.z > 0.99 and abs(p.center.z - 0.94) < 1e-5}
    check("flat-shaded import: bench top stays one island", ok and len(top) == 1, summary(r))

    reset()
    obj = shapes.frame_panel("Frame")
    ok, r = unwrap(obj, 'HARD_SURFACE')
    check("flat panel with a window: no cut across it", ok and not seams(obj) and r['islands'] == 1,
          f"{len(seams(obj))} seams, {r['islands']} island(s)")

    # an exported plate: its round cap is triangulated into long thin fans, solvers break down on those
    reset()
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, segments=96, radius=1.0)
    bmesh.ops.triangulate(bm, faces=list(bm.faces), quad_method='FIXED', ngon_method='EAR_CLIP')
    obj = mesh_object("Plate", bm)
    modify(obj, 'SOLIDIFY', thickness=0.05)
    ok, r = unwrap(obj, 'HARD_SURFACE')
    ids, cap = uvcheck.uv_island_ids(obj), [p.index for p in obj.data.polygons if abs(p.normal.z) > 0.99]
    tri_uv, area, poly = uvcheck.uv_triangles(obj)
    on = np.isin(poly, cap)
    ratio, area = np.abs(uvcheck.signed_area(tri_uv[on])) / area[on], area[on]
    off = area[np.abs(ratio / np.median(ratio) - 1) > 0.03].sum() / area.sum()
    check("sliver-fan plate: flat parts stay flat", ok and len(set(ids[cap])) == 2 and off < 0.005,
          f"{len(set(ids[cap]))} cap islands, texel density more than 3% off on {off:.2%} of them")

    # solid stars whose caps are single concave polygons
    worst = []
    for preset in ('HARD_SURFACE', 'ORGANIC', 'KEEP_SEAMS', 'QUICK'):
        reset()
        bm = bmesh.new()
        bm.faces.new([bm.verts.new((math.cos(k * math.tau / 24) * (0.4 if k % 2 else 1.0),
                                    math.sin(k * math.tau / 24) * (0.4 if k % 2 else 1.0), 0.0)) for k in range(24)])
        obj = mesh_object("Star", bm)
        modify(obj, 'SOLIDIFY', thickness=0.1)
        worst.append(unwrap(obj, preset)[1]['overlap'])
    check("concave n-gon star: no overlap in any mode", max(worst) < 0.001, " ".join(f"{o:.2%}" for o in worst))


def test_boxes():
    # bevel strips stay with a face, also when every edge is marked sharp
    reset()
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    obj = bpy.context.active_object
    modify(obj, 'BEVEL', width=0.04, segments=2)
    for e in obj.data.edges:
        e.use_edge_sharp = True
    ok, r = unwrap(obj, 'HARD_SURFACE')
    check("bevelled box: bevel strips stay on their faces", ok and r['islands'] <= 14,
          f"{r['islands']} islands for {len(obj.data.polygons)} faces")

    # a crate with gently chamfered edges (exactly 45 degrees)
    reset()
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    obj = bpy.context.active_object
    modify(obj, 'BEVEL', width=0.03, segments=1)
    ok, r = unwrap(obj, 'HARD_SURFACE')
    check(
        "chamfered crate: lies flat and fills the texture",
        ok and r['coverage'] > 0.5 and r['distortion'] < 0.05,
        summary(r),
    )

    # a corner cut off by a tiny chamfer is no island of its own
    reset()
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    obj = bpy.context.active_object
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    corner = max(bm.verts, key=lambda v: v.co.x + v.co.y + v.co.z)
    bmesh.ops.bevel(bm, geom=[corner], offset=0.003, segments=1, affect='VERTICES')
    bm.to_mesh(obj.data)
    bm.free()
    ok, r = unwrap(obj, 'HARD_SURFACE')
    ids = uvcheck.uv_island_ids(obj)
    tiny = [p.index for p in obj.data.polygons if p.area < 1e-4]
    check("tiny chamfer joins a neighbor", ok and tiny and all((ids == ids[i]).sum() > 1 for i in tiny), summary(r))

    # shading decides where hard edges are: six smooth sides are one strip, flat ones are not
    islands = []
    for smooth in (True, False):
        reset()
        bpy.ops.mesh.primitive_cylinder_add(vertices=6, depth=3)
        obj = bpy.context.active_object
        if smooth:
            obj.data.shade_smooth()
            for e in obj.data.edges:
                a, b = (obj.data.vertices[v].co.z for v in e.vertices)
                e.use_edge_sharp = abs(a - b) < 1e-6
        ok, r = unwrap(obj, 'HARD_SURFACE')
        side = {uvcheck.uv_island_ids(obj)[p.index] for p in obj.data.polygons if abs(p.normal.z) < 0.5}
        islands.append(len(side) if ok else 0)
    check("smooth shading keeps a side in one piece", islands[0] == 1 and islands[1] > 1, f"{islands} islands")


def test_round_shapes():
    # dome with a thin rim lip: no island is a ring
    reset()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.0)
    obj = bpy.context.active_object
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_center_median().z < 0.0], context='FACES')
    ext = bmesh.ops.extrude_edge_only(bm, edges=[e for e in bm.edges if e.is_boundary])
    for v in ext["geom"]:
        if isinstance(v, bmesh.types.BMVert):
            v.co.x *= 1.06
            v.co.y *= 1.06
    bm.to_mesh(obj.data)
    bm.free()
    ok, r = unwrap(obj, 'HARD_SURFACE', front_axis='ALL')
    ids = uvcheck.uv_island_ids(obj)
    lip = {int(ids[p.index]) for p in obj.data.polygons if abs(p.normal.z) > 0.95 and p.center.z < 0.01}
    tri_uv, _area, poly = uvcheck.uv_triangles(obj)
    full = []
    for k in lip:
        t = tri_uv[ids[poly] == k]
        full.append(np.abs(uvcheck.signed_area(t)).sum() / np.ptp(t.reshape(-1, 2), axis=0).prod())
    check("thin rim: no ring", ok and lip and min(full) > 0.6 and r['coverage'] > 0.45,
          f"rim pieces fill {[f'{x:.0%}' for x in full]} of their boxes, {summary(r)}")

    # a long bent pipe: its strip is cut into pieces that stack
    reset()
    cu = bpy.data.curves.new("pipe", 'CURVE')
    cu.dimensions = '3D'
    sp = cu.splines.new('BEZIER')
    sp.bezier_points.add(2)
    for bp, co in zip(sp.bezier_points, [(0, 0, 0), (1.0, 0, 0), (1.0, 1.0, 0)]):
        bp.co = co
        bp.handle_left_type = bp.handle_right_type = 'AUTO'
    cu.bevel_depth = 0.06
    cu.bevel_resolution = 4
    cu.resolution_u = 12
    cu.use_fill_caps = True
    pipe = bpy.data.objects.new("Pipe", cu)
    bpy.context.scene.collection.objects.link(pipe)
    select_only([pipe])
    bpy.ops.object.convert(target='MESH')
    pipe = bpy.context.active_object
    ok, r = unwrap(pipe, 'HARD_SURFACE')
    over = uvcheck.overlap_ratio(uvcheck.uv_triangles(pipe)[0], 2048)[0]
    check("bent pipe: long strip stacked, no overlap", ok and r['coverage'] > 0.5 and over < 1e-5, summary(r))

    reset()
    bpy.ops.mesh.primitive_torus_add(major_segments=48, minor_segments=16)
    ok, r = unwrap(bpy.context.active_object, 'HARD_SURFACE')
    check("torus: no curled island that wastes the texture", ok and r['coverage'] > 0.45, summary(r))


def test_organic_shapes():
    reset()
    obj = monkey()
    for e in obj.data.edges:
        e.use_edge_sharp = True
    ok, r = unwrap(obj, 'ORGANIC')
    check("organic, every edge marked sharp: not shredded", ok and r['islands'] < 40, summary(r))

    # sharp marks that stop in the middle of a surface never become slits
    reset()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16)
    obj = bpy.context.active_object
    marked = set()
    for e in obj.data.edges:
        a, b = (obj.data.vertices[i].co for i in e.vertices)
        c = (a + b) * 0.5
        if abs(c.z) < 0.35 and c.y < -0.6 and abs(c.x) < 0.25 and abs(b.z - a.z) > 0.5 * (b - a).length:
            e.use_edge_sharp = True
            marked.add(e.index)
    res = bpy.ops.uvforge.auto_seams('INVOKE_DEFAULT', preset='ORGANIC', front_axis='-Y')
    slits = len(marked & seams(obj))
    check("dead-end sharp edges are not cut", res == DONE and marked and slits < len(marked) * 0.3,
          f"{slits} of {len(marked)} marked edges became seams")

    # statue on a base (one mesh): the base shares no island with the figure
    reset()
    fig = character.humanoid()
    low = min(v.co.z for v in fig.data.vertices)
    base = shapes.box("Base", (1.4, 1.0, 0.15))
    base.location = (-0.7, -0.5, low - 0.15)
    select_only([fig, base])
    bpy.ops.object.join()
    obj = bpy.context.active_object
    ok, r = unwrap(obj, 'ORGANIC')
    ids = uvcheck.uv_island_ids(obj)
    under = np.array([(obj.matrix_world @ p.center).z < low + 1e-5 for p in obj.data.polygons])
    check("statue on a base: base apart", ok and not set(ids[under]) & set(ids[~under]), summary(r))

    # both halves of a symmetric model get the same seams
    reset()
    obj = monkey()
    ok, _r = unwrap(obj, 'ORGANIC')
    tree = KDTree(len(obj.data.vertices))
    for v in obj.data.vertices:
        tree.insert(v.co, v.index)
    tree.balance()
    image = [tree.find(Vector((-v.co.x, *v.co.yz)))[1] for v in obj.data.vertices]
    edge = {frozenset(e.vertices): e.index for e in obj.data.edges}
    twin = {e.index: edge.get(frozenset(image[v] for v in e.vertices)) for e in obj.data.edges}
    cut = seams(obj)
    same = sum(twin[i] in cut for i in cut)
    check("same seams left and right", ok and cut and same == len(cut), f"{same} of {len(cut)} have a mirror image")

    # copies of a part are laid out alike
    reset()
    bpy.ops.mesh.primitive_monkey_add()
    obj = bpy.context.active_object
    modify(obj, 'ARRAY', count=3, relative_offset_displace=(1.5, 0, 0))
    ok, r = unwrap(obj, 'ORGANIC')
    count = len(obj.data.polygons) // 3
    ids = uvcheck.uv_island_ids(obj)
    sets = [sorted(np.unique(ids[k * count:(k + 1) * count], return_counts=True)[1].tolist()) for k in range(3)]
    check(
        "copies of a part get the same islands",
        ok and sets[0] == sets[1] == sets[2],
        f"{[len(x) for x in sets]} islands",
    )


def test_odd_meshes():
    """Meshes with problems are unwrapped all the same: every face gets UVs inside the texture and nothing else
    changes."""
    def fin(bm):
        """An edge with three faces"""
        bmesh.ops.create_cube(bm, size=1.0)
        bm.faces.new([bm.verts.new(c) for c in ((0.5, 0.5, 0.5), (0.5, -0.5, 0.5), (1.5, 0.0, 1.5))])
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)

    def pinched(bm):
        """Two cones that share their tip"""
        bmesh.ops.create_cone(bm, segments=12, radius1=1.0, radius2=0.0, depth=2.0)
        bmesh.ops.create_cone(
            bm, segments=12, radius1=0.0, radius2=1.0, depth=2.0, matrix=Matrix.Translation((0, 0, 2))
        )
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)

    def flipped(bm):
        """Normals that disagree"""
        bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
        bmesh.ops.reverse_faces(bm, faces=[f for f in bm.faces if f.index % 5 == 0])

    def collapsed(bm):
        """Faces without area, a vertex and an edge without faces"""
        bmesh.ops.create_grid(bm, x_segments=6, y_segments=6, size=1.0)
        bm.verts.ensure_lookup_table()
        for v in bm.verts[:8]:
            v.co = bm.verts[0].co
        bm.edges.new((bm.verts.new((3, 0, 0)), bm.verts.new((3, 1, 0))))
        bm.verts.new((4, 0, 0))

    def doubled(bm):
        """The same cube twice at the same place"""
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.create_cube(bm, size=1.0)

    for make in (fin, pinched, flipped, collapsed, doubled):
        for preset in ('HARD_SURFACE', 'ORGANIC', 'KEEP_SEAMS', 'QUICK'):
            reset()
            bm = bmesh.new()
            make(bm)
            obj = mesh_object(make.__name__, bm)
            shape = [v.co.copy() for v in obj.data.vertices], [tuple(p.vertices) for p in obj.data.polygons]
            t = time.perf_counter()
            ok, r = unwrap(obj, preset)
            t = time.perf_counter() - t
            uv = raw_uvs(obj.data)
            same = shape == ([v.co.copy() for v in obj.data.vertices], [tuple(p.vertices) for p in obj.data.polygons])
            check(f"odd mesh {make.__name__:9s} {preset:12s}", ok and same and np.isfinite(uv).all() and t < 20.0,
                  f"{summary(r)}, {t:.1f} s")
    reset()
    empty = mesh_object("Empty", bmesh.new())
    res = [bpy.ops.uvforge.auto_unwrap('INVOKE_DEFAULT', preset=p) for p in ('HARD_SURFACE', 'ORGANIC', 'QUICK')]
    check("mesh without faces", res == [{'CANCELLED'}] * 3 and not empty.data.uv_layers)
    reset()
    obj = monkey(4)
    t = time.perf_counter()
    ok, r = unwrap(obj, 'ORGANIC')
    t = time.perf_counter() - t
    check(
        "dense mesh",
        ok and r['islands'] < 12 and t < 120,
        f"{len(obj.data.vertices)} vertices, {summary(r)}, {t:.1f} s",
    )


def test_my_seams():
    # a closed shape without seams, badly scaled
    reset()
    bpy.ops.mesh.primitive_cylinder_add()
    obj = bpy.context.active_object
    obj.scale = (5.0, 0.2, 1.0)
    ok, r = unwrap(obj, 'KEEP_SEAMS')
    check("My Seams: a closed shape is opened, no overlap", ok, summary(r))

    # Quick: the user's seams come back exactly as they were
    reset()
    obj = monkey(0)
    for e in obj.data.edges:
        e.use_seam = e.index % 7 == 0
    before = seams(obj)
    ok, r = unwrap(obj, 'QUICK')
    check("Quick: no overlap, seams untouched", ok and seams(obj) == before, summary(r))

    # the Unwrap button never removes a seam the user drew and cuts nothing that lies flat already
    reset()
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20, size=2.0)
    obj = bpy.context.active_object
    for e in obj.data.edges:
        a, b = (obj.data.vertices[i].co for i in e.vertices)
        c = (a + b) * 0.5
        # a tiny square island in the middle
        e.use_seam = (abs(c.x) < 0.11 and abs(abs(c.y) - 0.1) < 0.01) or (
            abs(c.y) < 0.11 and abs(abs(c.x) - 0.1) < 0.01
        )
    user = seams(obj)
    res = bpy.ops.uvforge.unwrap('INVOKE_DEFAULT')
    check("Unwrap keeps every user seam", res == DONE and user and seams(obj) == user, f"{len(user)} seams")

    # Keep My Seams adds to them
    reset()
    obj = monkey()
    user = {e.index for e in obj.data.edges if e.index % 50 == 0}
    for i in user:
        obj.data.edges[i].use_seam = True
    ok, r = unwrap(obj, 'ORGANIC', keep_existing=True)
    check("Keep My Seams: they stay and more are added", ok and user < seams(obj), summary(r))

    # material borders are seams
    reset()
    bpy.ops.mesh.primitive_uv_sphere_add()
    obj = bpy.context.active_object
    for name in "ab":
        obj.data.materials.append(bpy.data.materials.new(name))
    for p in obj.data.polygons:
        p.material_index = int(p.center.x > 0)
    ok, r = unwrap(obj, 'ORGANIC')
    ids = uvcheck.uv_island_ids(obj)
    mixed = {ids[p.index] for p in obj.data.polygons if p.material_index} & {
        ids[p.index] for p in obj.data.polygons if not p.material_index
    }
    check("material borders part islands", ok and not mixed, summary(r))


# ---------------------------------------------------------------------------
# Guides, live seams, viewport
# ---------------------------------------------------------------------------

def guide_field(obj):
    """What the guides of an object say, its regions split"""
    from uv_forge.uv import guides
    from uv_forge.uv.target import Target
    s = Target(obj, obj.data, np.ones(len(obj.data.polygons), bool)).surface
    field = guides.Field(s, obj)
    field.divide(character.visible(obj)[s.vi], [], (0.0, -1.0, 0.0))
    return field


def pieces(s, on):
    """Number of connected pieces of the faces ``on`` of a surface"""
    from uv_forge.uv.surface import components
    e = ~s.border & on[s.ef].all(1)
    return len(np.unique(components(s.nf, *s.ef[e].T)[on]))


def add_guide(obj, kind, co, normal=(0.0, 0.0, 1.0), radius=0.0):
    g = obj.uvforge_guides.add()
    g.kind, g.co, g.normal, g.radius = kind, co, normal, radius


def test_guides():
    from uv_forge.uv import guides as gd
    reset()
    obj = character.humanoid()
    bpy.context.scene.uvforge.preset = 'ORGANIC'
    res = bpy.ops.uvforge.guide_auto()
    kinds = [g.kind for g in obj.uvforge_guides]
    check("auto guides: character parts found",
          res == DONE and {'HEAD', 'TORSO', 'BOTTOM', 'ARMS', 'LEGS'} <= set(kinds) and kinds.count('HANDS') == 2
          and kinds.count('FEET') == 2, " ".join(kinds))
    field = guide_field(obj)
    s = field.s
    lab = s.labels(np.zeros(s.ne, bool))
    # the nose is a loose blob without a marker
    big = np.bincount(lab, s.farea)[lab] > 0.01 * s.total
    count = {label: pieces(s, big & (field.region == k)) for k, label in enumerate(field.labels)}
    check("guide regions: connected, one piece per marker",
          (field.region >= 0).all() and all(1 <= n <= kinds.count(k) for k, n in count.items()), str(count))
    ok, r = unwrap(obj, 'ORGANIC')
    ids, where = uvcheck.uv_island_ids(obj), {}
    for g in obj.uvforge_guides:
        where.setdefault(g.kind, set()).add(int(ids[uvcheck.nearest_face(obj, g.co)]))
    shared = [(a, b) for a in where for b in where if a < b and where[a] & where[b]]
    on_face = character.seam_report(obj)['face_front']
    check("unwrap follows the guide regions", ok and not shared and r['coverage'] > 0.4 and on_face < 0.05,
          f"regions sharing an island: {shared or 'none'}, seams on the face {on_face:.3f} m, {summary(r)}")

    # a cartoon head (big nose, mouth groove, hat): its creases pull the borders of regions across the face
    reset()
    obj = character.cartoon("Toon", 0.15)
    character.place_guides(obj, [('HEAD', (0.13, 2.06)), ('TORSO', (0.0, 1.3)), ('ARMS', (0.75, 1.32)),
                                 ('ARMS', (-0.75, 1.32)), ('LEGS', (0.2, 0.45)), ('LEGS', (-0.2, 0.45))])
    ok, r = unwrap(obj, 'ORGANIC')
    face = character.cartoon_face_seams(obj)
    check("Head guide keeps a cartoon face in one piece", ok and face < 0.02, f"{face:.3f} m of seam on the face")

    # face guides alone: the body still gets its parts, marked ears come off
    reset()
    obj = character.cartoon("Toon", 0.3, ears=True)
    add_guide(obj, 'TORSO', (0.0, 0.0, 1.2))
    res = bpy.ops.uvforge.face_auto()
    kinds = {g.kind for g in obj.uvforge_guides}
    ok, r = unwrap(obj, 'ORGANIC')
    face = character.cartoon_face_seams(obj)
    ids = uvcheck.uv_island_ids(obj)
    ears = [int(ids[uvcheck.nearest_face(obj, g.co)]) for g in obj.uvforge_guides if g.kind == 'EARS']
    nose = int(ids[uvcheck.nearest_face(obj, next(g.co for g in obj.uvforge_guides if g.kind == 'NOSE'))])
    check("Auto face guides: markers placed, others kept, face whole",
          res == DONE and {'NOSE', 'EYES', 'CHIN', 'TORSO'} <= kinds and ok and face < 0.02,
          f"markers {sorted(kinds)}, {face:.3f} m of seam on the face, {summary(r)}")
    check("marked ears come off", len(ears) == 2 and len(set(ears + [nose])) == 3, f"ears {ears}, face {nose}")

    # A pose: hands hang beside the thighs, below the crotch
    reset()
    obj = character.humanoid("APose", a_pose=True)
    bpy.ops.uvforge.guide_auto(kind='BODY')
    at = {k: [g.co for g in obj.uvforge_guides if g.kind == k] for k in gd.KIND_IDS}
    check("A pose (hands below the crotch) is found as a figure",
          len(at['HANDS']) == 2 and len(at['ARMS']) == 2 and len(at['FEET']) == 2 and at['HEAD'][0][2] > 1.7
          and all(c[2] < 0.95 for c in at['HANDS']), " ".join(f"{k} {len(v)}" for k, v in at.items() if v))

    # Barely Seen: the underside of a tabletop hands its texels to the rest
    reset()
    obj = shapes.table("Table")
    under = next(p for p in obj.data.polygons if p.normal.z < -0.9 and p.center.z > 0.85)
    add_guide(obj, 'LOW', under.center, under.normal)
    ok, r = unwrap(obj, 'HARD_SURFACE')
    low = uvcheck.density(obj, lambda p: p.normal.z < -0.9 and p.center.z > 0.85)
    top = uvcheck.density(obj, lambda p: p.normal.z > 0.9 and p.center.z > 0.95)
    check("Barely Seen: the underside gets less texture", ok and 0 < low < 0.5 * top,
          f"underside {low / max(top, 1e-9):.2f} x the top's texel density")

    # Keep Clean: a protected patch on the chest gets no seam
    reset()
    obj = character.humanoid()
    character.place_guides(obj, [('CLEAN', (0.0, 1.3))])
    obj.uvforge_guides[0].radius = 0.25
    field = guide_field(obj)
    inner = set(field.s.ei[field.inside('CLEAN')].tolist())
    ok, r = unwrap(obj, 'ORGANIC', hide_seams=False)
    check("Keep Clean area stays seam-free", ok and len(inner) > 20 and not inner & seams(obj),
          f"{len(inner & seams(obj))} seams on {len(inner)} protected edges")

    # Seams Here: a closed shell opens through the marked area
    reset()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16)
    obj = bpy.context.active_object
    add_guide(obj, 'SEAMS', (0.0, -1.0, 0.0), (0.0, -1.0, 0.0), 0.35)
    ok, r = unwrap(obj, 'ORGANIC')
    near = sum(min((obj.data.vertices[v].co - Vector((0, -1, 0))).length for v in obj.data.edges[i].vertices) < 0.35
               for i in seams(obj))
    check("Seams Here pulls the cut into the marked area", ok and near > 0, f"{near} seam edges inside the area")
    res = bpy.ops.uvforge.guide_clear()
    check("clear guides", res == DONE and len(obj.uvforge_guides) == 0)

    reset()
    obj = shapes.workbench("SM_Bench")
    select_only([obj])
    bpy.context.scene.uvforge.preset = 'HARD_SURFACE'
    bpy.ops.uvforge.guide_auto()
    tops = [g for g in obj.uvforge_guides if g.kind == 'CLEAN' and g.normal[2] > 0.9 and abs(g.co[2] - 0.94) < 1e-4]
    check("auto guides (hard surface): bench top marked Keep Clean",
          tops and all(g.normal[2] > -0.5 for g in obj.uvforge_guides), f"{len(obj.uvforge_guides)} guides")


def test_guide_tool():
    """The placement tool without a window: what it draws and says after the guides changed"""
    from uv_forge.uv import guide_ops
    reset()
    obj = character.cartoon("Toon", 0.3, ears=True)
    obj.location, obj.rotation_euler.z, obj.scale = (3, 2, 1), 0.0, (2, 2, 2)
    bpy.context.view_layer.update()
    s = bpy.context.scene.uvforge
    s.preset = 'ORGANIC'
    session = guide_ops.PlaceSession(bpy.context, [obj])
    placed = session.objects[obj.name]
    place, normal, _tri, _d = placed.target.surface.tree.ray_cast(Vector((3, -9, 4.9)), Vector((0, 1, 0)))
    at, up = placed.to_object(place, normal)
    session.push_history()
    guide_ops._add_guide(obj, 'NOSE', at, up)
    placed.mark()
    check("placement: the marker sits where the click went",
          (obj.matrix_world @ obj.uvforge_guides[0].co - place).length < 1e-5 and abs(up.length - 1) < 1e-5)
    guide_ops.apply_auto(bpy.context, obj, 'BODY')
    guide_ops.apply_auto_face(bpy.context, obj)
    texts = []
    for _ in range(40):
        time.sleep(0.05)
        if session.tick(bpy.context):
            texts.append(session.status)
    check("placement: preview shows regions, the face and ears",
          "regions" in session.status and "face kept whole" in session.status and "2 ears cut off" in session.status
          and "Reading which parts are visible..." in texts and len(placed.layers) == 3 and all(placed.layers),
          session.status)
    session.undo()
    check("placement: undo", not len(obj.uvforge_guides))


def test_playback():
    """Notes for the viewport playback: the face, regions, seams by reason and islands follow each other."""
    from uv_forge.ui import overlay_guides
    from uv_forge.uv import pipeline
    from uv_forge.uv.recorder import Recorder
    reset()
    obj = character.cartoon("Toon", 0.3)
    guided = character.humanoid("Guided")
    select_only([guided])
    bpy.ops.uvforge.guide_auto(kind='BODY')
    for o, want in ((obj, ("Face found",)), (guided, ("Regions grow", "Borders between"))):
        notes = Recorder()
        opts = pipeline.make_options(preset='ORGANIC')
        stats = pipeline.auto_unwrap(bpy.context, [o], opts, False, recorder=notes)
        play = overlay_guides.Playback(notes, [o])
        told = [text for _t, text in play.captions]
        shown = {int(e) for edges in notes[o.name].stages.values() for e in edges}
        check(f"playback {o.name}",
              all(any(t.startswith(w) for t in told) for w in want) and told[-1] == f"{stats['islands']} islands"
              and shown == seams(o) and [t for t, _c in play.captions] == sorted(t for t, _c in play.captions)
              and len(play.tracks) >= 3, " | ".join(told))


def test_live_seams():
    """Clearing a seam by hand joins just the two islands beside it, marking it parts them again. Nothing else moves and
    a part whose last seam is cleared keeps its UVs."""
    from uv_forge.uv import live_ops
    reset()
    obj = shapes.table("Live")
    unwrap(obj, 'HARD_SURFACE')
    me = obj.data
    layer = me.uv_layers.active.uv
    layer.foreach_set("vector", 0.7 * raw_uvs(me).ravel())
    ids, before = uvcheck.uv_island_ids(obj), raw_uvs(me)
    polygon = np.repeat(np.arange(len(me.polygons)), [p.loop_total for p in me.polygons])
    sides = {}
    for p in me.polygons:
        for i in p.loop_indices:
            sides.setdefault(me.loops[i].edge_index, []).append(int(ids[p.index]))
    pairs = {}
    for i in seams(obj):
        if len(set(sides[i])) == 2:
            pairs.setdefault(tuple(sorted(sides[i])), []).append(i)
    # the two islands may not close up when joined
    pair, border = min(pairs.items(), key=lambda kv: (len(kv[1]) > 1, kv[0]))

    def edit(edges, clear):
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_mode(type='EDGE')
        bpy.ops.mesh.select_all(action='DESELECT')
        bm = bmesh.from_edit_mesh(me)
        bm.edges.ensure_lookup_table()
        for i in edges:
            bm.edges[i].select = True
        bmesh.update_edit_mesh(me)
        bpy.ops.mesh.mark_seam(clear=clear)
        first = live_ops.update_seams(bpy.context, [obj], selected_only=True)
        again = live_ops.update_seams(bpy.context, [obj])
        bpy.ops.object.mode_set(mode='OBJECT')
        return first, again

    first, again = edit(border, True)
    new, after = uvcheck.uv_island_ids(obj), raw_uvs(me)
    touched = np.isin(ids, pair)
    r = uvcheck.report(obj)
    check("Live Seams: clearing a seam joins just those two islands, nothing else moves",
          first['islands'] == 1 and len(set(new[touched])) == 1 and (after == before)[~touched[polygon]].all()
          and r['pack_overlap'] < 1e-4 and r['in_bounds'] and again['islands'] == 0,
          f"{first['faces']} faces unwrapped again, a second pass found {again['islands']} to do")
    first, again = edit(border, False)
    parted, r = uvcheck.uv_island_ids(obj), uvcheck.report(obj)
    check("Live Seams: marking it again parts them",
          len(set(parted[touched])) == 2 and r['overlap'] < 0.001 and r['in_bounds'] and again['islands'] == 0,
          f"{first['islands']} islands unwrapped again, a second pass found {again['islands']} to do")
    kept = raw_uvs(me)
    part = ids[me.polygons[0].index]
    leg = {v for p in me.polygons if ids[p.index] == part for v in p.vertices}
    while more := {v for p in me.polygons if leg & set(p.vertices) for v in p.vertices} - leg:
        leg |= more
    first, _again = edit([e.index for e in me.edges if set(e.vertices) <= leg], True)
    check("Live Seams: a part without any seam keeps its UVs", first['closed'] == 1 and (raw_uvs(me) == kept).all())


def test_engine():
    """Parts of the seam search that can be checked on their own"""
    from uv_forge.uv import packer
    from uv_forge.uv.flow import cheapest_cut
    rng, wrong = np.random.default_rng(1), 0
    for _ in range(60):
        n = int(rng.integers(4, 9))
        pairs = [(i, j) for i in range(n) for j in range(i) if rng.random() < 0.6]
        price = [float(x) for x in rng.integers(1, 20, len(pairs))]
        side = cheapest_cut(n, pairs, price, 0, n - 1)

        def cost(on):
            return sum(p for (i, j), p in zip(pairs, price) if on[i] != on[j])

        best = min(cost([True, *((k >> b) & 1 == 1 for b in range(n - 2)), False]) for k in range(2 ** (n - 2)))
        wrong += not side[0] or side[-1] or abs(cost(side) - best) > 1e-9
    check("cheapest cut agrees with trying them all", wrong == 0, f"{wrong} of 60 wrong")

    # two quads that share two edges must not be cut along the same diagonal
    from uv_forge.uv.surface import from_mesh
    me = bpy.data.meshes.new("Doublet")
    me.from_pydata([(0, 0, 0), (1, 0, 0.3), (1, 1, 0), (0, 1, 0.3), (0.5, 0.45, 0.3)], [],
                   [(0, 1, 4, 3), (4, 1, 2, 3)])
    tri = from_mesh(me, Matrix()).tri
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1)
    most = np.unique(edges, axis=0, return_counts=True)[1].max()
    check("no edge of the triangles has more than two of them", most == 2, f"{most} at one edge")

    # random stars, discs and boxes: apart by the padding and inside the square in every quality
    def outline(kind):
        n = 24 if kind else 4
        a = np.arange(n) * math.tau / n + 0.3
        r = np.where(np.arange(n) % 2, 1.0, 0.45) if kind == 1 else np.ones(n)
        p = np.stack([np.cos(a), np.sin(a)], 1) * r[:, None] * rng.uniform(0.05, 0.4, 2)
        return np.stack([p, np.roll(p, -1, 0)], 1)

    outlines = [outline(int(k)) for k in rng.integers(0, 3, 30)]
    margin = 8 / 1024
    for effort in ('FAST', 'GOOD', 'BEST'):
        laid = packer.pack(outlines, margin, effort=effort)
        spots = []
        for o, a, t in zip(outlines, laid.angle, laid.shift):
            p, q = np.moveaxis((o @ [[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]] + t) * laid.scale, 1, 0)
            spots.append((p + np.linspace(0, 1, 9)[:, None, None] * (q - p)).reshape(-1, 2))
        gap = min(np.linalg.norm(a[:, None] - b[None], axis=2).min() for i, a in enumerate(spots) for b in spots[:i])
        every = np.concatenate(spots)
        check(f"packer {effort}: padding kept", gap > 0.98 * margin and every.min() > 0 and every.max() < 1,
              f"smallest gap {gap / margin:.2f} x the padding")


# ---------------------------------------------------------------------------
# Collision, export, materials
# ---------------------------------------------------------------------------

def test_collision():
    cases = [
        ("box", lambda: shapes.box("Crate"), 1, 1),
        ("ramp", lambda: shapes.ramp("Ramp"), 1, 1),
        ("L shape", lambda: shapes.l_shape("LWall"), 2, 2),
        ("U shape", lambda: shapes.u_shape("UBlock"), 3, 3),
        ("door wall", lambda: shapes.wall_with_door("DoorWall"), 3, 3),
        ("window wall", lambda: shapes.wall_with_window("WindowWall"), 4, 6),
        ("table", lambda: shapes.table("Table"), 5, 5),
        ("stairs", lambda: shapes.stairs("Stairs"), 2, 12),
        ("torus", lambda: shapes.primitive("torus", "Ring"), 4, 12),
        ("monkey", lambda: shapes.primitive("monkey", "Suzanne"), 2, 12),
        ("plane", lambda: shapes.primitive("plane", "Floor"), 1, 1),
    ]
    for label, make, lo, hi in cases:
        reset()
        obj = make()
        select_only([obj])
        t = time.perf_counter()
        res = bpy.ops.uvforge.generate_collision('INVOKE_DEFAULT')
        dt = time.perf_counter() - t
        hulls = [o for o in bpy.data.objects if o.name.startswith("UCX_" + obj.name + "_")]
        hulls.sort(key=lambda o: o.name)
        dg = bpy.context.evaluated_depsgraph_get()
        V = colcheck.world_verts(obj, dg)
        diag = float(np.linalg.norm(V.max(0) - V.min(0)))
        cov, worst = colcheck.coverage(obj, hulls, 0.01 * diag + 1e-4)
        convex = all(colcheck.is_convex(h) for h in hulls)
        names = all(h.name == f"UCX_{obj.name}_{i:02d}" for i, h in enumerate(hulls))
        parented = all(h.parent == obj for h in hulls)
        maxv = max((len(h.data.vertices) for h in hulls), default=0)
        ok = (res == {'FINISHED'} and lo <= len(hulls) <= hi and convex and names and parented
              and cov > 0.97 and maxv <= 32)
        check(f"UCX {label:11s}", ok,
              f"{len(hulls)} hulls, cover {cov * 100:.1f}%, worst {worst / diag * 100:.2f}%, {dt:.2f}s")

    # slopes: every face plane of a ramp must be a UCX plane (also rotated/scaled)
    reset()
    obj = shapes.ramp("Ramp")
    obj.rotation_euler = (0.3, 0.2, 0.5)
    obj.scale = (2.0, 1.0, 0.7)
    obj.location = (3, -2, 1)
    select_only([obj])
    bpy.context.view_layer.update()
    bpy.ops.uvforge.generate_collision('INVOKE_DEFAULT')
    hulls = [o for o in bpy.data.objects if o.name.startswith("UCX_Ramp_")]
    M3 = np.array(obj.matrix_world)[:3, :3]
    nmat = np.linalg.inv(M3).T
    planes_ok = True
    for p in obj.data.polygons:
        n = nmat @ np.array(p.normal)
        n /= np.linalg.norm(n)
        planes_ok &= colcheck.has_plane(hulls, n, 0.05)
    check("UCX slope exact on rotated + non-uniform scaled ramp", planes_ok and len(hulls) == 1)

    # stairs as one ramp hull
    reset()
    obj = shapes.stairs("Stairs")
    select_only([obj])
    bpy.ops.uvforge.generate_collision('INVOKE_DEFAULT', mode='SINGLE')
    hulls = [o for o in bpy.data.objects if o.name.startswith("UCX_Stairs_")]
    check("stairs -> single ramp hull", len(hulls) == 1 and colcheck.is_convex(hulls[0]))

    # regenerate replaces, delete/select operators
    bpy.ops.uvforge.generate_collision('INVOKE_DEFAULT', mode='AUTO')
    n_auto = len([o for o in bpy.data.objects if o.name.startswith("UCX_Stairs_")])
    names = sorted(o.name for o in bpy.data.objects if o.name.startswith("UCX_Stairs_"))
    check("regenerate replaces old hulls", names == [f"UCX_Stairs_{i:02d}" for i in range(n_auto)], f"{n_auto} hulls")
    select_only([obj])
    bpy.ops.uvforge.select_collision('INVOKE_DEFAULT')
    check("select UCX", all(o.name.startswith("UCX_") for o in bpy.context.selected_objects)
          and len(bpy.context.selected_objects) == n_auto)
    select_only([obj])
    bpy.ops.uvforge.delete_collision('INVOKE_DEFAULT')
    check("delete UCX", not any(o.name.startswith("UCX_Stairs") for o in bpy.data.objects))

    # modes
    for mode in ('BOX', 'PARTS'):
        reset()
        obj = shapes.table("Table")
        select_only([obj])
        bpy.ops.uvforge.generate_collision('INVOKE_DEFAULT', mode=mode)
        hulls = [o for o in bpy.data.objects if o.name.startswith("UCX_Table_")]
        want = 1 if mode == 'BOX' else 5
        check(f"UCX mode {mode}", len(hulls) == want and all(colcheck.is_convex(h) for h in hulls),
              f"{len(hulls)} hulls")

    # modifiers are respected (array of 3 crates -> covered)
    reset()
    obj = shapes.box("Crates", (1, 1, 1))
    arr = obj.modifiers.new("arr", 'ARRAY')
    arr.count = 3
    arr.relative_offset_displace = (2.0, 0, 0)
    select_only([obj])
    bpy.ops.uvforge.generate_collision('INVOKE_DEFAULT')
    hulls = [o for o in bpy.data.objects if o.name.startswith("UCX_Crates_")]
    cov, _w = colcheck.coverage(obj, hulls, 1e-3)
    check("UCX uses modifiers (array)", len(hulls) == 3 and cov > 0.999, f"{len(hulls)} hulls")

    # edit mode entry point
    reset()
    obj = shapes.l_shape("LWall")
    select_only([obj])
    bpy.ops.object.mode_set(mode='EDIT')
    res = bpy.ops.uvforge.generate_collision('INVOKE_DEFAULT')
    check("UCX from edit mode returns to edit mode", res == {'FINISHED'} and bpy.context.mode == 'EDIT_MESH')
    bpy.ops.object.mode_set(mode='OBJECT')


def test_export():
    reset()
    a = shapes.l_shape("SM_Wall")
    a.location = (5, 3, 0)
    b = shapes.box("SM_Crate")
    select_only([a, b])
    bpy.ops.uvforge.generate_collision('INVOKE_DEFAULT')
    select_only([a, b])
    out = tempfile.mkdtemp(prefix="uvforge_")
    s = bpy.context.scene.uvforge
    s.export_dir = out
    s.export_mode = 'PER_OBJECT'
    loc_before = a.matrix_world.translation.copy()
    res = bpy.ops.uvforge.export_ue()
    files = sorted(os.listdir(out))
    data = open(os.path.join(out, "SM_Wall.fbx"), "rb").read() if "SM_Wall.fbx" in files else b""
    check("export: one FBX per object", res == {'FINISHED'} and files == ["SM_Crate.fbx", "SM_Wall.fbx"], str(files))
    check("export: UCX inside the FBX", b"UCX_SM_Wall_00" in data and b"UCX_SM_Wall_01" in data)
    check("export: object moved back after export", (a.matrix_world.translation - loc_before).length < 1e-6)


def _render(path, res=128, samples=8):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    sc.cycles.device = 'CPU'
    sc.render.resolution_x = sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = 'Standard'
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path)
    px = np.array(img.pixels[:], dtype=np.float32).reshape(res, res, 4)
    bpy.data.images.remove(img)
    return px[..., :3]


def _pixels(img):
    px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(-1, 4)


def test_materials():
    """Combine Materials: the look is kept, slots split sensibly, nothing of
    the user's is lost or changed."""
    import matscene
    from uv_forge.utils import originals
    out = tempfile.mkdtemp(prefix="uvforge_mat_")

    def setup(**kw):
        reset()
        s = bpy.context.scene.uvforge
        s.atlas_size = '512'
        s.texture_folder = os.path.join(out, "tex") + os.sep
        for key, value in kw.items():
            setattr(s, key, value)
        return s

    # 9 materials (image, procedural, metal, glass, glow, cut-out, bump,
    # node group, mix shader) -> 1, and it still looks the same
    setup(atlas_slots='1')
    obj = matscene.build("SM_Props")
    matscene.stage(obj)
    before = _render(os.path.join(out, "a.png"))
    bpy.context.scene.cycles.seed = 3
    noise = float(np.abs(before - _render(os.path.join(out, "a2.png"))).mean())
    bpy.context.scene.cycles.seed = 0
    n_groups = len(bpy.data.node_groups)
    select_only([obj])
    t0 = time.perf_counter()
    res = bpy.ops.uvforge.combine_materials()
    dt = time.perf_counter() - t0
    after = _render(os.path.join(out, "b.png"))
    diff = float(np.abs(before - after).mean())
    slots = [sl.material.name for sl in obj.material_slots]
    maps = sorted(img.name for img in bpy.data.images if img.name.startswith("T_Props_"))
    check("materials: 9 -> 1, the object looks the same",
          res == {'FINISHED'} and slots == ["M_Props"] and diff < max(0.01, 3.0 * noise),
          f"render diff {diff:.4f} (noise {noise:.4f}), {dt:.1f}s")
    check("materials: Base Color / ORM / Normal / Emissive saved",
          maps == ["T_Props_BC", "T_Props_E", "T_Props_N", "T_Props_ORM"] and
          all(os.path.exists(bpy.path.abspath(bpy.data.images[m].filepath_raw)) for m in maps), str(maps))
    tmp = [d.name for coll in (bpy.data.materials, bpy.data.images, bpy.data.node_groups)
           for d in coll if d.name.startswith("UVF_tmp")]
    grp = bpy.data.node_groups["PBR Group"]
    check("materials: originals untouched, nothing temporary left",
          not tmp and len(bpy.data.node_groups) == n_groups and len(grp.interface.items_tree) == 2 and
          bpy.data.materials["Wood"].users > 0 and any(o.name == "SM_Props_original" for o in bpy.data.objects),
          str(tmp))
    r = uvcheck.report(obj)
    check("materials: atlas UVs inside 0-1, islands apart", r['pack_overlap'] < 0.001 and r['in_bounds'],
          f"overlap {r['pack_overlap'] * 100:.3f}%, {r['coverage'] * 100:.0f}% coverage")

    # 3 slots: glass and the cut-out leaf get their own, see-through materials
    setup(atlas_slots='3')
    obj = matscene.build("SM_Props")
    select_only([obj])
    res = bpy.ops.uvforge.combine_materials()
    mats = [sl.material for sl in obj.material_slots]
    blended = [m for m in mats if any(n.type == 'TEX_IMAGE' and n.outputs['Alpha'].is_linked
                                      for n in m.node_tree.nodes)]
    check("materials: 3 slots, glass and cut-out apart", res == {'FINISHED'} and len(mats) == 3 and len(blended) == 2,
          f"{[m.name for m in mats]}, {len(blended)} with opacity")

    # shared atlas for two objects
    setup(atlas_mode='SHARED')
    a = matscene.build("A")
    bpy.ops.mesh.primitive_cube_add(location=(6, 0, 0))
    b = bpy.context.active_object
    b.data.materials.append(bpy.data.materials["Gold"])
    select_only([a, b])
    res = bpy.ops.uvforge.combine_materials()
    check("materials: shared atlas for two objects",
          res == {'FINISHED'} and [s.material for s in a.material_slots] == [s.material for s in b.material_slots]
          and len(a.material_slots) == 1)

    # no UVs and no materials at all
    setup()
    bpy.ops.mesh.primitive_monkey_add()
    o = bpy.context.active_object
    while len(o.data.uv_layers):
        o.data.uv_layers.remove(o.data.uv_layers[0])
    select_only([o])
    res = bpy.ops.uvforge.combine_materials()
    r = uvcheck.report(o)
    check("materials: object without UVs or materials", res == {'FINISHED'} and len(o.data.uv_layers) == 1
          and len(o.material_slots) == 1 and r['pack_overlap'] < 0.001 and r['in_bounds'])

    # other UV channels (lightmap) stay as they were
    setup()
    obj = matscene.build("SM_Lm")
    lm = obj.data.uv_layers.new(name="Lightmap")
    lm_name = lm.name
    want = np.random.default_rng(1).random(len(obj.data.loops) * 2).astype(np.float32)
    obj.data.uv_layers[lm_name].data.foreach_set("uv", want)
    obj.data.uv_layers.active = obj.data.uv_layers["UVMap"]
    obj.data.uv_layers["UVMap"].active_render = True
    select_only([obj])
    bpy.ops.uvforge.combine_materials()
    got = np.empty_like(want)
    obj.data.uv_layers[lm_name].data.foreach_get("uv", got)
    check("materials: lightmap UV channel kept", [l.name for l in obj.data.uv_layers] == ["UVMap", lm_name]
          and np.allclose(got, want))

    # combining again keeps the names (Unreal re-imports the same files);
    # Restore Original brings the untouched object back
    setup(keep_original=False)
    obj = matscene.build("SM_Crate")
    select_only([obj])
    bpy.ops.uvforge.combine_materials()
    select_only([obj])
    bpy.ops.uvforge.combine_materials()
    names = sorted(i.name for i in bpy.data.images if i.name.startswith("T_Crate"))
    check("materials: combining again keeps the names",
          obj.material_slots[0].material.name == "M_Crate" and names == ["T_Crate_BC", "T_Crate_E", "T_Crate_N",
                                                                        "T_Crate_ORM"], str(names))
    setup()
    obj = matscene.build("SM_Kit")
    select_only([obj])
    bpy.ops.uvforge.combine_materials()
    select_only([bpy.data.objects["SM_Kit"]])
    res = bpy.ops.uvforge.restore_original()
    o = bpy.data.objects.get("SM_Kit")
    check("materials: Restore Original", res == {'FINISHED'} and o is not None and len(o.material_slots) == 9
          and originals.COLLECTION not in bpy.data.collections)
    select_only([o])
    bpy.ops.uvforge.combine_materials()
    o = bpy.data.objects.get("SM_Kit")
    names = sorted(i.name for i in bpy.data.images if i.name.startswith("T_Kit"))
    check("materials: combine after Restore Original reuses the names",
          o.material_slots[0].material.name == "M_Kit" and names == ["T_Kit_BC", "T_Kit_E", "T_Kit_N", "T_Kit_ORM"],
          str(names))

    # an unsaved file: textures are packed into the .blend
    setup()
    s = bpy.context.scene.uvforge
    s.texture_folder = "//textures/"
    obj = matscene.build("SM_Pk")
    select_only([obj])
    bpy.ops.uvforge.combine_materials()
    imgs = [i for i in bpy.data.images if i.name.startswith("T_Pk")]
    check("materials: unsaved file packs the textures", imgs and all(i.packed_file is not None for i in imgs))

    # DirectX normal maps are OpenGL ones with green flipped
    greens = {}
    for fmt in ('OPENGL', 'DIRECTX'):
        setup(normal_format=fmt)
        bpy.ops.mesh.primitive_plane_add(size=2)
        plane = bpy.context.active_object
        plane.data.materials.append(matscene.materials()["Bumpy"])
        select_only([plane])
        bpy.ops.uvforge.combine_materials()
        img = next(i for i in bpy.data.images if i.name.endswith("_N"))
        greens[fmt] = _pixels(img)[:, 1]
    g_gl, g_dx = greens['OPENGL'], greens['DIRECTX']
    detail = np.abs(g_gl - 0.5) > 0.05
    err = float(np.abs(g_gl + g_dx - 1.0)[detail].mean()) if detail.any() else 1.0
    check("materials: DirectX normal = OpenGL with green flipped", detail.mean() > 0.2 and err < 0.02,
          f"{detail.mean() * 100:.0f}% detailed texels, error {err:.4f}")


# ---------------------------------------------------------------------------
# Remesh
# ---------------------------------------------------------------------------


def remesh(obj, quads=1500, **settings):
    """The Remesh button. Returns what it did to the object"""
    select_only([obj])
    if "remesh_mode" not in settings:
        settings.update(remesh_mode='COUNT', remesh_quads=quads)
    settings.setdefault("remesh_small", False)
    return bpy.ops.uvforge.remesh('INVOKE_DEFAULT', **settings)


def points(obj, world=False):
    co = np.array([v.co for v in obj.data.vertices]).reshape(-1, 3)
    if world:
        m = np.array(obj.matrix_world)
        co = co @ m[:3, :3].T + m[:3, 3]
    return co


def quads_of(obj):
    """(share of quads, open rims, edges with more than two faces, edges two faces run along the same way)"""
    from uv_forge.uv.surface import components
    me = obj.data
    lv = np.array([v for p in me.polygons for v in p.vertices])
    nxt = np.array([v for p in me.polygons for v in (*p.vertices[1:], p.vertices[0])])
    n = len(me.vertices)
    keys, count = np.unique(np.minimum(lv, nxt) * n + np.maximum(lv, nxt), return_counts=True)
    ways = np.unique(lv * n + nxt, return_counts=True)[1]
    a, b = keys[count == 1] // n, keys[count == 1] % n
    return (np.mean([len(p.vertices) == 4 for p in me.polygons]), len(np.unique(components(n, a, b)[a])),
            int((count > 2).sum()), int((ways > 1).sum()))


def doublets(obj):
    """Points inside that only two quads share"""
    me = obj.data
    edges = np.array([k for p in me.polygons for k in p.edge_keys])
    keys, count = np.unique(edges, axis=0, return_counts=True)
    rim = np.isin(np.arange(len(me.vertices)), keys[count == 1])
    return int((~rim & (np.bincount([v for p in me.polygons for v in p.vertices]) == 2)).sum())


def edge_lengths(obj):
    a, b = points(obj)[np.array([e.vertices for e in obj.data.edges])].transpose(1, 0, 2)
    return np.linalg.norm(a - b, axis=1)


def area_of(obj):
    """Area of the triangles, a bent face counts as it is drawn"""
    obj.data.calc_loop_triangles()
    return sum(t.area for t in obj.data.loop_triangles)


def tree_of(obj, world=False):
    m = np.array(obj.matrix_world) if world else np.eye(4)
    co = points(obj) @ m[:3, :3].T + m[:3, 3]
    return BVHTree.FromPolygons(co.tolist(), [tuple(p.vertices) for p in obj.data.polygons])


def gap(a, tree):
    """Largest distance of points to a surface"""
    return max(tree.find_nearest(p)[3] for p in a.tolist())


def original(obj):
    from uv_forge.utils import originals
    return originals.of(obj)[-1]


def test_remesh():
    """Quads only, as many as wanted, with the edges, holes and symmetry of the original."""
    for kind, size in (("cube", 2.0), ("cylinder", 2.0), ("torus", 1.25), ("monkey", 1.4)):
        for wanted in (400, 1200, 3000):
            reset()
            obj = {"monkey": monkey, "cube": lambda: shapes.box("cube")}.get(
                kind, lambda: shapes.primitive(kind, kind)
            )()
            t = time.perf_counter()
            res = remesh(obj, wanted)
            t = time.perf_counter() - t
            pure, rim, fins, turned = quads_of(obj)
            old = original(obj)
            off = max(gap(points(obj), tree_of(old)), gap(points(old), tree_of(obj))) / size
            n = len(obj.data.polygons)
            length = edge_lengths(obj)
            short = length.min() / np.median(length)
            check(f"remesh {kind} to {wanted}", res == DONE and pure == 1 and not fins + turned and
                  rim == quads_of(old)[1] and 0.8 < n / wanted < 1.25 and off < 0.12 and short > 0.02 and t < 15,
                  f"{n} quads, {rim} open rims, {off:.3f} off the shape, shortest edge {short:.2f}, {t:.1f} s")

    for name, make in (
        ("L", shapes.l_shape),
        ("stairs", shapes.stairs),
        ("door", shapes.wall_with_door),
        ("window", shapes.wall_with_window),
        ("bench", shapes.workbench),
        ("table", shapes.table),
    ):
        reset()
        obj = make(name)
        for mod in obj.modifiers[:]:
            bpy.ops.object.modifier_apply(modifier=mod.name)
        remesh(obj, 1500)
        old = original(obj)
        pure, rim, fins, turned = quads_of(obj)
        co, was = points(obj), points(old)
        tree = KDTree(len(co))
        for i, p in enumerate(co):
            tree.insert(p, i)
        tree.balance()
        # corners of the original: vertices where creases of three directions meet
        far = max((tree.find(p)[2] for p in was[_corners(old)].tolist()), default=0.0)
        off = max(gap(co, tree_of(old)), gap(was, tree_of(obj)))
        sharp = sum(e.use_edge_sharp for e in obj.data.edges)
        check(f"remesh keeps the edges of {name}", pure == 1 and not fins + turned and far < 1e-4 and off < 1e-3,
              f"{len(co)} points, corners {far:.5f} off, shape {off:.5f} off, {sharp} sharp edges")

    reset()
    obj = monkey()
    remesh(obj, 2000)
    co = points(obj)
    tree = KDTree(len(co))
    for i, p in enumerate(co):
        tree.insert(p, i)
    tree.balance()
    off = max(tree.find(p)[2] for p in (co * (-1, 1, 1)).tolist())
    check("remesh is symmetric when the shape is", off < 1e-5, f"{off:.7f} off")
    reset()
    obj = monkey()
    remesh(obj, 2000, remesh_symmetry='NONE')
    check("remesh without symmetry", quads_of(obj)[0] == 1)

    reset()
    obj = _uneven(character.bust())
    remesh(obj, remesh_mode='AUTO')
    old, co = original(obj), points(obj)
    side = [int((co[:, 0] > 2e-3).sum()), int((co[:, 0] < -2e-3).sum())]
    off = max(gap(co, tree_of(old)), gap(points(old), tree_of(obj)))
    pure, rim, fins, turned = quads_of(obj)
    check("remesh lays a nearly symmetric shape out alike on both sides", side[0] == side[1] and off < 0.03 and
          pure == 1 and rim == 1 and not fins + turned + doublets(obj),
          f"{side} points, {off:.4f} off the shape, {doublets(obj)} points with two quads only")

    reset()
    obj = shapes.box("Box")
    remesh(obj, remesh_mode='SIZE', remesh_size=0.1)
    length = np.median(edge_lengths(obj))
    check("remesh to an edge length", 0.09 < length < 0.11, f"{length:.3f} m for 0.1 m")

    spread = []
    for adapt in (0.0, 1.0):
        reset()
        obj = monkey()
        remesh(obj, 3000, remesh_adapt=adapt)
        area = np.sort([p.area for p in obj.data.polygons])
        spread.append(area[int(0.95 * len(area))] / area[int(0.05 * len(area))])
    check(
        "remesh follows the detail",
        spread[1] > 1.5 * spread[0],
        f"large to small quads {spread[0]:.1f} -> {spread[1]:.1f}",
    )


def _corners(obj):
    """Vertices where at least three creases meet"""
    me = obj.data
    faces = {}
    for p in me.polygons:
        for a, b in p.edge_keys:
            faces.setdefault((a, b), []).append(p.normal.copy())
    count = np.zeros(len(me.vertices), int)
    for key, n in faces.items():
        if len(n) == 2 and n[0].angle(n[1], 0) > math.radians(45):
            count[list(key)] += 1
    return np.flatnonzero(count >= 3)


def test_remesh_data():
    """Everything the old mesh carried is on the new one."""
    # materials, colors, weights and an attribute that follow the place on a tube
    reset()
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.5, depth=4)
    obj = bpy.context.active_object
    modify(obj, 'TRIANGULATE')
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.subdivide(number_cuts=3)
    bpy.ops.object.mode_set(mode='OBJECT')
    me = obj.data
    for name in ("Red", "Blue"):
        me.materials.append(bpy.data.materials.new(name))
    for p in me.polygons:
        p.material_index = int(p.center.z > 0)
        p.use_smooth = True
    up, down = obj.vertex_groups.new(name="Up"), obj.vertex_groups.new(name="Down")
    for v in me.vertices:
        x = v.co.z / 4 + 0.5
        up.add([v.index], x, 'REPLACE')
        down.add([v.index], 1 - x, 'REPLACE')
    me.attributes.new("heat", 'FLOAT', 'POINT')
    me.color_attributes.new("Paint", 'FLOAT_COLOR', 'CORNER')
    # adding a layer moves the others in memory, so they are looked up once all exist
    me.attributes["heat"].data.foreach_set("value", [10 * v.co.x for v in me.vertices])
    for p in me.polygons:
        for i in p.loop_indices:
            me.color_attributes["Paint"].data[i].color = (1, 0, 0, 1) if p.center.z > 0 else (0, 0, 1, 1)
    areas = [sum(p.area for p in me.polygons if p.material_index == k) for k in (0, 1)]
    res = remesh(obj, 1200)
    me = obj.data
    got = [sum(p.area for p in me.polygons if p.material_index == k) for k in (0, 1)]
    line = [abs(me.vertices[v].co.z) for e in me.edges for v in e.vertices
            if len({p.material_index for p in me.polygons if set(e.vertices) <= set(p.vertices)}) == 2] \
        if len(me.edges) < 4000 else [0.0]
    check(
        "remesh: materials meet along the same line",
        res == DONE
        and [m.name for m in me.materials] == ["Red", "Blue"]
        and np.allclose(got, areas, rtol=0.02)
        and max(line) < 1e-4,
        f"areas {np.round(got, 2)} of {np.round(areas, 2)}",
    )
    err = max(abs(v.groups[0].weight - (v.co.z / 4 + 0.5 if v.groups[0].group == 0 else 0.5 - v.co.z / 4))
              if v.groups else 1.0 for v in me.vertices)
    check(
        "remesh: vertex groups",
        [g.name for g in obj.vertex_groups] == ["Up", "Down"] and err < 0.02,
        f"error {err:.4f}",
    )
    err = max(abs(a.value - 10 * v.co.x) for a, v in zip(me.attributes["heat"].data, me.vertices))
    check("remesh: attributes of the user", err < 0.2, f"error {err:.3f} of 5")
    paint = me.color_attributes["Paint"]
    wrong = sum(abs(paint.data[i].color[0] - (p.center.z > 0)) > 0.01 for p in me.polygons for i in p.loop_indices)
    check("remesh: colors stay on their side", paint.domain == 'CORNER' and wrong == 0, f"{wrong} corners differ")
    check("remesh: shading", all(p.use_smooth for p in me.polygons))

    # shape keys with a driver
    reset()
    obj = monkey()
    obj.shape_key_add(name="Basis")
    key = obj.shape_key_add(name="Tall")
    for i, v in enumerate(obj.data.vertices):
        key.data[i].co = (v.co.x, v.co.y, 2 * v.co.z)
    key.value = 0.25
    drive = key.driver_add("value").driver
    drive.expression = "0.5"
    remesh(obj, 1500)
    keys = obj.data.shape_keys
    err = max(abs(k.co.z - 2 * v.co.z) for k, v in zip(keys.key_blocks["Tall"].data, obj.data.vertices)) if keys else 9
    check(
        "remesh: shape keys and drivers",
        keys
        and [k.name for k in keys.key_blocks] == ["Basis", "Tall"]
        and err < 0.08
        and len(keys.animation_data.drivers) == 1
        and keys.animation_data.drivers[0].driver.expression == "0.5",
        f"error {err:.3f}",
    )

    # modifiers: those that give the shape go into it, the armature stays
    reset()
    bpy.ops.object.armature_add()
    rig = bpy.context.active_object
    obj = shapes.box("Half", (1, 1, 1))
    for kind in ('MIRROR', 'SUBSURF', 'ARMATURE'):
        mod = obj.modifiers.new(kind.title(), kind)
        if kind == 'ARMATURE':
            mod.object = rig
        elif kind == 'MIRROR':
            mod.merge_threshold = 0.01
        else:
            mod.levels = 2
    group = obj.vertex_groups.new(name="Bone")
    group.add(list(range(8)), 1.0, 'REPLACE')
    remesh(obj, 800)
    co = points(obj)
    old = original(obj)
    weights = [v.groups[0].weight if len(v.groups) else 0 for v in obj.data.vertices]
    check(
        "remesh: modifiers go into the shape",
        [m.type for m in obj.modifiers] == ['ARMATURE']
        and [m.type for m in old.modifiers] == ['MIRROR', 'SUBSURF', 'ARMATURE']
        and np.ptp(co[:, 0]) > 1.5
        and quads_of(obj)[0] == 1
        and len(co) > 500
        and min(weights) > 0.99,
        f"{len(co)} points, width {np.ptp(co[:, 0]):.2f}",
    )
    reset()
    obj = shapes.box("Plain", (1, 1, 1))
    obj.modifiers.new("Subdivision", 'SUBSURF').levels = 2
    remesh(obj, 600, remesh_modifiers=False)
    check("remesh: without modifiers", len(obj.modifiers) == 1 and np.isclose(np.ptp(points(obj)[:, 0]), 1.0))

    # scaled objects get square quads in the scene
    reset()
    obj = shapes.box("Long")
    obj.scale = (4, 1, 1)
    bpy.context.view_layer.update()
    remesh(obj, 1200)
    co = points(obj, world=True)
    q = co[[tuple(p.vertices) for p in obj.data.polygons]]
    ratio = np.linalg.norm(q[:, 1] - q[:, 0], axis=1) / np.linalg.norm(q[:, 2] - q[:, 1], axis=1)
    worst = np.maximum(ratio, 1 / ratio).max()
    check("remesh: quads are square on a stretched object", worst < 1.3 and tuple(obj.scale) == (4, 1, 1),
          f"worst {worst:.2f}")


def test_remesh_again():
    """Another try starts from the original, which can be brought back; modes and several objects."""
    from uv_forge.utils import originals
    reset()
    obj = monkey()
    was = points(obj)
    faces = len(obj.data.polygons)
    remesh(obj, 200)
    remesh(obj, 4000)
    old = original(obj)
    off = gap(points(obj), tree_of(old))
    check("remesh again starts from the original", len(originals.of(obj)) == 1 and off < 0.04 and
          np.array_equal(points(old), was), f"{len(originals.of(obj))} original, {off:.4f} off it")
    obj.data.vertices[0].co.x += 0.1
    remesh(obj, 1000)
    check("remesh of a changed result starts from the result", len(originals.of(obj)) == 2)
    for _ in range(2):
        select_only([next(o for o in bpy.context.view_layer.objects if o.type == 'MESH')])
        res = bpy.ops.uvforge.restore_original()
    obj = bpy.context.active_object
    check("Restore Original after Remesh", res == DONE and len(obj.data.polygons) == faces and
          np.array_equal(points(obj), was) and originals.COLLECTION not in bpy.data.collections)

    reset()
    obj = monkey(0)
    remesh(obj, 500, keep_original=False)
    check("remesh without keeping the original", len(bpy.data.objects) == 1 and len(bpy.data.meshes) == 1)

    reset()
    obj = monkey(0)
    twin = obj.copy()
    twin.location.x = 3
    bpy.context.scene.collection.objects.link(twin)
    remesh(obj, 500)
    check("remesh: copies that share the mesh follow", twin.data == obj.data and quads_of(twin)[0] == 1)

    for mode in ('EDIT', 'SCULPT'):
        reset()
        obj = monkey(0)
        bpy.ops.object.mode_set(mode=mode)
        res = bpy.ops.uvforge.remesh('INVOKE_DEFAULT', remesh_quads=600)
        now = obj.mode
        bpy.ops.object.mode_set(mode='OBJECT')
        check(f"remesh in {mode.title()} Mode", res == DONE and now == mode and quads_of(obj)[0] == 1)

    reset()
    a, b = shapes.box("A"), shapes.primitive("torus", "B")
    b.location.x = 5
    select_only([a, b])
    res = bpy.ops.uvforge.remesh('INVOKE_DEFAULT', remesh_quads=600, remesh_unwrap=True)
    reports = [uvcheck.report(o) for o in (a, b)]
    check("remesh and unwrap several objects", res == DONE and all(quads_of(o)[0] == 1 for o in (a, b)) and
          all(r['overlap'] < 0.001 and r['in_bounds'] for r in reports), summary(reports[0]))


def test_remesh_odd():
    """Meshes with problems: no crash, no holes that were not there, the same shape."""
    def loose(bm):
        """A cube whose faces are not joined, a lone edge and a lone vertex"""
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.split_edges(bm, edges=bm.edges)
        bm.edges.new((bm.verts.new((3, 0, 0)), bm.verts.new((3, 1, 0))))
        bm.verts.new((4, 0, 0))

    def fin(bm):
        """An edge with three faces"""
        bmesh.ops.create_cube(bm, size=1.0)
        bm.faces.new([bm.verts.new(c) for c in ((0.5, 0.5, 0.5), (0.5, -0.5, 0.5), (1.5, 0.0, 1.5))])
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)

    def flipped(bm):
        """Normals that disagree"""
        bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
        bmesh.ops.reverse_faces(bm, faces=[f for f in bm.faces if f.index % 5 == 0])

    def collapsed(bm):
        """Faces without area"""
        bmesh.ops.create_grid(bm, x_segments=6, y_segments=6, size=1.0)
        bm.verts.ensure_lookup_table()
        for v in bm.verts[:7]:
            v.co = bm.verts[0].co

    def triangle(bm):
        bm.faces.new([bm.verts.new(c) for c in ((0, 0, 0), (1, 0, 0), (0, 1, 0))])

    def ngon(bm):
        bmesh.ops.create_circle(bm, cap_ends=True, segments=24, radius=1.0)

    def crossing(bm):
        """Two cubes that go through each other"""
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.4, 0.3, 0.2)))

    def needles(bm):
        """Long thin triangles"""
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=200, radius1=1.0, radius2=0.0, depth=0.5)

    def doubled(bm):
        """Loose faces, each of them twice in the same place. One of them goes"""
        for _ in range(2):
            bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.split_edges(bm, edges=bm.edges)

    def sheet(bm):
        """The two sides of a cloth in the same place"""
        bmesh.ops.create_grid(bm, x_segments=12, y_segments=12, size=1.0)
        back = bmesh.ops.duplicate(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:])["geom"]
        bmesh.ops.reverse_faces(bm, faces=[f for f in back if isinstance(f, bmesh.types.BMFace)])

    def spike(bm):
        """One point pulled far away"""
        bmesh.ops.create_grid(bm, x_segments=6, y_segments=6, size=1.0)
        bm.verts.ensure_lookup_table()
        bm.verts[24].co.z = 30.0

    def cracked(bm):
        """A dense ball with every edge sharp whose sides are not quite alike"""
        bmesh.ops.create_icosphere(bm, subdivisions=6, radius=1.0)
        for e in bm.edges:
            e.smooth = False
        for v in bm.verts:
            v.co *= 1.012 if v.co.x > 0 else 1.0

    def speck(bm):
        """A cube and a face whose points lie in one line"""
        bmesh.ops.create_cube(bm, size=1.0)
        bm.faces.new([bm.verts.new((2 + x, 0, 0)) for x in (0.0, 0.1, 0.2)])

    for make in (loose, fin, flipped, collapsed, triangle, ngon, crossing, needles, doubled, sheet, spike, cracked, speck):
        for scale, away in ((1.0, 0.0), (1e-4, 0.0), (1e4, 1e6)):
            reset()
            bm = bmesh.new()
            make(bm)
            bmesh.ops.transform(bm, matrix=Matrix.Translation((away, 0, 0)) @ Matrix.Scale(scale, 4), verts=bm.verts)
            obj = mesh_object(make.__name__, bm)
            area = area_of(obj)
            t = time.perf_counter()
            res = remesh(obj, 500)
            t = time.perf_counter() - t
            now = area_of(obj) * (2 if make is doubled else 1)
            pure, _rim, fins, _turned = quads_of(obj)
            check(
                f"remesh odd mesh {make.__name__} x{scale:g}",
                res == DONE and abs(now / area - 1) < 0.12 and pure > 0.9 and not fins and t < 15,
                f"{len(obj.data.polygons)} faces, {pure:.0%} quads, area x{now / area:.3f}, {t:.1f} s",
            )
    from uv_forge.remesh import pipeline
    dense = pipeline.DENSE
    for name, pipeline.DENSE in ("", dense), ("dense ", 200):
        reset()
        bm = bmesh.new()
        sheet(bm)
        for v in bm.verts:
            v.co.z = 0.1 * math.sin(3 * v.co.x)
        obj = mesh_object("Cloth", bm)
        for side in ("Outside", "Lining"):
            obj.data.materials.append(bpy.data.materials.new(side))
        for p in obj.data.polygons:
            p.material_index = int(p.normal.z < 0)
        area = area_of(obj)
        remesh(obj, 400)
        sides = [sum(p.area for p in obj.data.polygons if (p.material_index, p.normal.z < 0) == (i, i)) for i in (0, 1)]
        check(f"remesh keeps the lining of a {name}cloth", all(abs(2 * a / area - 1) < 0.02 for a in sides),
              f"{sides[0] / area:.0%} outside, {sides[1] / area:.0%} lining")
    pipeline.DENSE = dense
    reset()
    empty = mesh_object("Empty", bmesh.new())
    check("remesh a mesh without faces", remesh(empty) == {'CANCELLED'} and empty.data.name == "Empty")
    reset()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=512, ring_count=512)
    obj = bpy.context.active_object
    t = time.perf_counter()
    remesh(obj, 4000)
    t = time.perf_counter() - t
    pure = quads_of(obj)[0]
    r = np.linalg.norm(points(obj), axis=1)
    check("remesh a dense mesh", pure == 1 and t < 40 and abs(r - 1).max() < 0.01, f"522 k triangles, {t:.1f} s")


def main(names):
    addon_utils.enable("uv_forge", default_set=True, handle_error=None)
    groups = {name[5:]: fn for name, fn in globals().items() if name.startswith("test_")}
    start = time.perf_counter()
    for name in names or groups:
        reset()
        try:
            groups[name]()
        except Exception:
            traceback.print_exc()
            check(f"group {name} ran to its end", False)
    passed = sum(ok for _n, ok, _d in RESULTS)
    print(f"\n==== {passed}/{len(RESULTS)} checks passed in {time.perf_counter() - start:.1f}s "
          f"(Blender {bpy.app.version_string}) ====")
    return passed == len(RESULTS)


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []) else 1)
