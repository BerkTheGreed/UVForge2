"""Live Seams: change seams by hand in Edit Mode - Blender's Mark Seam / Clear Seam (Ctrl+E, the UV editor), Select
Shortest Path with Tag Seam, a script, anything - and the islands those edges belong to are unwrapped again right away.
Nothing else moves. A light timer compares the seams with what they were (a few milliseconds, at most about 5% of the
time even on big meshes). Update Seams does the same on demand."""

import time

import bmesh
import bpy
import numpy as np
from bpy.props import BoolProperty

from ..utils import hud
from . import live, pipeline
from .solver import Solver
from .target import reading

_snap = {}  # mesh pointer -> seam flags, one per edge


def update_seams(context, objects, edges=None, selected_only=False):
    """Unwraps the islands around changed seams of objects in Edit Mode again. edges: {object name: edges to look at},
    else the selected edges (``selected_only``) or all. Returns the numbers of :func:`live.refresh` summed up"""
    s = context.scene.uvforge
    total = dict.fromkeys(live.COUNTS, 0)
    straight = pipeline.straight_limit(s.preset) if s.straighten else None
    with reading(objects) as targets, Solver() as solver:
        for t in targets:
            look = None
            if edges is not None:
                look = np.zeros(len(t.me.edges), bool)
                look[edges.get(t.obj.name, [])] = True
            elif selected_only:
                look = t.selected_edges
            got = live.refresh(t, solver, look, straight, s.padding_px / int(s.texture_size))
            for k in total:
                total[k] += got[k]
    return total


def _summary(st):
    n = st['islands']
    body = f"{n} island{'s' if n != 1 else ''} unwrapped again"
    if st['moved']:
        body += f"  ·  {st['moved']} moved to free space"
    if st['shrunk']:
        body += f"  ·  {st['shrunk']} made a little smaller to fit"
    if st['overlapping']:
        body += f"  ·  {st['overlapping']} found no room: press Pack"
    if st['folded'] or st['closed']:
        body += f"  ·  {st['folded'] + st['closed']} can't lie flat: mark one more seam there"
    return body


def _level(st):
    return 'WARNING' if st['overlapping'] or st['folded'] or st['closed'] else 'SUCCESS'


def _view3d():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                region = next((r for r in area.regions if r.type == 'WINDOW'), None)
                if region is not None:
                    return win, area, region
    return None, None, None


def _seams(bm):
    return np.array([e.seam for e in bm.edges], bool)


def _poll():
    """Timer: did any seam of a mesh in Edit Mode change since last time?"""
    try:
        ctx = bpy.context
        s = getattr(ctx.scene, "uvforge", None)
        if s is None or not s.live_seams or ctx.mode != 'EDIT_MESH':
            _snap.clear()
            return 0.5
        t0 = time.perf_counter()
        changed = {}
        alive = set()
        for obj in ctx.view_layer.objects:
            if obj.type != 'MESH' or obj.mode != 'EDIT':
                continue
            key = obj.data.as_pointer()
            alive.add(key)
            flags = _seams(bmesh.from_edit_mesh(obj.data))
            before = _snap.get(key)
            _snap[key] = flags
            # another number of edges: just entered Edit Mode or the topology changed
            if before is not None and len(before) == len(flags) and (before != flags).any():
                changed[obj.name] = np.flatnonzero(before != flags)
        for key in _snap.keys() - alive:
            del _snap[key]
        if changed:
            win, area, region = _view3d()
            if win is not None:
                with ctx.temp_override(window=win, area=area, region=region):
                    objects = [o for o in bpy.context.objects_in_mode if o.type == 'MESH' and o.name in changed]
                    st = update_seams(bpy.context, objects, changed) if objects else None
                if st and (st['islands'] or st['closed']):
                    hud.show("Live Seams", _summary(st), _level(st))
        return max(0.35, 20.0 * (time.perf_counter() - t0))
    except Exception as exc:  # never break the user's editing
        print("UV Forge: live seams skipped:", exc)
        return 1.0


class UVFORGE_OT_update_seams(bpy.types.Operator):
    bl_description = ("Unwrap again only the islands whose seams you changed by hand (marked or cleared) and fit them "
                      "back into the layout - nothing else moves")
    bl_idname = "uvforge.update_seams"
    bl_label = "Update Seams"
    bl_options = {'REGISTER', 'UNDO'}

    selected_only: BoolProperty(
        name="Selected Edges Only", default=False,
        description="Look only at the selected edges (off: every edge whose seam and UV cut disagree)")

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH' and any(o.type == 'MESH' for o in context.objects_in_mode)

    def execute(self, context):
        objs = [o for o in context.objects_in_mode if o.type == 'MESH']
        st = update_seams(context, objs, selected_only=self.selected_only)
        for obj in objs:                       # the live check starts from here
            _snap[obj.data.as_pointer()] = _seams(bmesh.from_edit_mesh(obj.data))
        if not st['islands'] and not st['closed']:
            self.report({'INFO'}, "Seams and UVs already match - nothing to update")
            hud.show("Update Seams", "Seams and UVs already match", 'INFO')
            return {'FINISHED'}
        self.report({'INFO'}, _summary(st))
        hud.show("Update Seams", _summary(st), _level(st))
        return {'FINISHED'}


classes = (UVFORGE_OT_update_seams,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    if not bpy.app.background and not bpy.app.timers.is_registered(_poll):
        bpy.app.timers.register(_poll, first_interval=1.0, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(_poll):
        bpy.app.timers.unregister(_poll)
    _snap.clear()
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
