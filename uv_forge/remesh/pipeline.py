"""From an object to its quads: takes the shape that is seen, finds the edges to keep, remeshes it and brings materials,
shading, vertex groups, colors and shape keys along."""

import math
import time
import zlib
from collections import namedtuple
from contextlib import contextmanager
from copy import copy

import bmesh
import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree
from mathutils.interpolate import poly_3d_calc

from ..utils import originals
from ..uv.cuts import marked
from ..uv.light import decimated
from ..uv.surface import corner_order, from_mesh, pair_key, read
from ..uv.target import shaded_over
from . import density, engine, features, mirror, shape, tris

DENSE = 150_000  # triangles worked on at most, denser meshes only give the final shape
WELD = 1e-5  # rims closer than this (in sizes of the object) belong together
BUNDLE = 1500  # quads laid out at once at least, several small parts together
STAMP = "uvforge_remesh"  # on a mesh made here: checksum of its points
# modifiers that stay on the object because they do not change its resting shape
LIVE = {'ARMATURE', 'TRIANGULATE', 'WEIGHTED_NORMAL', 'DATA_TRANSFER', 'CLOTH', 'SOFT_BODY', 'COLLISION', 'FLUID',
        'DYNAMIC_PAINT', 'PARTICLE_SYSTEM'}
KINDS = {'FLOAT': ("value", 1, float), 'INT': ("value", 1, int), 'BOOLEAN': ("value", 1, bool),
         'FLOAT_VECTOR': ("vector", 3, float), 'FLOAT2': ("vector", 2, float), 'FLOAT_COLOR': ("color", 4, float),
         'BYTE_COLOR': ("color", 4, float)}
SKIP = {"custom_normal", "crease_vert", "bevel_weight_vert", "sharp_face"}

Options = namedtuple("Options", "mode detail quads size adapt small angle sharp materials seams symmetry modifiers keep")


def options_from(settings):
    return Options(*(getattr(settings, "remesh_" + name) for name in Options._fields[:-1]), settings.keep_original)


def remesh(context, objects, opt, step=None):
    """[(object, facts)], facts is None for an object without faces. step: told the share that is done"""
    out = []
    for i, obj in enumerate(objects):
        with _scene(context) as scene:
            source = Source(obj, opt, scene)
            try:
                if not source.s.farea.any():
                    out.append((obj, None))
                    continue
                start = time.perf_counter()
                mesh, info = _lay(source, opt, lambda x: step and step((i + x) / len(objects)))
                _give(context, source, mesh, opt.keep)
                info["seconds"] = time.perf_counter() - start
                out.append((obj, info))
            finally:
                bpy.data.meshes.remove(source.me)
    return out


@contextmanager
def _scene(context):
    """A scene of its own to run modifiers in"""
    scene = bpy.data.scenes.new("uv_forge")
    scene.frame_current = context.scene.frame_current
    try:
        yield scene
    finally:
        bpy.data.scenes.remove(scene)


def _first(obj):
    """The kept original of a remeshed object as long as nobody changed the result, else the object itself"""
    stamp = obj.data.get(STAMP)
    if stamp is None or stamp != _stamp(obj.data):
        return obj
    return next((o for o in reversed(originals.of(obj)) if o.data.get(STAMP) != stamp), obj)


def _stamp(me):
    return str(zlib.crc32(read(me.vertices, "co", 3, float).tobytes()))


class Source:
    """The shape of an object the quads are laid over.

    first    object the shape is taken from: this one or the original it was remeshed from before
    me       mesh of its own with that shape, as large as the object is along its axes
    applied  names of the modifiers that are part of it
    keys     shape keys of the original, their points are those of ``me``
    scale    of the object along its axes, the largest one is 1
    unit     length one unit of ``me`` has in the scene
    tree     search tree of the faces of ``me``
    s        what is worked on as a surface: ``me`` itself or a light copy when it has very many faces
    soft     mask of its edges the shading runs smoothly over, None when nobody decided how it is shaded
    hard     mask of its edges the shading breaks at
    marks    mask of its edges the artist marked
    """

    def __init__(self, obj, opt, scene):
        self.obj, self.first = obj, _first(obj)
        scale = np.abs(np.array(obj.matrix_world.to_scale()))
        self.unit = float(scale.max()) or 1.0
        self.scale = np.where(scale > 1e-6 * self.unit, scale, self.unit) / self.unit
        self.me, self.applied = _shape(self.first, opt.modifiers, scene)
        self.keys = self.first.data.shape_keys
        self.me.transform(Matrix.Diagonal((*self.scale, 1.0)))
        me = self.me
        self.co = read(me.vertices, "co", 3, float)
        self.ls, self.lt = (read(me.polygons, name, 1, int) for name in ("loop_start", "loop_total"))
        self.lv = read(me.loops, "vertex_index", 1, int)
        self.tree = _tree(me, scene)
        weld = WELD * float(np.linalg.norm(np.ptp(self.co, 0))) if len(self.co) else 0.0
        self.s = s = from_mesh(me, Matrix(), weld=weld, sheets=True)
        self.soft = None
        if me.has_custom_normals or _sharp(me).any() and read(me.polygons, "use_smooth", 1, bool).mean() > 0.8:
            self.soft = np.zeros(s.ne, bool)
            self.soft[shaded_over(s, read(me.corner_normals, "vector", 3, float)[s.li])] = True
        self.hard = (_breaks(s, me, opt.angle) if self.soft is None else ~self.soft) & ~s.border
        self.marks = _marks(s, me, opt)
        if len(s.tri) > DENSE:
            self._thin_out(scene)

    def only(self, faces):
        """Leaves only these faces (a mask) to work on: the numbers of their vertices"""
        if faces.all():
            return np.arange(self.s.nv)
        self.s, vi, ei = self.s.sub(faces)
        for name in ("soft", "hard", "marks"):
            if getattr(self, name) is not None:
                setattr(self, name, getattr(self, name)[ei])
        return vi

    def _thin_out(self, scene):
        """Replaces the surface by a copy with fewer faces"""
        masks = {name: getattr(self, name) for name in ("soft", "hard", "marks") if getattr(self, name) is not None}
        s = self.s
        # the rim of a sheet with two sides: both of them lie in one plane, so no distance to it tells that it moves
        rim = np.unique(s.ev[s.folds[0] > 3.0]).tolist()
        me = decimated(mirror.write(s, **masks), DENSE / len(s.tri), scene, rim)
        self.s = s = from_mesh(me, Matrix(), sheets=True)
        for name in masks:
            setattr(self, name, read(me.attributes[name].data, "value", 1, bool)[s.ei] & ~s.border)
        bpy.data.meshes.remove(me)


def _shape(obj, modifiers, scene):
    """(new mesh with the shape an object has at rest, names of the modifiers in it). Shape keys rule modifiers out"""
    if obj.data.shape_keys:
        # without them, else their mix gets into the shape
        ob = bpy.data.objects.new("uv_forge", obj.data.copy())
        ob.shape_key_clear()
        me = ob.data
        bpy.data.objects.remove(ob)
        return me, []
    ob = obj.copy()
    try:
        for m in list(ob.modifiers):
            if m.type == 'MULTIRES':
                m.levels = m.total_levels
            elif not modifiers or not m.show_viewport or m.type in LIVE:
                ob.modifiers.remove(m)
        names = [m.name for m in ob.modifiers]
        if not names:
            return obj.data.copy(), []
        scene.collection.objects.link(ob)
        layer = scene.view_layers[0]
        layer.update()
        deps = layer.depsgraph
        return bpy.data.meshes.new_from_object(
            ob.evaluated_get(deps), preserve_all_data_layers=True, depsgraph=deps
        ), names
    finally:
        bpy.data.objects.remove(ob)


def _tree(me, scene):
    ob = bpy.data.objects.new("uv_forge", me)
    scene.collection.objects.link(ob)
    try:
        layer = scene.view_layers[0]
        layer.update()
        return BVHTree.FromObject(ob, layer.depsgraph)
    finally:
        bpy.data.objects.remove(ob)


def _sharp(me):
    a = me.attributes.get("sharp_edge")
    return np.zeros(len(me.edges), bool) if a is None else read(a.data, "value", 1, bool)


def _breaks(s, me, angle):
    """Mask of the edges marked sharp and of the folds next to flat faces that are real edges"""
    flat = np.append(~read(me.polygons, "use_smooth", 1, bool)[s.fi], False)
    return _sharp(me)[s.ei] | flat[s.ef].any(1) & features.steep(s, angle)


def _marks(s, me, opt):
    marks = np.zeros(s.ne, bool)
    if opt.sharp:
        marks |= marked(s, opt.angle, _sharp(me)[s.ei])
    if opt.seams:
        marks |= read(me.edges, "use_seam", 1, bool)[s.ei]
    if opt.materials:
        inner = np.flatnonzero(~s.border)
        a, b = read(me.polygons, "material_index", 1, int)[s.fi][s.ef[inner]].T
        marks[inner[a != b]] = True
    return marks & ~s.border


def _lay(source, opt, step):
    """(:class:`engine.Mesh` over the shape, facts). s and hard of the source become the round shape the quads lie on"""
    s, long = source.s, float(np.linalg.norm(np.ptp(source.s.co, 0)))
    step(0.02)
    part = _numbered(s.labels(np.zeros(s.ne, bool)))
    need = _need(source, part, long, np.zeros(s.ne, bool), features.steep(s, opt.angle, source.soft))
    own = need.details(np.bincount(part)) if opt.small else np.zeros(len(need.count), bool)
    details = _own(source, opt, own, part)
    count, free = need.count[~own].sum(), need.free[source.only(~own[part])]
    s, part = source.s, _numbered(part[~own[part]])
    first = copy(source), part

    def quads(count):
        """How many are wanted where the shape takes count"""
        if opt.mode == 'AUTO':
            wanted = opt.detail * count
        elif opt.mode == 'COUNT':
            wanted = max(opt.quads - len(details.faces), density.SHARE * opt.quads)
        else:
            wanted = s.total * source.unit**2 / opt.size**2
        return min(max(wanted, 6), density.MOST)

    keep = features.find(s, free * math.sqrt(count / quads(count)), opt.angle, source.marks, source.soft)
    need = _need(source, part, long, keep, keep & features.steep(s, opt.angle, source.soft))
    m = need.m
    m.size, longer = need.sizes(quads(need.count.sum()), opt.adapt)
    wish = engine.Wish(density.TURN * longer, need.far * longer**2, opt.adapt, opt.mode != 'AUTO')
    if opt.symmetry == 'AUTO':
        planes = mirror.planes(s, source.marks, part)
        planes += mirror.rough(s, source.marks | source.hard, part, m.size[: s.nv, 0], planes)
    elif opt.symmetry == 'NONE':
        planes = []
    else:
        n = len(need.count)
        planes = [mirror.Plane("XYZ".index(opt.symmetry), 0.0, np.ones(n, bool), np.zeros(n, int))]
    many = np.bincount(m.of, need.share / m.size[:, 0] ** 2)
    s, flags, size, part = shape.surface(*shape.rounded(m))
    keep, source.s, source.hard = flags & shape.LINE > 0, s, flags & shape.SHARP > 0
    if wish.exact:
        # points in between may have longer quads than those around
        size *= math.sqrt((s.tri_area / size[s.tri].mean(1) ** 2).sum() / many.sum())
    of = np.zeros(s.nv, int)
    of[s.tri] = part[s.tri_f][:, None]
    values, unit, kept = np.stack([size, of], 1), mirror.units(len(many), planes), np.zeros(len(many), bool)
    done, info = [details], {"small": int(own.sum())}
    start = 0.1
    step(start)
    for parts, used in _bundles(many, unit, planes):
        full, vi, ei = s.sub(parts[part])
        half, lines, inside, cuts = full, keep[ei], values[vi], []
        for plane in used:
            found = mirror.half(half, lines, inside, plane)
            if found:
                half, lines, inside = found
                cuts.append(plane)
        share = 0.85 * many[parts].sum() / many.sum()
        size, of = inside[:, 0], np.round(inside[:, 1]).astype(int)
        mesh, left = engine.remesh(half, size, lines, of, wish, full.tree, lambda x: step(start + share * x))
        kept[of[half.lv[half.ls[left]]]] = True
        for plane in reversed(cuts):
            n, mesh = len(mesh.p), mirror.whole(mesh, plane.axis, plane.mid, long)
            if plane.fit:
                mesh = mirror.fitted(mesh, n, full, keep[ei] | full.border)
        start += share
        done.append(mesh.merged())
    if opt.symmetry in ('AUTO', 'NONE'):
        kept = np.isin(unit, unit[kept])
    done.append(_own(first[0], opt, kept, first[1]))
    mesh = engine.Mesh.join(done)
    area = np.bincount(part, s.farea)
    info.update(kept=int(kept.sum()), quads=sum(len(f) == 4 for f in mesh.faces), faces=len(mesh.faces),
                wanted=quads(need.count.sum()), before=len(source.first.data.polygons), applied=len(source.applied),
                symmetry="".join("XYZ"[p.axis] for p in planes if area[p.parts].sum() > 0.5 * area.sum()))
    return mesh, info


def _numbered(labels):
    """Labels as numbers from 0 on"""
    return np.unique(labels, return_inverse=True)[1]


def _need(source, part, long, keep, cut):
    """How long the quads may be on the surface of the source. keep, cut: masks of the edges to keep and of those the
    surface breaks at"""
    flags = shape.LINE * keep + shape.CUT * cut + shape.SHARP * source.hard
    return density.Need(tris.of_surface(source.s, flags, np.zeros(source.s.nv), part), long)


def _own(source, opt, own, part):
    """The parts that keep their own faces"""
    s = source.s
    if opt.symmetry not in ('X', 'Y', 'Z') or not own.any():
        return engine.own(s, own[part], source.hard)
    # those above the plane and their images, what crosses it stays as it is
    axis = "XYZ".index(opt.symmetry)
    x = s.co[s.lv, axis]
    low, high = np.full(len(own), np.inf), np.full(len(own), -np.inf)
    np.minimum.at(low, part[s.lf], x)
    np.maximum.at(high, part[s.lf], x)
    above = own & (low >= 0)
    across = own & (low < 0) & (high > 0)
    return engine.Mesh.join([mirror.whole(engine.own(s, above[part], source.hard), axis, 0.0, 0.0),
                             engine.own(s, across[part], source.hard)])


def _bundles(many, unit, planes):
    """[(mask of the parts, planes they are symmetric about)] of what is laid out at once: parts that are images of each
    other, small ones in groups. many: quads for every part, unit: number of the images it belongs to"""
    kind = sum((plane.parts << i for i, plane in enumerate(planes)), np.zeros(len(many), int))
    size = np.bincount(unit, many)
    out = []
    for k in np.unique(kind).tolist():
        used = [plane for i, plane in enumerate(planes) if k >> i & 1]
        group = []
        units = np.unique(unit[kind == k])
        for u in units[np.argsort(-size[units])].tolist():
            group.append(u)
            if size[group].sum() >= BUNDLE:
                out.append((np.isin(unit, group), used))
                group = []
        if group:
            out.append((np.isin(unit, group), used))
    return out


# ---------------------------------------------------------------------------
# The new mesh
# ---------------------------------------------------------------------------


def _give(context, source, mesh, keep):
    """Gives the object its new mesh with everything the old one carried"""
    obj, old = source.obj, source.obj.data
    if keep and source.first is obj:
        originals.keep(context, obj)
    me = bpy.data.meshes.new(old.name)
    me.from_pydata((mesh.p / source.scale).tolist(), [], mesh.faces, shade_flat=False)
    me.validate()
    for material in source.me.materials:
        me.materials.append(material)
    near = _Near(source, mesh.p, read(me.vertex_normals, "vector", 3, float))
    names = [g.name for g in source.first.vertex_groups]
    if names:
        near.weights(me)
    near.attributes(me, mesh.p)
    _edges(source, mesh, me)
    for key, value in old.items():
        me[key] = value
    me[STAMP] = _stamp(me)
    # modifiers that went into the shape are those of one object, else all that share the mesh get the new one
    for o in [obj] if source.applied else [o for o in bpy.data.objects if o.data == old]:
        o.data = me
    if source.first is obj:
        for name in source.applied:
            obj.modifiers.remove(obj.modifiers[name])
    for name in names:
        obj.vertex_groups.new(name=name)
    if source.keys:
        near.shape_keys(obj)
    if not old.users:
        name = old.name
        bpy.data.meshes.remove(old)
        me.name = name


class _Near:
    """Where points lie on the original, on the side that looks the way of their normals.

    face    face of every point
    corner  corners of these faces one after the other, row: point each belongs to, share: how much it counts there
    """

    def __init__(self, source, points, normals):
        self.source, self.n = source, len(points)
        # two sides in the same place are apart where their quads are cut into triangles along other diagonals
        apart = 1e-3 * float(np.linalg.norm(np.ptp(source.co, 0)))
        hits = []
        for p, n in zip(points.tolist(), normals.tolist()):
            hit = source.tree.find_nearest(p)
            if hit[1].dot(n) < 0:
                near = source.tree.find_nearest_range(p, 4 * hit[3] + apart)
                hit = min((h for h in near if h[1].dot(n) > 0), key=lambda h: h[3], default=hit)
            hits.append(hit)
        self.face = np.array([h[2] for h in hits], int)
        lt = source.lt[self.face]
        self.corner = corner_order(source.ls[self.face], lt)
        self.start = np.cumsum(lt) - lt
        self.row = np.repeat(np.arange(self.n), lt)
        around, share = source.co[source.lv[self.corner]].tolist(), []
        for h, a, n in zip(hits, self.start.tolist(), lt.tolist()):
            share += poly_3d_calc(around[a : a + n], h[0])
        share = np.nan_to_num(np.array(share)) + 1e-9
        self.share = share / np.add.reduceat(share, self.start)[self.row]

    def blend(self, values):
        """Mean of values given at every corner"""
        return np.add.reduceat(values * self.share[:, None], self.start)

    def pick(self, values):
        """The value of the corner that counts most"""
        return values[np.lexsort((-self.share, self.row))[self.start]]

    def weights(self, me):
        """Vertex groups, at most as many per point as the original has"""
        verts = self.source.me.vertices
        used, at = np.unique(self.source.lv[self.corner], return_inverse=True)
        groups = [[(g.group, g.weight) for g in verts[i].groups] for i in used.tolist()]
        most = max(map(len, groups))
        points = [{} for _ in range(self.n)]
        for row, i, share in zip(self.row.tolist(), at.tolist(), self.share.tolist()):
            for g, w in groups[i]:
                points[row][g] = points[row].get(g, 0.0) + share * w
        bm = bmesh.new()
        bm.from_mesh(me)
        layer = bm.verts.layers.deform.verify()
        for v, point in zip(bm.verts, points):
            best = sorted(((w, g) for g, w in point.items() if w > 1e-4), reverse=True)[:most]
            whole = sum(point.values()) / max(sum(w for w, _g in best), 1e-9)
            for w, g in best:
                v[layer][g] = min(w * whole, 1.0)
        bm.to_mesh(me)
        bm.free()

    def shape_keys(self, obj):
        keys = self.source.keys
        first = read(keys.reference_key.data, "co", 3, float)
        base = read(obj.data.vertices, "co", 3, float)
        verts = self.source.lv[self.corner]
        for key in keys.key_blocks:
            new = obj.shape_key_add(name=key.name, from_mix=False)
            moved = self.blend((read(key.data, "co", 3, float) - first)[verts])
            new.data.foreach_set("co", (base + moved).astype(np.float32).ravel())
        ours = obj.data.shape_keys
        for key, new in zip(keys.key_blocks, ours.key_blocks):
            new.relative_key = ours.key_blocks[key.relative_key.name]
            for name in ("slider_min", "slider_max", "value", "mute", "vertex_group", "interpolation"):
                setattr(new, name, getattr(key, name))
        ours.use_relative = keys.use_relative
        if keys.animation_data:
            data = ours.animation_data_create()
            for driver in keys.animation_data.drivers:
                data.drivers.from_existing(src_driver=driver)
            if keys.animation_data.action:
                data.action = keys.animation_data.action
                data.action_slot = keys.animation_data.action_slot

    def attributes(self, me, p):
        """Everything stored per point, face or corner except UV maps: materials, smooth faces, colors, data of the
        user. p: the points of the mesh in the space of the source"""
        source, faces, corners = self.source, None, None
        lv, lt = read(me.loops, "vertex_index", 1, int), read(me.polygons, "loop_total", 1, int)
        middle = np.add.reduceat(p[lv], np.cumsum(lt) - lt) / lt[:, None]
        normal = read(me.polygon_normals, "vector", 3, float)
        for a in source.me.attributes:
            color = a.data_type in ('FLOAT_COLOR', 'BYTE_COLOR')
            if a.is_required or a.name[0] == "." or a.name in SKIP or a.data_type not in KINDS or \
                    a.domain not in ('POINT', 'FACE', 'CORNER') or a.domain == 'CORNER' and not color:
                continue
            name, width, kind = KINDS[a.data_type]
            values = read(a.data, name, width, kind)
            if a.domain == 'FACE':
                if faces is None:
                    faces = _Near(source, middle, normal).face
                values = values[faces]
            elif a.domain == 'CORNER':
                if corners is None:
                    # a little inside of the face: colors may change along its edges
                    corners = _Near(source, 0.9 * p[lv] + 0.1 * np.repeat(middle, lt, 0), np.repeat(normal, lt, 0))
                values = corners.blend(values[corners.corner])
            else:
                values = values[source.lv[self.corner]]
                values = self.blend(values.reshape(-1, width)) if kind is float else self.pick(values)
            new = me.attributes.new(a.name, a.data_type, a.domain)
            new.data.foreach_set(name, values.astype(np.float32 if kind is float else kind).ravel())
        for name in ("active_color_name", "default_color_name"):
            setattr(me.attributes, name, getattr(source.me.attributes, name))


def _edges(source, mesh, me):
    """Marks the edges sharp along which the shading of the original breaks"""
    pairs = [mesh.sharp]
    s = source.s
    hard = np.flatnonzero(source.hard)
    if len(hard) and len(mesh.edges):
        ends = mesh.p[mesh.edges]
        length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
        gap = 0.25 * float(np.median(length))
        far = engine.Lines(s.co[s.ev[hard]], gap).nearest(ends.mean(1))[1]
        pairs.append(mesh.edges[far < np.maximum(0.35 * length, gap)])
    a, b = np.sort(np.concatenate(pairs), 1).T
    n = len(mesh.p)
    c, d = np.sort(read(me.edges, "vertices", 2, int), 1).T
    flags = np.isin(pair_key(c, d, n), pair_key(a, b, n))
    if flags.any():
        me.attributes.new("sharp_edge", 'BOOLEAN', 'EDGE').data.foreach_set("value", flags)
