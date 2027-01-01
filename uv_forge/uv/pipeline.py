"""Auto Unwrap and the smaller UV jobs of the operators.

The faces of the objects are read as arrays, all the work is done on those, and seams and UVs are written back at the
very end. An error on the way leaves the user's meshes as they were, in Object Mode and in Edit Mode."""

import math
import time
from types import SimpleNamespace

import numpy as np

from . import engine, face, guides, packer, visibility
from .charts import Layout
from .islands import Islands, shorten, straighten
from .solver import Solver
from .surface import read
from .target import reading

STYLES = {'HARD_SURFACE': 'HARD', 'ORGANIC': 'ORGANIC', 'KEEP_SEAMS': 'KEEP', 'QUICK': 'QUICK'}
HIDDEN = 0.1  # visibility under which the inside of a head counts as hidden


def make_options(**kw):
    options = SimpleNamespace(
        preset='HARD_SURFACE',
        balance=0.5,  # 0: fewest seams, 1: least stretch
        seam_angle=math.radians(45.0),
        use_sharp=True,
        use_material=True,
        keep_existing=False,
        hide_seams=True,  # seams go to the back, the inside and the underside
        front_axis='-Y',  # where the model looks, 'ALL': to its face, props to every side
        auto_parts=True,  # Organic: neck and limbs come off
        use_guides=True,
        straighten=True,
        upright=True,
        texture_size=2048,
        padding_px=8,
        pack=True,
        pack_mode='PER_OBJECT',
        pack_quality='GOOD',
        td_mode='FIT',
        td_target=1024.0,
        fill_gaps=True,  # islands grow into the space left after packing
        visible_priority=0.5,  # 0: all alike, 1: hidden islands get far less of the texture
        max_grow=2.0,
        low_density=0.35,  # texel density of hardly seen areas and
        face_density=1.5,  # of the island with the face, compared with the rest
    )
    unknown = kw.keys() - vars(options).keys()
    if unknown:
        raise TypeError(f"no such option: {', '.join(sorted(unknown))}")
    vars(options).update(kw)
    return options


def options_from(*sources, **kw):
    """Options as set in the panel (``scene.uvforge``) or in an operator. A later source wins over an earlier one,
    ``kw`` over all."""
    got = {name: getattr(s, name) for s in sources for name in vars(make_options()) if hasattr(s, name)}
    got.update(kw)
    got['texture_size'] = int(got['texture_size'])
    return make_options(**got)


def straight_limit(preset):
    """Stretch islands may get for a straight layout"""
    return 0.0 if preset == 'ORGANIC' else 0.07


def describe(info):
    """One line about what was found on the model, for the result card"""

    def count(n, one, more=None):
        return f"{n} {one if n == 1 else more or one + 's'}"

    out = []
    if info.get('faces'):
        out.append("face found, no seam across it")
    if info.get('regions'):
        out.append(count(info['regions'], "region") + " from your guides")
    if info.get('parts'):
        out.append(count(info['parts'], "body part") + " cut off")
    if info.get('cavities'):
        out.append("inside of the mouth and other openings separate")
    if info.get('mirrored'):
        out.append("same seams left and right")
    if info.get('copies'):
        out.append(count(info['copies'], "part") + " laid out like its twin" * (info['copies'] == 1)
                   + " laid out like their twins" * (info['copies'] > 1))
    if info.get('straight'):
        out.append(count(info['straight'], "island") + " laid out straight")
    if info.get('padding'):
        out.append(f"padding only {info['padding']:.1f} px, so many islands need a larger texture")
    return "  ·  ".join(out)


# ---------------------------------------------------------------------------
# Auto Unwrap
# ---------------------------------------------------------------------------


def auto_unwrap(context, objects, opts, use_selection, progress=None, recorder=None):
    """Seams, layout and packing for the objects. Returns what the result card shows."""
    start = time.perf_counter()
    step = progress or (lambda share: None)
    stats = dict(objects=0, faces=0, islands=0, seams=0, coverage=0.0, seconds=0.0, analysis={})
    with reading(objects, use_selection) as targets:
        if not targets:
            return stats
        info = stats['analysis']
        jobs = _solve(targets, opts, lambda share: step(0.8 * share), info)
        items = [_item(j, layout, opts) for j, layout in zip(jobs, _layouts(jobs, opts, info))]
        step(0.85)
        groups = _groups(items, opts)
        for group in groups:
            _even([i.islands for i in group], opts, [i.factor for i in group])
        stats['coverage'] = sum(pack(group, opts, info) for group in groups) / len(groups)
        for t, j, i in zip(targets, jobs, items):
            seam = _seams(t, j, opts) if opts.preset != 'QUICK' else None
            if recorder is not None:
                _record(recorder.of(t.obj), t, j)
            t.write(seam, i.islands.uv)
            stats['seams'] += int(t.seam[np.unique(t.surface.ei)].sum() if seam is None else seam.sum())
        stats.update(
            objects=len(targets),
            faces=sum(int(t.faces.sum()) for t in targets),
            islands=sum(i.islands.n for i in items),
        )
    stats['seconds'] = time.perf_counter() - start
    return stats


def seams_only(context, objects, opts, use_selection, info=None, recorder=None):
    """Marks the seams Auto Unwrap would, without touching the UVs. Returns the number of seam edges."""
    count = 0
    with reading(objects, use_selection) as targets:
        for t, j in zip(targets, _solve(targets, opts, lambda share: None, {} if info is None else info)):
            seam = _seams(t, j, opts)
            if recorder is not None:
                _record(recorder.of(t.obj), t, j)
            t.write(seam)
            count += int(seam[np.unique(t.surface.ei)].sum())
    return count


def _groups(items, opts):
    """Those that share a texture"""
    return [list(items)] if opts.pack_mode == 'SHARED' else [[i] for i in items]


def _solve(targets, opts, step, info):
    """Seams and layout of every target: [Job], see :mod:`engine`. A job's surface is the target's, cut open along the
    seams it has to have, with the same faces and corners. ei: mesh edge behind each of its edges"""
    style = STYLES[opts.preset]
    axis, faces = opts.front_axis, []
    vis = _seen(targets, axis)
    fields = [guides.field_of(t.surface, t.obj) if opts.use_guides else None for t in targets]
    if style == 'ORGANIC':
        side, faces = find_faces(targets, vis, fields, axis)
        if side != axis:
            axis, vis = side, _seen(targets, side)
    front = ahead(axis, faces)
    sheets = {}
    for group in _groups(targets, opts):
        sheet = engine.Sheet(sum(t.surface.total for t in group), opts.texture_size, style, opts.balance)
        sheets.update((id(t), sheet) for t in group)
    jobs = []
    for t, v, field in zip(targets, vis, fields):
        s = t.surface
        kept = _kept(t, opts, style, v, faces, field, front)
        r, vi, ei = s.opened(kept)
        r.ei = s.ei[ei]
        job = engine.Job(r, v[vi] if opts.hide_seams else np.full(r.nv, 0.3), sheets[id(t)], style)
        job.seen, job.field, job.kept = v[vi], field, kept
        if style == 'HARD':
            job.angle = opts.seam_angle
            job.sharp = t.sharp[r.ei] if opts.use_sharp else None
            job.soft = None if t.soft is None else t.soft[r.ei]
        job.parts = opts.auto_parts
        if field is not None:
            _follow(job, field, vi, ei)
        jobs.append(job)
    engine.unwrap(jobs, front, faces, step)
    if faces and faces[0].score > 0.9:
        info['faces'] = 1
    info['regions'] = sum(len(f.labels) for f in fields if f is not None and f.labels)
    for j in jobs:
        j.faces = faces
        for k, n in j.found.items():
            info[k] = info.get(k, 0) + int(n)
    return jobs


def _seen(targets, axis):
    """Visibility of every vertex of the surface per target"""
    return [v[t.surface.vi] for t, v in zip(targets, visibility.compute([t.shape for t in targets], axis))]


def find_faces(targets, vis, fields, axis):
    """(side the model looks to, faces on it): those the guides outline or, without any, those that are found.
    vis: visibility of every vertex per target, fields: their guides, axis: the side it is told to look to or 'ALL'"""
    fields = [f for f in fields if f is not None]
    told = [f.face(visibility.FRONT.get(axis)) for f in fields if f.marks]
    if told:
        return axis, told
    parts, heads = [(t.surface, v) for t, v in zip(targets, vis)], [p for f in fields for p in f.heads]
    if axis != 'ALL':
        return axis, face.look(parts, face.View(visibility.FRONT[axis]), heads)
    side, faces = face.look_around(parts, visibility.FRONT, heads)
    return side or axis, faces


def ahead(axis, faces):
    """Direction the model looks in, None when it is seen from every side"""
    front = visibility.FRONT.get(axis)
    return faces[0].view.front if front is None and faces else front


def _kept(t, opts, style, vis, faces, field, front):
    """Edges of the target's surface that have to be seams: material borders, but none across a face or a clean area,
    the borders between guide regions and the user's seams"""
    s = t.surface
    keep = np.zeros(s.ne, bool)
    if style in ('HARD', 'ORGANIC'):
        if opts.use_material:
            a, b = s.ef.T
            keep |= (t.material[a] != t.material[b]) & (face.guards(s, vis, faces)[s.ev].mean(1) < 0.5)
        if field is not None:
            keep |= field.divide(vis, faces, front)
            keep &= ~field.inside('CLEAN')
    if style == 'KEEP' or opts.keep_existing and style != 'QUICK':
        keep |= t.seam[s.ei]
    return keep & ~s.border


def _follow(job, field, vi, ei):
    """Makes a job follow the guides. vi, ei: vertices and edges of the target's surface behind those of the job"""
    factor = field.factor()
    if factor is not None:
        job.factor = factor[ei]
        job.vis = field.favored(np.bincount(vi, job.vis) / np.maximum(np.bincount(vi), 1))[vi]
        job.seen = field.seen(np.bincount(vi, job.seen) / np.maximum(np.bincount(vi), 1))[vi]
        if job.style == 'HARD':
            clean = field.inside('CLEAN')[ei]
            job.sharp = None if job.sharp is None else job.sharp & ~clean
            job.soft = clean if job.soft is None and clean.any() else job.soft if job.soft is None else job.soft | clean
    job.parts = job.parts and field.labels is None


def _seams(t, job, opts):
    """Seams for the whole mesh of a target: what the job found, the edges it was opened along and the borders to faces
    that are not worked on. Others keep what they have."""
    old, s = t.seam, job.s
    seam, ne = old.copy(), len(old)
    sides = np.bincount(read(t.me.loops, "edge_index", 1, int), minlength=ne)
    outside = sides > np.bincount(s.ei[s.le], minlength=ne)
    seam[s.ei] = (np.bincount(s.ei, minlength=ne) > 1)[s.ei] | outside[s.ei]
    seam[s.ei[job.seam & ~s.border]] = True
    # the user's marks stay on open borders too, where they change nothing
    return seam | old if opts.preset == 'KEEP_SEAMS' or opts.keep_existing else seam


def _record(record, t, job):
    """Notes on the polygons and edges of the mesh what the unwrap found and why the seams are there."""
    s, r, field = t.surface, job.s, job.field

    def polygons(on, empty=False):
        out = np.full(len(t.faces), empty)
        out[s.fi] = on
        return out

    if job.faces:
        record.face = polygons(face.covered(r, job.seen, job.faces))
    guided = np.zeros(s.ne, bool)
    if field is not None:
        record.areas = [(kind, polygons(on)) for kind, on in field.areas]
        guided = field.border
        if field.labels:
            record.labels, record.region = field.labels, polygons(field.region, -1)
            record.reach = polygons(field.reach, 0.0)
    lab = r.labels(job.seam)
    a, b = r.ef.T
    new = job.seam & ~r.border
    hard = new & job.model.hard
    apart = lab[a] != lab[b]
    record.stages = {
        'hard': np.unique(np.concatenate([s.ei[job.kept & ~guided], r.ei[hard]])),
        'regions': np.unique(s.ei[guided]),
        'parts': np.unique(r.ei[new & ~hard & apart]),
        'slits': np.unique(r.ei[new & ~hard & ~apart]),
    }


# ---------------------------------------------------------------------------
# From charts to islands on the texture
# ---------------------------------------------------------------------------


class Item:
    """The islands of a target with the density factor and the wish to grow of each. keep: islands that stay as they
    stand"""

    def __init__(self, islands, factor=None, weight=None, keep=()):
        n = islands.n
        self.islands, self.keep = islands, list(keep)
        self.factor = np.ones(n) if factor is None else factor
        self.weight = np.ones(n) if weight is None else weight


def _layouts(jobs, opts, info):
    """The layout of every job, straightened if asked for. Strips too long for the texture get more seams."""
    layouts = [Layout(j.s, j.seam, j.uv) for j in jobs]
    if not opts.straighten or opts.preset == 'QUICK':
        return layouts
    with Solver() as solver:
        layouts, done = straighten(layouts, solver, straight_limit(opts.preset))
    info['straight'] = sum(int(d.sum()) for d in done)
    for j, layout in zip(jobs, layouts):
        j.seam = shorten(layout, 0.95 * j.sheet.side)
    return [Layout(j.s, j.seam, layout.uv) for j, layout in zip(jobs, layouts)]


def _item(job, layout, opts):
    """Turns the islands of a job and notes how much of the texture they should get."""
    islands = Islands(layout)
    islands.orient(opts.upright)
    seen = islands.mean(job.seen)
    item = Item(islands, *_shares(seen, opts))
    if job.field is not None:
        low = islands.share(job.field.low) >= 0.5
        item.factor[low] = opts.low_density
        item.weight[low] = 0.0
    if job.faces:
        _favor_face(item, job, opts)
    return item


def _shares(seen, opts):
    """(density factor, wish to grow) of islands by their visibility"""
    seen = np.minimum(1.0, 1.15 * seen)
    p = opts.visible_priority
    fixed = opts.td_mode == 'FIXED'
    return np.maximum(0.2, 1 - 0.75 * p * (1 - seen)) if fixed else np.ones(len(seen)), 1 - p + p * seen


def _favor_face(item, job, opts):
    """The island with the face stands upright and gets more of the texture, the hidden inside of the head less."""
    s, f, islands = job.s, job.faces[0], item.islands
    on = face.guard(s, job.seen, f)
    if (on * s.area).sum() < 0.3 * f.height**2:
        return
    k = islands.stand(f, on)
    x, y, _z = f.local(s.co)
    near = islands.mean(((np.abs(x) < 0.6) & (np.abs(y) < 0.9)).astype(float)) > 0.9
    low = near & (islands.mean(job.seen) < HIDDEN)
    item.factor[low] = opts.low_density
    item.weight[low] = 0.0
    item.factor[k] *= opts.face_density
    item.keep.append(k)


def _even(group, opts, factors=None):
    """Brings the islands of a group to one texel density, the one that was asked for or the mean of the group."""
    if opts.td_mode == 'FIXED':
        ratio = (opts.td_target / opts.texture_size) ** 2
    else:
        ratio = 1.0
    for n, islands in enumerate(group):
        islands.even(ratio, 1.0 if factors is None else factors[n])


def pack(group, opts, info=None):
    """Packs the islands of some items into the unit square, then lets them grow into the gaps, visible ones first.
    Without packing they are put side by side. Returns the share of the square they cover."""
    margin = max(0.0, float(opts.padding_px)) / max(opts.texture_size, 1)
    fixed = opts.td_mode == 'FIXED'
    first = np.cumsum([0] + [i.islands.n for i in group])
    if margin > packer.widest(first[-1]):
        margin = packer.widest(first[-1])
        if info is not None:
            info['padding'] = margin * opts.texture_size
    effort = opts.pack_quality if opts.pack else 'FAST'

    def outlines():
        return [o for i in group for o in i.islands.outlines()]

    def each(*values):
        """(islands, their part of the values) of every item"""
        return zip([i.islands for i in group], *(np.split(v, first[1:-1]) for v in values))

    keep = {int(o) + k for o, i in zip(first, group) for k in i.keep}
    laid = packer.pack(outlines(), margin, not opts.upright, keep, fixed, effort)
    for islands, angle, shift in each(laid.angle, laid.shift):
        islands.turn(angle)
        islands.move(shift)
        islands.uv *= laid.scale
    if opts.pack and opts.fill_gaps and not fixed and first[-1] > 1:
        weight = np.concatenate([i.weight for i in group])
        grown = packer.grow(outlines(), margin, weight, opts.max_grow, 'GOOD' if effort == 'FAST' else effort)
        for islands, factor, shift in each(*grown):
            islands.scale(factor)
            islands.move(shift)
    return float(sum(i.islands.room().sum() for i in group))


# ---------------------------------------------------------------------------
# Smaller jobs
# ---------------------------------------------------------------------------


def with_uvs(targets):
    """[(target, its islands as they lie now)] of the targets that have a UV map"""
    return [(t, Islands(t.layout(t.uv))) for t in targets if t.uv is not None]


def clear_seams(context, objects, use_selection):
    """Takes the seams off the faces, returns how many there were."""
    count = 0
    with reading(objects, use_selection) as targets:
        for t in targets:
            seam = t.seam
            es = np.unique(t.surface.ei)
            count += int(seam[es].sum())
            seam[es] = False
            t.write(seam)
    return count


def pack_only(context, objects, opts, use_selection, info=None):
    """Packs the islands as they are, returns (coverage, number of islands)."""
    with reading(objects, use_selection) as targets:
        found = with_uvs(targets)
        if not found:
            return 0.0, 0
        vis = None
        if opts.fill_gaps and opts.visible_priority > 0:
            vis = visibility.compute([t.shape for t in targets], opts.front_axis)
        items = []
        for t, islands in found:
            weight = None
            if vis is not None:
                seen = vis[targets.index(t)][t.surface.vi]
                field = guides.field_of(t.surface, t.obj) if opts.use_guides else None
                weight = _shares(islands.mean(seen if field is None else field.seen(seen)), opts)[1]
            items.append(Item(islands, None, weight))
        if opts.td_mode == 'FIXED':
            _even([i.islands for i in items], opts)
        groups = _groups(items, opts)
        coverage = sum(pack(g, opts, info) for g in groups) / len(groups)
        for t, islands in found:
            t.write(uv=islands.uv)
        return coverage, sum(i.n for _t, i in found)


def analyse(context, objects, use_selection, texture_size):
    """Report on islands, flipped, overlapping and outlying faces and the texel density. Selects the faces with
    problems."""
    report = dict(
        islands=0, flipped=0, out_of_bounds=0, overlapping=0, td_min=0.0, td_max=0.0, coverage=0.0, faces=0
    )
    with reading(objects, use_selection) as targets:
        found = with_uvs(targets)
        if not found:
            return report
        with Solver() as solver:
            over = solver.overlapping([(i.s, np.zeros(i.s.ne, bool)) for _t, i in found], [i.uv for _t, i in found])
        density = []
        for (t, i), lap in zip(found, over):
            s = i.s
            signed = np.bincount(s.tri_f, i.signed(), s.nf)
            facing = np.sign(np.bincount(i.of, signed, i.n))[i.of]
            flipped = (signed * facing < 0) | (np.abs(signed) < 1e-14)
            out = np.zeros(s.nf, bool)
            out[s.lf[((i.uv < -1e-4) | (i.uv > 1.0001)).any(1)]] = True
            room = i.room()
            density.append(np.sqrt(room / np.maximum(i.area, 1e-30))[i.area > 1e-12] * texture_size)
            report['islands'] += i.n
            report['faces'] += s.nf
            report['flipped'] += int(flipped.sum())
            report['out_of_bounds'] += int(out.sum())
            report['overlapping'] += int(lap.sum())
            report['coverage'] += float(room.sum()) / len(found)
            bad = np.zeros(len(t.faces), bool)
            bad[s.fi[flipped | out | lap]] = True
            t.select(bad)
        density = np.concatenate(density)
        if len(density):
            report['td_min'], report['td_max'] = float(density.min()), float(density.max())
    return report
