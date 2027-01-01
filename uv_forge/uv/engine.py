"""Seams and layouts for surfaces: searches for seams, lays the charts flat with Blender's solvers, splits what lies on
itself or wastes room and joins what is not worth its seam. Every step is judged by the layout it leads to."""

import math

import numpy as np

from . import cuts, face
from .charts import FILL, Layout, faults, room_of, splits
from .light import Lender, lighter, plane_of, transfer
from .patch import penalty, weigh
from .solver import Solver
from .surface import INF, Mirror, Surface, pair_key, same_part

LAM = {'HARD': 8.0, 'ORGANIC': 7.0, 'KEEP': 7.0, 'QUICK': 1.0}  # what stretch counts against seams
SHREDS = 20  # islands of one part from which on creases are worth a second look
WASTE = 1.5  # what wasted room costs
LAP = 4.0  # what overlapping surface costs while cuts are tried
NEAR = 0.04  # energy a layout without overlap may lose
LIGHT = 3000  # vertices of a light copy
CREASED = math.radians(45)
MORE = 0.45  # what seams beside the one down the back of a head have to save
PLAIN = 1.1  # what a head may cost without its seams to need no more of them


class Sheet:
    """What all parts that share a texture are measured by.

    area   their surface
    side   length of its sides
    px     pixels per unit of length
    lam    what stretch counts against seams
    waste  what wasted room counts
    """

    def __init__(self, area, texture=2048, style='ORGANIC', balance=0.5):
        """balance: 0 for the fewest seams, 1 for the least stretch"""
        self.area = max(area, 1e-30)
        self.side = math.sqrt(self.area / FILL)
        self.px = texture / self.side
        self.lam = LAM[style] * 4 ** (2 * balance - 1)
        self.waste = 0.0 if style in ('KEEP', 'QUICK') else WASTE

    def like(self, other):
        """Whether both lead to the same seams"""
        same = (self.lam, self.waste) == (other.lam, other.waste)
        return same and abs(self.area - other.area) <= 1e-3 * self.area and abs(self.px - other.px) <= 1e-3 * self.px


# ---------------------------------------------------------------------------
# A surface and its best layout
# ---------------------------------------------------------------------------


def _dirichlet(s, t, chart, n):
    """Mean symmetric Dirichlet energy of each of n charts at the size of its surface: 1 without stretch, much for
    folds"""
    a, b, c, d = s.jacobian(t)
    det = a * d - b * c
    full = np.bincount(chart, s.tri_area, n)
    k = (full / np.maximum(np.bincount(chart, np.abs(det) * s.tri_area, n), 1e-30))[chart]
    turned = np.sign(np.bincount(chart, det * s.tri_area, n))[chart]
    e = 0.25 * (a * a + b * b + c * c + d * d) * k * (1 + 1 / np.maximum(det * turned * k, 1e-3) ** 2)
    e = np.where(det * turned <= 0, 50.0, np.minimum(e, 50.0))
    return np.bincount(chart, e * s.tri_area, n) / np.maximum(full, 1e-30)


def _twins(layout, corners):
    """(chart that is the mirror image of every chart or -1, charts whose image has every corner)"""
    n = layout.s.nf
    twin, same = np.full(n, -1), np.zeros(n, bool)
    if corners is None:
        return twin, same
    of = layout.lab[layout.s.lf]
    c = np.flatnonzero(corners >= 0)
    size = np.bincount(of, minlength=n)
    key, count = np.unique(pair_key(of[c], of[corners[c]], n), return_counts=True)
    a, b = key // n, key % n
    k = count > 0.8 * size[a]
    twin[a[k]] = b[k]
    same[a[count == size[a]]] = True
    k = twin >= 0
    k[k] = twin[twin[k]] == np.flatnonzero(k)
    twin[~k] = -1
    return twin, same


class Model:
    """A surface with its seams and the best layout found so far.

    cost, vis     price of every edge per length, visibility of every vertex
    sym           its mirror image or None
    on            faces that take part, the others get their layout elsewhere
    hard, fixed   creases and seams that stay when islands are joined
    todo          faces of the charts that changed since the last solve
    touched       faces of all charts that were ever split

    Per chart: score of the layout, over: how often it lies on itself, its energy and the energy of the ``spare``
    layout, the best one without overlap.
    """

    def __init__(self, s, seam, cost, vis, sheet, sym=None, on=None):
        self.s, self.seam, self.cost, self.vis, self.sheet, self.sym = s, seam, cost, vis, sheet, sym
        self.on = np.ones(s.nf, bool) if on is None else on
        self.hard, self.fixed = np.zeros(s.ne, bool), np.zeros(s.ne, bool)
        self.corners = None if sym is None else sym.corners(s)
        self.todo, self.touched = self.on.copy(), np.zeros(s.nf, bool)
        self.score, self.energy, self.free = (np.full(s.nf, INF) for _ in range(3))
        self.over = np.zeros(s.nf, int)
        self.uv, self.spare = np.zeros((len(s.lv), 2)), np.zeros((len(s.lv), 2))

    def relabel(self):
        """Takes over changed seams and forgets the layout of the charts on the faces ``todo``."""
        self.layout = layout = Layout(self.s, self.seam)
        new = np.unique(layout.lab[self.todo])
        self.score[new] = self.free[new] = INF
        self.over[new] = 0
        self.twin, self.same = _twins(layout, self.corners)

    @property
    def placed(self):
        """The charts at their places."""
        if self.layout.uv is not self.uv:
            self.layout = self.layout.at(self.uv)
        return self.layout

    def charts(self, faces):
        return np.unique(self.layout.lab[faces])

    def pick(self, which=None):
        """Faces of the charts to solve, those ``which`` marks. Of two mirrored charts only one, see :meth:`reflect`."""
        q = np.arange(self.s.nf)
        k = ~((self.twin >= 0) & (self.twin < q) & self.same)
        return self.todo & (k if which is None else k & which)[self.layout.lab]

    def reflect(self):
        """Hands the layout of a chart to its mirror image."""
        lab = self.layout.lab
        q = np.arange(self.s.nf)
        t = np.flatnonzero((self.twin > q) & self.same & np.isin(q, lab[self.todo]))
        if not len(t):
            return
        for x in (self.score, self.over, self.energy, self.free):
            x[self.twin[t]] = x[t]
        c = np.flatnonzero(np.isin(lab, t)[self.s.lf])
        uv, spare = self.uv.copy(), self.spare
        for x in (uv, spare):
            x[self.corners[c]] = x[c] * [-1, 1]
        self.uv = uv

    def value(self, charts, layout):
        """What charts of a layout cost all in all: seams, islands, stretch and wasted room."""
        s, sheet = self.s, self.sheet
        area = sheet.area
        on = np.isin(layout.lab, charts)
        e = np.flatnonzero(layout.seam & ~s.border)
        a, b = on[s.ef[e]].T
        total = float((s.el * self.cost)[e][a | b].sum()) / math.sqrt(area)
        t = on[s.tri_f]
        q = s.measured(layout.uv[s.tc], layout.lab[s.tri_f])[t]
        surface = s.tri_area[t]
        seen = surface * (0.5 + 0.5 * np.clip(self.vis, 0.0, 1.0)[s.tri[t]].mean(1))
        total += float(weigh(penalty(q, surface, seen), surface, area, sheet.lam))
        for q in charts:
            k = layout.scale(q)
            outer = layout.outline(q)
            gap = room_of(layout.uv[outer] * k, sheet.side) - abs(layout.signed_area(outer)) * k * k
            around = sum(float(s.el[s.le[c]].sum()) for c in layout.loops[q])
            width = 2 * float(s.farea[layout.lab == q].sum()) / around
            total += sheet.waste * gap / area + self.island(width)
        return total

    def island(self, width):
        """Price of an island of that mean width."""
        return cuts.ISLE * (1.0 + min(max(cuts.THIN / max(width * self.sheet.px, 1e-9) - 1.0, 0.0), 6.0))

    def whole(self, q):
        """What chart q costs in its spare layout, without the seams around it."""
        if not np.isfinite(self.free[q]):
            return INF
        s, layout = self.s, self.layout.at(self.spare)
        e = np.flatnonzero(self.seam & ~s.border)
        a, b = (layout.lab[s.ef[e]] == q).T
        return self.value([q], layout) - float((s.el * self.cost)[e][a ^ b].sum()) / math.sqrt(self.sheet.area)

    def judge(self, only, r, got):
        """Takes over the charts on the faces ``only`` that came out better, the places ``got`` belong to their surface
        r. Returns how often every chart lies on itself now."""
        s = self.s
        uv = self.uv.copy()
        uv[r.li] = got
        lab = self.layout.lab
        charts = lab[only]
        energy = _dirichlet(r, got[r.tc], charts[r.tri_f], s.nf)
        over = self.layout.at(uv).laps(only)
        score = energy + 0.002 * np.minimum(over, 20)
        on = np.zeros(s.nf, bool)
        on[charts] = True
        better = on & ((score < self.score - 0.002) | ~np.isfinite(self.score))
        self.score[better], self.over[better], self.energy[better] = score[better], over[better], energy[better]
        k = better[lab][s.lf]
        self.uv = np.where(k[:, None], uv, self.uv)
        better = on & (over == 0) & (energy < self.free - 0.002)
        self.free[better] = energy[better]
        k = better[lab][s.lf]
        self.spare[k] = uv[k]
        return over

    def settle(self, charts):
        """Takes the spare layout for some charts."""
        if len(charts):
            self.over[charts] = 0
            self.energy[charts] = self.score[charts] = self.free[charts]
            k = np.isin(self.layout.lab, charts)[self.s.lf]
            self.uv = np.where(k[:, None], self.spare, self.uv)

    def with_twin(self, q):
        """Chart q and its mirror image."""
        return [q] if self.twin[q] < 0 else np.unique([q, self.twin[q]])


# ---------------------------------------------------------------------------
# Layouts
# ---------------------------------------------------------------------------


def _projected(s, chart, n):
    """Places of all corners with each of n charts projected onto the plane it faces"""
    f, c = chart[s.tri_f], chart[s.lf]
    z = np.stack([np.bincount(f, s.tri_n[:, k], n) for k in range(3)], 1)
    z /= np.maximum(np.linalg.norm(z, axis=1), 1e-30)[:, None]
    x = np.cross(z, np.eye(3)[np.argmin(np.abs(z), 1)])
    x /= np.maximum(np.linalg.norm(x, axis=1), 1e-30)[:, None]
    p = s.co[s.lv]
    return np.stack([(p * x[c]).sum(1), (p * np.cross(z, x)[c]).sum(1)], 1)


def solve(models, solver, quick=False):
    """Lays every chart that changed flat with the way that does it best, without overlap if there is one: projected
    when it is flat, then the closed-form solver, exact on everything that unrolls, then the one for the least
    stretch."""

    def run(only, method, steps=0):
        on = [(m, f, *m.s.sub(f)) for m, f in zip(models, only) if f.any()]
        parts = [(r, m.seam[ei] & ~r.border) for m, _f, r, _vi, ei in on]
        got = solver.relax(parts, steps) if method == 'LEAST_STRETCH' else solver.unwrap(parts, method)
        return {id(m): m.judge(f, r, uv) for (m, f, r, _vi, _ei), uv in zip(on, got)}

    def pick(which):
        return [m.pick(which(m)) for m in models]

    for m in models:
        m.relabel()
    only = pick(lambda m: None)
    if not any(f.any() for f in only):
        return
    for m, f in zip(models, only):
        if f.any():
            r = m.s.sub(f)[0]
            m.judge(f, r, _projected(r, m.layout.lab[f], m.s.nf))
    only = pick(lambda m: m.score > 1.0002)
    if any(f.any() for f in only):
        run(only, 'CONFORMAL')
    only = pick(lambda m: m.score > 1.004)
    size = sum(int(f[m.s.tri_f].sum()) for m, f in zip(models, only))
    if size:
        steps = 10 if quick else int(min(max(1.5e6 / size, 8), 40))
        run(only, 'LEAST_STRETCH', steps)
        if not quick:
            only = pick(lambda m: (m.over > 0) | (m.energy > 1.3))
            if any(f.any() for f in only):
                run(only, 'ANGLE_BASED')
            only = pick(lambda m: m.over > 0)
            n = 1
            while n < steps and any(f.any() for f in only):
                over = run(only, 'LEAST_STRETCH', n)
                # one that lies on itself now only gets worse with more steps
                only = [f & (over[id(m)] == 0)[m.layout.lab] if f.any() else f for m, f in zip(models, only)]
                n *= 2
    for m in models:
        m.settle(np.flatnonzero((m.over > 0) & (m.free < m.energy + NEAR)))
        m.reflect()


def _copies(s, k):
    """A surface made of k copies of the surface s"""
    n = np.arange(k)

    def rep(a, step):
        return (a[None] + (n * step).reshape((k,) + (1,) * a.ndim)).reshape((-1,) + a.shape[1:])

    c = len(s.lv)
    return Surface(
        np.tile(s.co, (k, 1)),
        rep(s.ev, s.nv),
        rep(s.ls, c),
        np.tile(s.lt, k),
        rep(s.lv, s.nv),
        rep(s.le, s.ne),
        rep(s.tri, s.nv),
        rep(s.tri_f, s.nf),
        rep(s.tc, c),
    )


def _trial(model, q, sets, solver):
    """Unwraps chart q once for every set of cuts: [(what the result costs, share of the surface that lies on
    itself)]"""
    s = model.s
    r, vi, ei = s.sub(model.layout.lab == q)
    k = len(sets)
    seam = np.tile(model.seam[ei] & ~r.border, k)
    for i, es in enumerate(sets):
        seam[np.searchsorted(ei, es) + i * r.ne] = True
    m = Model(_copies(r, k), seam, np.tile(model.cost[ei], k), np.tile(model.vis[vi], k), model.sheet)
    solve([m], solver, quick=True)
    return _values(m, r.nf)


def _values(m, nf):
    """[(what a copy costs, share of the surface that lies on itself)] for a model of copies with nf faces each"""
    layout = m.placed
    out = []
    for i in range(m.s.nf // nf):
        charts = np.unique(layout.lab[i * nf : (i + 1) * nf])
        lap = 0.0
        for c in charts[m.over[charts] > 0].tolist():
            pairs, cell = layout.overlap(c)
            lap += len(pairs) * cell * layout.scale(c) ** 2
        out.append((m.value(charts, layout), lap / m.sheet.area))
    return out


def split(model, solver, todo=None):
    """Cuts charts that lie on themselves or waste room, returns whether there were any. ``todo`` then marks what
    changed."""
    s, sheet = model.s, model.sheet
    layout, twin = model.placed, model.twin
    todo = model.on if todo is None else todo
    changed = np.zeros(s.nf, bool)
    stretched = []
    for n in range(40):
        new = set()
        for q in np.unique(layout.lab[todo]).tolist():
            t = int(twin[q])
            if q not in layout.loops or 0 <= t < q and layout.lab[t] == t:
                continue
            lap = len(layout.overlap(q)[0])
            if n and lap:
                # another round with a fresh layout
                continue
            found = splits(layout, q, model.cost, sheet.area, sheet.waste, model.sym if t == q else None)[:6]
            if not found or not lap and found[0][0] > -0.04:
                continue
            k = 0
            spare = model.whole(q) if lap else INF
            if lap and (len(found) > 1 or np.isfinite(spare)):
                tried = _trial(model, q, [f[1] for f in found], solver)
                worth = [v + 0.15 * (o > 0) + LAP * o for v, o in tried]
                k = int(np.argmin(worth))
                if spare < worth[k]:
                    stretched.append(q)
                    continue
            es = found[k][1]
            if t >= 0 and t != q:
                image = model.sym.e[es]
                es = es + image.tolist() if (image >= 0).all() else es
            new.update(e for e in es if not model.seam[e])
        if not new:
            break
        es = np.fromiter(new, int)
        model.seam[es] = True
        todo = np.zeros(s.nf, bool)
        todo[s.ef[es].ravel()] = True
        changed |= todo
        layout = Layout(s, model.seam, model.uv)
        twin = _twins(layout, model.corners)[0]
    if stretched:
        t = model.twin[stretched]
        model.settle(np.unique(np.concatenate([stretched, t[t >= 0]])).astype(int))
    model.touched |= changed
    model.todo = np.isin(layout.lab, layout.lab[changed])
    return bool(changed.any())


def part(models, solver, rounds=4):
    """Lays the charts flat and cuts them until none lies on itself, wastes much room or costs more than it has to."""
    solve(models, solver)
    for _ in range(rounds):
        if not any([split(m, solver) for m in models]):
            break
        solve(models, solver)
    clear(models, solver)


def clear(models, solver):
    """Cuts off what still lies on top of something else. Pieces that keep the stretch of the chart they come from are
    laid flat anew."""
    for m in models:
        m.todo = detach(m) & (m.energy > 1.05)[m.layout.lab]
    if not any(m.todo.any() for m in models):
        return
    kept = [(m, m.todo.copy(), m.uv.copy(), m.energy.copy()) for m in models]
    solve(models, solver)
    for m, todo, uv, energy in kept:
        worse = todo & ((m.over > 0) | ~(m.energy < energy))[m.layout.lab]
        name = np.unique(m.layout.lab[worse])
        m.uv = np.where(worse[m.s.lf][:, None], uv, m.uv)
        m.over[name], m.energy[name], m.score[name] = 0, energy[name], energy[name]


def detach(model):
    """Cuts off what still lies on top of something else and leaves the rest of the layout as it is, so nothing new can
    overlap. Returns the faces of the charts that were cut."""
    s, sheet = model.s, model.sheet
    changed = np.zeros(s.nf, bool)
    for n in range(60):
        bad = model.charts(model.on)
        bad = bad[model.over[bad] > 0]
        t = model.twin[bad]
        bad = bad[~((t >= 0) & (t < bad) & (model.over[t] > 0))]
        if not len(bad):
            break
        layout = model.placed
        cut = []
        for q in bad.tolist():
            t = int(model.twin[q])
            found = splits(layout, q, model.cost, sheet.area, sheet.waste, model.sym if t == q else None)
            best = max(found, key=lambda f: min(f[3], 0.6) - 10.0 * f[2], default=None)
            if np.isfinite(model.free[q]):
                spare = model.value([q], layout.at(model.spare))
                if spare < model.value([q], layout) + (0.3 if best is None else best[2]) + 0.05:
                    model.settle(model.with_twin(q))
                    continue
            if best is None or best[3] < 0.1 or n > 24:
                es = layout.peel(q)
                if not len(es):
                    model.over[q] = -1
                    continue
            else:
                es = np.array(best[1])
            cut.append(es)
            if t >= 0:
                image = model.sym.e[es]
                cut.append(image[image >= 0])
        if not cut:
            continue
        es = np.unique(np.concatenate(cut))
        model.todo = np.isin(layout.lab, layout.lab[s.ef[es].ravel()])
        changed |= model.todo
        model.seam[es] = True
        model.relabel()
        lab = model.layout.lab
        new = np.unique(lab[model.todo])
        single = np.isin(lab, new[np.bincount(lab, minlength=s.nf)[new] == 1])
        if single.any():
            r = s.sub(single)[0]
            model.uv = model.uv.copy()
            model.uv[r.li] = _projected(r, lab[single], s.nf)
        layout = model.placed
        model.over[new] = layout.laps(model.todo)[new]
        energy = _dirichlet(s, layout.uv[s.tc], lab[s.tri_f], s.nf)
        model.energy[new] = model.score[new] = energy[new]
    return changed


# ---------------------------------------------------------------------------
# Joining by the real layout
# ---------------------------------------------------------------------------


def _fits(layout, group, es):
    """Lays the charts ``group`` side by side along the seams es, stiff. (gap along the seams relative to their length,
    share of the smallest chart that ends up on top of another)"""
    s, lab = layout.s, layout.lab
    c = np.flatnonzero(layout.rim & np.isin(s.le, es) & (s.twin >= 0))
    c = c[lab[s.lf[c]] < lab[s.lf[s.twin[c]]]]
    pos = layout.uv.copy()
    size = {q: s.farea[lab == q].sum() for q in group}
    order = sorted(group, key=lambda q: -size[q])
    for q in group:
        pos[lab[s.lf] == q] *= layout.scale(q)
    done, gap = {order[0]}, 0.0
    while len(done) < len(group):
        for q in order:
            t = s.twin[c]
            a, b = lab[s.lf[c]], lab[s.lf[t]]
            one, two = np.isin(a, list(done)) & (b == q), np.isin(b, list(done)) & (a == q)
            if q in done or not (one | two).any():
                continue
            here = pos[np.concatenate([c[one], s.nxt[c[one]], s.nxt[t[two]], t[two]])]
            there = pos[np.concatenate([s.nxt[t[one]], t[one], c[two], s.nxt[c[two]]])]
            w = s.el[np.concatenate([s.le[c[one]]] * 2 + [s.le[c[two]]] * 2)][:, None]
            ca, cb = (here * w).sum(0) / w.sum(), (there * w).sum(0) / w.sum()
            x, y = here - ca, there - cb
            turn = math.atan2(
                float((w[:, 0] * (y[:, 0] * x[:, 1] - y[:, 1] * x[:, 0])).sum()), float((w * y * x).sum())
            )
            turn = np.array([[math.cos(turn), math.sin(turn)], [-math.sin(turn), math.cos(turn)]])
            off = math.sqrt(float((w * (y @ turn - x) ** 2).sum() / w.sum()))
            gap = max(gap, off / (0.5 * float(w.sum())))
            k = lab[s.lf] == q
            pos[k] = (pos[k] - cb) @ turn + ca
            done.add(q)
            break
        else:
            return 1.0, 1.0
    one = layout.at(pos)
    name = min(group)
    one.lab = np.where(np.isin(lab, list(group)), name, lab)
    one.rim = layout.rim & ~np.isin(s.le, es)
    pairs, cell = one.overlap(name)
    return gap, len(pairs) * cell / max(min(size.values()), 1e-30)


def refine(models, solver, most=6):
    """Joins neighbors again and sews up slits around the charts that were cut where the real layout shows that nothing
    is lost by it."""
    dead = [set() for _ in models]
    for _ in range(most):
        plans = [p for m, d in zip(models, dead) for p in _joins(m, d)]
        if not plans:
            return
        old = {
            id(m): (m.placed, m.score.copy(), m.over.copy(), m.energy.copy(), m.seam.copy()) for m in models
        }
        for m in models:
            m.todo = np.zeros(m.s.nf, bool)
        for m, _dead, _key, both in plans:
            for group, es, extra in both:
                m.seam[es] = False
                m.seam[extra] = True
                m.todo |= np.isin(m.layout.lab, list(group))
        solve(models, solver)
        back = {id(m): [] for m in models}
        for m, dead_, key, both in plans:
            before = old[id(m)][0]
            gain = 0.0
            for group, _es, _extra in both:
                now = m.charts(np.isin(before.lab, list(group)))
                gain += m.value(sorted(group), before) - m.value(now, m.placed) - 5.0 * bool((m.over[now] > 0).any())
            if gain <= 0:
                dead_.add(key)
                back[id(m)] += both
        for m in models:
            before, score, over, energy, seam = old[id(m)]
            uv = m.uv.copy()
            for group, es, extra in back[id(m)]:
                m.seam[es] = True
                m.seam[extra] = seam[extra]
                k = np.isin(before.lab, list(group))[m.s.lf]
                uv[k] = before.uv[k]
            m.uv = uv
            m.todo = np.zeros(m.s.nf, bool)
            m.relabel()
            for group, _es, _extra in back[id(m)]:
                q = sorted(group)
                m.score[q], m.over[q], m.energy[q], m.free[q] = score[q], over[q], energy[q], INF


def _joins(m, dead):
    """Joins of a model that look worth a try, at most one per chart: [(model, dead, key, [(charts, edges that open,
    extra cuts)])], the second of the pair is the mirror image. dead: keys of joins that failed, takes in those that
    cannot be"""
    if not m.touched.any():
        return []
    merge = cuts.Merge(
        m.s,
        m.vis,
        m.cost,
        m.seam,
        m.sym,
        m.sheet.lam,
        m.sheet.px,
        hard=m.hard,
        fixed=m.fixed,
        only=m.charts(m.touched),
    )
    gains = [merge.gain(k, es) for k, es in merge.pairs().items() if set(k) & merge.want]
    used, out = set(), []
    for _gain, es, extra, group in sorted((g for g in gains if g is not None and g[0] > 0.01), key=lambda g: -g[0]):
        key = np.sort(es).tobytes()
        if group & used or key in dead:
            continue
        gap, lap = _fits(m.placed, group, es)
        if gap > 0.12 or lap > 0.02:
            dead.add(key)
            continue
        both = [(group, es, extra)]
        twin, image = merge.twin(es), merge.image(extra)
        if twin is not None and not set(twin[0]) & (group | used) and (image >= 0).all():
            both.append((set(twin[0]), twin[1], image))
        for g, _es, _extra in both:
            used |= g
        out.append((m, dead, key, both))
    return out


# ---------------------------------------------------------------------------
# All of it
# ---------------------------------------------------------------------------


class Job:
    """One object to unwrap.

    s            its surface, cut open along the seams it has to have
    vis          visibility of every vertex, 0..1, below 0 where the seams are wanted
    sheet        what it shares a texture with
    style        'HARD': islands follow the creases, 'ORGANIC': seams hide and limbs come off, 'KEEP': only the seams it
                 has, more for parts that cannot be laid flat with those, 'QUICK': projections
    factor       price of every edge relative to the usual, None: 1
    angle        turn between two faces that makes a crease
    sharp, soft  edges that are always creases, edges that are only creases when they are among those, or None
    parts        whether neck and limbs come off

    :func:`unwrap` adds the seams (per edge) and uv (per corner), every chart at a place of its own, and counts in
    ``found`` what it came across.
    """

    def __init__(self, s, vis, sheet, style='ORGANIC'):
        self.s, self.vis, self.sheet, self.style = s, vis, sheet, style
        self.factor = self.sharp = self.soft = None
        self.angle, self.parts = CREASED, True
        self.found = dict.fromkeys(('parts', 'cavities', 'mirrored', 'copies'), 0)


class _Piece:
    """A connected part r of a job, vi and ei: its vertices and edges there."""

    def __init__(self, job, r, vi, ei):
        self.job, self.r, self.vi, self.ei = job, r, vi, ei
        self.size = r.nv, r.ne, r.nf, len(r.lv)

    def prepare(self, front, face_):
        """Notes its mirror image, visibility and edge costs."""
        job = self.job
        factor = 1.0 if job.factor is None else job.factor[self.ei]
        self.sym, self.vis, self.cost, self.price = _prepare(self.r, job.vis[self.vi], front, job, face_, factor)

    def again(self, other):
        """How the piece ``other`` matches when it is the same with the same marks, see :func:`same_part`."""
        a, b = other.job, self.job
        if (a.style, a.angle, a.parts) != (b.style, b.angle, b.parts) or not a.sheet.like(b.sheet):
            return None
        same = same_part(other.r, self.r)
        if same is None:
            return None
        for x, y in ((a.factor, b.factor), (a.sharp, b.sharp), (a.soft, b.soft)):
            if (x is None) != (y is None) or x is not None and (x[other.ei] != y[self.ei[same[1]]]).any():
                return None
        return same


def _worth(s, seam, cost, vis, sheet, solver):
    """What seams cost by a real unwrap on a surface that is all there is: (all in all, without the seams themselves)"""
    m = Model(s, seam, cost, vis, sheet)
    solve([m], solver)
    worth, lap = _values(m, s.nf)[0]
    worth = (worth + 0.15 * (lap > 0) + LAP * lap) * math.sqrt(sheet.area / s.total)
    return worth, worth - float((s.el * cost)[seam].sum()) / math.sqrt(s.total)


def _prepare(s, vis, front, job, face_, factor=1.0):
    """(mirror image, visibility made symmetric, edge cost for rings and for all other cuts) of a surface"""
    sym = Mirror.find(s)
    if sym is not None:
        vis = np.where(sym.v >= 0, 0.5 * (vis + vis[sym.v]), vis)
    cost = cuts.edge_weight(s, vis, sym, front) * factor
    return sym, vis, cost, cost * face.scalp(s, sym, face_, vis) if _headed(s, vis, job, face_) else cost


def _headed(s, vis, job, face_):
    """Whether the seams of a head are what a surface needs"""
    return job.style == 'ORGANIC' and face_ is not None and face.headed(s, vis, face_)


def _search(s, vis, cost, price, sym, job, face_, solver, creases=None, light=None):
    """(seams, those of them that stay when islands are joined, creases that still count) of a connected surface.
    cost: of the edges for rings, price: for all other cuts, face_: the face on the model or None, creases: seams of a
    hard surface"""
    sheet = job.sheet
    held = np.zeros(s.ne, bool)
    base = creases
    head_ = _headed(s, vis, job, face_)
    if job.style == 'ORGANIC':
        if head_:
            ring = face.neck(s, vis, cost, sym, face_) if job.parts else None
            held = s.mask(face.underside(s, vis, face_)) if ring is None else ring
        base = held
        if s.nv > 100:
            if job.parts:
                base = cuts.limbs(s, cost, sym, base)
                job.found['parts'] += _strands(s, base)
            head = INF if face_ is None else 15.0 * face_.height**2
            more = cuts.cavities(s, vis, cost, sym, base, head)
            job.found['cavities'] += _strands(s, more & ~base)
            held = held | more & ~base
            base = more
        if head_:
            line = s.mask(face.nape(s, vis, sym, face_, held))
            held, base = held | line, base | line

    def head(base):
        """The seams with nothing beside the line down the back of the head, unless more of them pay a lot"""
        seam = cuts.search(s, vis, cost * face.scalp(s, sym, face_, vis, 1e3), sym, sheet.lam, base, light)
        seam = face.tidy(s, vis, sym, face_, seam, base)
        nose = s.face_at(face.front_of(s, face_))
        lab = s.labels(base)
        r, vi, ei = s.sub(lab == lab[nose])
        few, rest = _worth(r, seam[ei] & ~r.border, cost[ei], vis[vi], sheet, solver)
        if rest > PLAIN:
            more = cuts.search(s, vis, price, sym, sheet.lam, base, light, only=nose)
            many, left = _worth(r, more[ei] & ~r.border, cost[ei], vis[vi], sheet, solver)
            if many < few - MORE and left < 0.7 * rest:
                seam[ei] = more[ei]
        return seam

    def cut(base):
        seam = head(base) if head_ else cuts.search(s, vis, price, sym, sheet.lam, base, light)
        fixed = base if job.style == 'ORGANIC' else None
        merge = cuts.Merge(s, vis, price, seam, sym, sheet.lam, sheet.px, hard=base, fixed=fixed)
        return merge.run(), merge

    seam, merge = cut(base)
    if creases is not None and len(merge.faces) > SHREDS:
        # folds all over a rounded shape shred it and part nothing
        free, other = cut(None)
        if other.total() < 0.2 * merge.total():
            return free, held, held
    return seam, held & seam, held if creases is None else creases


def _lost(s):
    """Whether a surface cannot be laid flat as it is or only stretched beyond use, like a ball with a pinhole"""
    if faults(s, s.border):
        return True
    rim = np.zeros(s.nv, bool)
    rim[s.ev[s.border]] = True
    return float((s.strain(s.solve(2 * math.pi - s.angsum, rim, None)) * s.tri_area).sum()) > s.total


def _strands(s, seam):
    """Number of rings and lines the seams form"""
    es = np.flatnonzero(seam & ~s.border)
    return len(np.unique(s.strands(es)[2])) if len(es) else 0


def _explore(p, vis, job, face_, front, solver):
    """:class:`Model` of a light copy with the seams of every connected piece"""
    sym, vis, cost, price = _prepare(p, vis, front, job, face_)
    seam, fixed = np.zeros(p.ne, bool), np.zeros(p.ne, bool)
    for r, vi, ei in p.parts():
        own = None if sym is None else sym.sub(vi, ei)
        seam[ei], fixed[ei], _creases = _search(r, vis[vi], cost[ei], price[ei], own, job, face_, solver)
    m = Model(p, seam, price, vis, job.sheet, sym)
    m.fixed = fixed
    return m


def _plan(job, seen, face_, front, solver):
    """Looks for the seams of a job and gives it a :class:`Model`. Returns (pieces solved on a light copy: [(model of
    the copy, piece)], pieces that are others again: [(original, piece, how they match)]).
    seen: pieces of all jobs so far by their size"""
    s = job.s
    seam, fixed, hard, on = np.zeros(s.ne, bool), np.zeros(s.ne, bool), np.zeros(s.ne, bool), np.ones(s.nf, bool)
    cost, vis = np.ones(s.ne), job.vis
    mirror = Mirror(np.full(s.nv, -1), np.full(s.ne, -1), np.zeros(s.nv), np.zeros(s.nv, bool), -1, 0.0)
    copies, twins = [], []

    def light(r, vis, cost, sym):
        """Seams of a dense region found on a light copy"""
        if r.nv <= 1.3 * LIGHT:
            return None
        p, pv = lighter(r, vis, plane_of(r, sym), LIGHT, solver.scene)
        return transfer(p, _explore(p, pv, job, None, front, solver).seam, r, cost, sym)

    for r, vi, ei in s.parts():
        piece = _Piece(job, r, vi, ei)
        twin = next(((a, same) for a in seen.get(piece.size, ()) for same in [piece.again(a)] if same), None)
        if twin:
            twins.append((twin[0], piece, twin[1]))
            on[r.fi] = False
            continue
        seen.setdefault(piece.size, []).append(piece)
        piece.prepare(front, face_)
        sym = piece.sym
        job.found['mirrored'] += sym is not None and r.total > 0.3 * s.total
        cost[ei] = piece.price
        if sym is not None:
            mirror.v[vi] = np.where(sym.v >= 0, vi[sym.v], -1)
            mirror.e[ei] = np.where(sym.e >= 0, ei[sym.e], -1)
            mirror.side[vi], mirror.on[vi] = sym.side, sym.on
        if job.style == 'KEEP' and not _lost(r):
            continue
        creases = None
        if job.style == 'HARD':
            sharp, soft = (None if a is None else a[ei] for a in (job.sharp, job.soft))
            creases = cuts.creases(r, job.angle, sharp, soft)
            creases = creases if creases.any() else None
        plane = plane_of(r, sym) if creases is None else None
        dense = r.nv > 1.3 * LIGHT
        rough = plane is not None and (sym is None or (sym.e < 0).any())
        if rough and not dense and _headed(r, piece.vis, job, face_) and face.bust(r, face_):
            rough = False  # its one line follows the edges best right here
        if creases is None and (dense or rough):
            p, pv = lighter(r, piece.vis, plane, LIGHT, solver.scene)
            copies.append((_explore(p, pv, job, face_, front, solver), piece))
            on[r.fi] = False
        else:
            seam[ei], fixed[ei], hard[ei] = _search(
                r, piece.vis, piece.cost, piece.price, sym, job, face_, solver, creases, light
            )
    job.model = m = Model(s, seam, cost, vis, job.sheet, mirror if (mirror.v >= 0).any() else None, on)
    m.fixed, m.hard = fixed, hard
    return copies, twins


def _enlarge(jobs, copies, face_, solver):
    """Brings the seams of the light copies back to the full surfaces and lays those flat."""
    models = [j.model for j in jobs]
    for m in models:
        m.todo = np.zeros(m.s.nf, bool)
    lent = []
    for copy, piece in copies:
        r, m = piece.r, piece.job.model
        seam = transfer(copy.s, copy.seam, r, piece.price, piece.sym)
        if seam is None:
            seam = _search(r, piece.vis, piece.cost, piece.price, piece.sym, piece.job, face_, solver)[0]
        else:
            lent.append((copy, piece))
        m.seam[piece.ei[seam]] = True
        m.on[r.fi] = m.todo[r.fi] = True
    solve(models, solver)
    for copy, piece in lent:
        _borrow(piece.job.model, piece.r.fi, copy)
    # the full surface can fold where its light copy did not
    for _ in range(3):
        for m in models:
            m.todo = m.on & (m.over > 0)[m.layout.lab]
        if not any([split(m, solver, m.todo) for m in models if m.todo.any()]):
            break
        solve(models, solver)
    clear(models, solver)


def _borrow(m, faces, copy):
    """Gives the charts on some faces of a model that lie on themselves the layout of its light copy where that
    works."""
    s, layout = m.s, m.placed
    on = np.zeros(s.nf, bool)
    on[faces] = True
    bad = np.unique(layout.lab[on & m.pick(m.over > 0)])
    if not len(bad):
        return
    lender = Lender(copy.s, copy.layout.lab, copy.uv)
    uv = m.uv.copy()
    for q in bad.tolist():
        corners, places = lender.lend(layout, q)
        uv[corners] = places
    energy = _dirichlet(s, uv[s.tc], layout.lab[s.tri_f], s.nf)
    over = layout.at(uv).laps()
    good = bad[(over[bad] == 0) & (energy[bad] < m.energy[bad] + 0.12)]
    if len(good):
        k = np.isin(layout.lab, good)[s.lf]
        m.uv = np.where(k[:, None], uv, m.uv)
        m.over[good] = 0
        m.energy[good] = m.score[good] = energy[good]
        m.reflect()


def _apart(m):
    """Layout with a place of its own for every chart: those that were cut off where they lay still touch the rest"""
    s, uv = m.s, m.uv
    names, chart = np.unique(s.labels(m.seam)[s.lf], return_inverse=True)
    lo, hi = np.full((len(names), 2), INF), np.full((len(names), 2), -INF)
    np.minimum.at(lo, chart, uv)
    np.maximum.at(hi, chart, uv)
    n = math.ceil(math.sqrt(len(names)))
    i = np.arange(len(names))
    step = 1.1 * float((hi - lo).max()) + 1e-6
    return uv - lo[chart] + step * np.stack([i % n, i // n], 1)[chart]


def _project(jobs):
    """Layouts for a blockout: projections along the main directions"""
    with Solver() as solver:
        places = solver.project([(j.s, np.zeros(j.s.ne, bool)) for j in jobs])
    for j, uv in zip(jobs, places):
        j.model = m = Model(j.s, Layout.lying(j.s, uv).seam, np.ones(j.s.ne), j.vis, j.sheet)
        m.relabel()
        m.uv = uv
        m.over = m.placed.laps()
        detach(m)


def untangle(layout):
    """The layout with the charts that lie on themselves unwrapped again, every one of them at a place of its own."""
    s = layout.s
    bad = np.isin(layout.lab, np.flatnonzero(layout.laps()))
    if not bad.any():
        return layout
    r, _vi, ei = s.sub(bad)
    cut, _vi, back = r.opened(layout.seam[ei] & ~r.border)
    job = Job(cut, np.ones(cut.nv), Sheet(cut.total, style='KEEP'), 'KEEP')
    unwrap([job])
    seam, uv = layout.seam.copy(), layout.uv.copy()
    seam[ei[back[job.seam]]] = True
    uv[r.li] = job.uv
    return Layout(s, seam, uv)


def unwrap(jobs, front=None, faces=(), step=lambda share: None):
    """Finds the seams of all jobs and lays them flat.
    front: direction the model looks or None, faces: :class:`face.Face` on it, no seam runs across one
    step: called with the share of the work that is done"""
    if faces:
        for j in jobs:
            j.vis = face.mark(j.s, j.vis, faces)
    first = faces[0] if faces else None
    twins = []
    if jobs[0].style == 'QUICK':
        _project(jobs)
    else:
        with Solver() as solver:
            copies, seen = [], {}
            for n, j in enumerate(jobs):
                light, same = _plan(j, seen, first, front, solver)
                copies += light
                twins += same
                step(0.4 * (n + 1) / len(jobs))
            every = [j.model for j in jobs] + [c for c, _p in copies]
            part(every, solver)
            step(0.7)
            refine(every, solver)
            step(0.85)
            if copies:
                _enlarge(jobs, copies, first, solver)
    for j in jobs:
        j.seam = j.model.seam
    for a, b, (corners, edges, flip) in twins:
        b.job.seam[b.ei[edges]] = a.job.seam[a.ei]
        b.job.model.uv[b.r.li[corners]] = a.job.model.uv[a.r.li] * ([-1, 1] if flip else [1, 1])
        b.job.found['copies'] += 1
    for j in jobs:
        j.uv = _apart(j.model)
    step(1.0)
