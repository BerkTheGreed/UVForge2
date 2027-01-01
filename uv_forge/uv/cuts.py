"""Where a surface gets cut: creases, rings around limbs and behind openings, the search per region and the joining of
islands that are not worth their seam."""

import heapq
import math

import numpy as np

from .patch import Patch, weigh
from .surface import INF, PI, components, pair_key

MID = 4.0  # how much dearer a seam down the middle of the front is
ISLE = 0.05  # price of one more island
BEND = 2.5  # price of a turn by 90 degrees in edges where a seam has to be straight
THIN = 12.0  # width in pixels below which an island gets dearer, texture bleeds over borders
HIDDEN = 0.12  # visibility below which a spot lies inside a pocket
ELSEWHERE = 0.3  # least visibility outside of the places where seams are wanted


def edge_weight(s, vis, sym=None, front=None):
    """Cost of cutting per length, 1 on average: plain view is dear, creases and hollows are cheap. A seam down the
    middle of the front of a symmetric part is seen first: chest, forehead, muzzle.
    vis: 0..1 per vertex, more where no seam may run, below 0 where they are wanted, front: direction the front looks
    in"""

    def price(v):
        v = np.maximum(v, 0.0)
        return 0.2 + 0.4 * v + 4.0 * v * v + 8.0 * np.maximum(v - 0.5, 0.0)

    if (vis < 0).any():
        vis = np.where(vis < 0, vis, np.maximum(vis, ELSEWHERE))
    angle, hollow = s.folds
    w = price(0.5 * (vis[s.ev[:, 0]] + vis[s.ev[:, 1]]))
    w *= s.total / max(float((price(np.minimum(vis, 1.0)) * s.area).sum()), 1e-30)
    w /= 1.0 + 1.5 * np.minimum(angle / (PI / 2), 1.0)
    w[hollow] *= 0.65
    if sym is not None and front is not None and sym.axis != 2 and abs(front[sym.axis]) < 0.5:
        ahead = np.clip((s.normals @ front - 0.1) / 0.3, 0, 1)[s.ev].mean(1)
        off = np.abs(s.co[s.ev, sym.axis] - sym.mid).max(1)
        w *= 1 + (MID - 1) * ahead * np.clip(1.5 - off / (0.06 * np.ptp(s.co[:, sym.axis])), 0, 1)
    return w


# ---------------------------------------------------------------------------
# Creases
# ---------------------------------------------------------------------------


def creases(s, angle, sharp=None, soft=None, weak=0.4):
    """Seams along the edges that part two surfaces: folds over ``angle`` and marked sharp. ``soft`` edges only when
    marked. A fold that fades for a bit (a dented rim) is closed along the gentler edges in between, a crease that ends
    inside a surface separates nothing and is dropped."""
    inner = ~s.border
    fold = s.folds[0]
    steep = fold > angle + 1e-4
    hard = inner & steep if soft is None else inner & steep & ~soft
    if sharp is not None:
        hard |= marked(s, angle, sharp)
    for _ in range(3):
        more = bridges(s, hard, fold, angle, weak * angle)
        if not more:
            break
        hard[more] = True
    lab = s.labels(hard)
    return hard & (lab[s.ef[:, 0]] != lab[s.ef[:, 1]])


def marked(s, angle, sharp):
    """Edges marked sharp (a mask) that mean a crease: those between faces in one plane do not, and where most of the
    gentle folds are marked it is only shading"""
    inner = ~s.border
    fold = s.folds[0]
    gentle = inner & (fold > math.radians(5)) & (fold <= angle + 1e-4)
    m = gentle & sharp
    if m.sum() >= 6 and m.sum() > 0.5 * gentle.sum():
        m[:] = False
    return m | inner & (fold > angle + 1e-4) & sharp


def bridges(s, hard, fold, angle, least, most=INF, share=0.6):
    """Edges that lead a crease from its loose ends on to the next crease or rim, almost straight and along folds.
    least: smallest fold to follow, most: longest way, share: the same in lengths of the crease"""
    degree = np.bincount(s.ev[hard | s.border].ravel(), minlength=s.nv)
    ends = np.flatnonzero(degree == 1).tolist()
    es = np.flatnonzero(hard)
    if not ends or not len(es):
        return []
    vs, pairs, strand = s.strands(es)
    size = np.bincount(strand[pairs[:, 0]], s.el[es], len(vs))
    room = np.zeros(s.nv)
    room[vs] = np.minimum(share * size[strand], most)
    at, total, closed = s.fans
    adj, el = s.adj, s.el.tolist()
    shut = (hard | s.border | (fold < least)).tolist()
    price = (s.el * (1 + 2 * (1 - np.minimum(fold / angle, 1)))).tolist()
    is_hard, degree = hard.tolist(), degree.tolist()
    out = []
    for a in ends:
        if not room[a]:
            continue
        came = {a: next(h for e, _w, h, _o in adj[a] if is_hard[e])}
        dist, par, done = {a: 0.0}, {}, set()
        heap = [(0.0, 0.0, a)]
        while heap:
            d, length, v = heapq.heappop(heap)
            if v in done:
                continue
            done.add(v)
            if v != a and degree[v] > 0:
                while v in par:
                    v, e = par[v]
                    out.append(e)
                break
            here, full = at[came[v]], total[v]
            for e, w, h, other in adj[v]:
                if shut[e] or w in done:
                    continue
                x = abs(here - at[h])
                if closed[v]:
                    x = min(x, full - x) * 2 * PI / full
                bend = abs(PI - x)
                if bend > 1.1 or length + el[e] > room[a]:
                    continue
                x = d + price[e] + el[e] * bend
                if x < dist.get(w, INF):
                    dist[w] = x
                    par[w] = v, e
                    came[w] = other
                    heapq.heappush(heap, (x, length + el[e], w))
    return out


# ---------------------------------------------------------------------------
# Rings
# ---------------------------------------------------------------------------


def straight(s, price, src, goals, ok):
    """Edges of the cheapest way from one of the vertices src to one of the vertices goals, first those at the goal.
    Every turn costs extra, one by 90 degrees as much as BEND edges. Empty without a way.
    price: of every edge, src: {vertex: price to start there}, ok: whether the way may use a vertex, as a list"""
    at, total, closed = s.fans
    adj, price = s.adj, price.tolist()
    goals = set(goals)
    dist, par, done = {}, {}, set()
    heap = []
    for v, first in src.items():
        for e, w, h, other in adj[v]:
            if ok[w] and first + price[e] < dist.get(other, INF):
                dist[other] = first + price[e]
                par[other] = None
                heap.append((dist[other], other, w, e))
    heapq.heapify(heap)
    while heap:
        d, q, v, e = heapq.heappop(heap)
        if q in done:
            continue
        done.add(q)
        if v in goals:
            es = [e]
            while par[q] is not None:
                q = par[q]
                es.append(q >> 1)
            return es
        here, full, ring, before = at[q], total[v], closed[v], price[e]
        for f, w, h, other in adj[v]:
            if h == q or not ok[w] or other in done:
                continue
            a = abs(here - at[h])
            if ring:
                a = min(a, full - a) * 2 * PI / full
            turn = (PI - a) / (0.5 * PI)
            x = d + price[f] + 0.5 * BEND * turn * turn * (before + price[f])
            if x < dist.get(other, INF):
                dist[other] = x
                par[other] = q
                heapq.heappush(heap, (x, other, w, f))
    return []


def cheapest_loop(s, cost, start, fence, limit, ok, sym=None):
    """Edges of the cheapest closed loop through the vertex ``start`` that steps over the fence an odd number of times,
    turns cost extra. None when there is none within ``limit``.
    cost: price of every edge (INF: closed), ok: vertices the loop may use, both as lists
    sym: given when the loop is its own mirror image, one half is looked for from the plane to the plane"""
    at, total, closed = s.fans
    adj = s.adj
    on = side = None
    if sym is not None:
        on, side = sym.on, sym.side
    dist, par, came, done = {(start, 0): 0.0}, {}, {}, set()
    heap = [(0.0, start, 0)]
    pop, push = heapq.heappop, heapq.heappush

    def way(q):
        es = []
        while q in par:
            q, e = par[q]
            es.append(e)
        # what the way uses twice is a stick and no part of the loop
        es, n = np.unique(es, return_counts=True)
        return es[n == 1]

    while heap:
        d, v, k = pop(heap)
        q = v, k
        if q in done:
            continue
        if d > limit:
            return None
        done.add(q)
        if on is None:
            if v == start and k == 1:
                return way(q)
        elif on[v] and v != start:
            es = way(q)
            image = sym.e[es]
            if (image >= 0).all():
                es, n = np.unique(np.concatenate([es, image]), return_counts=True)
                es = es[n == 1]
                if sum(e in fence for e in es.tolist()) % 2:
                    return es
            continue
        last = came.get(q, -1)
        if last >= 0:
            here, before, full, ring = at[last], cost[par[q][1]], total[v], closed[v]
        for e, w, h, other in adj[v]:
            if not ok[w] or (on is not None and side[w] < -1e-9 and not on[w]):
                continue
            t = w, k ^ (e in fence)
            if t in done:
                continue
            c = cost[e]
            x = d + c
            if last >= 0:
                a = abs(here - at[h])
                if ring:
                    a = (a if a < full - a else full - a) * 2 * PI / full
                x += 1.0 / PI * abs(PI - a) * (before + c)
            if x < dist.get(t, INF):
                dist[t] = x
                par[t] = q, e
                came[t] = other
                push(heap, (x, w, t[1]))
    return None


def best_loop(s, cost, starts, fence, ok, sym, judge, limit=INF):
    """The best of the cheapest loops through each of the vertices ``starts``: (price, edges) or None.
    judge(vertex, edges): price of a loop, None when it does not do"""
    best = None
    for v in starts:
        es = cheapest_loop(s, cost, v, fence, limit if best is None else best[0], ok, sym)
        if es is None or len(es) < 3:
            continue
        price = judge(v, es)
        if price is not None and (best is None or price < best[0]):
            best = price, es
    return best


def _few(vs, n):
    """At most n of the vertices vs, evenly spread"""
    return [vs[i] for i in np.linspace(0, len(vs) - 1, n).astype(int)] if len(vs) > n else vs


def limbs(s, weight, sym=None, base=None, least=0.03):
    """Adds rings around the base of whatever sticks out and is longer than thick to the seams ``base``: arms, legs,
    sleeves, tails. From the tip, or from an open end, the ring that lies ever farther away stays about as long until it
    reaches the body and jumps."""
    out = np.zeros(s.ne, bool) if base is None else base.copy()
    price = np.where(s.border, INF, s.el * weight / math.sqrt(s.total))
    found = []
    for src, d, par in _ends(s):
        tip = src[0]
        if len(src) == 1 and sym is not None and sym.v[tip] >= 0 and not sym.near[tip] and sym.side[tip] < 0:
            # its image does
            continue
        ring = _limb(s, src, d, par, price, sym, least)
        if ring is not None:
            found.append(ring)
    parts = len(np.unique(s.labels(out)))
    for _score, es in sorted(found, key=lambda f: -f[0]):
        both, more = es, 1
        if sym is not None and (sym.e[es] >= 0).all():
            both = np.unique(np.concatenate([es, sym.e[es]]))
            more = 2 if len(both) > len(es) else 1
        m = out.copy()
        m[both] = True
        lab = s.labels(m)
        k = np.flatnonzero(m & ~s.border)
        names, part = np.unique(lab, return_inverse=True)
        around = np.bincount(part[s.ef[k]].ravel(), np.repeat(s.el[k], 2), len(names))
        new = np.unique(part[s.ef[both]])
        area = np.bincount(part, s.farea)[new]
        if (
            len(names) == parts + more
            and (lab[s.ef[k, 0]] != lab[s.ef[k, 1]]).all()
            and area.min() > 0.4 * least * s.total
            and (area > 0.06 * around[new] ** 2).all()
        ):
            out, parts = m, len(names)
    return out


def _ends(s):
    """Where a limb can end: (vertices, distance of every vertex from them, way back) for the long open rims and for the
    places farthest from all others"""
    size = math.sqrt(s.total)
    out = []
    near = np.full(s.nv, INF)

    def add(src):
        d, par = s.spread(src)
        out.append((src, d, par))
        return np.minimum(near, d)

    es = np.flatnonzero(s.border)
    if len(es):
        vs, pairs, strand = s.strands(es)
        length = np.bincount(strand[pairs[:, 0]], s.el[es], len(vs))
        for q in np.argsort(-length)[:12].tolist():
            if length[q] > 0.02 * size:
                near = add(vs[strand == q].tolist())
    middle = (s.co * s.area[:, None]).sum(0) / s.area.sum()
    d = s.spread([int(np.argmin(((s.co - middle) ** 2).sum(1)))])[0]
    p = int(np.argmax(np.where(np.isfinite(d), np.minimum(d, near), -1)))
    for _ in range(10):
        near = add([p])
        p = int(np.argmax(np.where(np.isfinite(near), near, -1)))
        if near[p] < 0.15 * size:
            break
    return out


def _limb(s, src, d, par, price, sym, least):
    """(score, edges) of the ring around the base of the limb that ends in the vertices src, None without one"""
    f0, f1 = s.ef.T
    inner = np.flatnonzero(~s.border)
    far_face = np.zeros(s.nf)
    np.maximum.at(far_face, s.lf, d[s.lv])
    a, b = far_face[f0[inner]], far_face[f1[inner]]
    ts = np.linspace(0, float(far_face.max()), 161)[1:]

    def up_to(key, value):
        order = np.argsort(key)
        return np.concatenate([[0], np.cumsum(value[order])])[np.searchsorted(key[order], ts, side="right")]

    # length of the ring at every distance, the edges it follows zigzag
    around = 0.8 * (up_to(np.minimum(a, b), s.el[inner]) - up_to(np.maximum(a, b), s.el[inner]))
    area = up_to(far_face, s.farea)
    radius = around / (2 * PI)
    best = None
    for i in np.flatnonzero((area > least * s.total) & (area < 0.5 * s.total) & (around > 0)).tolist():
        long = area[i] / around[i] ** 2
        next_ = np.flatnonzero((ts > ts[i] + 0.4 * radius[i]) & (ts <= ts[i] + 2.5 * radius[i]))
        if long < 0.4 or not len(next_):
            continue
        jump = float(np.median(around[next_]) / around[i])
        score = min(long, 1.0) * min(jump, 2.0)
        if jump > 1.25 and (best is None or score > best[0]):
            best = score, i, long, jump
    if best is None:
        return None
    _score, i, long, jump = best
    t, r = float(ts[i]), radius[i]
    far = int(np.argmax(np.where(np.isfinite(d), d, -1)))
    path = [far]
    while par[path[-1]] >= 0:
        path.append(par[path[-1]])
    middle = None
    if sym is not None and (sym.near[src[0]] if len(src) == 1 else sym.near[src].any()):
        middle = sym
    fa, fb = s.face_at(src[0]), s.face_at(far)
    goal = np.zeros(s.nf, bool)
    goal[fb] = True
    fence = s.fence(fa, goal)[1]
    ok = (d > t - 2.0 * r) & (d < t + 2.0 * r)
    if sym is not None and middle is None:
        ok &= sym.on | (sym.side * np.median(np.sign(sym.side[src])) > -1e-9)

    def between(lo, hi, n):
        if middle is None:
            return _few([v for v in path if lo < d[v] < hi], n)
        return _few(np.flatnonzero(sym.on & (d > lo) & (d < hi)).tolist(), n)

    def judge(v, es):
        lab = s.labels(s.border | s.mask(es))
        if lab[fa] == lab[fb] or s.farea[lab == lab[fa]].sum() <= 0.6 * least * s.total:
            return None
        return float(price[es].sum()) * (1 + 0.4 * abs(d[v] - t) / r)

    got = best_loop(s, price.tolist(), between(t - 1.2 * r, t + 1.2 * r, 8), fence, ok.tolist(), middle, judge)
    if got is None or got[0] >= 0.45:
        return None
    if jump <= 1.7:
        # on a stick or a horn the next loop is as long as this one, on a body it is much longer
        length = np.where(s.border, INF, s.el).tolist()
        ring = float(s.el[got[1]].sum())
        ok = (d > t + 0.8 * r).tolist()
        wide = [cheapest_loop(s, length, v, fence, 6.0 * ring, ok, middle) for v in between(t + r, t + 2.2 * r, 4)]
        wide = [float(s.el[es].sum()) for es in wide if es is not None]
        if not wide or min(wide) <= 1.15 * ring:
            return None
    return long * jump, got[1]


def cavities(s, vis, weight, sym=None, base=None, unit=INF):
    """Adds rings just behind the opening of hidden pockets to the seams ``base``: the inside of a mouth, a vase, a
    boot. A pocket closes behind its opening or is a tube deep enough to pull at its surroundings (lips that turn
    inwards). unit: area of the head when a face is known"""
    out = np.zeros(s.ne, bool) if base is None else base.copy()
    a, b = s.ev.T
    hidden = (vis >= 0) & (vis < HIDDEN)
    e = hidden[a] & hidden[b] & ~out
    lab = components(s.nv, a[e], b[e])
    curvature = np.where(s.on_rim, 0.0, 2 * PI - s.angsum)
    area = np.bincount(lab, np.where(hidden, s.area, 0.0), s.nv)
    bend = np.bincount(lab, np.where(hidden, curvature, 0.0), s.nv)
    tube = np.bincount(lab, hidden & s.on_rim, s.nv) > 2
    big = (area > 0.0015 * min(s.total, unit)) & (area < np.where(tube, 0.1, 0.5) * s.total)
    price = np.where(s.border | out, INF, s.el * weight / math.sqrt(s.total))
    for q in np.flatnonzero(big).tolist():
        pocket = (lab == q) & hidden
        across = pocket[a] != pocket[b]
        # its image does
        if not across.any() or sym is not None and not sym.near[pocket].any() and np.median(sym.side[pocket]) < 0:
            continue
        es = _opening(s, pocket, across, not tube[q] or bend[q] > 5.5, curvature, price, sym, out)
        if es is not None:
            out[es] = True
    return out


def _opening(s, pocket, across, shut, curvature, price, sym, seam):
    """Edges of the ring just behind the opening of a pocket and of its mirror image, None without a good one.
    pocket: its vertices, across: edges that lead out of it, shut: it closes behind the opening"""
    a, b = s.ev[across].T
    mouth = np.unique(np.where(pocket[a], b, a))
    d, par = s.spread(mouth.tolist(), pocket)
    deep = np.where(pocket & np.isfinite(d) & (shut | s.on_rim), d, -1.0)
    far = int(np.argmax(deep))
    depth = deep[far]
    if depth <= 0:
        return None
    # the largest area outside of it
    clear = np.bincount(s.lf, pocket[s.lv], s.nf) == 0
    e = ~s.border & clear[s.ef[:, 0]] & clear[s.ef[:, 1]]
    lab = components(s.nf, s.ef[e, 0], s.ef[e, 1])
    clear &= lab == np.argmax(np.bincount(lab, np.where(clear, s.farea, 0.0), s.nf))
    inside = s.face_at(far)
    outside, fence = s.fence(inside, clear)
    if outside is None:
        return None
    own = sym is not None and sym.near[far]

    def judge(_v, es):
        lab = s.labels(seam | s.mask(es))
        if lab[inside] == lab[outside]:
            return None
        off = lab == lab[inside]
        taken = float(s.farea[off].sum())
        room = taken / float(s.el[es].sum()) ** 2
        held = float(curvature[s.verts_of(off) & pocket].sum())
        if taken >= 0.6 * s.total or not (room > 0.13 or held > 4.5 if shut else room > 0.08):
            return None
        return float(price[es].sum())

    path = [far]
    while par[path[-1]] >= 0:
        path.append(par[path[-1]])
    step = float(np.median(s.el[across]))
    cost = price.tolist()
    best = None
    # right behind the opening, deeper only when there is no way around
    for reach in (max(0.15 * depth, 1.5 * step), max(0.3 * depth, 3 * step), 0.6 * depth):
        near = pocket & (d <= reach)
        ok = near.copy()
        ok[mouth] = True
        line = np.flatnonzero(near & sym.on).tolist() if own else []
        middle = sym if line else None
        limit = INF if best is None else best[0]
        starts = _few(line or [v for v in path if near[v]], 12)
        got = best_loop(s, cost, starts, fence, ok.tolist(), middle, judge, limit)
        if got is not None and got[0] < limit:
            best = got
        if best is not None and best[0] < 0.3:
            break
    if best is None or best[0] > 0.45:
        return None
    es = best[1]
    if sym is not None and middle is None and (sym.e[es] >= 0).all():
        es = np.unique(np.concatenate([es, sym.e[es]]))
    return es


# ---------------------------------------------------------------------------
# Regions
# ---------------------------------------------------------------------------


def search(s, vis, weight, sym, lam, base=None, light=None, only=None):
    """Seams that let a connected surface lie flat. The seams ``base`` and loops split it into regions that are searched
    on their own, a mirrored region gets the mirrored cuts.
    light: looks for the seams of a dense region on a copy with fewer faces, returns None when that does not work
    only: a face whose region is the only one to look at"""
    seam = np.zeros(s.ne, bool) if base is None else base & ~s.border
    todo = [np.ones(s.nf, bool)]
    if seam.any():
        lab = s.labels(seam)
        todo = [lab == q for q in (np.unique(lab) if only is None else [lab[only]])]
    for _ in range(100 + 4 * len(todo)):
        if not todo:
            break
        faces = todo.pop()
        r, vi, ei = (s, np.arange(s.nv), np.arange(s.ne)) if faces.all() else s.sub(faces)
        own = None if sym is None else sym.sub(vi, ei)
        apart = False
        m = None
        if light is not None and not seam[ei[~r.border]].any():
            m = light(r, vis[vi], weight[ei], own)
        if m is None:
            p = Patch(r, vis[vi], weight[ei], seam[ei], own, s.total, lam)
            apart = p.run()
            m = np.zeros(r.ne, bool)
            m[p.back[p.seam]] = True
        new = ei[m & ~r.border]
        seam[new] = True
        if apart:
            lab = s.labels(seam)
            todo += [lab == q for q in np.unique(lab[faces])]
        if sym is not None:
            _reflect(s, sym, seam, faces, new, todo, apart)
    return seam


def _reflect(s, sym, seam, faces, new, todo, apart):
    """Hands the cuts ``new`` of a region to its mirror image among the regions ``todo``."""
    image, cuts = sym.v[np.flatnonzero(s.verts_of(faces))], sym.e[new]
    if (image < 0).any():
        return
    for i, m in enumerate(todo):
        if m.sum() != faces.sum() or (m == faces).all() or not s.verts_of(m)[image].all():
            continue
        if (cuts >= 0).all():
            seam[cuts] = True
            todo.pop(i)
            if apart:
                lab = s.labels(seam)
                todo += [lab == q for q in np.unique(lab[m])]
        return


# ---------------------------------------------------------------------------
# Joining
# ---------------------------------------------------------------------------


class Merge:
    """Joins neighboring islands again where the seam between them costs more than the stretch it saves.

    px      pixels per unit of length
    hard    creases, islands only join over them when one is a strip or a speck
    fixed   seams that stay
    only    islands to look at, all without them
    """

    def __init__(self, s, vis, weight, seam, sym, lam, px, hard=None, fixed=None, only=None):
        self.s, self.vis, self.weight, self.seam, self.sym = s, vis, weight, seam, sym
        self.lam, self.px = lam, px
        none = np.zeros(s.ne, bool)
        self.hard = none if hard is None else hard
        self.fixed = none if fixed is None else fixed
        self.lab = s.labels(seam)
        self.faces = {int(q): np.flatnonzero(self.lab == q) for q in np.unique(self.lab)}
        self.want = near = set(self.faces)
        if only is not None:
            self.want = set(only.tolist())
            near = self.want | {q for k in self.pairs() if set(k) & self.want for q in k}
        self.info = {}
        for q in self.faces:
            if q in near:
                self._measure(q)

    def _measure(self, q):
        """Notes (area, length around, triangles, penalty of every triangle) of an island that can be laid flat."""
        s = self.s
        r, vi, ei = s.sub(np.sort(self.faces[q]))
        flat = self._flat(r, vi, ei, self.seam[ei])
        self.info.pop(q, None)
        if flat is not None:
            self.info[q] = r.total, float(r.el[r.border].sum()), r.ti, flat[1]

    def _flat(self, r, vi, ei, seam):
        """(cost of the extra cuts, penalty of every triangle, extra cuts) of a region with these seams. Closed rims are
        opened along the cheapest way. None when it cannot be laid flat."""
        p = Patch(r, self.vis[vi], self.weight[ei], seam.copy(), area=self.s.total, lam=self.lam)
        r = p.s
        p.ground, p.K, _gap = p.state(p.seam)
        if not p.ground.any():
            return None
        extra = []
        for _ in range(4):
            vs, _ends, strand = r.strands(np.flatnonzero(p.seam))
            held = np.bincount(strand, np.where(p.ground[vs], 0.0, p.K[vs]), len(vs))
            hang = vs[np.abs(held[strand]) > 0.2]
            if not len(hang):
                break
            dist, edge, par = p.field(np.flatnonzero(p.ground).tolist(), free=True)
            v = min(hang.tolist(), key=lambda q: dist[q])
            if dist[v] == INF:
                break
            es = p.trace(edge, par, v)
            p.seam[es] = True
            extra += es
            p.ground, p.K, _gap = p.state(p.seam)
        if p.euler(p.seam) < 2:
            return None
        return p.cost(extra), p.bad(r.solve(p.K, p.ground, None)), p.back[np.array(extra, int)]

    def price(self, area, around):
        """What an island costs, more when it is thin."""
        width = 2 * area / max(around, 1e-12)
        return ISLE * (1.0 + min(max(THIN / max(width * self.px, 1e-9) - 1.0, 0.0), 6.0))

    def gain(self, k, es):
        """(gain, edges that open, extra cuts, islands) of joining the islands k = (a, b) over the seams es. A join that
        shares an island with its mirror image is weighed together with it, so both sides stay alike."""
        s = self.s
        _vs, ends, strand = s.strands(es)
        of = strand[ends[:, 0]]
        es = es[of == int(np.argmax(np.bincount(of, s.el[es])))]
        group = set(k)
        twin = self.twin(es)
        if twin is not None:
            pair, image = twin
            if not np.isin(image, es).all():
                if pair == k:
                    # would open one side only
                    return None
                if set(pair) & group:
                    group |= set(pair)
                    es = np.concatenate([es, image[~np.isin(image, es)]])
        info = [self.info.get(q) for q in group]
        if None in info or self.fixed[es].any():
            return None
        if self.hard[es].any():
            if len(info) > 2:
                return None
            wide = [i[0] / max(i[1], 1e-12) for i in info]
            if min(wide) >= 0.25 * max(wide) and info[int(np.argmin(wide))][0] * self.px**2 >= 24**2:
                return None
        r, vi, ei = s.sub(np.sort(np.concatenate([self.faces[q] for q in group])))
        seam = self.seam.copy()
        seam[es] = False
        if not (seam[ei] | r.border).any():
            return None
        flat = self._flat(r, vi, ei, seam[ei])
        if flat is None:
            return None
        cost, bad, extra = flat
        x = np.zeros(len(s.tri))
        x[r.ti] = bad
        for i in info:
            x[i[2]] -= i[3]
        loss = float(weigh(x[r.ti], r.tri_area, s.total, self.lam))
        area = sum(i[0] for i in info)
        around = sum(i[1] for i in info) - 2 * float(s.el[es].sum())
        gain = float((s.el * self.weight)[es].sum()) / math.sqrt(s.total) - cost - loss
        gain += sum(self.price(i[0], i[1]) for i in info) - self.price(area, around)
        return gain, es, ei[extra], group

    def twin(self, es):
        """(islands, edges) of the mirror image of the seams es, None without one."""
        if self.sym is None:
            return None
        m = self.sym.e[es]
        if (m < 0).any() or not self.seam[m].all():
            return None
        a, b = sorted(self.lab[self.s.ef[m[0]]].tolist())
        return None if a == b else ((a, b), m)

    def image(self, es):
        """Mirror image of the edges es."""
        return self.sym.e[es] if self.sym is not None and len(es) else es

    def pairs(self, only=None):
        """{(a, b): seam edges the islands a < b share}, those of the island ``only`` when given."""
        s = self.s
        e = np.flatnonzero(self.seam & ~s.border)
        a, b = self.lab[s.ef[e]].T
        k = a != b
        if only is not None:
            k &= (a == only) | (b == only)
        e, a, b = e[k], np.minimum(a, b)[k], np.maximum(a, b)[k]
        key = pair_key(a, b, s.nf)
        order = np.argsort(key, kind="stable")
        names, first = np.unique(key[order], return_index=True)
        return {(int(q // s.nf), int(q % s.nf)): g for q, g in zip(names, np.split(e[order], first[1:]))}

    def total(self):
        """What the seams, the islands and their stretch cost"""
        if len(self.info) < len(self.faces):
            return INF
        s, x = self.s, np.zeros(len(self.s.tri))
        cost = float((s.el * self.weight)[self.seam & ~s.border].sum()) / math.sqrt(s.total)
        for area, around, ti, bad in self.info.values():
            x[ti] = bad
            cost += self.price(area, around)
        return cost + float(weigh(x, s.tri_area, s.total, self.lam))

    def run(self):
        """Joins until nothing pays, returns the seams."""
        best = {}
        todo = self.pairs()
        while True:
            best.update((k, self.gain(k, es)) for k, es in todo.items())
            best = {k: g for k, g in best.items() if g is not None}
            if not best:
                return self.seam
            gain, es, extra, group = best[max(best, key=lambda q: best[q][0])]
            if gain < 0.005:
                return self.seam
            twin, image = self.twin(es), self.image(extra)
            gone = set(group)
            changed = [self._join(group, es, extra)]
            if twin is not None and not set(twin[0]) & gone and (image >= 0).all():
                gone |= set(twin[0])
                changed.append(self._join(set(twin[0]), twin[1], image))
            best = {k: g for k, g in best.items() if not (set(k) | g[3]) & gone}
            todo = {k: es for q in changed for k, es in self.pairs(q).items()}

    def _join(self, group, es, extra):
        a, *rest = sorted(group)
        self.seam[es] = False
        self.seam[extra] = True
        self.faces[a] = np.concatenate([self.faces[a]] + [self.faces.pop(b) for b in rest])
        self.lab[self.faces[a]] = a
        for b in rest:
            self.info.pop(b)
        self._measure(a)
        return a
