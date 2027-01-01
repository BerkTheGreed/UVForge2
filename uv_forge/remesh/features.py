"""The edges the quads follow: folds that stand out from the surface around them, edges marked by the user and rims."""

import math

import numpy as np

from ..uv.cuts import bridges
from ..uv.surface import components

ROUND = math.radians(80)  # edges shaded smooth count from here on
STAND = 6.0  # an edge nobody shaded has to be that much sharper than the folds around it, one shaded smooth less
STAND_SOFT = 4.0
STAND_FLAT = 20.0  # shaded smooth between flat areas it counts from the usual angle on
CAP = 5  # sides from which on a flat area with folds all around is a cap, its rim counts however coarse the rest is
NARROW = 0.15  # share of the flat area next to it up to which a face is a chamfer or a rib, not a facet like the others
WEAK = 0.3  # share of the angle a fold needs to lead a crease on across a gap
GAP = 2.0  # quads a crease may be led on over even ground to meet another one


def steep(s, angle, soft=None):
    """Mask of the edges the surface breaks at. soft: edges the shading runs smoothly over, None when nobody decided"""
    fold = s.folds[0]
    return ~s.border & (fold > angle - 1e-4) & (True if soft is None else ~soft | (fold > ROUND))


def find(s, quad, angle, marked=None, soft=None):
    """Mask of the edges of a surface to keep. quad: length of the quads to come at every vertex, angle: folds from here
    on count, marked: edges that count whatever their fold, soft: edges the shading runs smoothly over, None when the
    shading says nothing"""
    fold = s.folds[0]
    inner = ~s.border
    steep = inner & (fold > angle - 1e-4)
    a, b = s.ev.T
    # mean of the gentle folds around: high where the whole surface is a net of facets
    e = np.flatnonzero(inner & ~steep)
    ends = np.r_[a[e], b[e]]
    size = np.bincount(ends, np.r_[s.el[e], s.el[e]], s.nv)
    bend = np.bincount(ends, np.tile(s.el[e] * fold[e], 2), s.nv)
    wide = size + np.bincount(np.r_[a, b], np.r_[size[b], size[a]], s.nv)
    much = bend + np.bincount(np.r_[a, b], np.r_[bend[b], bend[a]], s.nv)
    noise = much / np.maximum(wide, 1e-30)
    noise = np.minimum(noise[a], noise[b])
    if soft is None:
        hard = steep & ((fold > STAND * noise) | _panels(s, steep))
    else:
        clear = inner & soft & (fold > ROUND) & (fold > STAND_SOFT * noise)
        hard = steep & (~soft | (fold > STAND_FLAT * noise)) | clear
    if marked is not None:
        hard |= inner & marked
    quad = quad[s.ev].mean(1)
    gap = GAP * float(np.median(quad))
    for least, most, share in ((angle, np.inf, 1.0), (WEAK * angle, np.inf, 0.6), (0.0, gap, 0.6)):
        hard[bridges(s, hard, fold, angle, least, most, share)] = True
    return _long(s, hard, quad, marked) | s.border


def _panels(s, steep):
    """Mask of the edges of flat areas with many sides that folds go around and of those with a narrow one beside"""
    bent = s.folds[0] > math.radians(1)
    of = s.labels(bent)
    n = int(of.max(initial=0)) + 1
    sides, folds = (np.bincount(of[s.ef[mask & ~s.border]].ravel(), minlength=n) for mask in (bent, steep))
    size = np.bincount(of, s.farea, n)[of[s.ef]]
    cap = ((sides >= CAP) & (folds > 0.8 * sides))[of[s.ef]].any(1)
    return cap | (size.min(1) < NARROW * size.max(1))


def _long(s, hard, quad, marked):
    """Drops what is too short to show in quads: twigs and small groups of edges"""
    keep = hard.copy()
    ev, el = s.ev, s.el
    for _ in range(3):
        es = np.flatnonzero(keep)
        if not len(es):
            return keep
        degree = np.bincount(ev[keep | s.border].ravel(), minlength=s.nv)
        # runs: edges joined at vertices where just two meet
        order = np.argsort(np.r_[ev[es, 0], ev[es, 1]], kind="stable")
        v = np.r_[ev[es, 0], ev[es, 1]][order]
        i = np.r_[np.arange(len(es)), np.arange(len(es))][order]
        pair = np.flatnonzero((v[1:] == v[:-1]) & (degree[v[1:]] == 2))
        run = components(len(es), i[pair], i[pair + 1])
        length = np.bincount(run, el[es], len(es))
        loose = np.zeros(len(es), bool)
        tip = degree[ev[es]] == 1
        loose[run[tip.any(1)]] = True
        # whole groups
        group = components(len(es), *(lambda p: (i[p], i[p + 1]))(np.flatnonzero(v[1:] == v[:-1])))
        total = np.bincount(group, el[es], len(es))
        rim = np.zeros(len(es), bool)
        on_rim = np.zeros(s.nv, bool)
        on_rim[ev[s.border].ravel()] = True
        rim[group[on_rim[ev[es]].any(1)]] = True
        drop = loose[run] & (length[run] < 1.5 * quad[es])
        drop |= (total[group] < 3.0 * quad[es]) & ~rim[group]
        if marked is not None:
            drop &= ~marked[es]
        if not drop.any():
            break
        keep[es[drop]] = False
    return keep
