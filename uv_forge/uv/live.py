"""Live seams: mark or clear a seam by hand and only the islands it touches are unwrapped again, the rest of the layout
stays where it is.

Where a seam no longer matches the cut in the UVs, the islands around it are laid flat again. Every new island goes back
to where its faces were, turned the same way and with the UV area they had. One that lies on another now moves to the
closest free place, a little smaller when there is no room at all."""

import numpy as np

from . import engine, packer
from .charts import Layout, cross
from .islands import Islands, straighten

SIZES = (1.0, 0.92, 0.85, 0.78, 0.7)  # of an island that finds no room
STILL = 2e-5  # an island whose corners all moved less than that did not change
COUNTS = ("islands", "faces", "moved", "shrunk", "overlapping", "folded", "closed")


def refresh(t, solver, edges=None, straight=None, margin=0.004):
    """Unwraps the islands of a target again whose seams changed. edges: mask of the mesh edges to look at or None for
    all, straight: stretch a straight layout may have or None for none, margin: padding as a share of the texture.
    Returns numbers: islands and faces that changed, islands moved, shrunk, still overlapping others, folded over
    themselves and parts left as they are because no edge opens them"""
    done = dict.fromkeys(COUNTS, 0)
    if t.uv is None:
        return done
    s, old = t.surface, t.layout(t.uv)
    seam = t.seam[s.ei] & ~s.border
    stale = ~s.border & (seam != old.seam)
    if edges is not None:
        stale &= edges[s.ei]
    if not stale.any():
        return done
    lab = s.labels(seam)
    sides = s.ef[seam | s.border]
    shut = np.setdiff1d(lab[s.ef[stale].ravel()], lab[sides[sides >= 0]])
    touched = np.isin(lab, lab[s.ef[stale].ravel()]) & ~np.isin(lab, shut)
    done['closed'] = len(shut)
    if not touched.any():
        return done
    r, _vi, ei = s.sub(touched)
    model = engine.Model(r, seam[ei] & ~r.border, np.ones(r.ne), np.ones(r.nv), engine.Sheet(s.total))
    engine.solve([model], solver)
    layout = model.placed
    if straight is not None:
        layout = straighten([layout], solver, straight)[0][0]
    new, before = Islands(layout), old.uv[r.li]
    t0 = old.uv[s.tc]
    room = 0.5 * float(np.abs(cross(t0[:, 1] - t0[:, 0], t0[:, 2] - t0[:, 0])).sum())
    _fit(new, before, (room or 0.5) / max(s.total, 1e-30))
    off = np.zeros(new.n)
    np.maximum.at(off, new.corner, np.abs(new.uv - before).max(1))
    changed = off > STILL
    of = np.zeros(s.nf, int)
    of[touched] = new.of
    a, b = of[s.ef[stale & seam]].T
    changed[np.r_[a[a != b], b[a != b]]] = True  # parted islands still touch
    new.uv = np.where(changed[new.corner][:, None], new.uv, before)
    if not changed.any():
        return done
    rest = [o for o, k in zip(new.outlines(), changed) if not k]
    if not touched.all():
        q = s.sub(~touched)[0]
        rest += Islands(Layout.lying(q, old.uv[q.li])).outlines()
    done.update(_place(new, np.flatnonzero(changed), rest, margin))
    uv = old.uv.copy()
    uv[r.li] = new.uv
    t.write(uv=uv)
    folded = int((layout.laps()[np.unique(layout.lab)] > 0)[changed].sum())
    done.update(islands=int(changed.sum()), faces=int(changed[new.of].sum()), folded=folded)
    return done


def _fit(islands, old, ratio):
    """Puts every island where its corners were, as well as one turn and one size can.
    ratio: UV area per surface for islands whose faces had none"""
    s, of, n = islands.s, islands.corner, islands.n
    w = (s.farea / s.lt)[s.lf]
    total = np.maximum(np.bincount(of, w, n), 1e-30)

    def mean(x):
        return np.stack([np.bincount(of, w * x[:, k], n) for k in (0, 1)], 1) / total[:, None]

    there = mean(old)
    islands.move(-mean(islands.uv))
    p, q = islands.uv, old - there[of]
    islands.turn(np.arctan2(np.bincount(of, w * cross(p, q), n), np.bincount(of, w * (p * q).sum(1), n)))
    t = old[s.tc]
    was = np.bincount(islands.tri, 0.5 * np.abs(cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])), n)
    size = np.where(was > 1e-4 * ratio * islands.area, was, ratio * islands.area)
    islands.scale(np.sqrt(size / np.maximum(islands.room(), 1e-30)))
    islands.move(there)


def _place(islands, new, rest, margin):
    """Moves the ``new`` islands that lie on others or stick out of their square of the UV space. rest: outlines that
    stay"""
    n = packer.EXACT
    pad = 0.5 * margin * n
    boards = {}

    def board(tile):
        """Cells of a square of the UV space that are taken"""
        if tile not in boards:
            boards[tile] = on = np.zeros((n, n), bool)
            for o in rest:
                _put(on, *packer.rasterize((o - tile) * n, pad))
        return boards[tile]

    moved = shrunk = left = 0
    room = islands.room()
    lo, hi = islands.boxes()
    middle = 0.5 * (lo + hi)
    outlines = islands.outlines()
    for i in sorted(new.tolist(), key=lambda i: -room[i]):
        tile = tuple(np.floor(middle[i]).tolist())
        taken = board(tile)
        for size in SIZES:
            mask, low = packer.rasterize(((outlines[i] - middle[i]) * size + middle[i] - tile) * n, pad)
            x, y = low.astype(int).tolist()
            place = (y, x) if _free(taken, mask, y, x) else _closest(taken, mask, y, x)
            if place is not None:
                break
        else:
            size, place = 1.0, (y, x)
            mask, low = packer.rasterize((outlines[i] - tile) * n, pad)
            place = low.astype(int).tolist()[::-1]
            left += 1
        by = np.array([place[1], place[0]]) - low
        moved += bool(by.any())
        shrunk += size < 1
        k = islands.corner == i
        islands.uv[k] = (islands.uv[k] - middle[i]) * size + middle[i] + by / n
        _put(taken, mask, np.array(place[::-1]))
    return dict(moved=moved, shrunk=shrunk, overlapping=left)


def _put(taken, mask, low):
    """Marks the cells of a mask as far as they lie in the square."""
    n = len(taken)
    (x, y), (h, w) = np.asarray(low).astype(int).tolist(), mask.shape
    a, b, c, d = max(y, 0), min(y + h, n), max(x, 0), min(x + w, n)
    if a < b and c < d:
        taken[a:b, c:d] |= mask[a - y : b - y, c - x : d - x]


def _free(taken, mask, y, x):
    n, (h, w) = len(taken), mask.shape
    return min(y, x) >= 0 and y + h <= n and x + w <= n and not (taken[y : y + h, x : x + w] & mask).any()


def _closest(taken, mask, y, x):
    """The free place for a mask closest to (y, x) or None. A Fourier transform counts the cells it hits at all
    places"""
    n, (h, w) = len(taken), mask.shape
    if max(h, w) > n:
        return None
    hits = np.fft.irfft2(np.fft.rfft2(taken) * np.conj(np.fft.rfft2(mask, s=(n, n))), s=(n, n))
    rows, columns = np.nonzero(hits[: n - h + 1, : n - w + 1] < 0.5)
    if not len(rows):
        return None
    k = int(np.argmin((rows - y) ** 2 + (columns - x) ** 2))
    return int(rows[k]), int(columns[k])
