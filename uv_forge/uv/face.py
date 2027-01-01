"""Finds faces in the relief of a model seen from the front, so that no seam runs across one."""

import math

import numpy as np

from .cuts import best_loop, creases, straight
from .surface import components

MARK = 8.0  # visibility on a face
SURE = 0.45  # score from which a place counts as a face
HEAD = 0.25  # score a place gains on something that sits on a neck
TOLD = 0.5  # score a place gains on a marked head and loses anywhere else
USUAL = 0.1  # score the first of several sides gains
DETAIL = 0.25  # score a face gains or loses when its half of the head has twice or half the detail of the other
WORN = 0.12  # surface on a face, relative to its height squared, that is too small to be the face
WORN_MARK = 1.4  # visibility of such a part, an eyeball or a ring
JAW = 1.5  # how closely the cut around the neck follows the jaw
CLEAR = 0.75  # score from which on a head is cut like one
BODY = 1.2  # surface below the jaw relative to the head from which on a neck is cut around
LINE = 0.12  # width of the middle line of a head in heights of its face, at least an edge
ASIDE = 16.0  # how much dearer seams on a head are beside it
DEEP = 2.2  # how far a head reaches behind its nose
HIDDEN = 0.1  # visibility below which a place on a head is inside of it
SMALL = 14  # height of the smallest face looked for, in pixels
STEP = 1.15  # step between the sizes looked for
FINE = 224  # pixels over the height of a part
WHOLE = 400  # and over the height of the model
COLUMNS = np.linspace(-0.7, 0.7, 25)
ROWS = np.linspace(-0.8, 0.7, 27)
BIAS = -2.2159
# Likeness to a face per place of its relief, learned from character models: rows from the chin up, columns from the
# middle to the side
PATTERN = np.array(
    """
     -81 -109 -155 -210 -147  -82  -51  -18  -63  -94  -90 -126 -121
     -22  -90 -162 -217 -164 -118  -72  -31 -147 -207 -177 -136 -135
      50  -52 -147 -192 -230 -264 -223 -143 -150 -263 -238 -209  -82
      62  -67 -191 -167 -213 -317 -307 -216 -128 -116  -63  -50   25
     145   48  -50  -82 -122 -203 -175 -165 -184 -116   34   69   69
      97   80   36  -52 -181 -333 -177 -149 -158 -148   35   58   32
     146  152   96    5 -129 -407 -155  -78  -74 -172   -7  -22  -22
     314  356  110   58   19 -283  -74   18  -15  -98  -36  -68   45
     285  304  105  111   40 -140  -12  -40  -81 -148 -127  -63  -22
     204  294  282  409  377  139  249  119   14  -97  -83  -57   11
     -55   90  227  405  495  138  118   36  -48 -131  -89  -73  -51
    -112   74  223  226  347  157  -23  -51   44  -97  -67  -70  -30
     -29   70  131  106  223   71  -39  -88   35  -97  -98  -52   47
     103  149   61  -53   60   63   22 -139 -113 -125 -125 -108  -14
     204  245  216  -22 -128   19   85  -28  -84 -122  -77 -105  -85
     333  408  344  -49 -178   11  137   19 -107 -163 -128 -183 -150
     365  442  362  -78 -133   91  205  117  -16 -168 -105 -129 -150
     371  427  235 -134 -122  130  261  204   43 -153 -160 -150 -166
     312  321   18 -307 -102  160  242  198  113  -87  -86 -169 -195
     228  224 -100 -433 -190   67  154  101   24 -112  -50  -76 -192
     235  260   21 -287 -147   68  127  -49   52  -71  -88  -49 -158
     168  215   55 -157  -55   95  122 -164  -59 -107  -81  -59 -158
      87  150  102   61  152  258  237  -44  -50 -172  -36  -52 -169
      94  172  184  247  344  326  252  -10    7 -164  -43 -143 -147
      14   81  161  287  360  261  183    0   69 -101  -42  -67 -133
      19   70  138  234  270  177  123   19   27  -91  -67  -36  -50
     123  146  174  225  189   95   90   35   -5 -102  -58   19   25
    """.split(),
    float,
).reshape(27, 13) * 1e-4


class View:
    """Looks at a model from the front: directions side, up and front, xyz: matrix that turns places into those
    three."""

    def __init__(self, front, up=(0.0, 0.0, 1.0)):
        self.front, self.up = np.asarray(front, float), np.asarray(up, float)
        self.side = np.cross(self.up, self.front)
        self.xyz = np.stack([self.side, self.up, self.front], 1)


class Face:
    """A face: score, height from brow to chin, its middle (side, up) in a view and half its width in heights."""

    def __init__(self, view, score, height, side, up, wide=0.62):
        self.view, self.score, self.height, self.side, self.up, self.wide = view, score, height, side, up, wide

    def local(self, co):
        """Places as (side, up, front) from its middle in face heights."""
        return ((co @ self.view.xyz) - (self.side, self.up, 0.0)).T / self.height


# ---------------------------------------------------------------------------
# Relief
# ---------------------------------------------------------------------------


def _depth(q, tri, px, corner, shape):
    """Depth picture (largest front per pixel, -inf where empty) from points spread over the triangles.
    q: places as (side, up, front), corner: (side, up) of the first pixel"""
    t = q[tri]
    t[:, :, 0] = (t[:, :, 0] - corner[0]) / px
    t[:, :, 1] = (t[:, :, 1] - corner[1]) / px
    a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    n = np.minimum(np.ceil(1.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])).astype(int) + 1, 20000)
    k = np.repeat(np.arange(len(t)), n)
    i = np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n)
    u, v = np.modf(0.5 + 0.7548776662466927 * i)[0], np.modf(0.5 + 0.5698402909980532 * i)[0]
    out = u + v > 1
    u, v = np.where(out, 1 - u, u), np.where(out, 1 - v, v)
    p = t[k, 0] + u[:, None] * a[k] + v[:, None] * b[k]
    h, w = shape
    x, y = p[:, 0].astype(int), p[:, 1].astype(int)
    on = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    d = np.full(h * w, -np.inf)
    np.maximum.at(d, y[on] * w + x[on], p[on, 2])
    d = d.reshape(h, w)
    # close pinholes
    for _ in range(2):
        p = np.pad(d, 1, constant_values=-np.inf)
        near = np.stack([p[1:-1, :-2], p[1:-1, 2:], p[:-2, 1:-1], p[2:, 1:-1]])
        there = np.isfinite(near)
        count = there.sum(0)
        mean = np.where(there, near, 0).sum(0) / np.maximum(count, 1)
        d = np.where(~np.isfinite(d) & (count >= 3), mean, d)
    return d


def _pictures(q, tri):
    """Depth pictures of a part from fine to coarse: [(depth in pixels, size of a pixel, corner)]"""
    p = q[np.unique(tri)]
    lo, hi = p.min(0), p.max(0)
    px = max(hi[1] - lo[1], 0.5 * (hi[0] - lo[0]), 1e-9) / FINE
    corner = lo[:2] - 4 * px
    d = _depth(q, tri, px, corner, (int((hi[1] - lo[1]) / px) + 8, int((hi[0] - lo[0]) / px) + 8)) / px
    out = []
    while min(d.shape) >= 20:
        out.append((d, px, corner))
        # half the size, mean of the filled pixels
        d = d[: d.shape[0] // 2 * 2, : d.shape[1] // 2 * 2]
        there = np.isfinite(d)
        d = np.where(there, d, 0)
        total, n = (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2] for a in (d, there.astype(float)))
        d = np.where(n > 0, total / np.maximum(n, 1), -np.inf) / 2
        px *= 2
    return out


class _Relief:
    """How far a surface stands out of its surroundings, for faces of any size."""

    def __init__(self, d, reach):
        """reach: widest blur that is asked for, in pixels"""
        self.there = np.isfinite(d)
        self.shape = tuple(n + int(3 * reach) + 1 for n in d.shape)
        y, x = np.fft.fftfreq(self.shape[0])[:, None], np.fft.rfftfreq(self.shape[1])[None, :]
        self.power = -2 * math.pi**2 * (y * y + x * x)
        self.d = np.fft.rfft2(np.where(self.there, d - d[self.there].min(), 0.0), self.shape)
        self.n = np.fft.rfft2(self.there.astype(float), self.shape)

    def _blur(self, size):
        g = np.exp(self.power * size * size)
        d, n = (np.fft.irfft2(a * g, self.shape) for a in (self.d, self.n))
        h, w = self.there.shape
        return d[:h, :w] / np.maximum(n[:h, :w], 1e-3)

    def at(self, h):
        """Relief at the scale of a face h pixels high, -1..1"""
        return np.where(self.there, np.tanh((self._blur(0.03 * h) - self._blur(0.22 * h)) / (0.06 * h)), 0.0)


def _symmetry(r, there, h):
    """(how well the window of a face h pixels high mirrors itself, strength of its relief, share filled) at every
    pixel"""
    rows, columns = r.shape
    n = max(int(0.62 * h), 3)
    both, each, filled = np.zeros(r.shape), np.zeros(r.shape), np.zeros(r.shape)
    there = there.astype(float)
    for d in range(1, min(n, (columns - 1) // 2)):
        a, b = r[:, 2 * d :], r[:, : -2 * d]
        both[:, d:-d] += a * b
        each[:, d:-d] += a * a + b * b
        filled[:, d:-d] += there[:, 2 * d :] * there[:, : -2 * d]
    lo, hi = int(round(0.75 * h)), int(round(0.62 * h))
    y = np.arange(rows)
    a, b = np.clip(y - lo, 0, rows), np.clip(y + hi + 1, 0, rows)

    def window(v):
        s = np.concatenate([np.zeros((1, columns)), np.cumsum(v, 0)])
        return s[b] - s[a]

    e = window(each)
    size = n * (lo + hi + 1.0)
    return 2 * window(both) / np.maximum(e, 1e-9), e / (2.0 * size), window(filled) / size


def _likeness(r, h, ys, xs):
    """Likeness of the relief around the pixels (ys, xs) to a face h pixels high"""
    y = np.round(ys[:, None] + ROWS[None] * h).astype(int)
    x = np.round(xs[:, None] + COLUMNS[None] * h).astype(int)
    on = ((y >= 0) & (y < r.shape[0]))[:, :, None] & ((x >= 0) & (x < r.shape[1]))[:, None, :]
    y, x = np.clip(y, 0, r.shape[0] - 1)[:, :, None], np.clip(x, 0, r.shape[1] - 1)[:, None, :]
    w = np.where(on, r[y, x], 0.0)
    w = 0.5 * (w + w[:, :, ::-1])
    w -= w.mean((1, 2), keepdims=True)
    w /= np.sqrt((w * w).mean((1, 2), keepdims=True)) + 1e-6
    return w[:, :, 12:].reshape(len(w), -1) @ PATTERN.ravel() + BIAS


class _Outline:
    """What the whole model looks like around a place."""

    def __init__(self, t):
        """t: corners of all triangles as (side, up, front)"""
        q = t.reshape(-1, 3)
        lo, hi = q.min(0), q.max(0)
        self.px = max(hi[1] - lo[1], 0.1 * (hi[0] - lo[0]), 1e-9) / WHOLE
        self.corner = lo[:2] - 2 * self.px
        shape = tuple(int(n) + 4 for n in (hi - lo)[1::-1] / self.px)
        self.d = _depth(q, np.arange(len(q)).reshape(-1, 3), self.px, self.corner, shape)

    def _look(self, x, y):
        """Front of the model on a grid of places, -inf where it is empty"""
        column, row = ((v - c) / self.px for v, c in zip((x, y), self.corner))
        column, row = np.floor(column).astype(int), np.floor(row).astype(int)
        h, w = self.d.shape
        d = self.d[np.clip(row, 0, h - 1)][:, np.clip(column, 0, w - 1)]
        return np.where(((row >= 0) & (row < h))[:, None] & ((column >= 0) & (column < w)), d, -np.inf)

    def around(self, h, x, y):
        """(height of the model above a face h high at (x, y), width of the head and of what is below it) in face
        heights"""
        up = np.arange(self.d.shape[0])[np.isfinite(self._look(x + np.linspace(-0.3, 0.3, 13) * h, self._ups())).any(1)]
        above = (self._ups()[up[-1]] - y) / h if len(up) else 0.0
        d = self._look(x + np.arange(-60, 61) * 0.05 * h, y + np.linspace(-1.5, 0.5, 21) * h)
        front = d[13:19, 54:67]
        front = front[np.isfinite(front)]
        if not len(front):
            return above, 0.0, 0.0
        on = d > np.median(front) - 1.2 * h
        wide = 0.05 * (np.cumprod(on[:, 60:], 1).sum(1) + np.cumprod(on[:, 60::-1], 1).sum(1))
        return above, float(np.median(wide[12:])), float(wide[:10].min())

    def alike(self, h, x, y):
        """Likeness of the relief around (x, y) to a face about h high"""
        n = int(np.clip(h / self.px, SMALL, 2 * SMALL))
        best = -math.inf
        for size in (0.75, 0.87, 1.0, 1.15, 1.32):
            px = h * size / n
            at = np.arange(-3 * n, 3 * n + 1)
            d = self._look(x + at * px, y + at * px) / px
            if np.isfinite(d).any():
                ys = 3 * n + np.linspace(-0.15, 0.15, 5) * n
                best = max(best, float(_likeness(_Relief(d, 0.22 * n).at(n), n, ys, np.full(5, 3.0 * n)).max()))
        return best

    def _ups(self):
        return self.corner[1] + (np.arange(self.d.shape[0]) + 0.5) * self.px


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def _find(q, tri, least, heads=(), most=6):
    """Faces on a part, the likeliest first: [(score, height, side, up)]. A face sits in the middle of the part, with a
    forehead and hair above it at most, so look-alikes on a belly or a sleeve lose points.
    q: places as (side, up, front), least: smallest height, heads: places (side, up) known to be on a head"""
    t = q[tri]
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    x = t[:, :, 0].mean(1)
    order = np.argsort(x)
    middle = float(x[order][np.searchsorted(np.cumsum(area[order]), 0.5 * area.sum())])
    out = []
    pictures = _pictures(q, tri)
    for k, (d, px, corner) in enumerate(pictures):
        top = d.shape[0] if k + 1 == len(pictures) else 2 * SMALL
        relief = _Relief(d, 0.22 * top)
        crown = np.where(relief.there, np.arange(d.shape[0])[:, None], 0).max(0).astype(float)
        h = float(SMALL)
        while h < top:
            if h * px >= least:
                r = relief.at(h)
                alike, strong, filled = _symmetry(r, relief.there, h)
                g = np.pad(np.where((filled > 0.7) & (strong > 0.45), alike, -1), 1, constant_values=-1.0)
                here = g[1:-1, 1:-1]
                ys, xs = np.nonzero((here > 0.86) & (here >= g[1:-1, :-2]) & (here >= g[1:-1, 2:]))
                if len(ys) > 3000:
                    best = np.argsort(-here[ys, xs])[:3000]
                    ys, xs = ys[best], xs[best]
                if len(ys):
                    n = max(int(0.3 * h), 1)
                    ridge = np.lib.stride_tricks.sliding_window_view(np.pad(crown, n), 2 * n + 1).max(1)
                    above = (ridge[xs] - ys) / h
                    off = np.abs(corner[0] + (xs + 0.5) * px - middle) / (h * px)
                    score = _likeness(r, h, ys, xs) - np.clip(off - 0.12, 0, 0.6)
                    score -= 0.8 * np.maximum(above - 1.7, 0) + 0.8 * np.maximum(0.85 - above, 0)
                    if len(heads):
                        gap = corner + (np.stack([xs, ys], 1) + 0.5) * px - np.asarray(heads)[:, None]
                        score += np.where(np.linalg.norm(gap, axis=2).min(0) < 0.9 * h * px, TOLD, -TOLD)
                    for i in np.argsort(-score)[:12].tolist():
                        at = corner + (np.array([xs[i], ys[i]]) + 0.5) * px
                        out.append((float(score[i]), h * px, float(at[0]), float(at[1])))
            h *= STEP
    keep = []
    for f in sorted(out, reverse=True):
        if len(keep) < most and all(math.dist(f[2:], g[2:]) > 0.6 * max(f[1], g[1]) for g in keep):
            keep.append(f)
    return keep


def _eyes(boxes, t, whole):
    """A face told by its eyes: two alike parts side by side with something of the head in between.
    boxes: [(lowest, highest corner, visibility)] of every loose part, t: corners of all triangles, both as (side, up,
    front). (score, height, side, up) or None"""
    lo, hi, seen = (np.array(a) for a in zip(*boxes))
    base, top = lo.min(0), hi.max(0)
    size = float((top - base).max())
    e, c = hi - lo, 0.5 * (lo + hi)
    r, flat = e.max(1), np.sort(e[:, :2], 1)
    round_ = (flat[:, 0] > 0.65 * flat[:, 1]) & (e[:, 2] < 1.3 * flat[:, 1]) & (r < 3.5 * np.maximum(e[:, 2], 1e-9))
    k = np.flatnonzero(round_ & (r > 0.004 * size) & (r < 0.25 * size) & (seen > 0.2))
    low, high = t[:, :, :2].min(1), t[:, :, :2].max(1)
    best = None
    for n, i in enumerate(k):
        j = k[n + 1 :]
        d = np.abs(c[j, 0] - c[i, 0])
        ok = (np.abs(c[j, 1] - c[i, 1]) < 0.12 * r[i]) & (np.abs(c[j, 2] - c[i, 2]) < 0.2 * r[i])
        ok &= (np.abs(e[j] - e[i]).max(1) < 0.12 * r[i]) & (d > 1.2 * r[i]) & (d < 5.6 * r[i])
        ok &= (d < 0.42 * (top - base)[1]) & (c[i, 1] - 1.5 * d > base[1])
        for q in j[ok].tolist():
            d = abs(float(c[q, 0] - c[i, 0]))
            m = 0.5 * (c[i] + c[q])
            if best is not None and m[1] <= best[1]:
                continue
            front = _surface_at(t[((low <= m[:2]) & (high >= m[:2])).all(1)], m[0] + 1e-4 * d, m[1])
            if front is None or not 0.05 < (front - m[2]) / d < 1.0:
                continue
            face = 1.9 * d, float(m[0]), float(m[1]) - 0.57 * d
            above, wide, _neck = whole.around(*face)
            if above > 0.75 and wide > 0.75 and whole.alike(*face) > -0.4:
                best = face, m[1]
    return best and (0.8, *best[0])


def _surface_at(t, x, y):
    """Front of the foremost of the triangles t at (x, y), None where there is none"""
    a, b, c = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    det = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
    det = np.where(np.abs(det) < 1e-30, 1e-30, det)
    x, y = x - a[:, 0], y - a[:, 1]
    g, h = (x * c[:, 1] - y * c[:, 0]) / det, (b[:, 0] * y - b[:, 1] * x) / det
    on = (g >= 0) & (h >= 0) & (g + h <= 1)
    return float((a[:, 2] + g * b[:, 2] + h * c[:, 2])[on].max()) if on.any() else None


def _loose(s, near):
    """Loose part of every face. Vertices closer than near count as one: imported models are often split along old
    seams"""
    _places, v = np.unique(np.round(s.co / near), axis=0, return_inverse=True)
    v = v.ravel()
    return np.unique(components(len(_places), *v[s.ev.T])[v[s.lv[s.ls]]], return_inverse=True)[1]


def look(parts, view, heads=()):
    """Faces on a model, the best first. parts: [(surface, visibility per vertex)], heads: places the user marked as
    head"""
    heads = [(np.asarray(p) @ view.xyz)[:2] for p in heads]
    places = [s.co @ view.xyz for s, _v in parts]
    t = np.concatenate([q[s.tri] for q, (s, _v) in zip(places, parts)])
    whole = _Outline(t)
    size = np.ptp(t.reshape(-1, 3), axis=0)
    pieces = []
    for n, (s, _v) in enumerate(parts):
        lab = _loose(s, 1e-5 * size.max())
        area, count = np.bincount(lab, s.farea), np.bincount(lab[s.tri_f])
        pieces += [(float(area[q]), int(count[q]), n, lab == q) for q in range(len(area))]
    total = sum(p[0] for p in pieces)
    least = max(0.045 * size[1], 0.01 * size.max())
    found = []
    for area, count, n, piece in sorted(pieces, key=lambda p: p[:3], reverse=True):
        if area >= 0.01 * total and count >= 60:
            s = parts[n][0]
            for score, *f in _find(places[n], s.tri[piece[s.tri_f]], least, heads):
                above, wide, neck = whole.around(*f)
                score -= 0.4 * min(max(above - 3.0, 0) + max(wide - 2.7, 0), 5.0)
                found.append((score + HEAD * (0.15 < neck / max(wide, 1e-9) < 0.7), *f))
    if max((f[0] for f in found), default=0.0) < 1.0:
        boxes = []
        for _area, _count, n, piece in pieces:
            s, v = parts[n]
            on = s.verts_of(piece)
            boxes.append((places[n][on].min(0), places[n][on].max(0), v[on].max()))
        two = _eyes(boxes, t, whole)
        if two:
            # eyes tell the size better
            here = [f for f in found if f[0] > SURE and math.dist(f[2:], two[2:]) < 0.5 * two[1]]
            if not any(0.6 < f[1] / two[1] < 1.6 for f in here):
                found = [f for f in found if f not in here] + [(max(two[0], *(f[0] for f in here), 0.0), *two[1:])]
    faces = []
    for f in sorted(found, reverse=True):
        # below a face comes a belly
        belly = any(abs(f[2] - g[2]) < 0.6 * g[1] and f[3] < g[3] - 0.5 * g[1] for g in faces)
        if f[0] > max(SURE, faces[0][0] - 0.7 if faces else SURE) and not belly:
            faces.append(f)
    return [Face(view, *f) for f in faces[:4]]


def look_around(parts, sides, heads=()):
    """The side a model looks to and the faces on it: (one of ``sides``, [Face]), (None, []) without a face.
    sides: {name: direction}, the usual one first, there the face may be less clear. parts, heads: see :func:`look`"""
    best, found = 0.0, (None, [])
    for n, (side, front) in enumerate(sides.items()):
        faces = look(parts, View(front), heads)
        if not faces:
            continue
        detail = _detail(parts, faces[0])
        score = faces[0].score + DETAIL * min(max(detail, -1.0), 1.0) + USUAL * (n == 0)
        if score > max(best, 1.0 if n else 0.75):
            best, found = score, (side, faces)
        if n == 0 and faces[0].score > 1.2 and detail > 0.25:
            break
    return found


def _detail(parts, face):
    """How much more curved a head is on the side of its face than on the back, 1: twice as much, -1: half as much"""
    depth, turn = [], []
    for s, vis in parts:
        x, y, z = face.local(s.co)
        on = (np.abs(x) < 0.75) & (y > -0.6) & (y < 0.9)
        depth.append(z[on])
        turn.append((np.abs(2 * np.pi - s.angsum) * (~s.on_rim & (vis > 0.05)))[on])
    z, turn = np.concatenate(depth), np.concatenate(turn)
    ahead = z > 0.5 * (z.min() + z.max())
    return float(np.log2((turn[ahead].sum() + 1e-3) / (turn[~ahead].sum() + 1e-3)))


def guard(s, vis, face):
    """How much every vertex belongs to the face, 0..1: inside its outline, not far behind what the front shows and not
    hidden"""
    x, y, z = face.local(s.co)
    outline = (x / face.wide) ** 2 + ((y - 0.15) / np.where(y > 0.15, 1.0, 0.72)) ** 2
    on = np.clip((1.3 - outline) / 0.5, 0, 1)
    # the underside of the chin is a good place for a seam
    on *= 1 - np.clip((-0.3 - y) / 0.1, 0, 1) * np.clip((0.2 - s.normals @ face.view.front) / 0.3, 0, 1)
    tri = s.tri[((np.abs(x[s.tri]) < 0.9) & (np.abs(y[s.tri]) < 1.4)).any(1)]
    if not on.any() or not len(tri):
        return on
    px, shape = 1 / 48.0, (112, 87)
    d = _depth(np.stack([x, y, z], 1), tri, px, (-0.9, -0.9), shape)
    middle = d[22:65, 27:60]
    middle = middle[np.isfinite(middle)]
    if not len(middle):
        return on
    # the ears and what lies behind them do not belong to it, however far the nose sticks out
    on *= np.clip((z - np.quantile(middle, 0.3) + 0.5) / 0.15, 0, 1)
    # what lies right beside the nose is not behind it
    d = np.lib.stride_tricks.sliding_window_view(np.pad(d, 2, mode="edge"), (5, 5)).min((2, 3))
    row = np.clip(((y + 0.9) / px).astype(int), 0, shape[0] - 1)
    column = np.clip(((x + 0.9) / px).astype(int), 0, shape[1] - 1)
    behind = d[row, column] - z
    behind = np.where(np.isfinite(behind), behind, 0.0)
    return on * np.clip((0.3 - behind) / 0.18, 0, 1) * np.clip((vis - 0.08) / 0.15, 0, 1)


def guards(s, vis, faces):
    """How much every vertex belongs to one of the faces."""
    return np.max([guard(s, vis, f) for f in faces], 0) if faces else np.zeros(s.nv)


def covered(s, vis, faces):
    """Which polygons of the surface lie on one of the faces."""
    return np.bincount(s.lf, guards(s, vis, faces)[s.lv], s.nf) > 0.5 * s.lt


def mark(s, vis, faces):
    """Visibility raised to :data:`MARK` on the faces, less on parts of their own that are small or closed and lie on
    the face as a whole: those need seams somewhere."""
    lab = s.labels(np.zeros(s.ne, bool))
    closed = np.bincount(lab[s.lf], s.twin < 0, s.nf) == 0
    out = vis
    for f in faces:
        p = guard(s, vis, f)
        area = np.bincount(lab[s.tri_f], s.tri_area * p[s.tri].mean(1), s.nf)
        worn = (area < WORN * f.height**2) | closed & (area > 0.5 * np.bincount(lab, s.farea, s.nf))
        most = np.full(s.nv, MARK)
        most[s.lv[worn[lab][s.lf]]] = WORN_MARK
        out = np.maximum(out, vis + p * min((f.score - 0.3) / 0.3, 1.0) * (most - vis))
    return out


# ---------------------------------------------------------------------------
# Head and neck
# ---------------------------------------------------------------------------


def _places(s, sym, face):
    """Places of the vertices from the middle of the face, side is 0 on the mirror plane when there is one"""
    x, y, z = face.local(s.co)
    if sym is not None and abs(face.view.side[sym.axis]) > 0.5:
        x = (s.co[:, sym.axis] - sym.mid) * face.view.side[sym.axis] / face.height
    return x, y, z


def scalp(s, sym, face, vis, aside=ASIDE):
    """Factor for the price of seams on a head. It gets one line down the middle of the back, so all else that can be
    seen is dear"""
    x, y, z = _places(s, sym, face)
    on = np.clip((y + 1.0) / 0.25, 0, 1) * np.clip((1.0 - np.abs(x)) / 0.3, 0, 1)
    on *= np.clip((z - z[front_of(s, face)] + DEEP) / 0.3, 0, 1) * np.clip((vis - HIDDEN) / 0.15, 0, 1)
    line = np.clip(1.5 - np.abs(x[s.ev]).max(1) / LINE, 0, 1)
    line *= np.clip((0.4 - s.normals @ face.view.front) / 0.3, 0, 1)[s.ev].mean(1)
    return 1 + on[s.ev].mean(1) * ((aside - 1) * (1 - line) - 0.5 * line)


def tidy(s, vis, sym, face, seam, base):
    """The seams of a head without those on its sides and its back that leave or cross the middle line, ``base``
    stays"""
    x, y, z = _places(s, sym, face)
    back = (vis > HIDDEN) & (y > -1.0) & ((z < 0.35) | (y > 0.5))
    lab, nose = s.labels(base), front_of(s, face)
    back[s.lv[(lab != lab[s.face_at(nose)])[s.lf]]] = False
    back &= z > z[nose] - DEEP
    beside = back & (np.abs(x) > LINE)
    on = s.ev[base].ravel()
    back[on[np.abs(x[on]) < LINE]] = True
    seam = seam.copy()
    for es, vs in s.runs(seam & ~base)[0]:
        across = np.ptp(x[vs]) * face.height > 0.6 * s.el[es].sum()
        if beside[vs].any() or across and back[vs].any():
            seam[es] = False
    return seam


def front_of(s, face):
    """Vertex of the surface in the middle of the face, None when that is on another one"""
    x, y, z = face.local(s.co)
    middle = np.flatnonzero((np.abs(x) < 0.15) & (np.abs(y) < 0.2))
    return int(middle[np.argmax(z[middle])]) if len(middle) else None


def underside(s, vis, face):
    """Edges around the flat or hollow bottom that closes a bust, empty without one"""
    lab = s.labels(creases(s, math.radians(45)))
    area = np.maximum(np.bincount(lab, s.farea, s.nf), 1e-30)
    down = -np.bincount(lab, np.bincount(s.tri_f, s.tri_n @ face.view.up, s.nf), s.nf) / area
    seen, high = (
        np.bincount(lab, np.bincount(s.tri_f, v[s.tri].mean(1) * s.tri_area, s.nf), s.nf) / area
        for v in (np.maximum(vis, 0), face.local(s.co)[1])
    )
    below = ((down > 0.4) & (seen < 0.35) & (high < -0.8) & (area > 0.005 * s.total))[lab]
    a, b = below[s.ef].T
    if not 0.02 * s.total < s.farea[below].sum() < 0.6 * s.total:
        return np.zeros(0, int)
    return np.flatnonzero(~s.border & (a != b))


def nape(s, vis, sym, face, base):
    """Edges of the seam down the middle of the back of the head, from the crown or the rim of an open skull to the
    seam or the rim that ends the neck, as straight as the edges allow. Empty without a way"""
    x, y, z = _places(s, sym, face)
    up, ahead = s.normals @ face.view.up, s.normals @ face.view.front
    crown = np.flatnonzero((y > 0.5) & (up > 0.3) & (np.abs(x) < 0.3) & (vis < 1.5))
    # number of the long rim or seam a vertex lies on
    ends = np.full(s.nv, -1)
    es = np.flatnonzero(base | s.border)
    if len(es):
        vs, pairs, strand = s.strands(es)
        long = np.bincount(strand[pairs[:, 0]], s.el[es], len(vs)) > 1.5 * face.height
        ends[vs] = np.where(long, np.arange(len(vs)), -1)[strand]
    if len(crown):
        top = int(crown[np.argmax(y[crown] - 2 * np.abs(x[crown]))])
        start = 4.0 * face.height * np.hypot(z[crown] - z[top], 1.5 * x[crown])
        behind = (np.abs(x) < 0.5) & (z < z[top] + 0.3)
        goal = (ends >= 0) & behind & (y < -0.3)
    else:
        behind = (np.abs(x) < 0.5) & (z < 0) & (ahead < 0)
        crown = np.flatnonzero((ends >= 0) & behind & (y > -0.3) & (vis < 1.5))
        start = np.zeros(len(crown))
        goal = (ends >= 0) & behind & (y < -0.3) & ~np.isin(ends, ends[crown])
    if not goal.any():
        goal = behind & (y < -0.6) & (up < -0.5)
    if not len(crown) or not goal.any():
        return []
    ok = behind & (vis < 1.5) & ((ahead < 0.5) | (y > 0.6))
    near = (behind & (np.abs(x) < 0.3))[s.ev].all(1)
    wide = max(LINE, float(np.median(s.el[near])) / face.height) if near.any() else LINE
    price = s.el * (1 + (x[s.ev].mean(1) / wide) ** 2)
    start = dict(zip(crown.tolist(), start.tolist()))
    return straight(s, price, start, np.flatnonzero(goal).tolist(), (ok | goal).tolist())


def headed(s, vis, face):
    """Whether the surface is the one with the face on it"""
    p = np.clip((vis - 1.0) / (MARK - 1.0), 0, 1)
    if face.score < CLEAR or float((p * s.area).sum()) < 0.7 * face.height**2:
        return False
    return front_of(s, face) is not None


def bust(s, face):
    """Whether no body hangs below the head"""
    low = face.local(s.co)[1] < -0.75
    return s.area[low].sum() < BODY * s.area[~low].sum()


def neck(s, vis, weight, sym, face):
    """Seams around the neck, under the jaw in front: the cheapest loop below the face that parts it from the body.
    None for a bust"""
    p = np.clip((vis - 1.0) / (MARK - 1.0), 0, 1)
    x, y, z = face.local(s.co)
    nose = front_of(s, face)
    if bust(s, face):
        return None
    # the cut hugs the plane from under the chin to the nape
    back = float(z[(np.abs(x) < 0.5) & (y > 0) & (y < 0.5)].min())
    chin = float(z[nose]) - 0.35
    above = y + 0.6 - 0.35 * np.clip((chin - z) / max(chin - back, 0.3), 0, 1.1)
    head = s.face_at(nose)
    body, fence = s.fence(head, np.bincount(s.lf, above[s.lv], s.nf) / s.lt < -0.35, last=True)
    if body is None:
        return None
    free = (p < 0.1) & (y < 0.45) & (y > -2.2)
    # an open rim on the way does as well as a cut
    price = np.where(s.border, 0.3 * np.median(weight), weight) * s.el / math.sqrt(s.total)
    price = price * (1 + JAW * np.minimum((above[s.ev].mean(1) / 0.35) ** 2, 9.0))
    if sym is not None and abs(face.view.side[sym.axis]) < 0.5:
        sym = None
    line = (np.abs(x) < 0.12 if sym is None else sym.on) & (y < -0.45) & (y > -1.6) & (z > z[nose] - 1.1) & free
    line = np.flatnonzero(line)
    if not len(line):
        return None
    line = line[np.argsort(-y[line])]
    line = line[np.unique(np.linspace(0, len(line) - 1, 14).astype(int))]

    def judge(_v, es):
        lab = s.labels(s.mask(es))
        if s.border[es].all() or lab[head] == lab[body]:
            return None
        return float(price[es].sum())

    best = best_loop(s, price.tolist(), line.tolist(), fence, free.tolist(), sym, judge, 3.0)
    return None if best is None else s.mask(best[1]) & ~s.border
