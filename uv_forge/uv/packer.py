"""Packs islands into the square by their exact shape.

Every island becomes a mask of small cells that reaches half the padding over its outline: islands whose masks share no
cell keep the padding. The cells keep their size, the search looks for the smallest square of cells that holds all
masks. The islands go in one after the other, each where it touches the most of what already lies there. An island that
finds no place comes earlier in the next try. Small islands wait until the big ones lie well and fill the space between
them."""

import math

import numpy as np
from mathutils.geometry import box_pack_2d

SHARED = 1e4  # one cell that is taken twice counts more than all contact
COARSE, FINE, SMALL, EXACT = 128, 256, 512, 1024  # cells along the square: search, layout, small islands, last slides
# cells the search, the layout and growing may look at, 1e8 take a second. A limit in seconds would give another layout
# on a busy machine
EFFORT = {'GOOD': (1e8, 2e8, 1.5e8), 'BEST': (3e8, 5e8, 4e8)}
FULL = 0.7  # share of the square islands usually cover
FILLED = 0.9  # share of the cells taken when small islands fill the gaps
PADDED = 0.5  # share of that the padding of the islands may take at most when they were points
BIG = 64  # islands at most that are arranged by the search
CROWD = 100  # from so many islands on the cells of the layout are as small as those for small islands
WIDE = 0.01  # padding from which on the shapes matter less and larger cells do
MANY = 3000  # more islands than that are packed as boxes
STRIPS = 4  # boxes a small island is made of
STEP = 0.08  # how much an island grows at once


class Pack:
    """Where the islands go: turn them by ``angle``, move them by ``shift`` and scale all by ``scale``"""

    def __init__(self, n):
        self.angle, self.shift, self.scale = np.zeros(n), np.zeros((n, 2)), 1.0


def widest(n):
    """The most padding n islands can have"""
    return math.sqrt(4 * PADDED * FULL / (math.pi * max(n, 1)))


def pack(outlines, margin, turn=True, keep=(), fixed=False, effort='GOOD'):
    """:class:`Pack` for the islands with these outlines (ends of their segments).
    margin: padding as a share of the square, at most :func:`widest`, turn: islands may be turned, but not those in
    ``keep``,
    fixed: the islands keep their size, the square is 1 wide, effort: 'FAST' packs boxes"""
    n = len(outlines)
    if effort == 'FAST' or n > MANY:
        return _boxes(outlines, margin, turn, keep, fixed)
    area = np.array([_area(o) for o in outlines])
    side = max(math.sqrt(area.sum() / FULL), max(float(np.ptp(o, (0, 1)).max()) for o in outlines) * 0.7, 1e-9)
    # with their padding they need more room, a lot more if they are many on a small texture
    around = sum(float(np.linalg.norm(o[:, 1] - o[:, 0], axis=1).sum()) for o in outlines)
    a, b = FULL - 0.25 * math.pi * n * margin**2, 0.25 * margin * around
    padded = (b + math.sqrt(b * b + a * area.sum())) / a
    side = padded if padded > 1.5 * side else side
    first = np.argsort(-area, kind="stable")
    big = first[: n if n <= BIG else min(np.searchsorted(np.cumsum(area[first]), 0.9 * area.sum()) + 1, BIG)].tolist()
    ways = [_ways(o, turn and i not in keep, side) for i, o in enumerate(outlines)]
    rng = np.random.default_rng(1)
    search, layout, _grow = EFFORT[effort]
    pad = 0.5 * margin * (1.0 if fixed else side)
    order = None
    for _ in range(3):
        coarse = _Masks(outlines, ways, side / COARSE, pad, big)
        order, _places, cells = _tighten(coarse, order or big, None, search, rng)
        whole = max(cells, math.sqrt(coarse.count.sum() / 0.78)) if len(big) < n else cells
        need = 0.5 * margin * (1.0 if fixed else whole * coarse.cell)
        if 0.95 * need <= pad <= 1.1 * need:
            break
        pad = need
    small = FINE if margin > WIDE else SMALL
    fine = small if n >= CROWD else FINE
    cells = cells * fine // COARSE
    while True:
        masks = _Masks(outlines, ways, side / fine, 1.02 * pad, big)
        order, places, cells = _tighten(masks, order, cells, layout, rng)
        places, size = dict(zip(order, places)), cells
        if len(big) < n:
            laid = masks
            if fine != small:
                masks = _Masks(outlines, ways, side / small, 1.02 * pad, big, boxy=laid.boxy)
            places = _slide(masks, _moved(laid, masks, places), cells * small // fine)
            size = masks.fill(places, first[len(big) :].tolist(), max(_used(masks, places), masks.least))
        exact = _Masks(outlines, ways, side / EXACT, 1.02 * pad, big, {i: t for i, (t, _y, _x) in places.items()})
        places = _slide(exact, _moved(masks, exact, places), math.ceil(size * masks.cell / exact.cell))
        across = 1.0 if fixed else _used(exact, places) * exact.cell
        if 0.5 * margin * across <= 1.02 * pad:
            break
        pad = 0.5 * margin * across
    out = Pack(n)
    for i, (t, y, x) in places.items():
        out.angle[i] = ways[i][t]
        out.shift[i] = (np.array([x, y]) - exact.low[i][t]) * exact.cell
    out.scale = 1.0 / across
    return out


def _area(outline):
    p, q = outline[:, 0], outline[:, 1]
    return 0.5 * abs(float((p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum()))


def _turned(outline, angle):
    c, s = round(math.cos(angle), 12), round(math.sin(angle), 12)
    x, y = outline[..., 0], outline[..., 1]
    return np.stack([c * x - s * y, s * x + c * y], -1)


def _ways(outline, turn, side):
    """Angles worth a try for an island: quarter turns, for a big one also those that make it fit the smallest square"""
    if not turn:
        return [0.0]
    ways = [k * 0.5 * math.pi for k in range(4)]
    if np.ptp(outline, (0, 1)).max() > 0.6 * side:
        a = np.radians(np.arange(5, 90, 5))
        size = [float(np.ptp(_turned(outline, x), (0, 1)).max()) for x in a]
        k = int(np.argmin(size))
        if size[k] < 0.95 * float(np.ptp(outline, (0, 1)).max()):
            ways += [a[k] + w for w in ways]
    return ways


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------


def rasterize(outline, pad):
    """(mask of the cells the inside of an outline touches, ``pad`` wider, place of its lower left corner), all in
    cells"""
    p, q = np.moveaxis(outline[(outline[:, 0] != outline[:, 1]).any(1)], 1, 0)
    if not len(p):
        # an island without any size
        p = outline[0, 0] + [[0.0, 0.0], [0.01, 0.0]]
        q = p[::-1]
    low = np.floor(np.minimum(p, q).min(0) - pad - 0.1)
    w, h = np.maximum(np.ceil(np.maximum(p, q).max(0) + pad + 0.1) - low, 1).astype(int)
    p, q = p - low, q - low
    d = q - p
    n = len(p)

    def spread(count):
        """Every segment ``count`` times: (segment, number of the copy)"""
        s = np.repeat(np.arange(n), count)
        return s, np.arange(len(s)) - np.repeat(np.cumsum(count) - count, count)

    # inside: the winding number at the centers of the cells
    first = np.ceil(np.minimum(p[:, 1], q[:, 1]) - 0.5).astype(int)
    s, k = spread(np.ceil(np.maximum(p[:, 1], q[:, 1]) - 0.5).astype(int) - first)
    row = first[s] + k
    column = np.ceil(p[s, 0] + (row + 0.5 - p[s, 1]) / d[s, 1] * d[s, 0] - 0.5).astype(int)
    turns = np.bincount(row * (w + 1) + np.clip(column, 0, w), np.sign(d[s, 1]), h * (w + 1)).reshape(h, w + 1)
    mask = np.abs(np.cumsum(turns, 1)[:, :w]) > 0.5
    # the outline and all that is closer to it than the padding: lines beside every segment and a fan on the outer side
    # of every corner. Points on the outermost line are so dense that no cell it cuts is missed by more than a tenth
    length = np.linalg.norm(d, axis=1)
    aside = np.stack([d[:, 1], -d[:, 0]], 1) / length[:, None]
    come, go = np.lexsort(q.T), np.lexsort(p.T)
    way = np.arctan2(d[:, 1], d[:, 0])[come]
    turn = (np.arctan2(d[:, 1], d[:, 0])[go] - way + math.pi) % (2 * math.pi) - math.pi
    reach = pad + 0.1
    points = []
    for r in reach * np.linspace(1, 0, math.ceil(reach / 0.7) + 1):
        step = 0.2 if r == reach else 0.45
        count = np.ceil(length / step).astype(int)
        s, k = spread(count + 1)
        line, off = p[s] + (k / count[s])[:, None] * d[s], r * aside[s]
        points += [line + off, line - off] if r else [line]
        count = np.ceil(np.abs(turn) * r / step).astype(int)
        s, k = spread(count)
        a = way[s] + turn[s] * (k + 0.5) / count[s] - np.sign(turn[s]) * 0.5 * math.pi
        points.append(q[come][s] + r * np.stack([np.cos(a), np.sin(a)], 1))
    x, y = np.concatenate(points).astype(int).T
    mask.ravel()[np.clip(y, 0, h - 1) * w + np.clip(x, 0, w - 1)] = True
    return mask, low


class _Masks:
    """All islands in all their ways: masks of cells of one size, the place of their lower left corners and the angles.
    big: islands that count for the search, chosen: {island: the only way that is needed}, boxy: which are as good as
    rectangles"""

    def __init__(self, outlines, ways, cell, pad, big, chosen=None, boxy=None):
        self.cell = cell
        self.mask, self.low = [], []
        for i, (o, w) in enumerate(zip(outlines, ways)):
            masks, lows = {}, {}
            for t in range(len(w)) if chosen is None else [chosen[i]]:
                if t % 4 == 0 or chosen is not None:
                    mask, low = rasterize(_turned(o, w[t]) / cell, pad / cell)
                else:
                    # a quarter turn moves cells onto cells
                    mask, low = np.ascontiguousarray(mask.T[:, ::-1]), np.array([-low[1] - len(mask), low[0]])
                masks[t], lows[t] = mask, low
            self.mask.append(masks)
            self.low.append(lows)
        if chosen is not None:
            return
        self.count = np.array([ms[0].sum() for ms in self.mask])
        self.boxy = boxy or [ms[0].mean() > 0.9 for ms in self.mask]
        for ms, boxy in zip(self.mask, self.boxy):
            for t in range(2, len(ms) if boxy else 0):
                del ms[t]
        # no square is smaller than the cells of all islands or the one that holds the biggest on its own
        alone = max(min(max(m.shape) for m in self.mask[i].values()) for i in big)
        self.least = max(alone, math.ceil(math.sqrt(self.count.sum() / (FILLED if len(big) < len(ways) else 1.0))))
        self.spectra, self.size = {}, 0
        self.looked = 0

    # -- big islands ------------------------------------------------------------------
    def kernel(self, i):
        """(transforms that count contact and collisions, length of the border) of an island in all its ways"""
        if i in self.spectra:
            return self.spectra[i]
        m = self.size
        stack, border = np.zeros((len(self.mask[i]), m, m)), []
        for k, mask in zip(stack, self.mask[i].values()):
            h, w = mask.shape
            if max(h, w) + 2 > m:
                border.append(1.0)
                continue
            ring = np.zeros((h + 2, w + 2), bool)
            one = slice(1, -1)
            for at in ((one, slice(0, -2)), (one, slice(2, None)), (slice(0, -2), one), (slice(2, None), one)):
                ring[at] |= mask
            ring[one, one] &= ~mask
            k[: h + 2, : w + 2] = ring
            k[1 : h + 1, 1 : w + 1] += SHARED * mask
            border.append(float(ring.sum()))
        self.looked += stack.size
        self.spectra[i] = np.conj(np.fft.rfft2(stack)), border
        return self.spectra[i]

    def lay(self, order, n):
        """Puts islands into a square of n cells: [(way, row, column)] in this order up to the first without a place"""
        if n + 2 > self.size:
            self.size, self.spectra = _smooth(math.ceil(1.1 * n) + 2), {}
        board = _Board(self.size, n)
        out = []
        for i in order:
            place = board.best(board.strips(self.mask[i].items(), 1) if self.boxy[i] else self._contact(board, i))
            if place is None:
                break
            board.put(self.mask[i][place[0]], *place[1:])
            out.append(place)
        self.looked += board.looked
        return out

    def _contact(self, board, i):
        """(way, rows, columns, share of the border that touches something there) of all free places for an island. A
        Fourier transform looks at all places at once"""
        spectra, border = self.kernel(i)
        board.looked += (len(border) + 1) * board.taken.size
        touch = np.fft.irfft2(np.fft.rfft2(board.taken) * spectra, s=board.taken.shape)
        for k, (t, mask) in enumerate(self.mask[i].items()):
            h, w = mask.shape
            c = touch[k, : max(board.n - h + 1, 0), : max(board.n - w + 1, 0)]
            y, x = np.nonzero(c < SHARED - 0.5)
            yield t, y, x, c[y, x] / border[k]

    # -- small islands ------------------------------------------------------------------
    def fill(self, places, small, n):
        """Adds the small islands to the laid ones {island: (way, row, column)} in a square of n cells. Returns the
        cells along the square, it grows when they need it"""
        board = _Board(2 * n + 2, n)
        for i, (t, y, x) in places.items():
            board.put(self.mask[i][t], y, x)
        for i in small:
            masks = list(self.mask[i].items())[:2]
            while (place := board.best(board.strips(masks, 1 if self.boxy[i] else STRIPS))) is None:
                board.widen(max(1, board.n // 100, min(max(m.shape) for _t, m in masks) - board.n))
            board.put(self.mask[i][place[0]], *place[1:])
            places[i] = place
        return board.n


class _Board:
    """A square of n cells inside a bigger one whose other cells are all taken. sums: taken cells below and left of
    each, looked: cells looked at so far"""

    def __init__(self, size, n):
        self.n, self.looked = n, 0
        self.taken = np.ones((size, size), np.uint8)
        self.taken[1 : n + 1, 1 : n + 1] = 0
        self.sums = None

    def widen(self, by):
        """Adds free rows and columns."""
        n, m = self.n, min(self.n + by, len(self.taken) - 2)
        if m < n + by:
            old = self.taken
            self.taken = np.ones((2 * (n + by) + 2,) * 2, np.uint8)
            self.taken[: n + 1, : n + 1] = old[: n + 1, : n + 1]
            m = n + by
        self.taken[1 : m + 1, n + 1 : m + 1] = 0
        self.taken[n + 1 : m + 1, 1 : m + 1] = 0
        self.n, self.sums = m, None

    def put(self, mask, y, x):
        """Takes the cells of a mask, or frees them if it is given a second time."""
        h, w = mask.shape
        self.taken[y + 1 : y + 1 + h, x + 1 : x + 1 + w] ^= mask
        self.sums = None

    def near(self, mask, y, x, reach):
        """Free place for a mask closest to (y, x) or None"""
        h, w = mask.shape
        if max(h, w) > self.n:
            return None
        step = max(1, reach // 4)
        a = np.arange(-reach, reach + 1, step)
        dy, dx = (d.ravel() for d in np.meshgrid(a, a))
        dy, dx = np.append(dy, 0), np.append(dx, 0)
        order = np.argsort(dy * dy + dx * dx, kind="stable")
        rows, columns = np.clip(y + dy[order], 0, self.n - h), np.clip(x + dx[order], 0, self.n - w)
        for r, c in dict.fromkeys(zip(rows.tolist(), columns.tolist())):
            self.looked += 100 + mask.size // 20
            if not (self.taken[r + 1 : r + 1 + h, c + 1 : c + 1 + w] * mask).any():
                return r, c
        return None

    def best(self, contact):
        """(way, row, column) of the most contact, of two alike the one closer to the corner"""
        most, place = -1.0, None
        for t, y, x, c in contact:
            if len(c):
                c = c - 1e-4 * (y + x)
                k = int(np.argmax(c))
                if c[k] > most:
                    most, place = float(c[k]), (t, int(y[k]), int(x[k]))
        return place

    def strips(self, masks, k):
        """The same as :meth:`_Masks._contact` for masks seen as k boxes on top of each other, from sums over boxes"""
        n, m = self.n, self.n + 3
        if self.sums is None:
            self.sums = np.zeros((m, m), np.int32)
            np.cumsum(np.cumsum(self.taken[: n + 2, : n + 2], 0, np.int32), 1, out=self.sums[1:, 1:])
        flat = self.sums.ravel()
        for t, mask in masks:
            h, w = mask.shape
            if max(h, w) > n:
                continue
            boxes = []
            rows = np.linspace(0, h, min(k, h) + 1).astype(int).tolist()
            for r0, r1 in zip(rows, rows[1:]):
                on = np.flatnonzero(mask[r0:r1].any(0))
                if len(on):
                    boxes.append((r0, r1, int(on[0]), int(on[-1]) + 1))
            boxes.sort(key=lambda b: (b[0] - b[1]) * (b[3] - b[2]))

            def cells(at, r0, r1, c0, c1):
                """Cells taken in rows r0..r1 and columns c0..c1 of the mask at these places, -1 is one below or left of
                it"""
                at = at + (r0 + 1) * m + c0 + 1
                up, along = (r1 - r0) * m, c1 - c0
                return flat[at + up + along] - flat[at + up] - flat[at + along] + flat[at]

            # most places are ruled out by the biggest box alone
            r0, r1, c0, c1 = boxes[0]
            low, high = (self.sums[1 + r : n - h + 2 + r] for r in (r0, r1))
            left, right = (slice(1 + c, n - w + 2 + c) for c in (c0, c1))
            y, x = np.nonzero(high[:, right] - high[:, left] == low[:, right] - low[:, left])
            at = y * m + x
            for box in boxes[1:]:
                at = at[cells(at, *box) == 0]
            touch = np.zeros(len(at), np.int32)
            for r0, r1, c0, c1 in boxes:
                touch += cells(at, r0, r1, c0 - 1, c1 + 1)
                if r0 == 0:
                    touch += cells(at, -1, 0, c0, c1)
                if r1 == h:
                    touch += cells(at, h, h + 1, c0, c1)
            self.looked += n * n + 20 * len(boxes) * len(at)
            yield t, *np.divmod(at, m), touch / (2.0 * (h + w))


def _smooth(n):
    """Smallest even number from n on without prime factors above 5"""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1 and n % 2 == 0:
            return n
        n += 1


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def _used(masks, places):
    """Side of the square that islands at some places {island: (way, row, column)} really use"""
    return max(max(np.add(masks.mask[i][t].shape, (y, x))) for i, (t, y, x) in places.items())


def _tighten(masks, order, n, budget, rng):
    """Looks for the smallest square of cells for the big islands: (order, their places, cells along its side)"""
    end = masks.looked + budget
    order = list(order)
    least = masks.least
    n = max(math.ceil(math.sqrt(masks.count.sum() / 0.85)), least) if n is None else n
    best, fails = None, 0
    while True:
        places = masks.lay(order, n)
        if len(places) == len(order):
            n = max(_used(masks, dict(zip(order, places))), least)
            best, fails = (list(order), places, n), 0
            if n <= least:
                break
            n = max(n - max(1, n // 100), least)
        else:
            fails += 1
            k = len(places)
            if best is None and (fails % 3 == 0 or masks.looked > end):
                n = math.ceil(1.03 * n)
            if fails < 12 and k:
                order.insert(int(rng.integers(0, k // 2 + 1)), order.pop(k))
            elif best is not None:
                order = list(best[0])
                for a, b in rng.integers(0, min(len(order), 12), (2, 2)):
                    order[a], order[b] = order[b], order[a]
        if best is not None and (fails >= 40 or masks.looked > end):
            break
    return best


def _moved(fine, exact, places):
    """The places {island: (way, row, column)} for the masks ``exact`` instead of ``fine``"""
    k = round(fine.cell / exact.cell)
    out = {}
    for i, (t, y, x) in places.items():
        column, row = (np.array([x, y]) - fine.low[i][t]) * k + exact.low[i][t]
        out[i] = t, int(row), int(column)
    return out


def _slide(masks, places, n):
    """Slides the islands towards the corner of the square, those next to it first"""
    board = _Board(n + 2, n)
    places = dict(places)
    for i in sorted(places, key=lambda i: sum(places[i][1:])):
        # masks of smaller cells can reach a cell further and touch
        t, y, x = places[i]
        mask, reach = masks.mask[i][t], 2
        while (place := board.near(mask, y, x, reach)) is None:
            board.widen(reach)
            reach *= 2
        board.put(mask, *place)
        places[i] = t, *place
    for _ in range(3):
        moved = 0
        for i in sorted(places, key=lambda i: sum(places[i][1:])):
            t, y, x = places[i]
            mask = masks.mask[i][t]
            h, w = mask.shape
            board.put(mask, y, x)
            for _turn in range(4):
                down = _room(board.taken[: y + h + 1, x + 1 : x + w + 1], mask, y)
                y -= down
                left = _room(board.taken[y + 1 : y + h + 1, : x + w + 1].T, mask.T, x)
                x -= left
                moved += down + left
                if not down + left:
                    break
            board.put(mask, y, x)
            places[i] = t, y, x
        if not moved:
            break
    return places


def _room(taken, mask, y):
    """How far a mask at row y can go down. taken: cells of the columns it lies over from the edge of the square to its
    last row"""
    under = mask.copy()
    under[1:] &= ~mask[:-1]
    row, column = np.nonzero(under)
    last = np.maximum.accumulate(np.where(taken, np.arange(len(taken), dtype=np.int32)[:, None], 0), 0)
    # a mask whose first row is empty stays inside all the same
    return min(int((row + y - last[row + y, column]).min()), y)


def grow(outlines, margin, weight, most, effort='GOOD'):
    """Lets the islands that lie in the square grow into the space between them, those of the most weight first and up
    to ``most`` times as wide: (factor, shift) of every island, its new place is factor * place + shift"""
    n, count = EXACT // 2, len(outlines)
    pad = 0.5 * margin * n
    board, end = _Board(n + 2, n), EFFORT[effort][2]
    outlines = [o * n for o in outlines]
    center = np.array([0.5 * (o.min((0, 1)) + o.max((0, 1))) for o in outlines])
    factor, off = np.ones(count), np.zeros((count, 2))
    lies = []
    for o in outlines:
        mask, low = rasterize(o, pad)
        # with its padding an island can be a cell wider than the square
        mask = mask[:n, :n]
        x, y = np.clip(low.astype(int), 0, [n - mask.shape[1], n - mask.shape[0]]).tolist()
        board.taken[y + 1 : y + 1 + mask.shape[0], x + 1 : x + 1 + mask.shape[1]] += mask
        lies.append((mask, y, x))
    wish = 1 + (most - 1) * np.clip(weight, 0.0, 1.0)
    room = np.array([_area(o) for o in outlines])
    active = [i for i in np.argsort(-room * weight, kind="stable").tolist() if wish[i] > 1.03]
    while active and board.looked < end:
        still = []
        for i in active:
            g = min(factor[i] * (1 + STEP * max(weight[i], 0.25)), wish[i])
            if g <= 1.004 * factor[i] or board.looked > end:
                continue
            old, y, x = lies[i]
            mask, low = rasterize((outlines[i] - center[i]) * g + center[i] + off[i], pad)
            h, w = mask.shape
            if max(h, w) > n:
                continue
            board.taken[y + 1 : y + 1 + old.shape[0], x + 1 : x + 1 + old.shape[1]] -= old
            place = board.near(mask, int(low[1]), int(low[0]), math.ceil(0.6 * (g / factor[i] - 1) * max(h, w)) + 2)
            if place is None:
                board.sums = None
                place = board.best(board.strips([(0, mask)], STRIPS))
                place = place and place[1:]
            if place is not None:
                y, x = place
                off[i] += np.array([x, y]) - low
                factor[i], old = g, mask
                lies[i] = mask, y, x
                still.append(i)
            board.taken[y + 1 : y + 1 + old.shape[0], x + 1 : x + 1 + old.shape[1]] += old
        active = still
    return factor, ((1 - factor)[:, None] * center + off) / n


def _boxes(outlines, margin, turn, keep, fixed):
    """Packs the boxes around the islands with Blender's packer"""
    n = len(outlines)
    out = Pack(n)
    low, high = np.array([o.min((0, 1)) for o in outlines]), np.array([o.max((0, 1)) for o in outlines])
    size = high - low
    if turn:
        flat = size[:, 1] > size[:, 0]
        flat[list(keep)] = False
        out.angle[flat] = 0.5 * math.pi
        low[flat] = np.stack([-high[flat, 1], low[flat, 0]], 1)
        size[flat] = size[flat, ::-1]
    side = 1.0 if fixed else math.sqrt(max(float(size.prod(1).sum()), 1e-12))
    for _ in range(4):
        boxes = [[0.0, 0.0, w, h, i] for i, (w, h) in enumerate((size + margin * side).tolist())]
        now = max(box_pack_2d(boxes))
        if fixed or abs(now - side) < 1e-4 * side:
            break
        side = now
    for x, y, _w, _h, i in boxes:
        out.shift[i] = np.array([x, y]) + 0.5 * margin * side - low[i]
    out.scale = 1.0 if fixed else 1.0 / now
    return out
