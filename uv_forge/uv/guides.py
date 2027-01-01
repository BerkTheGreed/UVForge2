"""Guides - markers the artist drops on the model to tell UV Forge what is what: "this is the head", "keep this clean",
"seams go here".

* **Region markers** (Head, Torso, Bottom, Arms, Hands, Legs, Feet, Part) split the model into regions. Regions grow
  from their markers over the surface, slower over creases, so neighbors meet in a crease. Each border then moves to the
  cheapest line near it, hidden and creased, never across a face, and becomes a seam. All markers of one body kind form
  one region (both arms), every *Part* marker is a region of its own (tabletop, drawer, wheel).
* **Area markers** change what seams cost around them. *Keep Clean* keeps a patch in one piece and gives it more texels,
  on a flat panel it covers all of it. *Seams Here* makes seams cheap, *Barely Seen* gives its texels to the rest.
* **Face markers** (Eyes, Nose, Mouth, Cheeks, Chin, Ears) say where the face is instead of the search for it.

Markers are stored on the object (``Object.uvforge_guides``, object space) and saved with the .blend file."""

import heapq
import math
from types import SimpleNamespace

import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

from . import face
from .cuts import edge_weight
from .flow import cheapest_cut
from .surface import INF, components

# id, name, description, color, role
KINDS = (
    ('HEAD', "Head", "Head and face", (1.00, 0.78, 0.22), 'REGION'),
    ('TORSO', "Torso", "Chest, belly and back", (1.00, 0.50, 0.20), 'REGION'),
    ('BOTTOM', "Bottom", "Hips, pelvis, top of the pants", (0.98, 0.36, 0.60), 'REGION'),
    ('ARMS', "Arms", "Arms - all Arms markers form one region", (0.45, 0.88, 0.36), 'REGION'),
    ('HANDS', "Hands", "Hands, gloves", (0.20, 0.84, 0.72), 'REGION'),
    ('LEGS', "Legs", "Legs, trousers", (0.32, 0.60, 1.00), 'REGION'),
    ('FEET', "Feet", "Feet, shoes", (0.62, 0.48, 1.00), 'REGION'),
    ('PART', "Part", "Any part - every Part marker becomes its own region "
                     "(tabletop, door, leg, wheel...)", (0.90, 0.90, 0.95), 'REGION'),
    ('CLEAN', "Keep Clean", "No seams here - the surface stays in one piece and gets "
                            "more texels (tabletop, face, logo)", (0.25, 0.95, 1.00), 'AREA'),
    ('SEAMS', "Seams Here", "Seams prefer this area - hidden side, inside, underneath",
     (1.00, 0.26, 0.30), 'AREA'),
    ('LOW', "Barely Seen", "Hardly ever seen - under a table, inside a drawer: gets less texture, "
                           "so the visible parts get more", (0.50, 0.51, 0.55), 'AREA'),
    # face guides (Organic): where the features of a face are
    ('EYES', "Eyes", "Each eye - the eyelids stay seam-free, an eye socket behind them is cut off, "
                     "and the face stands upright in UV", (0.40, 0.85, 1.00), 'FACE'),
    ('NOSE', "Nose", "Tip of the nose - the middle of the face, no seam runs across it", (1.00, 0.62, 0.42), 'FACE'),
    ('MOUTH', "Mouth", "Middle of the mouth - the lips stay with the face, a mouth bag inside is "
                       "cut off as its own island", (0.96, 0.38, 0.48), 'FACE'),
    ('CHEEKS', "Cheeks", "Each cheek - the face reaches this far to the side", (1.00, 0.76, 0.72), 'FACE'),
    ('CHIN', "Chin", "The chin - the face reaches down to here, the neck seam runs under it",
     (0.86, 0.80, 0.52), 'FACE'),
    ('EARS', "Ears", "Each ear - cut off along the crease where it meets the head", (0.78, 0.60, 0.98),
     'FACE'),
)
KIND_IDS = tuple(k[0] for k in KINDS)
FACE_KINDS = tuple(k[0] for k in KINDS if k[4] == 'FACE')
# one-line hints for narrow side panels
SHORT_HINT = {
    'HEAD': "Head and face", 'TORSO': "Chest, belly, back", 'BOTTOM': "Hips, top of the pants",
    'ARMS': "Both arms = one region", 'HANDS': "Hands, gloves", 'LEGS': "Legs, trousers",
    'FEET': "Feet, shoes", 'PART': "Each Part = own region", 'CLEAN': "No seams, more texels",
    'SEAMS': "Seams go here", 'LOW': "Less texture here, more for the rest",
    'EYES': "Each eye", 'NOSE': "Tip of the nose", 'MOUTH': "Middle of the mouth",
    'CHEEKS': "Each cheek", 'CHIN': "The chin", 'EARS': "Each ear (comes off at its base)",
}
# area tint in the viewport (Barely Seen darkens what it covers)
_AREA_TINT = {'LOW': (0.07, 0.07, 0.08)}
_BY_ID = {k[0]: k for k in KINDS}
# extra colors for Part regions (each Part marker is its own region)
PART_COLORS = (
    (0.90, 0.90, 0.95), (0.98, 0.66, 0.30), (0.40, 0.80, 0.98), (0.80, 0.55, 1.00),
    (0.55, 0.95, 0.55), (1.00, 0.55, 0.70), (0.95, 0.90, 0.40), (0.45, 0.65, 0.95),
    (0.70, 0.98, 0.85), (1.00, 0.75, 0.55), (0.65, 0.70, 1.00), (0.85, 0.95, 0.45),
)

CLEAN_CREASE = math.radians(40.0)  # Keep Clean and Barely Seen areas stop at harder creases
FLAT = math.cos(math.radians(3.0))  # between the normals of a flat panel
DEFAULT_RADIUS = 0.12  # x object size, for new area markers
REACH = 0.45  # share of the way back to its marker a border may move
BAND = 8000  # faces at most among which a border moves
PRICE = {'CLEAN': 50.0, 'SEAMS': 0.15, 'LOW': 0.4}  # of seams in an area, relative to the usual
FLAP = 1.25  # surface an ear has, relative to a flat disc in the ring around it
# what belongs to an ear around its marker, relative to the height of the face
EARS = (0.06, 0.1, 0.15, 0.2, 0.26, 0.33)
SIDES = (0.75, 0.65)  # where the head begins, relative to how far out the ear reaches
# height of the features over the middle of a face, height of a face over the distance between its two
RISE = {'EYES': 0.3, 'NOSE': -0.03, 'MOUTH': -0.27, 'CHIN': -0.55, 'EARS': 0.05, 'CHEEKS': -0.05}
SPAN = {'EYES': 1.9, 'CHEEKS': 1.25, 'EARS': 0.77}


def kind_name(kind):
    return _BY_ID.get(kind, _BY_ID['PART'])[1]


def kind_color(kind):
    return _BY_ID.get(kind, _BY_ID['PART'])[3]


def area_tint(kind):
    """Color an area marker paints the surface it covers."""
    return _AREA_TINT.get(kind, kind_color(kind))


def is_area(kind):
    return _BY_ID.get(kind, _BY_ID['PART'])[4] == 'AREA'


def is_face(kind):
    return _BY_ID.get(kind, _BY_ID['PART'])[4] == 'FACE'


def palette_kinds(current):
    """The kinds the placement palette offers: face guides together, the body and area guides together."""
    face_ = is_face(current)
    return [k[0] for k in KINDS if is_face(k[0]) == face_]


def label_of(kind, index):
    """Region label: body kinds share one label, every Part is its own."""
    return f"PART{index}" if kind == 'PART' else kind


def region_names(labels):
    """(names, colors) of regions: Parts are counted from 1 and get a color each"""
    names, colors, part = [], [], 0
    for label in labels:
        if label.startswith("PART"):
            names.append(f"Part {part + 1}")
            colors.append(PART_COLORS[part % len(PART_COLORS)])
            part += 1
        else:
            names.append(kind_name(label))
            colors.append(kind_color(label))
    return names, colors


def has_guides(obj):
    return len(getattr(obj, "uvforge_guides", ())) > 0


def read(obj):
    """Guides of ``obj`` as plain objects, places in object space."""
    return [
        SimpleNamespace(index=i, kind=g.kind, co=Vector(g.co), normal=Vector(g.normal), radius=g.radius)
        for i, g in enumerate(getattr(obj, "uvforge_guides", ()))
    ]


def object_size(obj):
    """Diagonal of the box around an object in world space, for the size of markers"""
    p = np.array(obj.bound_box) @ np.array(obj.matrix_world.to_3x3()).T
    return max(float(np.linalg.norm(np.ptp(p, 0))), 1e-6)


# ---------------------------------------------------------------------------
# What the markers of an object say
# ---------------------------------------------------------------------------


class Field:
    """The markers of an object on its surface ``s``.

    count    markers that lie on it
    areas    [(kind, mask of faces)] of the area markers
    marks    {kind: [places]} of the face markers
    heads    places of the Head markers
    seeds    {label: [faces]} of the region markers
    labels   names of the regions, region: number of the region of every face or -1, reach: distance of every face from
             its marker, 1 for the farthest. None before :meth:`split` or with fewer than two regions
    """

    def __init__(self, s, obj):
        self.s, self.size = s, object_size(obj)
        self.areas, self.marks, self.heads, self.seeds = [], {}, [], {}
        self.labels = self.region = self.reach = None
        self.count = 0
        guides = read(obj)
        if not guides or not s.nf:
            return
        a, b = s.ef[~s.border].T
        self.step = np.zeros(s.ne)
        self.step[~s.border] = np.linalg.norm(s.center[a] - s.center[b], axis=1)
        for g in guides:
            place = obj.matrix_world @ g.co
            hit = s.tree.find_nearest(place, 0.02 * self.size)
            if hit[2] is None:
                continue
            f = int(s.tri_f[hit[2]])
            self.count += 1
            if is_area(g.kind):
                self.areas.append((g.kind, self._area(f, g)))
            elif is_face(g.kind):
                self.marks.setdefault(g.kind, []).append((np.array(place), f))
            else:
                self.seeds.setdefault(label_of(g.kind, g.index), []).append(f)
                if g.kind == 'HEAD':
                    self.heads.append(np.array(place))

    def _area(self, seed, guide):
        """Faces around ``seed`` an area marker covers"""
        s = self.s
        radius = guide.radius if guide.radius > 0 else DEFAULT_RADIUS * self.size
        if guide.kind == 'SEAMS':
            return _grow(s, [[seed]], self.step, radius)[0] < INF
        on = _grow(s, [[seed]], np.where(s.folds[0] > CLEAN_CREASE, INF, self.step), radius)[0] < INF
        n = s.face_normals
        flat = n @ n[seed] >= FLAT
        e = np.flatnonzero(~s.border)
        e = e[flat[s.ef[e]].all(1)]
        panel = components(s.nf, *s.ef[e].T)
        return on | flat & (panel == panel[seed])

    # -- areas ----------------------------------------------------------------------
    def inside(self, kind):
        """Edges inside the areas of a kind."""
        s, out = self.s, np.zeros(self.s.ne, bool)
        for k, on in self.areas:
            if k == kind:
                out |= ~s.border & on[s.ef].all(1)
        return out

    def factor(self):
        """Price of every edge relative to the usual, None without areas."""
        if not self.areas:
            return None
        out = np.ones(self.s.ne)
        for kind, price in PRICE.items():
            out[self.inside(kind)] = price
        return out

    def favored(self, vis):
        """The visibility of every vertex, below 0 in the areas where seams are wanted."""
        on = np.any([on for kind, on in self.areas if kind == 'SEAMS'] or [np.zeros(self.s.nf, bool)], 0)
        return np.where(self.s.verts_of(on), -1.0, vis)

    def seen(self, vis):
        """The visibility of every vertex as far as texels go: areas to keep clean count as seen, others less."""
        for kind, on in self.areas:
            v = self.s.verts_of(on)
            vis = np.where(v, {'CLEAN': 1.0, 'LOW': 0.0}.get(kind, 0.4 * vis), vis)
        return vis

    @property
    def low(self):
        """Faces in the Barely Seen areas."""
        return np.any([on for kind, on in self.areas if kind == 'LOW'] or [np.zeros(self.s.nf, bool)], 0)

    # -- the face ---------------------------------------------------------------------
    def face(self, front):
        """The :class:`face.Face` the face markers outline, None without any. front: direction the model looks in or
        None"""
        marks = {k: np.array([p for p, _f in v]) for k, v in self.marks.items()}
        if not marks:
            return None
        at = {k: v.mean(0) for k, v in marks.items()}
        up, low = np.array([0.0, 0.0, 1.0]), at.get('MOUTH', at.get('CHIN'))
        if 'EYES' in at and low is not None:
            up = _near(_unit(at['EYES'] - low), up)
        if 'NOSE' in at and len(marks.get('EARS', ())) > 1:
            ahead = at['NOSE'] - at['EARS']
        elif front is not None:
            ahead = np.asarray(front, float)
        else:
            ahead = self.s.face_normals[[f for v in self.marks.values() for _p, f in v]].sum(0)
        ahead = _unit(ahead - up * (ahead @ up))
        view = face.View(ahead if front is None else _near(ahead, np.asarray(front, float)), up)
        # height and middle that suit the markers best, a common size where they say nothing
        rows = [(1.0, r, at[k] @ up) for k, r in RISE.items() if k in at]
        rows += [
            (0.0, 1.0, SPAN[k] * abs(float(np.ptp(marks[k] @ view.side)))) for k in SPAN if len(marks.get(k, ())) > 1
        ]
        rows.append((0.0, 0.05, 0.05 * 0.12 * self.size))
        a = np.array(rows)
        middle, height = np.linalg.lstsq(a[:, :2], a[:, 2], rcond=None)[0]
        height = min(max(height, 0.03 * self.size), self.size)
        side = np.mean(
            [at[k] @ view.side for k in at if k == 'NOSE' or len(marks[k]) != 1] or [at[k] @ view.side for k in at]
        )
        wide = 0.62
        if len(marks.get('CHEEKS', ())) > 1:
            wide = min(max(0.65 * float(np.ptp(marks['CHEEKS'] @ view.side)) / height, 0.4), 0.9)
        return face.Face(view, 2.0, float(height), float(side), float(middle), wide)

    def ears(self, price, face_):
        """Edges of the rings along which the marked ears meet the head. price: of every edge"""
        out = np.zeros(self.s.ne, bool)
        for place, f in self.marks.get('EARS', ()):
            ring = ear(self.s, price, place, f, self.step, face_)
            if ring is not None:
                out |= ring
        return out

    # -- regions ----------------------------------------------------------------------
    def divide(self, vis, faces, front, settle=True):
        """Splits the surface into the regions. Returns the edges that have to be seams for the guides: the borders
        between regions and the rings around the marked ears.
        vis: visibility of every vertex, faces: on the model, front: direction it looks in or None, see :meth:`split`"""
        s = self.s
        price = edge_weight(s, face.mark(s, vis, faces), None, front) * s.el
        areas = self.factor()
        price = price if areas is None else price * areas
        self.split(price, face.covered(s, vis, faces), settle)
        return (self.border | self.ears(price, faces[0]) if faces else self.border) & ~self.inside('CLEAN')

    def split(self, price, head=None, settle=True):
        """Grows the regions from their markers and moves the borders to the cheapest edges near them.
        price: of every edge, head: faces known to belong to the head, settle: whether the borders move"""
        s, seeds = self.s, {k: list(v) for k, v in self.seeds.items()}
        if seeds and head is not None and head.any() and ('HEAD' in seeds or self.marks):
            taken = {f for k, v in seeds.items() if k != 'HEAD' for f in v}
            seeds['HEAD'] = seeds.get('HEAD', []) + [f for f in np.flatnonzero(head).tolist() if f not in taken]
        if len(seeds) < 2:
            return
        self.labels = sorted(seeds, key=_palette_order)
        starts = [seeds[k] for k in self.labels]
        fold, hollow = s.folds
        # growing over a crease is slow, so regions meet in creases
        step = self.step * (1 + np.where(hollow, 4.0, 2.0) * np.minimum(fold / (0.5 * math.pi), 1.5))
        dist, region = _grow(s, starts, step)
        far = dist < INF
        self.reach = np.where(far, dist / max(float(dist[far].max(initial=0.0)), 1e-30), 0.0)
        held = np.zeros(s.nf, bool)
        held[np.concatenate(starts)] = True
        a, b = s.ef[~s.border].T
        pairs = np.unique(np.sort(np.stack([region[a], region[b]], 1), 1), axis=0)
        for i, j in pairs[pairs[:, 0] != pairs[:, 1]].tolist() if settle else ():
            _settle(s, region, i, j, dist, held, price)
        self.region = _adopt(s, _tidy(s, region, starts))

    @property
    def border(self):
        """Edges between two regions."""
        s = self.s
        if self.region is None:
            return np.zeros(s.ne, bool)
        a, b = self.region[s.ef].T
        return ~s.border & (a != b)


def field_of(s, obj):
    """The :class:`Field` of an object, None without markers on its surface"""
    f = Field(s, obj)
    return f if f.count else None


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-30)


def _near(v, usual):
    """The usual direction unless v is clearly another one"""
    return usual if v @ usual > math.cos(math.radians(15)) else v


def _palette_order(label):
    if label.startswith("PART"):
        return KIND_IDS.index('PART'), int(label[4:] or 0)
    return KIND_IDS.index(label), 0


# ---------------------------------------------------------------------------
# Regions on a surface
# ---------------------------------------------------------------------------


def _grow(s, starts, step, most=INF):
    """(distance of every face from the closest group of faces in ``starts``, number of that group or -1)
    step: what it costs to cross every edge, most: where to stop"""
    near, step = s.near_faces, step.tolist()
    dist, own = [INF] * s.nf, [-1] * s.nf
    heap = []
    for k, fs in enumerate(starts):
        for f in fs:
            if own[f] < 0:
                dist[f], own[f] = 0.0, k
                heap.append((0.0, f))
    while heap:
        d, f = heapq.heappop(heap)
        if d > dist[f]:
            continue
        for g, e in near[f]:
            x = d + step[e]
            if x < dist[g] and x <= most:
                dist[g], own[g] = x, own[f]
                heapq.heappush(heap, (x, g))
    return np.array(dist), np.array(own)


def _settle(s, region, i, j, dist, held, price):
    """Moves the border between the regions i and j to the cheapest edges near it. held: faces that stay"""
    a, b = s.ef.T
    inner = ~s.border
    border = inner & ((region[a] == i) & (region[b] == j) | (region[a] == j) & (region[b] == i))
    rim = np.zeros(s.nf, bool)
    rim[s.ef[border].ravel()] = True
    reach = REACH
    while True:
        free = np.zeros(s.nf, bool)
        for q in (i, j):
            own = region == q
            if not (rim & own).any():
                return
            free |= own & ~held & (dist >= (1 - reach) * np.median(dist[rim & own]))
        # what hangs together with the border
        e = inner & (free[a] & free[b])
        part = components(s.nf, a[e], b[e])
        free &= np.isin(part, part[free & rim])
        if free.sum() <= BAND or reach < 0.05:
            break
        reach *= 0.6
    around = inner & (free[a] != free[b])
    ends = np.unique(np.where(free[a], b, a)[around])
    for q in (i, j):
        if not (region[ends] == q).any():
            # a small region lies in the band as a whole, its innermost faces hold it
            own = np.flatnonzero(free & (region == q))
            if not len(own):
                return
            own = own[np.argsort(dist[own], kind="stable")][: max(1, len(own) // 8)]
            free[own] = False
    node = np.full(s.nf, -1)
    faces = np.flatnonzero(free)
    node[faces] = np.arange(len(faces))
    node[~free & (region == i)], node[~free & (region == j)] = len(faces), len(faces) + 1
    e = np.flatnonzero(inner & (free[a] | free[b]) & (node[a] >= 0) & (node[b] >= 0))
    if not len(e):
        return
    side = cheapest_cut(len(faces) + 2, node[s.ef[e]].tolist(), price[e].tolist(), len(faces), len(faces) + 1)
    region[faces] = np.where(np.array(side[:-2], bool), i, j)


def _tidy(s, region, starts):
    """Gives every piece of a region without a marker to the neighbor it shares the longest border with."""
    own = np.zeros(s.nf, bool)
    own[np.concatenate(starts)] = True
    a, b = s.ef.T
    inner = ~s.border
    for _ in range(4):
        e = inner & (region[a] == region[b])
        part = components(s.nf, a[e], b[e])
        # a marker counts for its own region only
        good = np.zeros(s.nf, bool)
        for k, fs in enumerate(starts):
            fs = np.array(fs)
            good[part[fs[region[fs] == k]]] = True
        stray = np.unique(part[~good[part] & (region >= 0)])
        if not len(stray):
            break
        for q in stray.tolist():
            e = np.flatnonzero(inner & ((part[a] == q) != (part[b] == q)))
            if len(e):
                other = region[np.where(part[a[e]] == q, b[e], a[e])]
                region[part == q] = np.argmax(np.bincount(other, s.el[e]))
    return region


def _adopt(s, region):
    """Gives loose parts without a marker, like eyes, to the region closest to them."""
    lost = region < 0
    if not lost.any():
        return region
    tree = KDTree(int((~lost).sum()))
    for f in np.flatnonzero(~lost).tolist():
        tree.insert(s.center[f], f)
    tree.balance()
    lab = s.labels(np.zeros(s.ne, bool))
    for q in np.unique(lab[lost]).tolist():
        fs = np.flatnonzero(lab == q)
        region[fs] = region[min((tree.find(p) for p in s.center[fs[:: 1 + len(fs) // 60]]), key=lambda t: t[2])[1]]
    return region


def ear(s, price, place, f, step, face_):
    """Edges of the ring along which an ear, marked at ``place`` on the face f, meets the head: of the cheapest rings
    around a growing spot the first that holds about the most surface for its length. None when nothing sticks out
    there. price: of every edge, step: distance between the faces at every edge"""
    x = np.abs(face_.local(s.center)[0])
    out = abs(float(face_.local(np.asarray(place)[None])[0][0]))
    dist = _grow(s, [[f]], step, 1.6 * face_.height)[0] / face_.height
    here = dist < INF
    found = []
    for side in SIDES:
        for r in EARS:
            head = here & (dist > r + 0.03) & ((x < side * out) | (dist > 1.5))
            if not head.any():
                continue
            on = _cut_off(s, here & (dist <= r), head, here, price)
            ring = ~s.border & (on[s.ef[:, 0]] != on[s.ef[:, 1]])
            area = float(s.farea[on].sum())
            found.append((area, 4 * math.pi * area / max(float(s.el[ring].sum()) ** 2, 1e-30), ring))
    most = max((flap for _area, flap, _ring in found), default=0.0)
    if most < FLAP:
        return None
    return min((f for f in found if f[1] > 0.9 * most), key=lambda f: f[0])[2]


def _cut_off(s, own, other, among, price):
    """Faces on the side of ``own`` of the cheapest seam that parts them from the faces ``other``"""
    node = np.full(s.nf, -1)
    free = np.flatnonzero(among & ~own & ~other)
    n = len(free)
    node[free], node[own], node[other] = np.arange(n), n, n + 1
    e = np.flatnonzero(~s.border)
    a, b = node[s.ef[e]].T
    k = (a >= 0) & (b >= 0) & (a != b)
    side = cheapest_cut(n + 2, np.stack([a[k], b[k]], 1).tolist(), price[e[k]].tolist(), n, n + 1)
    on = own.copy()
    on[free[np.array(side[:n], bool)]] = True
    return on
