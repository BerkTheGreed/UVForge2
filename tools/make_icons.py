"""Generate the UV Forge icon set (64x64 PNG, anti-aliased).

Run with any Python that has NumPy, e.g. Blender's bundled interpreter:
    "<blender>/5.0/python/bin/python.exe" tools/make_icons.py
"""

import math
import os
import struct
import sys
import zlib

import numpy as np

S = 64          # output size
SS = 4          # supersampling
N = S * SS
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "uv_forge", "icons")

WHITE = (0.93, 0.95, 0.98, 1.0)
LIGHT = (0.80, 0.83, 0.88, 1.0)
GRAY = (0.55, 0.59, 0.66, 1.0)
DARK = (0.30, 0.33, 0.38, 1.0)
BLUE = (0.31, 0.62, 1.00, 1.0)
CYAN = (0.27, 0.86, 0.95, 1.0)
ORANGE = (1.00, 0.58, 0.20, 1.0)
GREEN = (0.36, 0.88, 0.50, 1.0)
RED = (1.00, 0.36, 0.38, 1.0)
PURPLE = (0.66, 0.50, 1.00, 1.0)
YELLOW = (1.00, 0.84, 0.30, 1.0)

_c = (np.arange(N) + 0.5) / SS
X, Y = np.meshgrid(_c, _c)


class Icon:
    def __init__(self):
        self.rgb = np.zeros((N, N, 3))
        self.a = np.zeros((N, N))

    def paint(self, mask, color, alpha=1.0):
        a = mask.astype(np.float64) * color[3] * alpha
        self.rgb = self.rgb * (1 - a[..., None]) + np.asarray(color[:3]) * a[..., None]
        self.a = self.a * (1 - a) + a

    def erase(self, mask):
        keep = 1.0 - mask.astype(np.float64)
        self.rgb *= keep[..., None]
        self.a *= keep

    def save(self, name):
        rgb = self.rgb.reshape(S, SS, S, SS, 3).mean((1, 3))
        a = self.a.reshape(S, SS, S, SS).mean((1, 3))
        safe = np.where(a > 1e-6, a, 1.0)
        out = np.dstack((np.clip(rgb / safe[..., None], 0, 1), np.clip(a, 0, 1)))
        write_png(os.path.join(OUT, name + ".png"), (out * 255 + 0.5).astype(np.uint8))


def write_png(path, rgba):
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as fh:
        fh.write(png)


# --- shape masks (coordinates in output pixels, y down) ------------------------

def rrect(x0, y0, x1, y1, r=0.0):
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = (x1 - x0) / 2 - r, (y1 - y0) / 2 - r
    dx = np.maximum(np.abs(X - cx) - hx, 0)
    dy = np.maximum(np.abs(Y - cy) - hy, 0)
    return np.sqrt(dx * dx + dy * dy) <= r + 1e-9


def rrect_outline(x0, y0, x1, y1, r, w):
    return rrect(x0, y0, x1, y1, r) & ~rrect(x0 + w, y0 + w, x1 - w, y1 - w, max(r - w, 0))


def circle(cx, cy, r):
    return (X - cx) ** 2 + (Y - cy) ** 2 <= r * r


def ring(cx, cy, r, w):
    d = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    return (d <= r + w / 2) & (d >= r - w / 2)


def seg(x0, y0, x1, y1, w):
    px, py = X - x0, Y - y0
    dx, dy = x1 - x0, y1 - y0
    L = dx * dx + dy * dy
    t = np.clip((px * dx + py * dy) / L, 0, 1) if L > 0 else 0
    ex, ey = px - t * dx, py - t * dy
    return ex * ex + ey * ey <= (w / 2) ** 2


def polyline(pts, w, closed=False):
    m = np.zeros((N, N), bool)
    n = len(pts)
    for i in range(n if closed else n - 1):
        a, b = pts[i], pts[(i + 1) % n]
        m |= seg(a[0], a[1], b[0], b[1], w)
    return m


def polygon(pts):
    inside = np.zeros((N, N), bool)
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        cond = (y0 > Y) != (y1 > Y)
        with np.errstate(divide='ignore', invalid='ignore'):
            xint = (x1 - x0) * (Y - y0) / (y1 - y0 + 1e-12) + x0
        inside ^= cond & (X < xint)
    return inside


def arc(cx, cy, r, a0, a1, w):
    d = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    ang = np.degrees(np.arctan2(-(Y - cy), X - cx)) % 360
    a0 %= 360
    a1 %= 360
    sweep = (ang - a0) % 360 <= (a1 - a0) % 360
    return (np.abs(d - r) <= w / 2) & sweep


def dashed(x0, y0, x1, y1, w, n):
    m = np.zeros((N, N), bool)
    for i in range(n):
        t0 = i / n
        t1 = (i + 0.38) / n
        m |= seg(x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0, x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1, w)
    return m


def gradient(c0, c1):
    t = np.clip((Y - 4) / 56.0, 0, 1)[..., None]
    return np.asarray(c0[:3]) * (1 - t) + np.asarray(c1[:3]) * t


# --- icons -------------------------------------------------------------------

def make_all():
    os.makedirs(OUT, exist_ok=True)
    W = 6.0   # main stroke width

    # logo: gradient tile, bold U, orange spark
    ic = Icon()
    tile = rrect(3, 3, 61, 61, 13)
    grad = gradient(BLUE, PURPLE)
    a = tile.astype(float)
    ic.rgb = ic.rgb * (1 - a[..., None]) + grad * a[..., None]
    ic.a = np.maximum(ic.a, a)
    u = polyline([(20, 15), (20, 34)], 8.5) | arc(32, 34, 12, 180, 360, 8.5) | polyline([(44, 34), (44, 15)], 8.5)
    ic.paint(u, WHITE)
    ic.paint(circle(48.5, 47.5, 6.5), ORANGE)
    ic.save("logo")

    # auto unwrap: lightning bolt in a UV tile
    ic = Icon()
    ic.paint(rrect_outline(5, 5, 59, 59, 10, 4.5), BLUE, 0.85)
    bolt = [(36, 6), (15, 36), (30, 36), (25, 58), (49, 24), (33, 24), (40, 6)]
    ic.paint(polygon(bolt), ORANGE)
    ic.save("auto_unwrap")

    # seams: tile with a red dashed cut
    ic = Icon()
    ic.paint(rrect_outline(6, 6, 58, 58, 9, 4.5), WHITE)
    ic.paint(dashed(10, 54, 54, 10, 6.5, 5), RED)
    ic.save("seams")

    # unwrap: cube net (cross)
    ic = Icon()
    cells = [(1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (1, 3)]
    for cx, cy in cells:
        x0 = 10 + cx * 15
        y0 = 2 + cy * 15
        ic.paint(rrect(x0, y0, x0 + 13.5, y0 + 13.5, 2.5), BLUE if (cx, cy) != (1, 1) else CYAN)
    ic.save("unwrap")

    # pack: frame with packed blocks
    ic = Icon()
    ic.paint(rrect_outline(4, 4, 60, 60, 8, 4), WHITE)
    ic.paint(rrect(11, 11, 34, 38, 3), BLUE)
    ic.paint(rrect(38, 11, 53, 27, 3), ORANGE)
    ic.paint(rrect(38, 31, 53, 53, 3), GREEN)
    ic.paint(rrect(11, 42, 34, 53, 3), PURPLE)
    ic.save("pack")

    # straighten: perfect grid
    ic = Icon()
    ic.paint(rrect_outline(6, 6, 58, 58, 6, 4.5), CYAN)
    for t in (23.5, 40.5):
        ic.paint(seg(t, 8, t, 56, 4), CYAN)
        ic.paint(seg(8, t, 56, t, 4), CYAN)
    ic.save("straighten")

    # remesh: rows of quads that bend around a corner
    ic = Icon()
    for i, r in enumerate((14, 28, 42, 54)):
        ic.paint(arc(6, 58, r, 0, 90, 4.5), CYAN if i % 3 else ORANGE)
    for a in (0, 30, 60, 90):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        ic.paint(seg(6 + 14 * c, 58 - 14 * s, 6 + 54 * c, 58 - 54 * s, 4.5), CYAN)
    ic.save("remesh")

    # upright: arrow up on a base line
    ic = Icon()
    ic.paint(seg(32, 52, 32, 14, W + 1), WHITE)
    ic.paint(polygon([(32, 4), (17, 22), (47, 22)]), WHITE)
    ic.paint(seg(12, 57, 52, 57, W), BLUE)
    ic.save("upright")

    # orient: tilted tile + rotate arrow
    ic = Icon()
    c, s = math.cos(math.radians(20)), math.sin(math.radians(20))
    sq = [(-13, -13), (13, -13), (13, 13), (-13, 13)]
    pts = [(30 + x * c - y * s, 34 + x * s + y * c) for x, y in sq]
    ic.paint(polyline(pts, 5, closed=True), WHITE)
    ic.paint(arc(32, 32, 26, 20, 140, 5), ORANGE)
    ic.paint(polygon([(53, 13), (60, 27), (45, 26)]), ORANGE)
    ic.save("orient")

    # relax: wave
    ic = Icon()
    wave = [(6 + i * 2.0, 32 + 13 * math.sin(i * 0.38) * math.exp(-i * 0.06)) for i in range(27)]
    ic.paint(polyline(wave, W), CYAN)
    ic.save("relax")

    # check: green tick in a ring
    ic = Icon()
    ic.paint(ring(32, 32, 24, 5), WHITE)
    ic.paint(polyline([(19, 33), (28, 42), (45, 22)], 7), GREEN)
    ic.save("check")

    # texel density: small checker + ruler
    ic = Icon()
    for i in range(3):
        for j in range(3):
            col = WHITE if (i + j) % 2 == 0 else GRAY
            ic.paint(rrect(12 + i * 13.5, 6 + j * 13.5, 25 + i * 13.5, 19 + j * 13.5, 1.5), col)
    ic.paint(seg(8, 55, 56, 55, 5), YELLOW)
    for t in (8, 20, 32, 44, 56):
        ic.paint(seg(t, 49, t, 60, 4), YELLOW)
    ic.save("texel")

    # checker
    ic = Icon()
    tile = rrect(5, 5, 59, 59, 9)
    for i in range(4):
        for j in range(4):
            cell = (X >= 5 + i * 13.5) & (X < 5 + (i + 1) * 13.5) & (Y >= 5 + j * 13.5) & (Y < 5 + (j + 1) * 13.5)
            ic.paint(cell & tile, WHITE if (i + j) % 2 == 0 else BLUE)
    ic.save("checker")

    # UV editor: window with an island
    ic = Icon()
    ic.paint(rrect_outline(4, 6, 60, 58, 7, 4.5), WHITE)
    ic.paint(seg(4, 17, 60, 17, 4.5), WHITE)
    ic.paint(polygon([(16, 50), (24, 26), (44, 24), (50, 44), (34, 52)]), BLUE)
    ic.save("uv_editor")

    # collision: hull around an L shape
    ic = Icon()
    hull = [(8, 56), (8, 8), (28, 8), (56, 36), (56, 56)]
    ic.paint(polygon(hull), GREEN, 0.28)
    ic.paint(polyline(hull, 4.5, closed=True), GREEN)
    ic.paint(polygon([(15, 50), (15, 15), (25, 15), (25, 38), (50, 38), (50, 50)]), LIGHT)
    ic.save("collision")

    # lightmap: sun
    ic = Icon()
    ic.paint(circle(32, 32, 11), YELLOW)
    for k in range(8):
        a = k * math.pi / 4
        ic.paint(seg(32 + math.cos(a) * 18, 32 + math.sin(a) * 18,
                     32 + math.cos(a) * 27, 32 + math.sin(a) * 27, 5), YELLOW)
    ic.save("lightmap")

    # export: tray + arrow
    ic = Icon()
    ic.paint(polyline([(8, 34), (8, 56), (56, 56), (56, 34)], W), WHITE)
    ic.paint(seg(32, 44, 32, 14, W + 1), ORANGE)
    ic.paint(polygon([(32, 3), (18, 20), (46, 20)]), ORANGE)
    ic.save("export")

    # materials: three material balls
    ic = Icon()
    for cx, cy, col in ((32, 21, GREEN), (20, 41, ORANGE), (44, 41, BLUE)):
        ic.erase(circle(cx, cy, 16.5))
        ic.paint(circle(cx, cy, 14.5), col)
        ic.paint(circle(cx - 5, cy - 5, 4.5), WHITE, 0.6)
    ic.save("materials")

    # atlas: one texture made of four materials
    ic = Icon()
    ic.paint(rrect(7, 7, 31, 31, 4), ORANGE)
    ic.paint(rrect(33, 7, 57, 31, 4), BLUE)
    ic.paint(rrect(7, 33, 31, 57, 4), GREEN)
    ic.paint(rrect(33, 33, 57, 57, 4), PURPLE)
    ic.paint(rrect_outline(2, 2, 62, 62, 9, 3.5), WHITE)
    ic.save("atlas")

    # settings: gear
    ic = Icon()
    gear = circle(32, 32, 19)
    for k in range(8):
        a = k * math.pi / 4
        gear |= circle(32 + math.cos(a) * 21, 32 + math.sin(a) * 21, 6)
    ic.paint(gear, LIGHT)
    ic.erase(circle(32, 32, 8))
    ic.save("settings")

    # preset: hard surface (shaded cube)
    ic = Icon()
    top = [(32, 6), (56, 18), (32, 30), (8, 18)]
    left = [(8, 18), (32, 30), (32, 58), (8, 46)]
    right = [(32, 30), (56, 18), (56, 46), (32, 58)]
    ic.paint(polygon(top), LIGHT)
    ic.paint(polygon(left), GRAY)
    ic.paint(polygon(right), DARK)
    ic.paint(polyline([(8, 18), (32, 30), (56, 18)], 3.5) | seg(32, 30, 32, 58, 3.5), BLUE)
    ic.save("hard_surface")

    # preset: organic (soft blob)
    ic = Icon()
    blob = circle(26, 36, 17) | circle(40, 26, 15) | circle(42, 42, 12)
    ic.paint(blob, GREEN)
    ic.paint(circle(33, 25, 5), WHITE, 0.55)
    ic.save("organic")

    # preset: my seams (pen + dashed seam)
    ic = Icon()
    ic.paint(dashed(6, 58, 34, 30, 6, 3), RED)
    pen = [(36, 28), (52, 12), (58, 18), (42, 34)]
    ic.paint(polygon(pen), WHITE)
    ic.paint(polygon([(36, 28), (42, 34), (32, 38)]), ORANGE)
    ic.save("my_seams")

    # preset: quick (fast-forward)
    ic = Icon()
    ic.paint(polygon([(8, 12), (32, 32), (8, 52)]), CYAN)
    ic.paint(polygon([(32, 12), (56, 32), (32, 52)]), CYAN)
    ic.save("quick")

    # collision shapes
    ic = Icon()
    a_pts = [(8, 56), (8, 8), (26, 8), (26, 56)]
    b_pts = [(30, 56), (30, 36), (56, 36), (56, 56)]
    for pts in (a_pts, b_pts):
        ic.paint(polygon(pts), GREEN, 0.3)
        ic.paint(polyline(pts, 4.5, closed=True), GREEN)
    ic.save("col_auto")

    ic = Icon()
    hexa = [(32 + 25 * math.cos(math.radians(30 + k * 60)), 32 + 25 * math.sin(math.radians(30 + k * 60)))
            for k in range(6)]
    ic.paint(polygon(hexa), GREEN, 0.3)
    ic.paint(polyline(hexa, 4.5, closed=True), GREEN)
    ic.save("col_single")

    ic = Icon()
    front = [(8, 22), (40, 22), (40, 56), (8, 56)]
    ic.paint(polygon(front), GREEN, 0.3)
    ic.paint(polyline(front, 4, closed=True) | polyline([(8, 22), (24, 8), (56, 8), (40, 22)], 4)
             | polyline([(56, 8), (56, 42), (40, 56)], 4), GREEN)
    ic.save("col_box")

    ic = Icon()
    for cx, cy, r in ((18, 20, 11), (46, 18, 9), (32, 46, 12)):
        ic.paint(circle(cx, cy, r), GREEN, 0.3)
        ic.paint(ring(cx, cy, r, 4), GREEN)
    ic.save("col_parts")

    # guides: a map pin standing on a surface line
    def pin(ic, cx, top, r, color):
        body = circle(cx, top + r, r) | polygon([(cx - r * 0.86, top + r * 1.5), (cx + r * 0.86, top + r * 1.5),
                                                 (cx, top + r * 3.1)])
        ic.paint(body, color)
        ic.erase(circle(cx, top + r, r * 0.42))
        ic.paint(circle(cx, top + r, r * 0.42), WHITE)

    ic = Icon()
    ic.paint(seg(8, 58, 56, 58, 4.5), GRAY)
    pin(ic, 32, 4, 15, ORANGE)
    ic.save("guides")

    ic = Icon()
    ic.paint(seg(4, 58, 46, 58, 4.5), GRAY)
    pin(ic, 25, 8, 13, ORANGE)
    for cx, cy, r in ((51, 13, 7), (55, 34, 4.5), (41, 4, 3.5)):
        star = polygon([(cx, cy - r), (cx + r * 0.3, cy - r * 0.3), (cx + r, cy), (cx + r * 0.3, cy + r * 0.3),
                        (cx, cy + r), (cx - r * 0.3, cy + r * 0.3), (cx - r, cy), (cx - r * 0.3, cy - r * 0.3)])
        ic.paint(star, YELLOW)
    ic.save("guide_auto")

    # guide kinds: coloured disc with a small white glyph
    kinds = {
        "head": (1.00, 0.78, 0.22, 1.0), "torso": (1.00, 0.50, 0.20, 1.0), "bottom": (0.98, 0.36, 0.60, 1.0),
        "arms": (0.45, 0.88, 0.36, 1.0), "hands": (0.20, 0.84, 0.72, 1.0), "legs": (0.32, 0.60, 1.00, 1.0),
        "feet": (0.62, 0.48, 1.00, 1.0), "part": (0.90, 0.90, 0.95, 1.0), "clean": (0.25, 0.95, 1.00, 1.0),
        "seams": (1.00, 0.26, 0.30, 1.0), "low": (0.50, 0.51, 0.55, 1.0),
        "eyes": (0.40, 0.85, 1.00, 1.0), "nose": (1.00, 0.62, 0.42, 1.0), "mouth": (0.96, 0.38, 0.48, 1.0),
        "cheeks": (1.00, 0.76, 0.72, 1.0), "chin": (0.86, 0.80, 0.52, 1.0), "ears": (0.78, 0.60, 0.98, 1.0),
    }
    INK = (0.08, 0.09, 0.11, 1.0)
    glyphs = {
        "head": ring(32, 32, 9, 5),
        "torso": rrect_outline(21, 18, 43, 46, 6, 5),
        "bottom": polygon([(19, 22), (45, 22), (32, 44)]),
        "arms": seg(15, 32, 49, 32, 7),
        "hands": circle(32, 37, 8) | seg(25, 30, 25, 18, 4.5) | seg(32, 28, 32, 15, 4.5) | seg(39, 30, 39, 18, 4.5),
        "legs": seg(25, 17, 25, 47, 6.5) | seg(39, 17, 39, 47, 6.5),
        "feet": polyline([(24, 15), (24, 44), (45, 44)], 7),
        "part": rrect_outline(19, 19, 45, 45, 4, 5),
        "clean": polyline([(20, 33), (28, 42), (45, 22)], 7),
        "seams": dashed(17, 47, 47, 17, 6, 3),
        # a closed eye: hardly ever seen
        "low": (arc(32, 24, 14, 200, 340, 5.5) | seg(22.1, 33.9, 17.5, 39.5, 4.2) |
                seg(32, 38, 32, 46, 4.2) | seg(41.9, 33.9, 46.5, 39.5, 4.2)),
        # face guides
        "eyes": ring(21, 32, 7.5, 4.5) | ring(43, 32, 7.5, 4.5) | circle(21, 32, 2.6) | circle(43, 32, 2.6),
        "nose": polyline([(30, 14), (38, 38), (27, 43)], 5.5),
        "mouth": arc(32, 22, 15, 210, 330, 5.5) | seg(18, 30, 46, 30, 3.0),
        "cheeks": circle(21, 33, 7) | circle(43, 33, 7),
        "chin": polyline([(17, 16), (19, 36), (32, 47), (45, 36), (47, 16)], 5.0),
        "ears": arc(34, 32, 13, 60, 300, 5.5) | arc(36, 32, 5.5, 100, 260, 4.2),
    }
    for name, col in kinds.items():
        ic = Icon()
        ic.paint(circle(32, 32, 28), col)
        ic.paint(ring(32, 32, 27, 3), (col[0] * 0.6, col[1] * 0.6, col[2] * 0.6, 1.0))
        ic.paint(glyphs[name], INK, 0.85)
        ic.save("g_" + name)


def contact_sheet(path, scale=2, sizes=(16, 32, 64)):
    """Preview of every icon on a Blender-like dark background."""
    names = sorted(f[:-4] for f in os.listdir(OUT) if f.endswith(".png"))
    import zlib as _z

    def read_png(p):
        data = open(p, "rb").read()
        pos = 8
        idat = b""
        w = h = 0
        while pos < len(data):
            ln = struct.unpack(">I", data[pos:pos + 4])[0]
            tag = data[pos + 4:pos + 8]
            body = data[pos + 8:pos + 8 + ln]
            if tag == b"IHDR":
                w, h = struct.unpack(">II", body[:8])
            elif tag == b"IDAT":
                idat += body
            pos += 12 + ln
        raw = _z.decompress(idat)
        rows = [raw[y * (w * 4 + 1) + 1:(y + 1) * (w * 4 + 1)] for y in range(h)]
        return np.frombuffer(b"".join(rows), np.uint8).reshape(h, w, 4).astype(np.float64) / 255

    cell = sum(sizes) + 12 * len(sizes)
    cols = 5
    rows = -(-len(names) // cols)
    sheet = np.zeros((rows * 76, cols * cell, 3))
    sheet[:] = (0.16, 0.16, 0.17)
    for k, name in enumerate(names):
        img = read_png(os.path.join(OUT, name + ".png"))
        r, c = divmod(k, cols)
        x = c * cell + 6
        for sz in sizes:
            idx = (np.arange(sz) * 64 / sz + 32 / sz).astype(int)
            small = img[idx][:, idx]
            y = r * 76 + 6
            a = small[..., 3:4]
            sheet[y:y + sz, x:x + sz] = sheet[y:y + sz, x:x + sz] * (1 - a) + small[..., :3] * a
            x += sz + 12
    out = (np.repeat(np.repeat(sheet, scale, 0), scale, 1) * 255).astype(np.uint8)
    rgba = np.dstack((out, np.full(out.shape[:2], 255, np.uint8)))
    write_png(path, rgba)
    return names


if __name__ == "__main__":
    make_all()
    if len(sys.argv) > 1:
        print(contact_sheet(sys.argv[1]))
    print("icons written to", OUT)
