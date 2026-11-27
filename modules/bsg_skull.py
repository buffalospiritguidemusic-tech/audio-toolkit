"""Procedural ornamental buffalo-skull line art (carved / painted skull style).
build_head(size) -> (lines, accent, fill) L images on a size x size canvas.
Design space 1000 x 1000, right half defined and mirrored.
"""
import math
import numpy as np
from PIL import Image, ImageDraw
from modules.bsg_head import catmull, spiral, mirror, draw_mandala, DESIGN

MANDALA = (500, 300, 52)          # cx, cy, radius (design space)
EYES = [(636, 462), (364, 462)]   # spirit-eye glow positions


def resample(path, step):
    pts = np.array(path, float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    out = []
    for s in np.arange(0, d[-1], step):
        i = min(np.searchsorted(d, s), len(pts) - 1)
        out.append(tuple(pts[i]))
    out.append(tuple(pts[-1]))
    return out


def zigzag(path, amp, step):
    pts = resample(path, step)
    out = []
    for i, (x, y) in enumerate(pts):
        a = np.array(pts[min(i + 1, len(pts) - 1)]) - np.array(pts[max(i - 1, 0)])
        n = np.array([a[1], -a[0]]); n /= (np.hypot(*n) + 1e-9)
        sgn = 1 if i % 2 else -1
        out.append((x + n[0] * amp * sgn, y + n[1] * amp * sgn))
    return out


def offset_path(path, dist):
    pts = np.array(path, float)
    out = []
    for i in range(len(pts)):
        a = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
        n = np.array([a[1], -a[0]]); n /= (np.hypot(*n) + 1e-9)
        out.append(tuple(pts[i] + n * dist))
    return out


def build_head(size=1000, ss=2, wscale=1.7):
    S = size * ss
    k = S / DESIGN
    lines = Image.new("L", (S, S), 0)
    acc = Image.new("L", (S, S), 0)
    fill = Image.new("L", (S, S), 0)
    ld, ad, fd = ImageDraw.Draw(lines), ImageDraw.Draw(acc), ImageDraw.Draw(fill)

    def sc(p):
        return [(x * k, y * k) for x, y in p]

    def stroke(p, w=5, v=255, close=False, a=False):
        dr = ad if a else ld
        pp = sc(p)
        if close:
            pp = pp + [pp[0]]
        dr.line(pp, fill=v, width=max(1, int(w * wscale * k / 2)), joint="curve")
        r = max(1, int(w * wscale * k / 4))
        for x, y in (pp[0], pp[-1]):
            dr.ellipse([x - r, y - r, x + r, y + r], fill=v)

    def both(p, w=5, v=255, close=False, a=False):
        stroke(p, w, v, close, a); stroke(mirror(p), w, v, close, a)

    def blob(p):
        fd.polygon(sc(p), fill=255); fd.polygon(sc(mirror(p)), fill=255)

    def circle(x, y, r, w=3, v=255, a=False, fillv=None):
        for xx in (x, DESIGN - x):
            dr = ad if a else ld
            dr.ellipse([(xx - r) * k, (y - r) * k, (xx + r) * k, (y + r) * k],
                       outline=v, width=max(1, int(w * wscale * k / 2)), fill=fillv)

    def ellipse_pts(cx, cy, rx, ry, rot=0.0, n=40):
        out = []
        for t in np.linspace(0, 2 * math.pi, n):
            x, y = rx * math.cos(t), ry * math.sin(t)
            out.append((cx + x * math.cos(rot) - y * math.sin(rot), cy + x * math.sin(rot) + y * math.cos(rot)))
        return out

    # ------------------------------------------------------------ skull silhouette
    outline = catmull([(500, 168), (592, 178), (664, 208), (698, 256), (708, 330), (722, 410), (704, 490),
                       (668, 560), (634, 640), (618, 720), (612, 800), (620, 870), (596, 934)], 12)
    arch = catmull([(596, 934), (566, 890), (546, 846), (500, 820)], 10)
    both(outline, 6)
    both(arch, 5)
    blob(outline + [(500, 820), (500, 168)])

    # ------------------------------------------------------------ horns
    outer = catmull([(700, 270), (790, 268), (868, 238), (930, 178), (964, 96), (962, 34)], 14)
    inner = catmull([(938, 30), (930, 88), (896, 146), (846, 190), (790, 218), (706, 228)], 14)
    horn = outer + [(950, 14)] + inner
    both(horn, 6, close=True)
    blob(horn)
    n_o, n_i = len(outer), len(inner)
    # ribs along the horn
    for t in (0.35, 0.6):
        rib = [(o[0] * (1 - t) + inner[n_i - 1 - j][0] * t, o[1] * (1 - t) + inner[n_i - 1 - j][1] * t)
               for j, o in enumerate(outer[int(0.22 * n_o):])]
        rib = [(o[0] * (1 - t) + inner[n_i - 1 - (j + int(0.22 * n_o))][0] * t,
                o[1] * (1 - t) + inner[n_i - 1 - (j + int(0.22 * n_o))][1] * t)
               for j, o in enumerate(outer[int(0.22 * n_o):int(0.9 * n_o)])]
        both(rib, 3, 120)

    # beaded / zig-zag cuffs at the horn base
    def across(f, s):
        i = int(f * (n_o - 1)); ii = n_i - 1 - i
        o, q = outer[i], inner[ii]
        return (o[0] * (1 - s) + q[0] * s, o[1] * (1 - s) + q[1] * s)

    for f in (0.06, 0.20):
        both([across(f, 0), across(f, 1)], 5)
    zz = []
    for j in range(9):
        s0, s1 = j / 8, (j + 0.5) / 8
        zz += [across(0.06, s0), across(0.20, s1)]
    zz.append(across(0.06, 1.0))
    both(zz, 3, 255, a=True)

    # ------------------------------------------------------------ hanging beads + feathers
    def bead_string(x0, y0, x1, y1, n, r):
        for i in range(n):
            u = i / (n - 1)
            circle_x, circle_y = x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
            circle(circle_x, circle_y, r, 3, 255, a=(i % 2 == 0))
    bead_string(738, 290, 752, 420, 6, 11)

    def feather(base, ctrl, tip, wmax):
        P0, P1, P2 = [np.array(p, float) for p in (base, ctrl, tip)]
        left, right, mid = [], [], []
        us = np.linspace(0, 1, 40)
        for u in us:
            c = (1 - u) ** 2 * P0 + 2 * u * (1 - u) * P1 + u ** 2 * P2
            dv = 2 * (1 - u) * (P1 - P0) + 2 * u * (P2 - P1)
            nrm = np.array([dv[1], -dv[0]]); nrm /= (np.hypot(*nrm) + 1e-9)
            w = wmax * math.sin(math.pi * min(0.97, u * 0.97 + 0.03)) ** 0.8
            left.append(tuple(c + nrm * w)); right.append(tuple(c - nrm * w)); mid.append(tuple(c))
        both(left + right[::-1], 4, close=True)
        both(mid, 3, 180)
        for j in range(3, 38, 3):
            both([mid[j], left[min(39, j + 3)]], 2, 150, a=True)
            both([mid[j], right[min(39, j + 3)]], 2, 150, a=True)
    feather((754, 428), (770, 520), (798, 625), 20)
    feather((722, 420), (728, 490), (716, 565), 13)

    # ------------------------------------------------------------ forehead diamond + borders
    cx, cy = 500, 300
    for (w, h, v, a) in ((140, 124, 255, False), (112, 100, 200, True), (84, 76, 150, False)):
        stroke([(cx - w, cy), (cx, cy - h), (cx + w, cy), (cx, cy + h)], 4, v, close=True, a=a)
    # stepped / zig-zag trim around the outer diamond
    for p0, p1 in (((cx - 156, cy), (cx, cy - 138)), ((cx, cy - 138), (cx + 156, cy)),
                   ((cx + 156, cy), (cx, cy + 138)), ((cx, cy + 138), (cx - 156, cy))):
        stroke(zigzag([p0, p1], 10, 24), 3, 230, a=True)

    # nasal bone edges (painted stripe) with zig-zag trim
    edge = catmull([(520, 440), (532, 540), (538, 650), (542, 760), (540, 818)], 12)
    both(edge, 4)
    both(zigzag(offset_path(edge, 14), 6, 18), 3, 220, a=True)
    # nasal bone: central black stripe with ladder rungs
    stroke([(500, 440), (500, 812)], 3, 120)
    for yy in range(456, 806, 26):
        both([(500, yy), (524, yy + 9)], 3, 150)
    # crown scallops & dotted rim
    for i, x in enumerate(range(430, 575, 36)):
        stroke([(x + 18 * math.cos(a_), 198 + 14 * math.sin(a_)) for a_ in np.linspace(math.pi, 2 * math.pi, 12)], 3, 200)
    for i in range(0, len(outline), 6):
        x, y = outline[i]
        if 220 < y < 520:
            circle(x - 16, y, 2.5, 3, 150, fillv=150)

    # ------------------------------------------------------------ eye sockets (bold, bony ridges)
    for rx, ry, w, v in ((44, 54, 6, 255), (58, 70, 3, 140)):
        both(ellipse_pts(636, 464, rx, ry, 0.25), w, v, close=True)
    both(catmull([(594, 410), (636, 392), (690, 410)], 8), 4)

    # ------------------------------------------------------------ cheek scrolls (carved filigree)
    both(spiral(640, 570, 3, 26, 2.4, 0.4), 4)
    both(spiral(628, 650, 3, 24, 2.2, 3.5), 4)
    both(spiral(620, 730, 3, 20, 2.0, 1.1), 4)
    for yy, xx in ((560, 596), (640, 586), (720, 580)):
        both(catmull([(xx - 38, yy), (xx - 14, yy - 18), (xx + 8, yy)], 8), 3, 170)
        both(catmull([(xx - 38, yy + 14), (xx - 14, yy - 4), (xx + 8, yy + 14)], 8), 3, 120)

    lines = lines.resize((size, size), Image.LANCZOS)
    acc = acc.resize((size, size), Image.LANCZOS)
    fill = fill.resize((size, size), Image.LANCZOS)
    return lines, acc, fill


if __name__ == "__main__":
    import sys
    from PIL import ImageChops
    L, A, F = build_head(1000)
    prev = Image.new("RGB", (1000, 1000), (10, 6, 24))
    prev.paste(Image.new("RGB", (1000, 1000), (3, 2, 8)), mask=F)
    c1, c2 = (255, 80, 230), (40, 230, 255)
    t1 = Image.merge("RGB", [L.point(lambda v, c=c: int(v * c / 255)) for c in c1])
    t2 = Image.merge("RGB", [A.point(lambda v, c=c: int(v * c / 255)) for c in c2])
    prev = ImageChops.add(ImageChops.add(prev, t1), t2)
    d = ImageDraw.Draw(prev)
    cx, cy, R = MANDALA
    draw_mandala(d, cx, cy, R, 0.2, (255, 200, 60), 3)
    for ex, ey in EYES:
        d.ellipse([ex - 12, ey - 12, ex + 12, ey + 12], fill=(255, 255, 255))
    prev.save(sys.argv[1] if len(sys.argv) > 1 else "skull_preview.png")
