"""Procedural symmetric buffalo-head line art (neon style).
build_head(size) -> (lines: L image, fill: L image) on a size x size canvas, plus mandala centre/radius.
Design space is 1000 x 1000; the right half is defined, the left is mirrored.
"""
import math
import numpy as np
from PIL import Image, ImageDraw

DESIGN = 1000.0
MANDALA = (500, 306, 80)  # cx, cy, radius in design space


def catmull(points, n=14, closed=False):
    pts = list(points)
    if closed:
        pts = [pts[-1]] + pts + pts[:2]
    else:
        pts = [pts[0]] + pts + [pts[-1]]
    out = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = [np.array(p, float) for p in pts[i - 1:i + 3]]
        for j in range(n):
            t = j / n
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(np.array(pts[-2], float))
    return [tuple(p) for p in out]


def furify(path, amp, period):
    """Add shaggy zig-zag fur tips along a path (offsets along the outward normal)."""
    pts = np.array(path)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    out = []
    for i, (x, y) in enumerate(pts):
        a = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
        n = np.array([a[1], -a[0]]); n /= (np.hypot(*n) + 1e-9)
        ph = (d[i] % period) / period
        tri = ph ** 1.5
        out.append((x + n[0] * amp * tri, y + n[1] * amp * tri))
    return out


def spiral(cx, cy, r0, r1, turns, start=0.0, n=80):
    pts = []
    for i in range(n):
        u = i / (n - 1)
        a = start + u * turns * 2 * math.pi
        r = r0 + (r1 - r0) * u
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def mirror(pts):
    return [(DESIGN - x, y) for x, y in pts]


def build_head(size=1000, ss=2):
    S = size * ss
    k = S / DESIGN
    lines = Image.new("L", (S, S), 0)
    fill = Image.new("L", (S, S), 0)
    ld, fd = ImageDraw.Draw(lines), ImageDraw.Draw(fill)

    def sc(p):
        return [(x * k, y * k) for x, y in p]

    def stroke(p, w=5, v=255, close=False):
        pp = sc(p)
        if close:
            pp = pp + [pp[0]]
        ld.line(pp, fill=v, width=max(1, int(w * k / 2)), joint="curve")
        r = max(1, int(w * k / 4))
        for x, y in (pp[0], pp[-1]):
            ld.ellipse([x - r, y - r, x + r, y + r], fill=v)

    def both(p, w=5, v=255, close=False):
        stroke(p, w, v, close); stroke(mirror(p), w, v, close)

    def blob(p):
        fd.polygon(sc(p), fill=255); fd.polygon(sc(mirror(p)), fill=255)

    def dot(x, y, r, v=255):
        for xx in (x, DESIGN - x):
            ld.ellipse([(xx - r) * k, (y - r) * k, (xx + r) * k, (y + r) * k], fill=v)

    # ---- mane / beard (shaggy outline), drawn from top centre down the right side
    mane_ctrl = [(600, 244), (690, 285), (745, 370), (775, 470), (775, 590), (745, 705),
                 (695, 810), (630, 895), (565, 955), (500, 985)]
    mane = furify(catmull(mane_ctrl, 10), 46, 70)
    both(mane, 5)
    blob(mane + [(500, 240)])
    # inner mane strands flowing down
    for off, (ax, ay) in enumerate([(30, 0), (62, 10), (94, 26)]):
        strand = catmull([(640 + ax, 300 + ay), (700 + ax * 0.5, 420), (720 + ax * 0.3, 560),
                          (690 + ax * 0.2, 690), (630, 800 + ay), (565, 900)], 10)
        both(strand, 3, 190)

    # ---- face outline
    face = catmull([(500, 212), (565, 222), (622, 252), (655, 305), (668, 370), (655, 440),
                    (632, 520), (612, 610), (600, 680), (606, 735), (575, 785), (500, 805)], 12)
    both(face, 6)
    blob(face + [(500, 805)])

    # ---- horns (crescent, sweeping outward then up)
    outer = catmull([(640, 252), (715, 246), (785, 222), (835, 182), (860, 134), (852, 96)], 14)
    cap = [(846, 84), (834, 92)]
    inner = catmull([(834, 92), (826, 142), (790, 188), (735, 224), (685, 244), (645, 262)], 14)
    horn = outer + cap + inner
    both(horn, 6, close=True)
    blob(horn)
    for t, v in ((0.28, 150), (0.5, 120)):
        rib = catmull([(660 + 60 * t, 254 - 4 * t), (735 + 40 * t, 244), (800 + 20 * t, 205 - 10 * t),
                       (838 - 6 * t, 150 + 12 * t), (846 - 8 * t, 108 + 10 * t)], 12)
        both(rib, 3, v)
    for i in range(5):
        u = (i + 1) / 6
        px, py = outer[int(u * (len(outer) - 1))]
        qx, qy = inner[int((1 - u) * (len(inner) - 1))]
        both([(px, py), (qx, qy)], 3, 170)

    # ---- curly bonnet tuft on top of the head
    for i, cx_ in enumerate((440, 480, 520, 560)):
        arc = [(cx_ + 22 * math.cos(a), 222 + 16 * math.sin(a) - 8) for a in np.linspace(math.pi, 2 * math.pi, 14)]
        stroke(arc, 4, 230 - 15 * (i % 2))
    for cx_ in (460, 500, 540):
        stroke([(cx_ + 20 * math.cos(a), 204 + 13 * math.sin(a)) for a in np.linspace(math.pi, 2 * math.pi, 14)], 3, 170)

    # ---- ears
    ear = catmull([(662, 345), (725, 322), (800, 332), (770, 380), (715, 420), (668, 424)], 10)
    both(ear, 5, close=True)
    both(catmull([(680, 362), (730, 352), (772, 350)], 8), 3, 160)

    # ---- eyes
    eye = catmull([(540, 432), (578, 410), (622, 416), (640, 436), (604, 450), (566, 448)], 10, closed=True)
    both(eye, 5)
    dot(590, 431, 12)
    both(catmull([(535, 400), (580, 380), (635, 388), (660, 412)], 10), 4)       # brow
    both(catmull([(540, 462), (585, 480), (630, 470)], 8), 3, 170)               # under-eye

    # ---- central blaze with diamonds
    stroke([(500, 395), (500, 660)], 3, 150)
    for cy_ in (430, 495, 560, 625):
        d = [(500, cy_ - 24), (524, cy_), (500, cy_ + 24), (476, cy_), (500, cy_ - 24)]
        stroke(d, 4)
        dot(500 + 0, cy_, 4) if False else None

    # ---- cheek scales (nested arcs)
    for i in range(4):
        y0 = 480 + i * 42
        arc = catmull([(585, y0 + 16), (618, y0), (648, y0 + 14)], 8)
        both(arc, 4, 220 - i * 20)
        arc2 = catmull([(585, y0 + 28), (618, y0 + 12), (648, y0 + 26)], 8)
        both(arc2, 3, 150 - i * 15)

    # ---- spirals on the mane
    both(spiral(735, 470, 3, 30, 2.4, 0.5), 4)
    both(spiral(722, 610, 3, 26, 2.2, 3.6), 4)
    both(spiral(668, 745, 3, 22, 2.0, 1.2), 4)

    # ---- muzzle and nose
    muz = [(500 + 100 * math.copysign(abs(math.cos(a)) ** 0.8, math.cos(a)), 742 + 62 * math.copysign(abs(math.sin(a)) ** 0.9, math.sin(a))) for a in np.linspace(0, 2 * math.pi, 60)]
    stroke(muz, 5, close=True)
    for sgn in (1, -1):
        cx_, cy_ = 500 + sgn * 42, 735
        nos = [(cx_ + 15 * math.cos(a) * 1.0, cy_ + 26 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 30)]
        stroke(nos, 4, close=True)
    stroke(catmull([(500, 790), (500, 770)], 4), 3, 160)
    stroke(catmull([(455, 775), (500, 792), (545, 775)], 8), 3, 170)

    # ---- dotted trim along the face outline
    for i in range(0, len(face), 5):
        x, y = face[i]
        if 260 < y < 700:
            dot(x - 14, y, 2.4, 170)

    lines = lines.resize((size, size), Image.LANCZOS)
    fill = fill.resize((size, size), Image.LANCZOS)
    return lines, fill


def draw_mandala(draw, cx, cy, R, rot, color, w=3):
    """Rotating forehead mandala; coordinates already in output pixels."""
    for rr, ww in ((1.0, w), (0.74, w), (0.34, w)):
        r = R * rr
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=ww)
    n = 12
    for i in range(n):
        a = rot + i * 2 * math.pi / n
        tip = (cx + R * 0.74 * math.cos(a), cy + R * 0.74 * math.sin(a))
        b1 = (cx + R * 0.38 * math.cos(a - 0.22), cy + R * 0.38 * math.sin(a - 0.22))
        b2 = (cx + R * 0.38 * math.cos(a + 0.22), cy + R * 0.38 * math.sin(a + 0.22))
        draw.line([b1, tip, b2], fill=color, width=w)
        dpt = (cx + R * 0.88 * math.cos(a + math.pi / n), cy + R * 0.88 * math.sin(a + math.pi / n))
        draw.ellipse([dpt[0] - w, dpt[1] - w, dpt[0] + w, dpt[1] + w], fill=color)


if __name__ == "__main__":
    import sys
    L, F = build_head(1000)
    prev = Image.new("RGB", (1000, 1000), (10, 6, 24))
    tint = Image.merge("RGB", [L.point(lambda v: int(v * 1.0)), L.point(lambda v: int(v * 0.3)),
                               L.point(lambda v: int(v * 0.9))])
    d = ImageDraw.Draw(tint)
    cx, cy, R = MANDALA
    draw_mandala(d, cx, cy, R, 0.2, (255, 90, 230), 3)
    prev.paste(Image.new("RGB", (1000, 1000), (3, 2, 8)), mask=F)
    from PIL import ImageChops
    prev = ImageChops.add(prev, tint)
    prev.save(sys.argv[1] if len(sys.argv) > 1 else "head_preview.png")
