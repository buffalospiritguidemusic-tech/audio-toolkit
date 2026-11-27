"""Painted Southwestern-style buffalo skull (bone, terracotta stepped diamond, black chevron bands,
medicine wheel, thunderbird discs, ribbed horns).
build_head(size) -> (outline L, paint RGB, alpha L).  Design space 1000 x 1000, right half defined.
"""
import math
import numpy as np
from PIL import Image, ImageDraw
from modules.bsg_head import catmull, spiral, mirror, DESIGN
from modules.bsg_skull import zigzag, offset_path, resample

WHEEL = (500, 322, 62)
EYES = [(704, 442), (296, 442)]

BONE = (226, 214, 190)
BONE_D = (190, 176, 150)
TERRA = (176, 92, 48)
BLACK = (18, 14, 16)
WHITE = (246, 240, 226)
HORN = (104, 96, 90)
HORN_D = (52, 46, 44)
YELLOW = (238, 188, 44)
RED = (196, 52, 40)


def build_head(size=1000, ss=2):
    S = size * ss
    k = S / DESIGN
    O = Image.new("L", (S, S), 0)
    P = Image.new("RGB", (S, S), (0, 0, 0))
    A = Image.new("L", (S, S), 0)
    od, pd, ad = ImageDraw.Draw(O), ImageDraw.Draw(P), ImageDraw.Draw(A)

    def sc(p):
        return [(x * k, y * k) for x, y in p]

    def line(dr, p, col, w, close=False):
        pp = sc(p)
        if close:
            pp = pp + [pp[0]]
        wi = max(1, int(w * k))
        dr.line(pp, fill=col, width=wi, joint="curve")
        r = wi / 2
        for x, y in (pp[0], pp[-1]):
            dr.ellipse([x - r, y - r, x + r, y + r], fill=col)

    def poly(dr, p, col):
        dr.polygon(sc(p), fill=col)

    def both_line(dr, p, col, w, close=False):
        line(dr, p, col, w, close); line(dr, mirror(p), col, w, close)

    def both_poly(dr, p, col):
        poly(dr, p, col); poly(dr, mirror(p), col)

    def dot(dr, x, y, r, col):
        dr.ellipse([(x - r) * k, (y - r) * k, (x + r) * k, (y + r) * k], fill=col)

    def dotted(dr, path, r, col, step=15, both=True):
        for x, y in resample(path, step):
            dot(dr, x, y, r, col)
            if both:
                dot(dr, DESIGN - x, y, r, col)

    def ellipse_pts(cx, cy, rx, ry, rot=0.0, n=40):
        out = []
        for t in np.linspace(0, 2 * math.pi, n):
            x, y = rx * math.cos(t), ry * math.sin(t)
            out.append((cx + x * math.cos(rot) - y * math.sin(rot), cy + x * math.sin(rot) + y * math.cos(rot)))
        return out

    # ---------------------------------------------------------------- silhouette
    outline = catmull([(500, 168), (592, 178), (664, 208), (698, 256), (708, 330), (722, 410), (704, 490),
                       (668, 560), (634, 640), (618, 720), (612, 800), (620, 870), (596, 934)], 12)
    arch = catmull([(596, 934), (566, 890), (546, 846), (500, 820)], 10)
    sk = outline + [(500, 820), (500, 168)]

    outer = catmull([(700, 270), (790, 268), (868, 238), (930, 178), (964, 96), (962, 34)], 14)
    inner = catmull([(938, 30), (930, 88), (896, 146), (846, 190), (790, 218), (706, 228)], 14)
    horn = outer + [(950, 14)] + inner
    n_o, n_i = len(outer), len(inner)

    def across(f, s):
        i = int(f * (n_o - 1)); ii = n_i - 1 - i
        o, q = outer[i], inner[ii]
        return (o[0] * (1 - s) + q[0] * s, o[1] * (1 - s) + q[1] * s)

    both_poly(ad, sk, 255); both_poly(ad, horn, 255)

    # ---------------------------------------------------------------- horns: gray, ribbed, wrapped base
    both_poly(pd, horn, HORN)
    for f in np.linspace(0.22, 0.97, 16):
        both_line(pd, [across(f, 0.0), across(f, 1.0)], HORN_D, 3)
    for f in np.linspace(0.0, 0.2, 8):                     # fibre wrap at the base
        both_line(pd, [across(f, -0.05), across(f, 1.05)], (86, 60, 44), 5)
    for f in (0.0, 0.2):
        both_line(pd, [across(f, -0.06), across(f, 1.06)], BLACK, 4)
    both_line(pd, outer, HORN_D, 3); both_line(pd, inner, HORN_D, 3)

    # ---------------------------------------------------------------- bone skull
    both_poly(pd, sk, BONE)
    for x_off, a in ((0, 0.0),):
        pass
    # soft shading on the edges (darker rim)
    both_line(pd, outline, BONE_D, 14)
    both_poly(pd, sk, BONE)  # re-fill inner so rim stays only outside edge
    both_line(pd, outline, BONE_D, 4)

    # nasal opening between the prongs
    both_poly(pd, arch + [(500, 934)], (28, 20, 18))
    both_line(pd, arch, BLACK, 5)

    # ---------------------------------------------------------------- crown zig-zag band
    crown = catmull([(500, 190), (590, 198), (650, 228), (684, 270)], 10)
    for off in (0,):
        zz = zigzag(offset_path(crown, 4), 11, 20)
        both_line(pd, zz, BLACK, 5)

    # ---------------------------------------------------------------- stepped terracotta diamond
    cx, cy, w, h, n = 500, 322, 118, 136, 5

    def stepped(cx, cy, w, h, n):
        pts = []
        quads = [((0, -1), (1, 0)), ((1, 0), (0, 1)), ((0, 1), (-1, 0)), ((-1, 0), (0, -1))]
        for (ax, ay), (bx, by) in quads:
            p0 = (cx + ax * w, cy + ay * h); p1 = (cx + bx * w, cy + by * h)
            for i in range(n):
                t0, t1 = i / n, (i + 1) / n
                a = (p0[0] + (p1[0] - p0[0]) * t0, p0[1] + (p1[1] - p0[1]) * t0)
                b = (p0[0] + (p1[0] - p0[0]) * t1, p0[1] + (p1[1] - p0[1]) * t1)
                # staircase: move horizontally then vertically (orientation depends on quadrant)
                if (bx - ax) * (by - ay) > 0 or True:
                    pts += [a, (b[0], a[1]) if ax == 0 and ay == -1 or ax == 0 and ay == 1 else (a[0], b[1])]
            pts.append(p1)
        return pts

    d_out = stepped(cx, cy, w, h, n)
    poly(pd, d_out, TERRA)
    for f, col, wd in ((1.14, BLACK, 9), (1.07, WHITE, 5), (1.0, BLACK, 4)):
        sp = stepped(cx, cy, w * f, h * f, n)
        line(pd, sp, col, wd, close=True)
    line(od, stepped(cx, cy, w * 1.14, h * 1.14, n), 255, 4, close=True)
    # fine dotted ring inside the diamond
    dotted(pd, [(x, y) for x, y in stepped(cx, cy, w * 0.9, h * 0.9, n)], 2.6, WHITE, 16, both=False)

    # ---------------------------------------------------------------- black chevron bands -> nasal stripe
    band = catmull([(678, 240), (662, 322), (630, 412), (568, 500), (526, 552)], 12)
    both_line(pd, band, BLACK, 46)
    for off in (27, -27):
        both_line(pd, offset_path(band, off), WHITE, 4)
    for off in (40, -40):
        dotted(pd, offset_path(band, off), 2.6, BLACK, 14)
    stripe = [(470, 520), (530, 520), (514, 862), (500, 886), (486, 862)]
    poly(pd, stripe, BLACK)
    for sgn in (1, -1):
        edge = [(500 + sgn * 34, 520), (500 + sgn * 24, 862)]
        line(pd, edge, WHITE, 4)
    dotted(pd, [(500 - 44, 520), (500 - 32, 860)], 2.6, BLACK, 14, both=False)
    dotted(pd, [(500 + 44, 520), (500 + 32, 860)], 2.6, BLACK, 14, both=False)

    # ---------------------------------------------------------------- eye sockets (bulging orbits)
    for rx, ry, col, wd in ((40, 56, BONE_D, 12), (32, 46, BLACK, 0)):
        pts = ellipse_pts(704, 442, rx, ry, 0.1)
        if wd:
            both_line(pd, pts, col, wd, close=True)
        both_poly(pd, pts, col if not wd else BONE)
    both_poly(pd, ellipse_pts(704, 442, 32, 46, 0.1), (28, 18, 16))

    # ---------------------------------------------------------------- thunderbird discs on the cheeks
    for (dx, dy, r) in ((584, 652, 46),):
        for xx in (dx, DESIGN - dx):
            pd.ellipse([(xx - r) * k, (dy - r) * k, (xx + r) * k, (dy + r) * k], fill=TERRA, outline=BLACK, width=int(5 * k))
            pd.ellipse([(xx - r + 8) * k, (dy - r + 8) * k, (xx + r - 8) * k, (dy + r - 8) * k], outline=WHITE, width=int(2 * k))
            line(pd, [(xx, dy - 18), (xx, dy + 26)], BLACK, 10)                   # bird body
            dot(pd, xx, dy - 24, 8, BLACK)                                         # head
            for i in range(3):                                                     # stacked wing chevrons
                y0 = dy - 8 + i * 11
                line(pd, [(xx - 32, y0 + 6), (xx, y0 - 10), (xx + 32, y0 + 6)], BLACK, 5)
                line(pd, [(xx - 32, y0 + 11), (xx, y0 - 5), (xx + 32, y0 + 11)], WHITE, 2)
            line(pd, [(xx - 8, dy + 26), (xx, dy + 38), (xx + 8, dy + 26)], BLACK, 5)   # tail
        # outline glow on discs
        for xx in (dx, DESIGN - dx):
            od.ellipse([(xx - r) * k, (dy - r) * k, (xx + r) * k, (dy + r) * k], outline=255, width=int(3 * k))

    # hairline cracks in the bone
    for pts in ([(560, 200), (556, 236), (566, 262), (558, 296)], [(640, 470), (628, 500), (636, 530), (622, 566)],
                [(596, 700), (604, 740), (592, 784)]):
        both_line(pd, pts, BONE_D, 2.5)

    # ---------------------------------------------------------------- neon edge outlines
    both_line(od, outline, 255, 5)
    both_line(od, arch, 255, 4)
    both_line(od, horn, 255, 5, close=True)

    O = O.resize((size, size), Image.LANCZOS)
    P = P.resize((size, size), Image.LANCZOS)
    A = A.resize((size, size), Image.LANCZOS)
    # gentle cylindrical shading on the skull (darker toward the sides and the muzzle tip)
    arr = np.asarray(P, np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = np.clip(np.abs(xx / size * 1000 - 500) / 230.0, 0, 1)
    ny = np.clip((yy / size * 1000 - 700) / 260.0, 0, 1)
    shade = 1.0 - 0.30 * nx ** 2 - 0.18 * ny
    inside = (np.abs(xx / size * 1000 - 500) < 240)[..., None]
    arr = np.where(inside, arr * shade[..., None], arr)
    P = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return O, P, A


def draw_wheel(draw, cx, cy, R, rot, bright=1.0):
    """Medicine wheel: serrated ring, cream disc, dotted ring, rotating four-colour cross."""
    def c(col):
        return tuple(int(v * bright) for v in col)
    draw.ellipse([cx - R, cy - R, cx + R, cy + R], fill=c(BLACK))
    for i in range(36):                                      # serration ticks
        a = rot * 0.5 + i * 2 * math.pi / 36
        draw.line([(cx + R * 0.82 * math.cos(a), cy + R * 0.82 * math.sin(a)),
                   (cx + R * math.cos(a), cy + R * math.sin(a))], fill=c(WHITE), width=2)
    r2 = R * 0.80
    draw.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], fill=c((236, 226, 200)))
    for i in range(28):                                      # dotted ring
        a = -rot * 0.5 + i * 2 * math.pi / 28
        px, py = cx + R * 0.68 * math.cos(a), cy + R * 0.68 * math.sin(a)
        draw.ellipse([px - 1.8, py - 1.8, px + 1.8, py + 1.8], fill=c(BLACK))
    arms = [BLACK, YELLOW, RED, BLACK]
    for i, col in enumerate(arms):
        a = rot + i * math.pi / 2
        ca, sa = math.cos(a), math.sin(a)
        L, Wd = R * 0.64, R * 0.15
        pts = [(cx - sa * Wd, cy + ca * Wd), (cx + ca * L - sa * Wd, cy + sa * L + ca * Wd),
               (cx + ca * L + sa * Wd, cy + sa * L - ca * Wd), (cx + sa * Wd, cy - ca * Wd)]
        draw.polygon(pts, fill=c(col))
    draw.ellipse([cx - R * 0.08, cy - R * 0.08, cx + R * 0.08, cy + R * 0.08], fill=c(BLACK))


if __name__ == "__main__":
    import sys
    from PIL import ImageChops
    O, P, A = build_head(1000)
    prev = Image.new("RGB", (1000, 1000), (10, 6, 24))
    prev.paste(P, mask=A)
    glow = Image.merge("RGB", [O.point(lambda v: int(v * 1.0)), O.point(lambda v: int(v * 0.3)), O.point(lambda v: int(v * 0.9))])
    prev = ImageChops.add(prev, glow)
    d = ImageDraw.Draw(prev)
    cx, cy, R = WHEEL
    draw_wheel(d, cx, cy, R, 0.3)
    for ex, ey in EYES:
        d.ellipse([ex - 9, ey - 9, ex + 9, ey + 9], fill=(255, 255, 255))
    prev.save(sys.argv[1] if len(sys.argv) > 1 else "skull2_preview.png")
