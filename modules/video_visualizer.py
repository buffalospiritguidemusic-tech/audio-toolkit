"""
modules/video_visualizer.py
───────────────────────────
Integration of the Claude + Buffalo Spirit Guide Automated Audio-Reactive Video Visualizer Engine
(`render.py`, `render_full.py`, `skull.py`, `skull2.py`, `head.py`).

Features:
  1. Three Visual Art Themes:
     • `"painted"`: Painted Southwestern Buffalo Skull (bone, terracotta stepped diamond,
       rotating 4-color Medicine Wheel, thunderbird cheek discs, ribbed horns, neon rim glow & spirit eyes)
     • `"neon"`: Neon Ornamental Carved Buffalo Skull + Rotating Forehead Mandala + Beaded Feathers
     • `"shaggy_neon"`: Shaggy Neon Buffalo Head + Spirals + Rotating Mandala (`head.py`)
     • Optional **Live FFT Spectrum Bar Overlay** at the bottom of the frame
  2. Automatic or Preset Track Energy & Section Maps:
     • Built-in `TBY Bounce 2` (124 BPM) & `TBY Bounce 3` section maps
     • `"auto_dynamic"`: Automatically computes bar-by-bar RMS energy, drop bars, and hue shifts
       for ANY uploaded song so any track gets a beat-synced reactive visualizer video!
  3. Single-Frame Preview PNG & Full H.264 + 320k AAC MP4 Video Rendering via system `ffmpeg`.
"""
from __future__ import annotations

import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Optional

import librosa
import numpy as np
import soundfile as sf
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

import modules.bsg_head as shaggy_head_art
import modules.bsg_skull as neon_skull_art
import modules.bsg_skull2 as painted_skull_art
from config import OUTPUT_DIR

DEFAULT_TITLE = "f: (\u2212\u221e, \u221e) \u2192 \u211d"
DEFAULT_ARTIST = "BUFFALO SPIRIT GUIDE"

TBY2_KEYS = [
    (1, 0.12, 0.72), (9, 0.25, 0.72), (17, 0.25, 0.55), (17.01, 0.45, 0.55), (33, 0.45, 0.55),
    (33.01, 0.55, 0.50), (49, 0.55, 0.50), (49.01, 0.40, 0.85), (65, 0.50, 0.85), (81, 0.55, 0.85),
    (81.01, 0.60, 0.08), (99, 0.95, 0.04), (99.01, 0.30, 0.60), (113, 0.30, 0.60),
    (113.01, 0.06, 0.60), (117, 0.06, 0.60), (117.01, 1.00, 0.88), (151, 1.00, 0.88),
    (151.01, 0.50, 0.55), (193, 0.80, 0.10), (193.01, 0.30, 0.60), (209, 0.30, 0.60),
    (209.01, 0.06, 0.60), (217, 0.06, 0.60), (217.01, 1.00, 0.92), (251, 1.00, 0.92),
    (251.01, 0.35, 0.72), (259, 0.0, 0.72),
]

TBY2_BUILD = [
    (33, 0.30), (49, 0.45), (65, 0.55), (81, 0.62), (99, 1.0), (99.01, 0.35), (113, 0.50), (113.01, 0.0),
    (117, 0.10), (117.01, 1.0), (151, 1.0), (151.01, 0.50), (171, 0.65), (193, 0.95), (193.01, 0.35),
    (209, 0.55), (209.01, 0.0), (217, 0.10), (217.01, 1.0), (251, 1.0), (251.01, 0.30), (259, 0.0),
]

TBY3_KEYS = [
    (1, 0.10, 0.72), (8, 0.15, 0.72), (8.01, 0.55, 0.55), (25, 0.55, 0.55), (25.01, 0.60, 0.50), (50, 0.60, 0.50),
    (50.01, 0.40, 0.85), (65, 0.45, 0.85), (82, 0.55, 0.85), (82.01, 0.15, 0.60), (114, 0.30, 0.60),
    (114.01, 0.06, 0.60), (117, 0.06, 0.60), (117.01, 1.00, 0.88), (151, 1.00, 0.88), (151.01, 0.50, 0.55),
    (162, 0.70, 0.10), (162.01, 0.20, 0.60), (193, 0.45, 0.60), (193.01, 0.20, 0.62), (216, 0.06, 0.62),
    (217, 0.06, 0.62), (217.01, 1.00, 0.92), (245, 1.00, 0.92), (245.01, 0.35, 0.72), (251, 0.30, 0.72),
    (258, 0.0, 0.72),
]

TBY3_BUILD = [
    (9, 0.35), (33, 0.55), (49, 0.65), (49.01, 0.35), (81, 0.90), (81.01, 0.20), (113, 0.60), (113.01, 0.0),
    (117, 0.10), (117.01, 1.0), (151, 1.0), (151.01, 0.45), (161, 0.90), (161.01, 0.20), (193, 0.70),
    (193.01, 0.20), (215, 0.50), (215.01, 0.0), (217, 0.10), (217.01, 1.0), (245, 1.0), (245.01, 0.30),
    (251, 0.30), (258, 0.0),
]

SHADES = [1.0, 0.45, 0.75, 0.3]


def _hsv(h: float, s: float, v: float) -> tuple[int, int, int]:
    h = h % 1.0
    i = int(h * 6)
    f = h * 6 - i
    p, q, t_ = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    r, g, b = [(v, t_, p), (q, v, p), (p, v, t_), (p, q, v), (t_, p, v), (v, p, q)][i % 6]
    return int(r * 255), int(g * 255), int(b * 255)


def _bar_hue(i: int) -> float:
    return (i * 0.382 + 0.05) % 1.0


def _load_linux_font(size: int, math_glyphs: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/home/Chasen/.local/share/fonts/JetBrainsMonoNerdFont/JetBrainsMonoNerdFontMono-Regular.ttf",
    ]
    if not math_glyphs:
        candidates = [
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, max(10, int(size)))
        except Exception:
            continue
    return ImageFont.load_default()


def extract_reactive_features(
    audio_path: str | Path,
    fps: int = 30,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
) -> dict[str, Any]:
    """
    Extract frame-by-frame Kick (30–120Hz), Bass (120–400Hz), Highs (3k–14kHz),
    RMS energy, Kick Envelope (`kenv`), and 32-band FFT spectrum for the visualizer.
    """
    info = sf.info(str(audio_path))
    sr = info.samplerate
    start_frame = int(round(start_sec * sr))
    frames_to_read = int(round(duration_sec * sr)) if duration_sec else -1

    data, sr = sf.read(
        str(audio_path),
        start=start_frame,
        frames=frames_to_read if frames_to_read > 0 else None,
        dtype="float32",
        always_2d=True,
    )
    mono = data.mean(axis=1)
    del data

    hop = max(1, int(round(sr / fps)))
    n = 4096
    win = np.hanning(n).astype(np.float32)
    nfr = max(1, len(mono) // hop)
    freqs = np.fft.rfftfreq(n, 1 / sr)

    bands = {"kick": (30, 120), "bass": (120, 400), "hi": (3000, 14000)}
    masks = {k: (freqs >= a) & (freqs < b) for k, (a, b) in bands.items()}
    out: dict[str, Any] = {k: np.zeros(nfr, np.float32) for k in bands}
    out["rms"] = np.zeros(nfr, np.float32)

    # 32-band log-spaced spectrum for optional spectrum bar overlay
    n_spec_bands = 32
    spec_edges = np.geomspace(35, min(14000, sr // 2 - 100), n_spec_bands + 1)
    spec_masks = [(freqs >= spec_edges[j]) & (freqs < spec_edges[j + 1]) for j in range(n_spec_bands)]
    spec_mat = np.zeros((nfr, n_spec_bands), np.float32)

    padded = np.concatenate([mono, np.zeros(n, np.float32)])
    for i in range(nfr):
        c = i * hop
        seg = padded[c : c + n] * win
        sp = np.abs(np.fft.rfft(seg))
        for k, m in masks.items():
            out[k][i] = sp[m].sum()
        out["rms"][i] = math.sqrt(float((seg ** 2).mean()))
        for j, sm in enumerate(spec_masks):
            spec_mat[i, j] = sp[sm].mean() if np.any(sm) else 0.0

    for k in ("kick", "bass", "hi", "rms"):
        v = out[k]
        v /= max(float(np.percentile(v, 98)), 1e-9)
        out[k] = np.clip(v, 0, 1.2)

    spec_max = max(float(np.percentile(spec_mat, 98)), 1e-9)
    out["spec32"] = np.clip(spec_mat / spec_max, 0, 1.0)

    kk = out["kick"]
    env = np.zeros_like(kk)
    cur = 0.0
    for i, x in enumerate(kk):
        cur = float(x) if x > cur else cur * 0.80
        env[i] = cur
    out["kenv"] = env
    out["dur"] = len(mono) / sr
    return out


class BSGVideoRenderer:
    """
    Cross-platform port of Claude + Chasen's Buffalo Spirit Guide audio-reactive renderer
    with support for `painted`, `neon`, and `shaggy_neon` buffalo art, custom artist/title,
    auto-dynamic energy curves for any song, and optional 32-band spectrum equalizer overlay.
    """

    def __init__(
        self,
        W: int,
        H: int,
        feats: dict[str, Any],
        fps: int = 30,
        art: str = "painted",
        bpm: float = 124.0,
        title: str = DEFAULT_TITLE,
        artist: str = DEFAULT_ARTIST,
        profile_mode: str = "auto_dynamic",
        show_spectrum_bars: bool = True,
    ):
        self.W, self.H, self.f, self.fps = W, H, feats, fps
        self.s = H / 720.0
        self.art = art
        self.bpm = max(50.0, float(bpm))
        self.beat = 60.0 / self.bpm
        self.bar = self.beat * 4.0
        self.title = title
        self.artist = artist
        self.profile_mode = profile_mode
        self.show_spectrum_bars = show_spectrum_bars

        if profile_mode == "tby2":
            self.keys, self.build, self.bg_start_bar, self.drop_bars = TBY2_KEYS, TBY2_BUILD, 33, [117, 217]
        elif profile_mode == "tby3":
            self.keys, self.build, self.bg_start_bar, self.drop_bars = TBY3_KEYS, TBY3_BUILD, 9, [117, 217]
        else:
            self.keys, self.build, self.bg_start_bar, self.drop_bars = TBY2_KEYS, TBY2_BUILD, 2, [5, 17, 33]

        rng = np.random.default_rng(7)
        self.stars = rng.random((160, 4))
        qw, qh = max(1, W // 4), max(1, H // 4)
        yy, xx = np.mgrid[0:qh, 0:qw].astype(np.float32)
        self.r2 = ((xx - qw / 2) / qw) ** 2 + ((yy - qh * 0.45) / qh) ** 2

        self.title_f = _load_linux_font(int(115 * self.s), True)
        self.title_s = _load_linux_font(int(36 * self.s), True)
        self.art_f = _load_linux_font(int(36 * self.s), False)
        self.art_s = _load_linux_font(int(22 * self.s), False)
        self.hs = int(H * 0.63)

        if art == "neon":
            self.head_l, self.head_a2, self.head_f = neon_skull_art.build_head(self.hs)
        elif art == "shaggy_neon":
            self.head_l, self.head_f = shaggy_head_art.build_head(self.hs)
            self.head_a2 = self.head_l
        else:
            self.head_o, self.head_p, self.head_a = painted_skull_art.build_head(self.hs)

    def feat(self, key: str, i: int) -> float:
        a = self.f[key]
        return float(a[min(max(i, 0), len(a) - 1)])

    def _energy_and_hue(self, t: float, i: int) -> tuple[float, float, float]:
        bar_now = t / self.bar + 1.0
        if self.profile_mode in ("tby2", "tby3"):
            E = self._interp_keys(bar_now, 1)
            hue = self._interp_keys(bar_now, 2)
            bld = self._interp_build(bar_now)
            return E, hue, bld

        # Auto-dynamic mode for any arbitrary track clip: smooth local RMS + kick energy
        rms = self.feat("rms", i)
        kenv = self.feat("kenv", i)
        E = float(np.clip(0.32 + 0.55 * rms + 0.25 * kenv, 0.22, 1.0))
        nb = int(t / self.beat)
        hue = (_bar_hue(nb // 4) + 0.03 * (t % 8.0)) % 1.0
        bld = float(np.clip(0.35 + 0.65 * rms, 0.25, 1.0))
        return E, hue, bld

    def _interp_keys(self, bar: float, idx: int) -> float:
        ks = self.keys
        if bar <= ks[0][0]:
            return ks[0][idx]
        for a, b in zip(ks, ks[1:]):
            if a[0] <= bar <= b[0]:
                if b[0] == a[0]:
                    return b[idx]
                u = (bar - a[0]) / (b[0] - a[0])
                return a[idx] + (b[idx] - a[idx]) * u
        return ks[-1][idx]

    def _interp_build(self, bar: float) -> float:
        ks = self.build
        if bar <= ks[0][0]:
            return ks[0][1]
        for a, b in zip(ks, ks[1:]):
            if a[0] <= bar <= b[0]:
                if b[0] == a[0]:
                    return b[1]
                return a[1] + (b[1] - a[1]) * (bar - a[0]) / (b[0] - a[0])
        return ks[-1][1]

    def _text_c(self, d: ImageDraw.ImageDraw, xy: tuple[float, float], txt: str, font: Any, col: tuple[int, int, int], spacing: int = 0):
        if spacing and hasattr(d, "textlength"):
            ws = [d.textlength(c, font=font) for c in txt]
            total = sum(ws) + spacing * (len(txt) - 1)
            x = xy[0] - total / 2
            for c, w in zip(txt, ws):
                d.text((x + w / 2, xy[1]), c, font=font, fill=col, anchor="mm")
                x += w + spacing
        else:
            d.text(xy, txt, font=font, fill=col, anchor="mm")

    def frame(self, t: float) -> Image.Image:
        W, H, s = self.W, self.H, self.s
        i = int(t * self.fps)
        E, hue, bld = self._energy_and_hue(t, i)
        kick = self.feat("kenv", i)
        hi = self.feat("hi", i)
        k = min(kick, 1.0) * (0.35 + 0.65 * E)
        c1 = _hsv(hue, 0.85, 1.0)
        c2 = _hsv(hue + 0.12, 0.8, 1.0)

        # Background gradient + radial glow
        gy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
        base = np.zeros((H, W, 3), np.float32)
        base[:] = (np.array([8, 4, 18], np.float32) * (1 - gy) + np.array([2, 2, 8], np.float32) * gy)[:, None, :].reshape(H, 1, 3)
        glow_amt = (0.10 + 0.9 * E * (0.45 + 0.55 * k)) * 0.85
        g = np.exp(-self.r2 * 7.0)[..., None] * np.array(_hsv(hue, 0.9, 1.0), np.float32) * glow_amt * 0.55
        g_img = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
        base += np.asarray(g_img, np.float32)

        bar_now = t / self.bar + 1.0
        if bar_now >= self.bg_start_bar:
            nb = int(t / self.beat)
            ph = (t / self.beat) - nb
            pulse = math.exp(-ph * 2.6)
            bg_hue = (_bar_hue(nb // 4) + 0.07 * bld * (nb % 4)) % 1.0
            shade = 1.0 - (1.0 - SHADES[nb % 4]) * (0.35 + 0.65 * bld)
            amt = min(1.0, max(0.2, (bar_now - self.bg_start_bar) / 0.5)) * (0.2 + 0.8 * bld)
            bg_col = np.array(_hsv(bg_hue, 0.8 + 0.15 * bld, 1.0), np.float32)
            lvl = shade * (0.55 + 0.45 * pulse)
            wide = np.exp(-self.r2 * (2.6 - 1.2 * bld))[..., None] * bg_col * (0.10 + 0.40 * lvl) * amt
            wide_img = Image.fromarray(np.clip(wide, 0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
            base += np.asarray(wide_img, np.float32)
            base += bg_col / 255.0 * (8 + 46 * lvl) * amt
            if bld > 0.8 and nb % 4 == 0:
                base += bg_col / 255.0 * 60 * ((bld - 0.8) / 0.2) * math.exp(-ph * 6)

        neon = Image.new("RGB", (W, H), (0, 0, 0))
        d = ImageDraw.Draw(neon)
        horizon = H * 0.64

        # Perspective grid floor
        if E > 0.08:
            a = min(1.0, E * 1.2)
            col = tuple(int(c * a * 0.8) for c in c2)
            scroll = (t / self.beat) * 0.5 % 1.0
            for j in range(14):
                z = (j + scroll) / 14.0
                y = horizon + (H - horizon) * (z ** 2.2)
                d.line([(0, y), (W, y)], fill=col, width=max(1, int(2 * s)))
            for j in range(-14, 15):
                x_end = W / 2 + j * W * 0.22
                d.line([(W / 2 + j * 6 * s, horizon), (x_end, H)], fill=col, width=max(1, int(2 * s)))

        # Beat rings
        if E > 0.22:
            every = 1 if E > 0.75 else 2
            b0 = int(t / self.beat)
            for kb in range(b0 - 5, b0 + 1):
                if kb < 0 or kb % every:
                    continue
                age = t - kb * self.beat
                rad = age * (260 + 500 * E) * s
                fade = max(0.0, 1 - age / (self.beat * 2.5)) * min(1.0, E * 1.3)
                rc = _hsv(_bar_hue(kb // 4), 0.85, 1.0)
                col = tuple(int(c * fade) for c in rc)
                cx, cy = W / 2, H * 0.42
                d.ellipse([cx - rad, cy - rad * 0.62, cx + rad, cy + rad * 0.62], outline=col, width=max(1, int(3 * s)))

        # Star particles
        for sx, sy, sp, sz in self.stars:
            y = (sy - t * (0.02 + 0.08 * sp) * (0.4 + E)) % 1.0
            x = sx + 0.01 * math.sin(t * sp * 2 + sz * 9)
            br = (0.25 + 0.75 * hi) * (0.3 + 0.7 * E) * (0.4 + 0.6 * sz)
            col = tuple(int(c * br) for c in (255, 255, 255))
            r = (1 + 2 * sz) * s
            d.ellipse([x * W - r, y * H * 0.7 - r, x * W + r, y * H * 0.7 + r], fill=col)

        # Optional 32-Band Audio-Reactive FFT Spectrum Equalizer Bars
        if self.show_spectrum_bars and "spec32" in self.f:
            spec_vec = self.f["spec32"][min(max(i, 0), len(self.f["spec32"]) - 1)]
            n_bars = len(spec_vec)
            bar_w = (W * 0.56) / n_bars
            x_start = W * 0.22
            base_y = H - 86 * s
            for b_idx, val in enumerate(spec_vec):
                bh = max(3 * s, float(val) * 95 * s * (0.5 + 0.6 * E))
                bx0 = x_start + b_idx * bar_w
                bx1 = bx0 + max(2.0, bar_w * 0.68)
                bcol = _hsv((hue + b_idx * 0.012) % 1.0, 0.85, 1.0)
                d.rectangle([bx0, base_y - bh, bx1, base_y], fill=bcol)

        q = neon.resize((max(1, W // 4), max(1, H // 4)), Image.BILINEAR).filter(ImageFilter.GaussianBlur(3))
        glow = q.resize((W, H), Image.BICUBIC)
        comp = np.asarray(neon, np.float32) + np.asarray(glow, np.float32) * 1.6 + base

        vis = float(np.clip((E - 0.1) / 0.25, 0, 1))

        # Painted Southwestern Buffalo Skull
        if vis > 0.02 and self.art == "painted":
            sc = 1 + 0.045 * k
            hs = int(self.hs * sc)
            Oh = self.head_o.resize((hs, hs), Image.BILINEAR)
            Ph = self.head_p.resize((hs, hs), Image.BILINEAR)
            Ah = self.head_a.resize((hs, hs), Image.BILINEAR)
            ox, oy = int(W / 2 - hs / 2), int(H * 0.48 - hs / 2 - 10 * s * k)
            mask = Image.new("L", (W, H), 0)
            mask.paste(Ah, (ox, oy))
            m = np.asarray(mask, np.float32)[..., None] / 255.0
            pb = vis * min(1.0, 0.34 + 0.40 * E + 0.26 * k)
            paint = Image.new("RGB", (W, H), (0, 0, 0))
            paint.paste(Ph, (ox, oy))
            pdr = ImageDraw.Draw(paint)
            wx, wy, wR = painted_skull_art.WHEEL
            painted_skull_art.draw_wheel(pdr, ox + wx * hs / 1000, oy + wy * hs / 1000, wR * hs / 1000, t * (0.3 + 1.1 * E))
            pa = np.asarray(paint, np.float32) * pb
            comp = comp * (1 - m * vis) + pa * m
            ph_glow = paint.resize((max(1, W // 4), max(1, H // 4)), Image.BILINEAR).filter(ImageFilter.GaussianBlur(4)).resize((W, H), Image.BICUBIC)
            comp += np.asarray(ph_glow, np.float32) * 0.35 * pb
            br = vis * min(1.0, 0.75 + 0.35 * k)
            tint = Image.merge("RGB", [Oh.point(lambda v, c=c: int(v * c * br / 255)) for c in c1])
            out = Image.new("RGB", (W, H), (0, 0, 0))
            out.paste(tint, (ox, oy))
            od = ImageDraw.Draw(out)
            for ex, ey in painted_skull_art.EYES:
                px, py = ox + ex * hs / 1000, oy + ey * hs / 1000
                er = (5 + 6 * k) * s
                od.ellipse([px - er, py - er, px + er, py + er], fill=tuple(int(255 * vis) for _ in range(3)))
            og = out.resize((max(1, W // 4), max(1, H // 4)), Image.BILINEAR).filter(ImageFilter.GaussianBlur(3)).resize((W, H), Image.BICUBIC)
            comp += np.asarray(out, np.float32) + np.asarray(og, np.float32) * 2.0

        # Neon Line-Art Skull / Shaggy Buffalo Head
        elif vis > 0.02 and self.art in ("neon", "shaggy_neon"):
            sc = 1 + 0.05 * k
            hs = int(self.hs * sc)
            Lh = self.head_l.resize((hs, hs), Image.BILINEAR)
            Ah = self.head_a2.resize((hs, hs), Image.BILINEAR)
            ox, oy = int(W / 2 - hs / 2), int(H * 0.48 - hs / 2 - 10 * s * k)
            mask = Image.new("L", (W, H), 0)
            mask.paste(self.head_f.resize((hs, hs), Image.BILINEAR).point(lambda v: int(v * vis)), (ox, oy))
            m = np.asarray(mask, np.float32)[..., None] / 255.0
            comp = comp * (1 - m * 0.97)
            br = vis * min(1.0, 0.75 + 0.35 * k)
            tint = Image.merge("RGB", [Lh.point(lambda v, c=c: int(v * c * br / 255)) for c in c1])
            tint2 = Image.merge("RGB", [Ah.point(lambda v, c=c: int(v * c * br / 255)) for c in c2])
            out = Image.new("RGB", (W, H), (0, 0, 0))
            out.paste(tint, (ox, oy))
            outa = Image.new("RGB", (W, H), (0, 0, 0))
            outa.paste(tint2, (ox, oy))
            out = ImageChops.add(out, outa)
            od = ImageDraw.Draw(out)
            mcx, mcy, mR = neon_skull_art.MANDALA if self.art == "neon" else shaggy_head_art.MANDALA
            shaggy_head_art.draw_mandala(
                od,
                ox + mcx * hs / 1000,
                oy + mcy * hs / 1000,
                mR * hs / 1000,
                t * (0.25 + 1.2 * E),
                tuple(int(c * br) for c in _hsv(hue + 0.45, 0.8, 1.0)),
                max(2, int(3 * s)),
            )
            for ex, ey in neon_skull_art.EYES:
                px, py = ox + ex * hs / 1000, oy + ey * hs / 1000
                er = (6 + 6 * k) * s
                od.ellipse([px - er, py - er, px + er, py + er], fill=tuple(int(255 * vis) for _ in range(3)))
            og = out.resize((max(1, W // 4), max(1, H // 4)), Image.BILINEAR).filter(ImageFilter.GaussianBlur(3)).resize((W, H), Image.BICUBIC)
            comp += np.asarray(out, np.float32) + np.asarray(og, np.float32) * 2.0

        img = Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8))

        # Artist & Title Overlay
        tl = Image.new("RGB", (W, H), (0, 0, 0))
        td = ImageDraw.Draw(tl)
        tc = (255, 255, 255)
        if t < 4.5:
            big = min(1.0, t / 1.2) * max(0.0, 1.0 - max(0.0, (t - 3.0) / 1.5))
            col = tuple(int(c * big) for c in tc)
            self._text_c(td, (W / 2, H * 0.11), self.title, self.title_f, col)
            self._text_c(td, (W / 2, H * 0.11 + 88 * s), self.artist, self.art_f, tuple(int(c * big * 0.85) for c in c2), spacing=int(10 * s))
        self._text_c(td, (W / 2, H - 56 * s), self.title, self.title_s, tuple(int(c * 0.88) for c in tc))
        self._text_c(td, (W / 2, H - 24 * s), self.artist, self.art_s, tuple(int(c * 0.82) for c in c2), spacing=int(6 * s))

        tg = tl.resize((max(1, W // 4), max(1, H // 4)), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2)).resize((W, H), Image.BICUBIC)
        img = ImageChops.add(img, ImageChops.add(tl, Image.eval(tg, lambda v: min(255, int(v * 1.2)))))
        return img


def render_visualizer_frame_preview(
    audio_path: Optional[str | Path] = None,
    preview_time_sec: float = 12.0,
    art_style: str = "painted",
    resolution: str = "1280x720",
    bpm: float = 124.0,
    title: str = DEFAULT_TITLE,
    artist: str = DEFAULT_ARTIST,
    profile_mode: str = "auto_dynamic",
    show_spectrum_bars: bool = True,
) -> Path:
    """Render an instant high-res PNG preview frame of the audio-reactive visualizer."""
    w_str, h_str = resolution.split("x")
    W, H = int(w_str), int(h_str)

    if audio_path and Path(audio_path).exists():
        feats = extract_reactive_features(audio_path, fps=30, start_sec=max(0.0, preview_time_sec - 2.0), duration_sec=4.0)
        local_t = min(2.0, feats["dur"] * 0.5)
    else:
        # Synthetic high-energy preview frame so the user can preview the artwork even before uploading audio
        feats = {
            "kenv": np.array([0.88], dtype=np.float32),
            "hi": np.array([0.75], dtype=np.float32),
            "rms": np.array([0.82], dtype=np.float32),
            "spec32": np.linspace(0.85, 0.25, 32, dtype=np.float32)[None, :],
            "dur": 30.0,
        }
        local_t = preview_time_sec

    renderer = BSGVideoRenderer(
        W=W,
        H=H,
        feats=feats,
        fps=30,
        art=art_style,
        bpm=bpm,
        title=title,
        artist=artist,
        profile_mode=profile_mode,
        show_spectrum_bars=show_spectrum_bars,
    )
    img = renderer.frame(local_t)
    out_dir = OUTPUT_DIR / "visualizer_videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"bsg_preview_{art_style}_{int(time.time())}.png"
    img.save(png_path)
    return png_path


def render_visualizer_video(
    audio_path: str | Path,
    art_style: str = "painted",
    start_sec: float = 0.0,
    duration_sec: float = 15.0,
    resolution: str = "1280x720",
    fps: int = 24,
    bpm: Optional[float] = None,
    title: str = DEFAULT_TITLE,
    artist: str = DEFAULT_ARTIST,
    profile_mode: str = "auto_dynamic",
    show_spectrum_bars: bool = True,
    output_path: Optional[Path] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> tuple[Path, Path]:
    """
    Render an audio-reactive MP4 music visualizer video (`libx264` + 320k `aac`)
    plus a thumbnail preview PNG.
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    w_str, h_str = resolution.split("x")
    W, H = int(w_str), int(h_str)

    if bpm is None or bpm <= 0:
        try:
            y_tmp, sr_tmp = librosa.load(str(audio_path), sr=22050, mono=True, offset=start_sec, duration=min(45.0, max(10.0, duration_sec)))
            t_est, _ = librosa.beat.beat_track(y=y_tmp, sr=sr_tmp)
            bpm = float(np.atleast_1d(t_est)[0]) or 124.0
        except Exception:
            bpm = 124.0

    if progress_cb:
        progress_cb(10, f"Extracting FFT Kick / Bass / High envelopes & 32-band spectrum ({bpm:.1f} BPM) …")

    feats = extract_reactive_features(audio_path, fps=fps, start_sec=start_sec, duration_sec=duration_sec)
    actual_dur = min(float(duration_sec), float(feats["dur"]))
    n_frames = max(1, int(round(actual_dur * fps)))

    renderer = BSGVideoRenderer(
        W=W,
        H=H,
        feats=feats,
        fps=fps,
        art=art_style,
        bpm=bpm,
        title=title,
        artist=artist,
        profile_mode=profile_mode,
        show_spectrum_bars=show_spectrum_bars,
    )

    out_dir = OUTPUT_DIR / "visualizer_videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = out_dir / f"{audio_path.stem}_{art_style}_{W}x{H}.mp4"
    output_path = Path(output_path)

    # Save mid-clip preview frame PNG
    preview_png = output_path.with_suffix(".png")
    renderer.frame(min(actual_dur * 0.5, 4.0)).save(preview_png)

    ffmpeg_bin = shutil.which("ffmpeg") or "ffmpeg"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}",
        "-r", str(fps),
        "-i", "-",
        "-ss", str(start_sec),
        "-t", str(actual_dur),
        "-i", str(audio_path),
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "320k",
        "-shortest",
        str(output_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for idx in range(n_frames):
        t = idx / fps
        frame_img = renderer.frame(t)
        proc.stdin.write(frame_img.tobytes())
        if progress_cb and (idx % max(1, n_frames // 15) == 0 or idx == n_frames - 1):
            pct = 20 + int(75 * (idx + 1) / n_frames)
            progress_cb(pct, f"Rendering visualizer frame {idx + 1}/{n_frames} ({W}x{H} @ {fps}fps) …")

    proc.stdin.close()
    stderr_bytes = proc.stderr.read() if proc.stderr else b""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg video encoding failed:\n{stderr_bytes.decode('utf-8', errors='replace')[-600:]}")

    if progress_cb:
        progress_cb(100, f"Visualizer MP4 ready -> {output_path}")

    return output_path, preview_png
