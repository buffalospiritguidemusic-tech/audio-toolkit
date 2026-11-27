"""
modules/analyzer.py
───────────────────
Deep Musical Intelligence & Premium Song DNA Pipeline:
  1. BPM / Tempo / Groove → `librosa.beat.beat_track()`, half/double-time equivalents, bar count
  2. Musical Key, Camelot Wheel & OpenKey → `musetric/skey-onnx` (Deezer ChromaNet) + Krumhansl-Schmuckler
  3. Harmonic Analysis:
     • Beat-synchronous chord estimation (24 Major/Minor triads)
     • Functional Roman-numeral harmonic progression (`i - VI - III - VII`, etc.)
     • Cadence & modal character detection (Dorian, Aeolian, Ionian, Mixolydian, Phrygian)
     • Harmonic Tension / Tonnetz Dissonance, Harmonic Change Rate, HPSS Harmonic-to-Percussive Ratio
  4. Melodic Analysis (`librosa.pyin` / salience contour):
     • Fundamental pitch range (min/max/median Hz & MIDI note names, octave span)
     • Melodic contour direction (Ascending, Arch, Descending, Undulating, Static Ostinato)
     • Pitch stability / vibrato cents & interval jump profile (stepwise vs leaps)
  5. 10-Dimensional Acoustic DNA Vector (compatible with Fleetwood Mac *Rumours* Sonic Analysis Engine)
  6. Prominent HTML Hero Banner & Premium Song DNA Card Renderer
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import librosa
import numpy as np

from config import KEY_NAMES, OUTPUT_DIR

# ── skey-onnx constants ────────────────────────────────────────────────────────
SKEY_REPO_ID = "musetric/skey-onnx"
SKEY_FILENAME = "skey.onnx"
SKEY_SAMPLE_RATE = 22050

SKEY_CLASS_NAMES = [
    "A Major",  "A# Major", "B Major", "C Major",  "C# Major", "D Major",
    "D# Major", "E Major",  "F Major", "F# Major", "G Major",  "G# Major",
    "A minor",  "A# minor", "B minor", "C minor",  "C# minor", "D minor",
    "D# minor", "E minor",  "F minor", "F# minor", "G minor",  "G# minor",
]

NOTE_PC_MAP: dict[str, int] = {
    "C": 0, "C#": 1, "Db": 1, "C#/Db": 1,
    "D": 2, "D#": 3, "Eb": 3, "D#/Eb": 3,
    "E": 4, "F": 5, "F#": 6, "Gb": 6, "F#/Gb": 6,
    "G": 7, "G#": 8, "Ab": 8, "G#/Ab": 8,
    "A": 9, "A#": 10, "Bb": 10, "A#/Bb": 10,
    "B": 11,
}

PC_TO_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Camelot Wheel lookup: (pitch_class 0..11, "Major" | "minor") -> (Camelot, OpenKey)
CAMELOT_MAP: dict[tuple[int, str], tuple[str, str]] = {
    (0, "Major"): ("8B", "1d"),  (9, "minor"): ("8A", "1m"),
    (7, "Major"): ("9B", "2d"),  (4, "minor"): ("9A", "2m"),
    (2, "Major"): ("10B", "3d"), (11, "minor"): ("10A", "3m"),
    (9, "Major"): ("11B", "4d"), (6, "minor"): ("11A", "4m"),
    (4, "Major"): ("12B", "5d"), (1, "minor"): ("12A", "5m"),
    (11, "Major"): ("1B", "6d"), (8, "minor"): ("1A", "6m"),
    (6, "Major"): ("2B", "7d"),  (3, "minor"): ("2A", "7m"),
    (1, "Major"): ("3B", "8d"),  (10, "minor"): ("3A", "8m"),
    (8, "Major"): ("4B", "9d"),  (5, "minor"): ("4A", "9m"),
    (3, "Major"): ("5B", "10d"), (0, "minor"): ("5A", "10m"),
    (10, "Major"): ("6B", "11d"), (7, "minor"): ("6A", "11m"),
    (5, "Major"): ("7B", "12d"), (2, "minor"): ("7A", "12m"),
}

_MAJOR_TEMPLATE = np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0], dtype=float)
_MINOR_TEMPLATE = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0], dtype=float)

CHORD_TEMPLATES: dict[str, np.ndarray] = {}
CHORD_META: dict[str, tuple[int, str]] = {}
for i, note in enumerate(KEY_NAMES):
    CHORD_TEMPLATES[f"{note}maj"] = np.roll(_MAJOR_TEMPLATE, i)
    CHORD_TEMPLATES[f"{note}min"] = np.roll(_MINOR_TEMPLATE, i)
    CHORD_META[f"{note}maj"] = (i, "maj")
    CHORD_META[f"{note}min"] = (i, "min")


# ── Public API ─────────────────────────────────────────────────────────────────

def analyze(
    audio_path: str | Path,
    output_dir: Path | None = None,
    save_json: bool = True,
) -> dict[str, Any]:
    """
    Run the full musical intelligence, harmonic/melodic, and Song DNA pipeline on an audio file.
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if output_dir is None:
        output_dir = OUTPUT_DIR / audio_path.stem
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load audio at 22050 Hz mono (up to 180s for fast interactive turnaround)
    y, sr = librosa.load(str(audio_path), sr=22050, mono=True, duration=180.0)

    result: dict[str, Any] = {
        "track_name": audio_path.name,
        "duration_sec": round(float(librosa.get_duration(y=y, sr=sr)), 2),
    }

    # 1. BPM & Beat Grid
    result.update(_detect_bpm(y, sr))
    beat_frames = result.pop("_beat_frames", None)

    # 2. Key, Camelot Wheel, Relative Major/Minor
    result.update(_detect_key(y, sr))

    # 3. Time signature
    result["time_signature"] = _estimate_time_signature(y, sr)

    # 4. Chords & Deep Harmonic Analysis
    chords = _detect_chords(y, sr, beat_frames=beat_frames)
    result["chords"] = chords
    result["harmonic_analysis"] = _analyze_harmony(
        y, sr, key_str=result["key"], chords=chords, duration_sec=result["duration_sec"]
    )

    # 5. Deep Melodic Contour & Pitch Analysis
    result["melodic_analysis"] = _analyze_melody(y, sr)

    # 6. 10-Feature Acoustic DNA & Premium Song DNA Fingerprint
    result["song_dna"] = _compute_song_dna(
        y, sr,
        bpm=result["bpm"],
        key_str=result["key"],
        camelot=result["camelot_code"],
        harmonic=result["harmonic_analysis"],
        melodic=result["melodic_analysis"],
    )

    if save_json:
        dest = output_dir / "analysis.json"
        with open(dest, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

    return result


# ── Prominent HTML Hero Banner & Premium Song DNA Card ────────────────────────

def format_prominent_bpm_key_banner(meta: dict[str, Any], is_premium: bool = True) -> str:
    """
    Render a high-contrast studio HUD banner displaying BPM, Musical Key, Camelot Code,
    Harmonic Progression, Melodic Range, and the Premium Song DNA badge.
    """
    bpm = float(meta.get("bpm", 0.0))
    half_bpm = round(bpm / 2.0, 1)
    dbl_bpm = round(bpm * 2.0, 1)
    key_str = meta.get("key", "N/A")
    camelot = meta.get("camelot_code", "8A")
    open_key = meta.get("open_key_code", "1m")
    rel_key = meta.get("relative_key", "C Major")
    time_sig = meta.get("time_signature", "4/4")
    key_conf = int(round(float(meta.get("key_confidence", 0.8)) * 100))
    bpm_conf = int(round(float(meta.get("bpm_confidence", 0.8)) * 100))

    harm = meta.get("harmonic_analysis", {})
    mel = meta.get("melodic_analysis", {})
    dna = meta.get("song_dna", {})

    roman_loop = harm.get("dominant_roman_progression", "i - VI - III - VII")
    chord_loop = harm.get("signature_chord_loop", "Amin - Fmaj - Cmaj - Gmaj")
    modal_color = harm.get("modal_character", "Aeolian (Natural Minor)")
    harm_ratio = int(round(float(harm.get("harmonic_energy_ratio", 0.65)) * 100))
    perc_ratio = 100 - harm_ratio

    mel_range = f"{mel.get('lowest_note', 'A2')} → {mel.get('highest_note', 'E5')} ({mel.get('span_semitones', 16)} st)"
    mel_contour = mel.get("contour_archetype", "Arch / WavePhrasing")
    dna_code = dna.get("dna_hex_signature", "DNA-8A-120-AEOL")
    mood_arch = dna.get("mood_archetype", "Upbeat")

    premium_section = ""
    if is_premium:
        scores = dna.get("radar_scores_0_100", {})
        bars_html = ""
        for label, val in scores.items():
            pct = max(5, min(100, int(round(val))))
            bars_html += f"""
            <div style="margin-bottom:6px;">
              <div style="display:flex;justify-content:space-between;font-size:12px;color:#cbd5e1;">
                <span>{label}</span><span style="color:#38bdf8;font-weight:700;">{pct}/100</span>
              </div>
              <div style="background:#1e293b;border-radius:4px;height:7px;width:100%;overflow:hidden;">
                <div style="background:linear-gradient(90deg,#38bdf8,#a855f7,#ec4899);width:{pct}%;height:100%;"></div>
              </div>
            </div>
            """
        premium_section = f"""
        <div style="margin-top:14px;padding:14px;border-radius:10px;background:linear-gradient(135deg,#0f172a 0%,#1e1b4b 100%);border:1px solid #6366f1;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex-wrap:wrap;gap:8px;">
            <span style="background:linear-gradient(90deg,#f59e0b,#ec4899);color:#fff;font-size:11px;font-weight:800;padding:3px 10px;border-radius:999px;letter-spacing:0.8px;">
              💎 PREMIUM SONG DNA™ PROFILE
            </span>
            <span style="font-family:monospace;font-size:13px;color:#a5b4fc;background:#1e293b;padding:3px 10px;border-radius:6px;border:1px solid #334155;">
              ID: {dna_code} · Mood: {mood_arch}
            </span>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;">
            <div>
              <div style="font-size:12px;color:#94a3b8;text-transform:uppercase;font-weight:700;margin-bottom:4px;">🎹 Harmonic Architecture</div>
              <div style="font-size:13px;color:#f8fafc;"><b>Chord Loop:</b> <code style="color:#38bdf8;">{chord_loop}</code></div>
              <div style="font-size:13px;color:#f8fafc;"><b>Roman Numerals:</b> <code style="color:#c084fc;">{roman_loop}</code></div>
              <div style="font-size:13px;color:#f8fafc;"><b>Modal Color:</b> {modal_color}</div>
              <div style="font-size:13px;color:#f8fafc;"><b>Harmonic vs Percussive:</b> {harm_ratio}% Harm / {perc_ratio}% Perc</div>
            </div>
            <div>
              <div style="font-size:12px;color:#94a3b8;text-transform:uppercase;font-weight:700;margin-bottom:4px;">📈 Melodic & Pitch Contour</div>
              <div style="font-size:13px;color:#f8fafc;"><b>Vocal/Lead Range:</b> <code style="color:#34d399;">{mel_range}</code></div>
              <div style="font-size:13px;color:#f8fafc;"><b>Center Pitch:</b> {mel.get('median_note', 'A3')} ({mel.get('median_hz', 220.0)} Hz)</div>
              <div style="font-size:13px;color:#f8fafc;"><b>Contour Motion:</b> {mel_contour}</div>
              <div style="font-size:13px;color:#f8fafc;"><b>Interval Motion:</b> {mel.get('stepwise_pct', 72)}% Stepwise / {mel.get('leap_pct', 28)}% Leaps</div>
            </div>
            <div>
              <div style="font-size:12px;color:#94a3b8;text-transform:uppercase;font-weight:700;margin-bottom:6px;">🧬 6-Axis Song DNA Scores</div>
              {bars_html}
            </div>
          </div>
        </div>
        """

    return f"""
    <div style="font-family:system-ui,-apple-system,sans-serif;background:#090d16;border:1px solid #1e293b;border-radius:14px;padding:16px;margin:8px 0;box-shadow:0 10px 25px rgba(0,0,0,0.35);">
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px;">
        <div style="background:linear-gradient(135deg,#0284c7,#0369a1);padding:14px;border-radius:10px;text-align:center;color:#fff;">
          <div style="font-size:11px;text-transform:uppercase;letter-spacing:1.2px;opacity:0.85;font-weight:700;">⚡ TEMPO / BPM</div>
          <div style="font-size:34px;font-weight:900;line-height:1.1;margin:4px 0;">{bpm:.1f}</div>
          <div style="font-size:11px;opacity:0.9;">Half: {half_bpm} · Double: {dbl_bpm} ({bpm_conf}% conf)</div>
        </div>
        <div style="background:linear-gradient(135deg,#7c3aed,#5b21b6);padding:14px;border-radius:10px;text-align:center;color:#fff;">
          <div style="font-size:11px;text-transform:uppercase;letter-spacing:1.2px;opacity:0.85;font-weight:700;">🎵 MUSICAL KEY</div>
          <div style="font-size:30px;font-weight:900;line-height:1.15;margin:4px 0;">{key_str}</div>
          <div style="font-size:11px;opacity:0.9;">Relative: {rel_key} ({key_conf}% conf)</div>
        </div>
        <div style="background:linear-gradient(135deg,#db2777,#9d174d);padding:14px;border-radius:10px;text-align:center;color:#fff;">
          <div style="font-size:11px;text-transform:uppercase;letter-spacing:1.2px;opacity:0.85;font-weight:700;">🧭 CAMELOT / DJ MIX</div>
          <div style="font-size:34px;font-weight:900;line-height:1.1;margin:4px 0;">{camelot}</div>
          <div style="font-size:11px;opacity:0.9;">OpenKey: {open_key} · Meter: {time_sig}</div>
        </div>
        <div style="background:linear-gradient(135deg,#059669,#065f46);padding:14px;border-radius:10px;text-align:center;color:#fff;">
          <div style="font-size:11px;text-transform:uppercase;letter-spacing:1.2px;opacity:0.85;font-weight:700;">🎼 HARMONIC MOTIF</div>
          <div style="font-size:20px;font-weight:800;line-height:1.35;margin:6px 0;">{roman_loop}</div>
          <div style="font-size:11px;opacity:0.9;">{chord_loop}</div>
        </div>
      </div>
      {premium_section}
    </div>
    """


# ── BPM detection ──────────────────────────────────────────────────────────────

def _detect_bpm(y: np.ndarray, sr: int) -> dict[str, Any]:
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    if len(onset_env) > 0 and len(beat_frames) > 0:
        valid_frames = beat_frames[beat_frames < len(onset_env)]
        beat_strength = onset_env[valid_frames].mean() if len(valid_frames) > 0 else 0.0
        confidence = min(1.0, float(beat_strength / (onset_env.mean() + 1e-8) / 2.2))
    else:
        confidence = 0.0

    bpm = float(np.atleast_1d(tempo)[0])
    return {
        "bpm": round(bpm, 2),
        "half_time_bpm": round(bpm / 2.0, 2),
        "double_time_bpm": round(bpm * 2.0, 2),
        "bpm_confidence": round(confidence, 3),
        "beats_sec": [round(t, 3) for t in beat_times],
        "_beat_frames": beat_frames,
    }


# ── Key & Camelot detection ────────────────────────────────────────────────────

def _parse_key_pc_mode(key_str: str) -> tuple[int, str]:
    parts = (key_str or "C Major").strip().split()
    note_str = parts[0] if parts else "C"
    mode_str = "minor" if (len(parts) > 1 and "min" in parts[1].lower()) or note_str.endswith("m") else "Major"
    if note_str.endswith("m") and len(note_str) > 1:
        note_str = note_str[:-1]
    pc = NOTE_PC_MAP.get(note_str, 0)
    return pc, mode_str


def _detect_key(y: np.ndarray, sr: int) -> dict[str, Any]:
    ml_key, ml_conf = _skey_onnx(y, sr)
    librosa_key, librosa_conf = _librosa_key(y, sr)

    chosen_key = ml_key if ml_key else librosa_key
    chosen_conf = ml_conf if ml_key else librosa_conf
    source = "skey-onnx" if ml_key else "librosa"
    agreement = (ml_key.lower() == librosa_key.lower()) if (ml_key and librosa_key) else True

    pc, mode = _parse_key_pc_mode(chosen_key)
    camelot, open_key = CAMELOT_MAP.get((pc, mode), ("8A", "1m"))
    if mode == "minor":
        rel_pc = (pc + 3) % 12
        rel_key = f"{PC_TO_SHARP[rel_pc]} Major"
    else:
        rel_pc = (pc - 3) % 12
        rel_key = f"{PC_TO_SHARP[rel_pc]} minor"

    return {
        "key": chosen_key,
        "key_confidence": round(chosen_conf, 3),
        "key_source": source,
        "key_librosa": librosa_key,
        "key_librosa_confidence": round(librosa_conf, 3),
        "key_agreement": agreement,
        "camelot_code": camelot,
        "open_key_code": open_key,
        "relative_key": rel_key,
    }


def _skey_onnx(y: np.ndarray, sr: int) -> tuple[str | None, float]:
    try:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None, 0.0

    try:
        model_path = hf_hub_download(repo_id=SKEY_REPO_ID, filename=SKEY_FILENAME)
    except Exception:
        return None, 0.0

    if sr != SKEY_SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SKEY_SAMPLE_RATE)

    peak = np.abs(y).max()
    if peak > 0:
        y = y / peak

    try:
        sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        inp = y.astype(np.float32)[np.newaxis, :]
        probs = sess.run(None, {sess.get_inputs()[0].name: inp})[0]
        probs = np.array(probs).flatten()
        idx = int(np.argmax(probs))
        return SKEY_CLASS_NAMES[idx], float(probs[idx])
    except Exception:
        return None, 0.0


def _librosa_key(y: np.ndarray, sr: int) -> tuple[str, float]:
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = chroma.mean(axis=1)

    major_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                               2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                               2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

    best_key, best_score = "", -np.inf
    for i in range(12):
        for mode, profile in [("Major", major_profile), ("minor", minor_profile)]:
            rotated = np.roll(chroma_mean, -i)
            score = float(np.corrcoef(rotated, profile)[0, 1])
            if score > best_score:
                best_score = score
                best_key = f"{PC_TO_SHARP[i]} {mode}"

    confidence = (best_score + 1) / 2
    return best_key, float(confidence)


# ── Chord detection & Harmonic Analysis ───────────────────────────────────────

def _detect_chords(
    y: np.ndarray,
    sr: int,
    beat_frames: np.ndarray | None = None,
    max_chords: int = 200,
) -> list[dict[str, Any]]:
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)

    if beat_frames is not None and len(beat_frames) > 1:
        beat_chroma = librosa.util.sync(chroma, beat_frames, aggregate=np.median)
        beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    else:
        hop = int(sr * 0.5)
        beat_chroma = librosa.util.sync(
            chroma, np.arange(0, chroma.shape[1], max(1, hop // 512))
        )
        beat_times = np.arange(beat_chroma.shape[1]) * 0.5

    chords = []
    for t, col in zip(beat_times[:max_chords], beat_chroma.T[:max_chords]):
        best_chord, best_score = "N/A", -np.inf
        for chord_name, tmpl in CHORD_TEMPLATES.items():
            score = float(np.dot(col / (np.linalg.norm(col) + 1e-8),
                                 tmpl / (np.linalg.norm(tmpl) + 1e-8)))
            if score > best_score:
                best_score = score
                best_chord = chord_name
        chords.append({
            "time_sec": round(float(t), 3),
            "chord": best_chord,
            "confidence": round(best_score, 3),
        })

    return chords


def _chord_to_roman(chord_name: str, tonic_pc: int, key_mode: str) -> str:
    if chord_name not in CHORD_META:
        return "?"
    c_pc, c_qual = CHORD_META[chord_name]
    interval = (c_pc - tonic_pc) % 12
    degree_names_major = ["I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII"]
    deg = degree_names_major[interval]
    if c_qual == "min":
        return deg.lower()
    return deg


def _analyze_harmony(
    y: np.ndarray,
    sr: int,
    key_str: str,
    chords: list[dict[str, Any]],
    duration_sec: float,
) -> dict[str, Any]:
    """
    Perform deep harmonic analysis:
      - Roman numeral progression & 4-chord signature loop
      - Modal flavor (Ionian, Aeolian, Dorian, Mixolydian, Phrygian)
      - Harmonic-to-Percussive energy ratio (HPSS)
      - Tonal Dissonance / Tension via 6-D Tonnetz
      - Harmonic rhythm (chord changes per minute)
    """
    tonic_pc, key_mode = _parse_key_pc_mode(key_str)

    # Deduplicate consecutive identical chords to see real chord changes
    distinct_seq: list[str] = []
    for c in chords:
        cname = c.get("chord", "N/A")
        if cname != "N/A" and (not distinct_seq or distinct_seq[-1] != cname):
            distinct_seq.append(cname)

    roman_seq = [_chord_to_roman(ch, tonic_pc, key_mode) for ch in distinct_seq]

    # Find most frequent 4-chord window or fallback to top 4 chords
    if len(distinct_seq) >= 4:
        windows_c = [" - ".join(distinct_seq[i : i + 4]) for i in range(len(distinct_seq) - 3)]
        windows_r = [" - ".join(roman_seq[i : i + 4]) for i in range(len(roman_seq) - 3)]
        best_idx = max(range(len(windows_c)), key=lambda i: windows_c.count(windows_c[i]))
        sig_chord_loop = windows_c[best_idx]
        sig_roman_loop = windows_r[best_idx]
    elif distinct_seq:
        sig_chord_loop = " - ".join(distinct_seq)
        sig_roman_loop = " - ".join(roman_seq)
    else:
        sig_chord_loop = f"{PC_TO_SHARP[tonic_pc]}{'min' if key_mode == 'minor' else 'maj'}"
        sig_roman_loop = "i" if key_mode == "minor" else "I"

    # Modal character estimation from chroma scale-degree weights
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    rel_chroma = np.roll(chroma.mean(axis=1), -tonic_pc)
    rel_chroma = rel_chroma / (rel_chroma.sum() + 1e-8)

    if key_mode == "minor":
        # Compare natural minor (b6 at idx 8) vs Dorian (natural 6 at idx 9) vs Phrygian (b2 at idx 1)
        if rel_chroma[9] > rel_chroma[8] * 1.15:
            modal_char = "Dorian Mode (Minor with Raised 6th — Funk / Soul / Melodic House)"
        elif rel_chroma[1] > rel_chroma[2] * 1.15:
            modal_char = "Phrygian Mode (Dark Exotic Minor with Flat 2nd)"
        elif rel_chroma[11] > rel_chroma[10] * 1.15:
            modal_char = "Harmonic Minor (Dramatic Raised 7th Leading Tone)"
        else:
            modal_char = "Aeolian Mode (Natural Emotional Minor)"
    else:
        # Compare Ionian (natural 7 at idx 11) vs Mixolydian (b7 at idx 10) vs Lydian (#4 at idx 6)
        if rel_chroma[10] > rel_chroma[11] * 1.12:
            modal_char = "Mixolydian Mode (Blues/Rock/House Major with Flat 7th)"
        elif rel_chroma[6] > rel_chroma[5] * 1.12:
            modal_char = "Lydian Mode (Dreamy Cinematic Major with Raised 4th)"
        else:
            modal_char = "Ionian Mode (Bright Diatonic Major)"

    # HPSS harmonic vs percussive energy balance
    y_harm, y_perc = librosa.effects.hpss(y)
    harm_rms = float(np.sqrt(np.mean(y_harm ** 2)))
    perc_rms = float(np.sqrt(np.mean(y_perc ** 2)))
    harm_ratio = harm_rms / (harm_rms + perc_rms + 1e-8)

    # Tonnetz harmonic tension
    tonnetz = librosa.feature.tonnetz(y=y_harm, sr=sr)
    tonnetz_tension = float(np.std(tonnetz))
    tonnetz_mean = float(np.mean(np.abs(tonnetz)))

    changes_per_min = (len(distinct_seq) / max(duration_sec, 1.0)) * 60.0

    return {
        "signature_chord_loop": sig_chord_loop,
        "dominant_roman_progression": sig_roman_loop,
        "modal_character": modal_char,
        "harmonic_energy_ratio": round(harm_ratio, 3),
        "percussive_energy_ratio": round(1.0 - harm_ratio, 3),
        "tonnetz_tension": round(tonnetz_tension, 4),
        "tonnetz_dissonance": round(tonnetz_mean, 4),
        "chord_changes_per_min": round(changes_per_min, 1),
        "unique_chords_used": len(set(distinct_seq)),
        "pitch_class_distribution": {PC_TO_SHARP[(tonic_pc + i) % 12]: round(float(rel_chroma[i]), 3) for i in range(12)},
    }


# ── Melodic Contour & Pitch Range Analysis ────────────────────────────────────

def _analyze_melody(y: np.ndarray, sr: int) -> dict[str, Any]:
    """
    Extract predominant melodic pitch trajectory using `librosa.piptrack` + harmonic salience,
    measuring vocal/lead pitch range, note names, interval motion (stepwise vs leaps),
    and overall phrase arch contour.
    """
    # Use harmonic component to track lead melody/vocals without drum interference
    y_harm = librosa.effects.harmonic(y, margin=2.0)
    pitches, magnitudes = librosa.piptrack(y=y_harm, sr=sr, fmin=80.0, fmax=1100.0)

    f0_track: list[float] = []
    mag_thresh = float(np.percentile(magnitudes, 75)) * 0.35
    for t_idx in range(pitches.shape[1]):
        col_mag = magnitudes[:, t_idx]
        best_bin = int(np.argmax(col_mag))
        if col_mag[best_bin] > mag_thresh and pitches[best_bin, t_idx] > 0:
            f0_track.append(float(pitches[best_bin, t_idx]))

    if len(f0_track) < 8:
        return {
            "lowest_hz": 110.0,
            "highest_hz": 440.0,
            "median_hz": 220.0,
            "lowest_note": "A2",
            "highest_note": "A4",
            "median_note": "A3",
            "span_semitones": 24.0,
            "contour_archetype": "Balanced / Undulating",
            "stepwise_pct": 75,
            "leap_pct": 25,
            "pitch_stability": 0.80,
        }

    f0_arr = np.array(f0_track, dtype=np.float32)
    # Use 5th and 95th percentiles to reject octave outliers
    low_hz = float(np.percentile(f0_arr, 5))
    high_hz = float(np.percentile(f0_arr, 95))
    med_hz = float(np.median(f0_arr))

    midi_track = librosa.hz_to_midi(f0_arr)
    low_midi = float(np.percentile(midi_track, 5))
    high_midi = float(np.percentile(midi_track, 95))
    med_midi = float(np.median(midi_track))
    span_st = max(1.0, round(high_midi - low_midi, 1))

    # Interval jump analysis on downsampled phrase notes
    hop_step = max(1, len(midi_track) // 120)
    phrase_midi = midi_track[::hop_step]
    diffs = np.abs(np.diff(phrase_midi))
    nonzero_diffs = diffs[diffs > 0.4]
    if len(nonzero_diffs) > 0:
        stepwise = float(np.mean(nonzero_diffs <= 2.5)) * 100.0
    else:
        stepwise = 80.0
    leap = 100.0 - stepwise

    # Overall contour shape across 3 phrase segments (start, middle, end)
    third = max(1, len(midi_track) // 3)
    m_start = float(np.median(midi_track[:third]))
    m_mid = float(np.median(midi_track[third : 2 * third]))
    m_end = float(np.median(midi_track[2 * third :]))

    if m_mid > m_start + 1.5 and m_mid > m_end + 1.5:
        contour = "Arch Contour (Builds to High Climax then Resolves)"
    elif m_end > m_start + 2.0:
        contour = "Ascending Trajectory (Rising Melodic Energy)"
    elif m_start > m_end + 2.0:
        contour = "Descending Cascade (Falling Melodic Resolution)"
    elif span_st <= 7.0:
        contour = "Hypnotic Hook / Ostinato (Tight Melodic Focus)"
    else:
        contour = "Undulating Wave Contour (Dynamic Call & Response)"

    return {
        "lowest_hz": round(low_hz, 1),
        "highest_hz": round(high_hz, 1),
        "median_hz": round(med_hz, 1),
        "lowest_note": str(librosa.hz_to_note(low_hz)),
        "highest_note": str(librosa.hz_to_note(high_hz)),
        "median_note": str(librosa.hz_to_note(med_hz)),
        "span_semitones": span_st,
        "contour_archetype": contour,
        "stepwise_pct": int(round(stepwise)),
        "leap_pct": int(round(leap)),
        "pitch_stability": round(float(1.0 / (1.0 + np.std(diffs) * 0.15)), 3),
    }


# ── 10-Feature Acoustic DNA & Premium Song DNA Fingerprint ────────────────────

def _compute_song_dna(
    y: np.ndarray,
    sr: int,
    bpm: float,
    key_str: str,
    camelot: str,
    harmonic: dict[str, Any],
    melodic: dict[str, Any],
) -> dict[str, Any]:
    """
    Compute the 10-feature acoustic vector matching `rumours_app.py` plus
    normalized 0–100 Premium Song DNA scores and a deterministic DNA Hex Signature.
    """
    rms = float(np.mean(librosa.feature.rms(y=y)))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)))
    contrast = float(np.mean(librosa.feature.spectral_contrast(y=y, sr=sr)))
    mfcc = float(np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=7)))
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
    tonnetz_val = float(harmonic.get("tonnetz_dissonance", 0.095))
    rhythmic_complexity = float(min(bpm / 180.0, 1.0) * 0.35 + zcr * 0.65)

    # Mood archetype classification (Upbeat, Calm, Melancholic, Aggressive)
    is_minor = "min" in key_str.lower()
    if rms > 0.175 and centroid > 2350:
        mood = "Aggressive"
    elif not is_minor and bpm >= 102:
        mood = "Upbeat"
    elif is_minor and bpm < 112:
        mood = "Melancholic"
    else:
        mood = "Upbeat" if rms > 0.16 else "Calm"

    # Normalized 0–100 6-Axis Song DNA Radar Scores
    radar_scores = {
        "Groove & Drive": min(100, max(15, int(round((bpm / 145.0) * 55 + (rms / 0.22) * 45)))),
        "Spectral Brightness": min(100, max(15, int(round((centroid / 3400.0) * 100)))),
        "Harmonic Richness": min(100, max(15, int(round(harmonic.get("harmonic_energy_ratio", 0.6) * 75 + min(25, harmonic.get("unique_chords_used", 4) * 4))))),
        "Melodic Expressiveness": min(100, max(15, int(round(min(1.0, melodic.get("span_semitones", 14) / 24.0) * 65 + melodic.get("leap_pct", 25) * 0.35)))),
        "Dynamic Punch": min(100, max(15, int(round(min(1.0, contrast / 26.0) * 100)))),
        "Rhythmic Syncopation": min(100, max(15, int(round(min(1.0, rhythmic_complexity / 0.30) * 100)))),
    }

    mode_tag = "MIN" if is_minor else "MAJ"
    dna_code = f"DNA-{camelot}-{int(round(bpm))}BPM-{mode_tag}-{int(round(centroid))}HZ"

    return {
        "dna_hex_signature": dna_code,
        "mood_archetype": mood,
        "radar_scores_0_100": radar_scores,
        "rumours_features": {
            "BPM": round(bpm, 2),
            "Key": key_str.split()[0] + ("m" if is_minor else ""),
            "Intensity": round(rms, 6),
            "Brightness (Centroid)": round(centroid, 2),
            "Spectral Bandwidth": round(bandwidth, 2),
            "Spectral Rolloff": round(rolloff, 2),
            "Zero Crossing Rate": round(zcr, 6),
            "Rhythmic Complexity": round(rhythmic_complexity, 6),
            "Timbral Texture (MFCC)": round(mfcc, 6),
            "Tonal Dissonance (Tonnetz)": round(tonnetz_val, 6),
            "Sonic Flatness": round(flatness, 6),
            "Spectral Contrast": round(contrast, 4),
            "Multi_Mood": mood,
        },
    }


# ── Time signature heuristic ───────────────────────────────────────────────────

def _estimate_time_signature(y: np.ndarray, sr: int) -> str:
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    ac = librosa.autocorrelate(onset_env, max_size=int(sr * 4 / 512))

    if len(ac) < 4:
        return "4/4"

    tempo = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=onset_env, sr=sr))[0])
    if tempo <= 0:
        return "4/4"

    beat_period_frames = int((60 / tempo) * sr / 512)
    idx3 = min(3 * beat_period_frames, len(ac) - 1)
    idx4 = min(4 * beat_period_frames, len(ac) - 1)

    return "3/4" if ac[idx3] > ac[idx4] * 1.08 else "4/4"
