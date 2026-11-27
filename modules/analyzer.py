"""
modules/analyzer.py
───────────────────
Audio analysis pipeline:
  - BPM / tempo  → librosa.beat.beat_track()
  - Key detection → musetric/skey-onnx (Deezer ChromaNet, 0.33 MB ONNX)
                     with librosa Krumhansl-Schmuckler fallback
  - Chord estimation → beat-synchronous chroma template matching (librosa)
  - Time signature → onset autocorrelation heuristic

HuggingFace model refs:
  - Key:   https://huggingface.co/musetric/skey-onnx
  - Skey source: https://github.com/deezer/skey
  - librosa: https://librosa.org/
"""
from __future__ import annotations

import json
import numpy as np
from pathlib import Path
from typing import Optional

import librosa
import soundfile as sf

from config import KEY_NAMES, OUTPUT_DIR

# ── skey-onnx constants ────────────────────────────────────────────────────────
SKEY_REPO_ID   = "musetric/skey-onnx"
SKEY_FILENAME  = "skey.onnx"
SKEY_SAMPLE_RATE = 22050

# skey outputs 24 classes: 12 major then 12 minor, starting from A
# Order matches the chromatic scale from A (not C)
SKEY_CLASS_NAMES = [
    "A Major",  "A# Major", "B Major", "C Major",  "C# Major", "D Major",
    "D# Major", "E Major",  "F Major", "F# Major", "G Major",  "G# Major",
    "A minor",  "A# minor", "B minor", "C minor",  "C# minor", "D minor",
    "D# minor", "E minor",  "F minor", "F# minor", "G minor",  "G# minor",
]

# Chord templates for 24 chord types (major + minor triads), in chroma order C..B
_MAJOR_TEMPLATE = np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0], dtype=float)
_MINOR_TEMPLATE = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0], dtype=float)

CHORD_TEMPLATES: dict[str, np.ndarray] = {}
for i, note in enumerate(KEY_NAMES):
    CHORD_TEMPLATES[f"{note}maj"] = np.roll(_MAJOR_TEMPLATE, i)
    CHORD_TEMPLATES[f"{note}min"] = np.roll(_MINOR_TEMPLATE, i)


# ── Public API ─────────────────────────────────────────────────────────────────

def analyze(
    audio_path: str | Path,
    output_dir: Path | None = None,
    save_json: bool = True,
) -> dict:
    """
    Run the full analysis pipeline on an audio file.

    Returns a dict with keys:
      bpm, bpm_confidence, beats_sec,
      key, key_confidence, key_source, key_librosa_agreement,
      chords, time_signature, duration_sec
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if output_dir is None:
        output_dir = OUTPUT_DIR / audio_path.stem
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load audio at librosa default (22050 Hz mono)
    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)

    result = {}
    result["duration_sec"] = float(librosa.get_duration(y=y, sr=sr))

    # BPM
    result.update(_detect_bpm(y, sr))

    # Key (ML primary + DSP fallback)
    result.update(_detect_key(y, sr))

    # Chords
    result["chords"] = _detect_chords(y, sr, beat_frames=result.get("_beat_frames"))
    result.pop("_beat_frames", None)

    # Time signature heuristic
    result["time_signature"] = _estimate_time_signature(y, sr)

    if save_json:
        dest = output_dir / "analysis.json"
        with open(dest, "w") as f:
            json.dump(result, f, indent=2)

    return result


# ── BPM detection ──────────────────────────────────────────────────────────────

def _detect_bpm(y: np.ndarray, sr: int) -> dict:
    """
    Tempo and beat tracking via librosa.
    Returns BPM, a confidence proxy, and beat timestamps.
    """
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()

    # Confidence: ratio of onset strength at beat positions vs overall mean
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    if len(onset_env) > 0 and len(beat_frames) > 0:
        beat_strength = onset_env[beat_frames[beat_frames < len(onset_env)]].mean()
        confidence = min(1.0, float(beat_strength / (onset_env.mean() + 1e-8)))
    else:
        confidence = 0.0

    bpm = float(np.atleast_1d(tempo)[0])

    return {
        "bpm": round(bpm, 2),
        "bpm_confidence": round(confidence, 3),
        "beats_sec": [round(t, 3) for t in beat_times],
        "_beat_frames": beat_frames,  # passed to chord detector, removed before JSON
    }


# ── Key detection ──────────────────────────────────────────────────────────────

def _detect_key(y: np.ndarray, sr: int) -> dict:
    """
    Two-stage key detection:
      1. Primary: skey-onnx (Deezer ChromaNet ONNX, 24-class)
         https://huggingface.co/musetric/skey-onnx
      2. Fallback: librosa chroma + Krumhansl-Schmuckler profiles
    Both results are returned; source is indicated in output.
    """
    ml_key, ml_conf = _skey_onnx(y, sr)
    librosa_key, librosa_conf = _librosa_key(y, sr)

    if ml_key:
        agreement = (ml_key.lower() == librosa_key.lower()) if librosa_key else None
        return {
            "key": ml_key,
            "key_confidence": round(ml_conf, 3),
            "key_source": "skey-onnx",
            "key_librosa": librosa_key,
            "key_librosa_confidence": round(librosa_conf, 3),
            "key_agreement": agreement,
        }
    else:
        return {
            "key": librosa_key,
            "key_confidence": round(librosa_conf, 3),
            "key_source": "librosa",
            "key_librosa": librosa_key,
            "key_librosa_confidence": round(librosa_conf, 3),
            "key_agreement": True,
        }


def _skey_onnx(y: np.ndarray, sr: int) -> tuple[str | None, float]:
    """
    Run the Deezer skey ChromaNet model via ONNX Runtime.
    Model: https://huggingface.co/musetric/skey-onnx
    Architecture: harmonic VQT → ConvNeXt → 24-class softmax
    Input: 22050 Hz mono, peak-normalized float32
    Output: 24 softmax probabilities → argmax → SKEY_CLASS_NAMES
    """
    try:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None, 0.0

    try:
        model_path = hf_hub_download(repo_id=SKEY_REPO_ID, filename=SKEY_FILENAME)
    except Exception:
        return None, 0.0

    # Resample if needed (skey requires exactly 22050 Hz)
    if sr != SKEY_SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SKEY_SAMPLE_RATE)

    # Peak-normalize (required by skey — see model card)
    peak = np.abs(y).max()
    if peak > 0:
        y = y / peak

    try:
        sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        # Input: float32 [1, N]
        inp = y.astype(np.float32)[np.newaxis, :]
        probs = sess.run(None, {sess.get_inputs()[0].name: inp})[0]  # shape (24,)
        probs = np.array(probs).flatten()
        idx = int(np.argmax(probs))
        key_name = SKEY_CLASS_NAMES[idx]
        confidence = float(probs[idx])
        return key_name, confidence
    except Exception:
        return None, 0.0


def _librosa_key(y: np.ndarray, sr: int) -> tuple[str, float]:
    """
    Krumhansl-Schmuckler key profiles via librosa chroma.
    Returns (key_string, confidence_0_to_1).
    """
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = chroma.mean(axis=1)  # (12,) one value per pitch class C..B

    # Major and minor key profiles (Krumhansl-Schmuckler)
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
                # Chroma starts at C; shift index to match note names
                best_key = f"{KEY_NAMES[i]} {mode}"

    # Normalise correlation (-1..1) to a 0..1 confidence
    confidence = (best_score + 1) / 2
    return best_key, float(confidence)


# ── Chord detection ────────────────────────────────────────────────────────────

def _detect_chords(
    y: np.ndarray,
    sr: int,
    beat_frames: np.ndarray | None = None,
    max_chords: int = 200,
) -> list[dict]:
    """
    Beat-synchronous chord estimation using chroma template matching.
    Returns a list of {time_sec, chord, confidence} dicts.
    """
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)

    if beat_frames is not None and len(beat_frames) > 1:
        # Aggregate chroma over each beat interval
        beat_chroma = librosa.util.sync(chroma, beat_frames, aggregate=np.median)
        beat_times  = librosa.frames_to_time(beat_frames, sr=sr)
    else:
        # Fall back to 0.5-second windows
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


# ── Time signature heuristic ───────────────────────────────────────────────────

def _estimate_time_signature(y: np.ndarray, sr: int) -> str:
    """
    Heuristic: compare 3/4 vs 4/4 likelihood from the tempogram
    by checking the strength of 3- and 4-beat autocorrelation peaks.
    """
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    ac = librosa.autocorrelate(onset_env, max_size=int(sr * 4 / 512))
    freqs = librosa.tempo_frequencies(len(ac), sr=sr)

    if len(ac) < 4:
        return "4/4"

    # Rough index for 3 and 4 beats-per-bar at the estimated tempo
    tempo = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=onset_env, sr=sr))[0])
    if tempo <= 0:
        return "4/4"

    beat_period_frames = int((60 / tempo) * sr / 512)
    idx3 = min(3 * beat_period_frames, len(ac) - 1)
    idx4 = min(4 * beat_period_frames, len(ac) - 1)

    return "3/4" if ac[idx3] > ac[idx4] else "4/4"
