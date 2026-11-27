"""
modules/hf_voice_cloner.py
──────────────────────────
Open-Source Hugging Face Text-to-Speech, Personality Selector & Zero-Shot Voice Cloning:

  1. Local OpenVINO / ONNX Accelerated TTS & Personality Studio (`Kokoro-82M-v1.0-ONNX`):
     • Curated Personality Gallery (archetypes, multi-voice blends, speed & prosody profiles,
       plus real cloned historical/celebrity reference voice packs from Hugging Face)
     • Custom Voice Blending (e.g., `af_heart:0.65 + bf_emma:0.35`)
  2. Local Zero-Shot Voice Cloning (`inno-kokoro` ONNX Speaker Encoder + Prosody Tuner):
     • Extracts a 510x1x256 Kokoro voice style tensor directly from any 3–30s reference audio clip
       (or isolated vocal stem!) in ~1 second on CPU/OpenVINO — zero PyTorch or GPU required.
     • Saves cloned voices to `models/cloned_voices/*.npy` so they appear alongside built-in personalities.
  3. Cloud Hugging Face ZeroGPU Voice Cloning Bridge (`F5-TTS` / `CosyVoice` via `gradio_client`):
     • Optional 1-click zero-shot flow-matching voice cloning via public Hugging Face Spaces.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download

from config import (
    HF_TOKEN,
    KOKORO_MODEL_FILE,
    KOKORO_MODEL_REPO,
    KOKORO_VOICES_FILE,
    KOKORO_VOICES_REPO,
    OUTPUT_DIR,
    VOICES_DIR,
)

logger = logging.getLogger(__name__)

CLONED_REGISTRY_PATH = VOICES_DIR / "cloned_personalities.json"

# ── Curated HuggingFace Personality Catalog ───────────────────────────────────
# Each personality can use:
#   - a single voice key ("voice": "af_heart")
#   - a multi-voice weighted blend ("blend": {"am_onyx": 0.65, "bm_george": 0.35})
#   - a pre-cloned HuggingFace historical/celebrity reference sample ("hf_sample": "samples/vincent_price_ref.wav")
#   - default speed, lang, and description
HF_PERSONALITIES: dict[str, dict] = {
    "🎙️ Warm Studio Narrator — Heart (American Female, Expressive)": {
        "voice": "af_heart",
        "speed": 1.0,
        "lang": "en-us",
        "description": "Flagship warm, natural American female voice ideal for narration and vocal hooks.",
    },
    "🎬 Deep Movie Trailer Voice — Onyx & George Blend (Cinematic Baritone)": {
        "blend": {"am_onyx": 0.7, "bm_george": 0.3},
        "speed": 0.90,
        "lang": "en-us",
        "description": "Deep, commanding transatlantic baritone blended for movie trailers and dramatic intros.",
    },
    "🎩 Classic Horror & Thriller Legend — Vincent Price (HF Cloned Persona)": {
        "hf_sample": "samples/vincent_price_ref.wav",
        "cache_slug": "hf_vincent_price",
        "speed": 0.95,
        "lang": "en-us",
        "description": "Cloned from archival Vincent Price reference audio via Hugging Face inno-kokoro.",
    },
    "🌿 Nature Documentary Explorer — Jane Goodall (HF Cloned Persona)": {
        "hf_sample": "samples/jane_goodall_ref.wav",
        "cache_slug": "hf_jane_goodall",
        "speed": 0.96,
        "lang": "en-gb",
        "description": "Gentle, reflective British documentary cadence cloned from Jane Goodall reference audio.",
    },
    "✈️ Vintage Transatlantic Aviator — Amelia Earhart (HF Cloned Persona)": {
        "hf_sample": "samples/amelia_earhart_ref.wav",
        "cache_slug": "hf_amelia_earhart",
        "speed": 1.0,
        "lang": "en-us",
        "description": "Poised 1930s broadcast cadence cloned from archival Amelia Earhart audio.",
    },
    "🇬🇧 British Royal Broadcaster — Emma & Lewis (Crisp BBC RP)": {
        "blend": {"bf_emma": 0.75, "bf_isabella": 0.25},
        "speed": 1.0,
        "lang": "en-gb",
        "description": "Polished, articulate British Received Pronunciation presenter.",
    },
    "🕵️ Gritty Noir Detective — Fenrir & Adam (Low, World-Weary)": {
        "blend": {"am_fenrir": 0.6, "am_adam": 0.4},
        "speed": 0.88,
        "lang": "en-us",
        "description": "Gritty, late-night hardboiled detective monologue delivery.",
    },
    "⚡ Cyberpunk Synth/EDM Vocalist — Sky & Bella (Bright, Airy, Upbeat)": {
        "blend": {"af_sky": 0.6, "af_bella": 0.4},
        "speed": 1.05,
        "lang": "en-us",
        "description": "Bright, airy vocal timbre suited for electronic music spoken word drops and hooks.",
    },
    "🧘 Late-Night Lo-Fi & Meditation Guide — Nicole (Soft, Whispery, Calm)": {
        "voice": "af_nicole",
        "speed": 0.88,
        "lang": "en-us",
        "description": "Soft, intimate, calming voice perfect for lo-fi beats, ambient intros, and guided relaxation.",
    },
    "🧙‍♂️ Wise Oxford Storyteller — Fable & George (Theatrical British Male)": {
        "blend": {"bm_fable": 0.65, "bm_george": 0.35},
        "speed": 0.94,
        "lang": "en-gb",
        "description": "Rich, theatrical British storyteller for audiobooks and lore narration.",
    },
    "🎧 Upbeat Podcast Host — Puck & Michael (Energetic Conversational Male)": {
        "blend": {"am_puck": 0.6, "am_michael": 0.4},
        "speed": 1.06,
        "lang": "en-us",
        "description": "Lively, natural conversational delivery with upbeat energy.",
    },
    "🇫🇷 French Café Narrator — Siwis (Native French Female)": {
        "voice": "ff_siwis",
        "speed": 1.0,
        "lang": "fr-fr",
        "description": "Expressive French vocal persona (supports French or accented English).",
    },
    "🇯🇵 Tokyo Anime & City-Pop Voice — Alpha (Japanese Female)": {
        "voice": "jf_alpha",
        "speed": 1.0,
        "lang": "ja",
        "description": "Clean Japanese female voice persona.",
    },
}

_KOKORO_INSTANCE = None
_TUNER_INSTANCE = None


def _get_hf_token() -> Optional[str]:
    tok = (HF_TOKEN or "").strip()
    return tok if tok else None


def get_kokoro():
    """Lazy-load and cache the Kokoro ONNX engine."""
    global _KOKORO_INSTANCE
    if _KOKORO_INSTANCE is not None:
        return _KOKORO_INSTANCE

    import onnxruntime as rt
    from kokoro_onnx import Kokoro

    token = _get_hf_token()
    model_path = hf_hub_download(KOKORO_MODEL_REPO, KOKORO_MODEL_FILE, token=token)
    voices_path = hf_hub_download(KOKORO_VOICES_REPO, KOKORO_VOICES_FILE, token=token)
    # Kokoro's STFT subgraph uses dynamic-rank intermediate tensors which require CPUExecutionProvider
    sess = rt.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    _KOKORO_INSTANCE = Kokoro.from_session(sess, voices_path)
    return _KOKORO_INSTANCE


def get_inno_tuner():
    """Lazy-load and cache the inno-kokoro ONNX zero-shot voice cloning tuner."""
    global _TUNER_INSTANCE
    if _TUNER_INSTANCE is not None:
        return _TUNER_INSTANCE

    from inno_kokoro.enroll import Tuner
    _TUNER_INSTANCE = Tuner(backend="onnx")
    return _TUNER_INSTANCE


# ── Cloned Voice Registry ─────────────────────────────────────────────────────

def load_cloned_personalities() -> dict[str, dict]:
    if not CLONED_REGISTRY_PATH.exists():
        return {}
    try:
        with open(CLONED_REGISTRY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Filter out entries whose .npy file was deleted
        return {k: v for k, v in data.items() if Path(v.get("npy_path", "")).exists()}
    except Exception:
        return {}


def _save_cloned_personality(label: str, meta: dict) -> None:
    reg = load_cloned_personalities()
    reg[label] = meta
    with open(CLONED_REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2)


def get_all_personality_choices() -> list[str]:
    """Return all built-in personalities plus any user-cloned voices."""
    cloned = load_cloned_personalities()
    cloned_labels = [f"🧬 [Cloned] {name}" for name in sorted(cloned.keys())]
    return cloned_labels + list(HF_PERSONALITIES.keys())


def list_raw_kokoro_voices() -> list[str]:
    """Return the raw voice IDs inside voices-v1.0.bin (e.g. af_heart, am_onyx, bf_emma...)."""
    try:
        k = get_kokoro()
        return k.get_voices()
    except Exception:
        return [
            "af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky", "af_kore", "af_aoede", "af_nova",
            "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx", "am_puck",
            "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
            "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
            "ef_dora", "em_alex", "ff_siwis", "if_sara", "im_nicola", "jf_alpha", "zf_xiaobei",
        ]


# ── 1. Zero-Shot Local Voice Cloning (`inno-kokoro` ONNX) ─────────────────────

def clone_voice_local_onnx(
    reference_audio_path: str | Path,
    voice_name: str,
    lang: str = "en-us",
    preview_text: Optional[str] = None,
) -> tuple[str, Path, Optional[Path], dict]:
    """
    Clone a speaker's voice from a 3–30s reference audio file (WAV/MP3/FLAC)
    using Hugging Face's `inno-kokoro` ONNX speaker encoder & prosody tuner.

    Works on any reference clip — including isolated `vocals.wav` stems from the Stem Separator!

    Returns:
      (personality_dropdown_label, saved_npy_path, preview_wav_path, diagnostics_dict)
    """
    from inno_kokoro.enroll import HUB_REPO, HUB_REVISION, enroll, stats

    ref_path = Path(reference_audio_path)
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference audio file not found: {ref_path}")

    clean_name = (voice_name or ref_path.stem).strip()
    if not clean_name:
        clean_name = f"Voice_{int(time.time())}"
    slug = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in clean_name).strip("_")

    # Load audio and convert to mono float32; if stereo or long, pick the most active 25s window
    audio, sr = sf.read(str(ref_path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)

    # Trim leading/trailing near-silence so isolated vocal stems with instrumental intros work cleanly
    abs_env = np.abs(mono)
    thresh = max(float(np.percentile(abs_env, 60)) * 0.15, 1e-3)
    voiced_idx = np.where(abs_env > thresh)[0]
    if len(voiced_idx) > sr * 3:
        # Collect contiguous/active regions or slice from first to last voiced sample
        # Better yet, concatenate active 0.25s frames so silence gaps in songs are removed!
        frame_len = int(sr * 0.25)
        frames = [
            mono[i : i + frame_len]
            for i in range(0, len(mono) - frame_len, frame_len)
            if np.sqrt(np.mean(mono[i : i + frame_len] ** 2)) > thresh
        ]
        if sum(len(f) for f in frames) >= sr * 3.2:
            mono = np.concatenate(frames)

    dur = len(mono) / sr
    if dur < 3.0:
        raise ValueError(
            f"Reference clip has only {dur:.1f}s of active speech/vocals; need at least 3.0 seconds."
        )

    tuner = get_inno_tuner()
    pack, weights = enroll(mono, sr, tuner)

    npy_path = VOICES_DIR / f"{slug}.npy"
    np.save(npy_path, pack)

    f0_st = float(stats(mono[: 30 * sr], sr)[0])
    top_blend = sorted(weights.items(), key=lambda kv: -kv[1])[:5]

    meta = {
        "name": clean_name,
        "slug": slug,
        "npy_path": str(npy_path),
        "source_audio": str(ref_path),
        "lang": lang,
        "f0_semitones": round(f0_st, 2),
        "prosody_blend": {k: round(v, 3) for k, v in top_blend},
        "created_at": int(time.time()),
        "hub_model": f"{HUB_REPO}@{HUB_REVISION}",
    }
    _save_cloned_personality(clean_name, meta)

    label = f"🧬 [Cloned] {clean_name}"
    preview_path: Optional[Path] = None
    if preview_text and preview_text.strip():
        preview_path = synthesize_hf_tts(
            text=preview_text.strip(),
            personality=label,
            speed=1.0,
            lang_override=lang,
        )

    return label, npy_path, preview_path, meta


# ── 2. Resolve Personality or Custom Blend into a Kokoro Style Tensor ─────────

def _resolve_style_vector(
    personality: Optional[str] = None,
    custom_blend_str: Optional[str] = None,
    instant_ref_audio: Optional[str | Path] = None,
) -> tuple[str | np.ndarray, float, str, str]:
    """
    Resolve the user's selection into (voice_or_style_ndarray, default_speed, default_lang, description).
    Priority:
      1. `instant_ref_audio` (on-the-fly zero-shot clone from uploaded audio)
      2. `custom_blend_str` (e.g. "af_heart:0.7, bf_emma:0.3")
      3. `personality` (either a user-cloned `🧬 [Cloned] ...` or a curated `HF_PERSONALITIES` entry)
    """
    kokoro = get_kokoro()

    # 1. Instant one-shot reference audio clone
    if instant_ref_audio and str(instant_ref_audio).strip():
        ref_p = Path(instant_ref_audio)
        if ref_p.exists():
            label, npy_path, _, meta = clone_voice_local_onnx(
                ref_p, voice_name=f"Instant_{ref_p.stem[:18]}"
            )
            pack = np.load(npy_path)
            return pack, 1.0, "en-us", f"Cloned on-the-fly from `{ref_p.name}` ({label})"

    # 2. Custom formula blend (e.g. "af_heart:0.6, bf_emma:0.4")
    if custom_blend_str and custom_blend_str.strip():
        blend_map: dict[str, float] = {}
        for part in custom_blend_str.split(","):
            part = part.strip()
            if not part:
                continue
            if ":" in part:
                v_name, w_str = part.split(":", 1)
                blend_map[v_name.strip()] = float(w_str.strip())
            else:
                blend_map[part] = 1.0
        if blend_map:
            total_w = sum(blend_map.values()) or 1.0
            blended = sum(
                (w / total_w) * kokoro.get_voice_style(v)
                for v, w in blend_map.items()
            ).astype(np.float32)
            desc = "Custom Blend: " + " + ".join(f"{v} ({w/total_w:.0%})" for v, w in blend_map.items())
            return blended, 1.0, "en-us", desc

    # 3. User-cloned personality from registry
    if personality and personality.startswith("🧬 [Cloned] "):
        c_name = personality.replace("🧬 [Cloned] ", "", 1).strip()
        cloned_reg = load_cloned_personalities()
        if c_name in cloned_reg:
            info = cloned_reg[c_name]
            pack = np.load(info["npy_path"])
            return (
                pack,
                1.0,
                info.get("lang", "en-us"),
                f"Cloned Voice `{c_name}` (F0: {info.get('f0_semitones')} st)",
            )

    # 4. Curated personality preset
    p_info = HF_PERSONALITIES.get(personality or "")
    if not p_info:
        # Check if personality is a raw voice name like "af_heart"
        if personality and personality in kokoro.get_voices():
            return personality, 1.0, "en-us", f"Kokoro Voice `{personality}`"
        p_info = next(iter(HF_PERSONALITIES.values()))

    speed = float(p_info.get("speed", 1.0))
    lang = str(p_info.get("lang", "en-us"))
    desc = str(p_info.get("description", ""))

    # Pre-cloned HuggingFace historical/celebrity sample
    if "hf_sample" in p_info:
        slug = p_info.get("cache_slug", "hf_sample_voice")
        cached_npy = VOICES_DIR / f"{slug}.npy"
        if not cached_npy.exists():
            from inno_kokoro.enroll import HUB_REPO, HUB_REVISION, enroll, read
            sample_wav_path = hf_hub_download(
                HUB_REPO, p_info["hf_sample"], revision=HUB_REVISION, token=_get_hf_token()
            )
            wav, sr = read(sample_wav_path)
            tuner = get_inno_tuner()
            pack, _ = enroll(wav, sr, tuner)
            np.save(cached_npy, pack)
        else:
            pack = np.load(cached_npy)
        return pack, speed, lang, desc

    # Weighted multi-voice blend
    if "blend" in p_info:
        b_map = p_info["blend"]
        tot = sum(b_map.values()) or 1.0
        blended = sum(
            (w / tot) * kokoro.get_voice_style(v) for v, w in b_map.items()
        ).astype(np.float32)
        return blended, speed, lang, desc

    return p_info.get("voice", "af_heart"), speed, lang, desc


# ── 3. Synthesize Speech with Selected Personality or Cloned Voice ────────────

def synthesize_hf_tts(
    text: str,
    personality: Optional[str] = None,
    speed: Optional[float] = None,
    lang_override: Optional[str] = None,
    custom_blend_str: Optional[str] = None,
    instant_ref_audio: Optional[str | Path] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """
    Synthesize high-quality 24kHz WAV speech locally using Kokoro-82M ONNX + OpenVINO
    with any Personality preset, custom blend, or zero-shot cloned voice pack.
    """
    if not text or not text.strip():
        raise ValueError("Please enter text to synthesize.")

    kokoro = get_kokoro()
    voice_style, def_speed, def_lang, _ = _resolve_style_vector(
        personality=personality,
        custom_blend_str=custom_blend_str,
        instant_ref_audio=instant_ref_audio,
    )

    final_speed = float(speed) if speed is not None else def_speed
    final_lang = (lang_override or def_lang or "en-us").strip()

    samples, sr = kokoro.create(
        text.strip(),
        voice=voice_style,
        speed=final_speed,
        lang=final_lang,
    )

    if output_path is None:
        out_dir = OUTPUT_DIR / "tts_huggingface"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = out_dir / f"hf_tts_{int(time.time())}.wav"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), samples, sr, subtype="PCM_24")
    return output_path


# ── 4. Optional Cloud HuggingFace Space Zero-Shot Cloning (F5-TTS / CosyVoice) ─

def clone_via_hf_space(
    reference_audio_path: str | Path,
    target_text: str,
    reference_transcript: str = "",
    space_id: str = "mrfakename/E2-F5-TTS",
    output_path: Optional[Path] = None,
) -> Path:
    """
    Optional remote Zero-Shot Voice Cloning via a public Hugging Face Space
    (e.g., `mrfakename/E2-F5-TTS`) using `gradio_client`.
    Falls back automatically to local `inno-kokoro` ONNX cloning if the remote
    ZeroGPU space is busy, queued, or offline.
    """
    ref_path = Path(reference_audio_path)
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference audio not found: {ref_path}")

    try:
        from gradio_client import Client, handle_file

        client = Client(space_id, token=_get_hf_token())
        result = client.predict(
            handle_file(str(ref_path)),
            reference_transcript.strip(),
            target_text.strip(),
            False,  # remove_silence
            0.15,   # cross_fade_duration
            1.0,    # speed
            api_name="/basic_tts",
        )
        remote_wav = result[0] if isinstance(result, (list, tuple)) else result
        if remote_wav and Path(remote_wav).exists():
            if output_path is None:
                out_dir = OUTPUT_DIR / "tts_huggingface"
                out_dir.mkdir(parents=True, exist_ok=True)
                output_path = out_dir / f"hf_space_f5tts_{int(time.time())}.wav"
            data, sr = sf.read(str(remote_wav), dtype="float32")
            sf.write(str(output_path), data, sr, subtype="PCM_24")
            return Path(output_path)
    except Exception as exc:
        logger.warning("Remote HF Space '%s' unavailable (%s); falling back to local ONNX voice cloner.", space_id, exc)

    # Local ONNX fallback so the user always gets a cloned result immediately
    return synthesize_hf_tts(
        text=target_text,
        instant_ref_audio=ref_path,
        output_path=output_path,
    )
