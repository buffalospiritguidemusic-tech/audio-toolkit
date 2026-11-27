"""
modules/google_audio.py
───────────────────────
Google Gemini Audio Engine (Interactions API v1beta, google-genai >= 2.25.0):

  1. Expressive Text-to-Speech (`gemini-3.8-flash-tts` / `gemini-3.8-flash-lite-tts`):
     • 30 Prebuilt Studio Voices (Kore, Puck, Charon, Fenrir, Aoede, Zephyr, Leda, Orus, etc.)
     • Curated Personality Styles via `speech_metadata` annotations + inline vocal tags
       (`<laugh>`, `<sigh>`, `<short pause>`, `<breath>`)
  2. Voice Design (`client.voices.create(type="prompted")`):
     • Generate persistent custom voice personas from a natural-language text description
  3. Voice Replication (`client.voices.create(type="replicated")`):
     • Clone a voice via Google's Voices endpoint using reference + consent audio
  4. Smart Audio Transcription (`gemini-3.5-transcribe`) & Audio Analysis (`gemini-3.8-flash`)
  5. Lyria Music & Loop Generation (`lyria-3-clip-preview` / `lyria-3.5`)
"""
from __future__ import annotations

import base64
import json
import logging
import mimetypes
import os
import time
from pathlib import Path
from typing import Optional

from config import (
    GEMINI_API_KEY,
    GEMINI_AUDIO_MODEL,
    GEMINI_MUSIC_MODEL,
    GEMINI_TRANSCRIBE_MODEL,
    GEMINI_TTS_MODEL,
    OUTPUT_DIR,
    VOICES_DIR,
)

logger = logging.getLogger(__name__)

GOOGLE_VOICES_REGISTRY = VOICES_DIR / "google_custom_voices.json"

# ── 30 Official Gemini 3.8 Studio Voices ──────────────────────────────────────
GOOGLE_STUDIO_VOICES: dict[str, str] = {
    "Kore — Firm, Confident Studio Female": "Kore",
    "Puck — Upbeat, Lively Storyteller Male": "Puck",
    "Charon — Calm, Deep Documentary Male": "Charon",
    "Fenrir — Excitable, Passionate Dynamic Male": "Fenrir",
    "Aoede — Breezy, Natural Conversational Female": "Aoede",
    "Zephyr — Bright, Clear Energetic Female": "Zephyr",
    "Leda — Youthful, Expressive Female": "Leda",
    "Orus — Firm, Measured Baritone Male": "Orus",
    "Achernar — Soft, Gentle Higher Voice": "Achernar",
    "Achird — Friendly, Warm Lower-Middle": "Achird",
    "Algenib — Gravelly, Cinematic Lower": "Algenib",
    "Algieba — Smooth, Rich Lower": "Algieba",
    "Alnilam — Firm, Authoritative Lower-Middle": "Alnilam",
    "Autonoe — Bright, Crisp Middle": "Autonoe",
    "Callirrhoe — Easy-going, Relaxed Middle": "Callirrhoe",
    "Despina — Smooth, Polished Middle": "Despina",
    "Enceladus — Breathy, Intimate Lower": "Enceladus",
    "Erinome — Clear, Articulate Middle": "Erinome",
    "Gacrux — Mature, Experienced Middle": "Gacrux",
    "Iapetus — Clear, Grounded Lower-Middle": "Iapetus",
    "Laomedeia — Upbeat, Spirited Higher": "Laomedeia",
    "Pulcherrima — Forward, Engaging Middle": "Pulcherrima",
    "Rasalgethi — Informative, Broadcast Middle": "Rasalgethi",
    "Sadachbia — Lively, Resonant Lower": "Sadachbia",
    "Sadaltager — Knowledgeable, Professorial Middle": "Sadaltager",
    "Schedar — Even, Balanced Lower-Middle": "Schedar",
    "Sulafat — Warm, Inviting Middle": "Sulafat",
    "Umbriel — Easy-going, Mellow Lower-Middle": "Umbriel",
    "Vindemiatrix — Gentle, Soothing Middle": "Vindemiatrix",
    "Zubenelgenubi — Casual, Everyday Lower-Middle": "Zubenelgenubi",
}

# ── Curated Personality Delivery Presets for Gemini TTS `speech_metadata` ─────
GOOGLE_PERSONALITY_PRESETS: dict[str, dict[str, str]] = {
    "🎙️ Late-Night Radio DJ (Smooth, Charismatic, Warm)": {
        "default_voice": "Algieba",
        "style": "smooth, charismatic late-night FM radio host with warm vocal resonance and relaxed pacing",
    },
    "🎬 Epic Movie Trailer Narrator (Deep, Dramatic, Cinematic)": {
        "default_voice": "Algenib",
        "style": "deep, gravelly cinematic movie trailer narrator with dramatic pauses and commanding intensity",
    },
    "🌍 British Nature Documentary Host (Calm, Wonder-filled, Measured)": {
        "default_voice": "Charon",
        "style": "calm, hushed, awe-inspired nature documentary narrator with measured cadence and articulate warmth",
    },
    "⚡ Hype Esports & Festival Announcer (Explosive, Energetic, Fast)": {
        "default_voice": "Fenrir",
        "style": "high-energy, electrified stadium announcer bursting with excitement and punchy emphasis",
    },
    "🧘 Zen Meditation & Lo-Fi Guide (Soft, Breathy, Serene)": {
        "default_voice": "Enceladus",
        "style": "soft, breathy, tranquil mindfulness guide speaking slowly and soothingly",
    },
    "🕵️ Noir Detective Monologue (Gritty, World-Weary, Cynical)": {
        "default_voice": "Orus",
        "style": "gritty, world-weary 1940s hardboiled detective speaking in a low, reflective monologue",
    },
    "🤖 Cyberpunk AI Assistant (Crisp, Futuristic, Poised)": {
        "default_voice": "Zephyr",
        "style": "crisp, hyper-intelligent futuristic AI ship computer with clean articulation and subtle warmth",
    },
    "🧙‍♂️ Arcane Fantasy Storyteller (Wise, Theatrical, Ancient)": {
        "default_voice": "Sadaltager",
        "style": "wise, theatrical fantasy chronicler telling an ancient legend by hearthfire",
    },
    "🎧 Co-Host Podcast Banter (Upbeat, Witty, Conversational)": {
        "default_voice": "Puck",
        "style": "upbeat, witty podcast host chatting naturally with infectious enthusiasm",
    },
    "📰 Breaking News Anchor (Authoritative, Crisp, Urgent)": {
        "default_voice": "Kore",
        "style": "authoritative, crisp prime-time broadcast news anchor delivering breaking headlines",
    },
}


def _resolve_api_key(api_key: Optional[str] = None) -> str:
    key = (api_key or GEMINI_API_KEY or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not key:
        raise ValueError(
            "GEMINI_API_KEY is not configured. Paste your key in the UI or add GEMINI_API_KEY=... to audio-toolkit/.env "
            "(get a key at https://aistudio.google.com/apikey)."
        )
    return key


def _get_client(api_key: Optional[str] = None):
    from google import genai
    key = _resolve_api_key(api_key)
    return genai.Client(api_key=key, http_options={"api_version": "v1beta"})


def load_saved_google_voices() -> dict[str, dict]:
    """Load saved custom Voice Design / Voice Replication IDs or keys from disk."""
    if not GOOGLE_VOICES_REGISTRY.exists():
        return {}
    try:
        with open(GOOGLE_VOICES_REGISTRY, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_google_voice_entry(name: str, entry: dict) -> None:
    voices = load_saved_google_voices()
    voices[name] = entry
    with open(GOOGLE_VOICES_REGISTRY, "w", encoding="utf-8") as f:
        json.dump(voices, f, indent=2)


# ── 1. Expressive Speech Generation (Gemini 3.8 TTS) ──────────────────────────

def google_tts_synthesize(
    text: str,
    voice: str = "Kore",
    personality_preset: Optional[str] = None,
    custom_style: Optional[str] = None,
    model: str = GEMINI_TTS_MODEL,
    api_key: Optional[str] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """
    Synthesize expressive speech using `gemini-3.8-flash-tts` or `gemini-3.8-flash-lite-tts`
    via the Interactions API (`client.interactions.create`).

    Supports:
      - Prebuilt 30 studio voices ("Kore", "Puck", "Charon", etc.)
      - Saved custom Voice Design / Replicated voices (`voice_...` or `voicekey_...`)
      - Personality delivery styles passed cleanly via `speech_metadata` annotations
    """
    if not text or not text.strip():
        raise ValueError("Please provide text to synthesize.")

    client = _get_client(api_key)

    # Resolve voice label -> actual voice ID / key
    resolved_voice = GOOGLE_STUDIO_VOICES.get(voice, voice)
    saved_custom = load_saved_google_voices()
    if resolved_voice in saved_custom:
        resolved_voice = saved_custom[resolved_voice].get("voice_id") or saved_custom[resolved_voice].get("voice_key") or resolved_voice

    # Build style string from personality preset + custom style instructions
    style_parts = []
    if personality_preset and personality_preset in GOOGLE_PERSONALITY_PRESETS:
        preset_info = GOOGLE_PERSONALITY_PRESETS[personality_preset]
        style_parts.append(preset_info["style"])
        if not voice or voice == "Auto (Match Personality)":
            resolved_voice = preset_info["default_voice"]
    if custom_style and custom_style.strip():
        style_parts.append(custom_style.strip())
    final_style = "; ".join(style_parts)

    text_content: dict = {
        "type": "text",
        "text": text.strip(),
    }
    if final_style:
        text_content["annotations"] = [
            {
                "type": "speech_metadata",
                "style": final_style,
            }
        ]

    interaction = client.interactions.create(
        model=model,
        input=[
            {
                "type": "user_input",
                "content": [text_content],
            }
        ],
        response_format={"type": "audio"},
        generation_config={
            "speech_config": [
                {"voice": resolved_voice},
            ],
        },
    )

    audio_out = interaction.output_audio
    if not audio_out or not getattr(audio_out, "data", None):
        raise RuntimeError("Gemini TTS interaction completed without returning audio data.")

    raw_bytes = base64.b64decode(audio_out.data) if isinstance(audio_out.data, str) else bytes(audio_out.data)

    if output_path is None:
        out_dir = OUTPUT_DIR / "tts_google"
        out_dir.mkdir(parents=True, exist_ok=True)
        slug = "".join(c if c.isalnum() else "_" for c in str(resolved_voice)[:20]).strip("_")
        output_path = out_dir / f"gemini_tts_{slug}_{int(time.time())}.wav"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(raw_bytes)

    return output_path


# ── 2. Google Voice Design (Create Persona from Natural Language Prompt) ──────

def google_design_voice(
    display_name: str,
    description: str,
    model: str = GEMINI_TTS_MODEL,
    store: bool = True,
    api_key: Optional[str] = None,
) -> tuple[str, Optional[Path]]:
    """
    Create a persistent custom voice persona from a natural language description
    using `client.voices.create(type="prompted")`.

    Returns (voice_identifier, audition_wav_path).
    """
    if not display_name or not display_name.strip():
        raise ValueError("Please provide a display name for the custom voice.")
    if not description or not description.strip():
        raise ValueError("Please provide a vocal description (age, accent, timbre, pacing).")

    client = _get_client(api_key)
    created = client.voices.create(
        store=store,
        voice={
            "model": model,
            "type": "prompted",
            "display_name": display_name.strip(),
            "description": description.strip(),
        },
    )

    voice_id = getattr(created, "id", None) or getattr(created, "key", None) or str(created)
    sample_path: Optional[Path] = None
    sample_audio = getattr(created, "sample_audio", None)
    if sample_audio:
        data = getattr(sample_audio, "data", sample_audio)
        if data:
            raw = base64.b64decode(data) if isinstance(data, str) else bytes(data)
            sample_path = VOICES_DIR / f"google_designed_{display_name.strip().replace(' ', '_')}.wav"
            with open(sample_path, "wb") as f:
                f.write(raw)

    _save_google_voice_entry(
        display_name.strip(),
        {
            "type": "prompted",
            "voice_id": voice_id,
            "description": description.strip(),
            "sample_path": str(sample_path) if sample_path else None,
            "created_at": int(time.time()),
        },
    )
    return voice_id, sample_path


# ── 3. Google Voice Replication (Clone Speaker from Reference + Consent Audio) ─

def google_replicate_voice(
    display_name: str,
    source_audio_path: str | Path,
    consent_audio_path: str | Path,
    model: str = GEMINI_TTS_MODEL,
    store: bool = True,
    api_key: Optional[str] = None,
) -> str:
    """
    Clone a speaker's voice via Google's `client.voices.create(type="replicated")` endpoint.
    Requires both a reference clip (`source_audio_path`) and a consent clip (`consent_audio_path`).
    """
    src_path = Path(source_audio_path)
    con_path = Path(consent_audio_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Reference audio not found: {src_path}")
    if not con_path.exists():
        raise FileNotFoundError(f"Consent audio not found: {con_path}")

    with open(src_path, "rb") as f:
        src_b64 = base64.b64encode(f.read()).decode("utf-8")
    with open(con_path, "rb") as f:
        con_b64 = base64.b64encode(f.read()).decode("utf-8")

    client = _get_client(api_key)
    replicated = client.voices.create(
        store=store,
        voice={
            "model": model,
            "type": "replicated",
            "display_name": display_name.strip(),
            "replicated": {
                "source_audio": {"mime_type": "audio/wav", "data": src_b64},
                "consent_audio": {"mime_type": "audio/wav", "data": con_b64},
            },
        },
    )

    voice_id = getattr(replicated, "id", None) or getattr(replicated, "key", None) or str(replicated)
    _save_google_voice_entry(
        display_name.strip(),
        {
            "type": "replicated",
            "voice_id": voice_id,
            "source_audio": str(src_path),
            "created_at": int(time.time()),
        },
    )
    return voice_id


# ── 4. Smart Audio Transcription & Multimodal Audio Understanding ─────────────

def google_transcribe_or_understand(
    audio_path: str | Path,
    task: str = "transcribe",
    custom_prompt: Optional[str] = None,
    api_key: Optional[str] = None,
) -> str:
    """
    Run Google's audio intelligence engine on any audio file:
      - task == "transcribe": Uses `gemini-3.5-transcribe` for high-accuracy ASR & diarization.
      - task == "analyze": Uses `gemini-3.8-flash` for producer notes, lyric extraction,
        instrumentation breakdown, mix feedback, or custom questions.
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    client = _get_client(api_key)
    mime_type, _ = mimetypes.guess_type(str(audio_path))
    mime_type = mime_type or "audio/wav"

    uploaded = client.files.upload(file=str(audio_path))

    if task == "transcribe" and not (custom_prompt and custom_prompt.strip()):
        interaction = client.interactions.create(
            model=GEMINI_TRANSCRIBE_MODEL,
            input=[
                {
                    "type": "audio",
                    "uri": uploaded.uri,
                    "mime_type": getattr(uploaded, "mime_type", None) or mime_type,
                }
            ],
        )
    else:
        prompt_text = (
            custom_prompt.strip()
            if (custom_prompt and custom_prompt.strip())
            else (
                "Analyze this audio track for a music producer. Provide:\n"
                "1. Full lyrics or spoken transcript (with timestamps if applicable)\n"
                "2. Genre, mood, vocal timbre, and instrumentation breakdown\n"
                "3. Arrangement structure and production/mixing characteristics."
            )
        )
        interaction = client.interactions.create(
            model=GEMINI_AUDIO_MODEL,
            input=[
                {"type": "text", "text": prompt_text},
                {
                    "type": "audio",
                    "uri": uploaded.uri,
                    "mime_type": getattr(uploaded, "mime_type", None) or mime_type,
                },
            ],
        )

    return interaction.output_text or "_No text returned by model._"


# ── 5. Lyria Music & Loop Generation ──────────────────────────────────────────

def google_generate_music(
    prompt: str,
    model: str = GEMINI_MUSIC_MODEL,
    api_key: Optional[str] = None,
    output_path: Optional[Path] = None,
) -> tuple[Path, str]:
    """
    Generate a 30s loop (`lyria-3-clip-preview`) or full track (`lyria-3.5`) from a text prompt
    using Google's Lyria models via the Interactions API.

    Returns (audio_file_path, structure_or_lyrics_notes).
    """
    if not prompt or not prompt.strip():
        raise ValueError("Please enter a music prompt describing genre, instruments, tempo, and mood.")

    client = _get_client(api_key)
    interaction = client.interactions.create(
        model=model,
        input=prompt.strip(),
    )

    audio_out = interaction.output_audio
    if not audio_out or not getattr(audio_out, "data", None):
        raise RuntimeError(f"Model '{model}' did not return an audio track.")

    raw_bytes = base64.b64decode(audio_out.data) if isinstance(audio_out.data, str) else bytes(audio_out.data)
    mime = getattr(audio_out, "mime_type", "audio/mp3") or "audio/mp3"
    ext = ".wav" if "wav" in mime else ".mp3"

    if output_path is None:
        out_dir = OUTPUT_DIR / "google_music"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = out_dir / f"lyria_{int(time.time())}{ext}"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(raw_bytes)

    notes = interaction.output_text or "Generated 44.1kHz stereo audio via Google Lyria."
    return output_path, notes
