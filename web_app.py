#!/usr/bin/env python3
"""
AudioToolkit Browser Studio (Gradio)
────────────────────────────────────
Unified web application for:
  1. 🎙️ OpenVINO Stem Separator & Vocal Isolator (HTDemucs / RoFormer + BPM/Key/Chord analysis)
  2. 🧬 HuggingFace Voice Cloning & Personality TTS Studio (Kokoro-82M ONNX + inno-kokoro Zero-Shot Cloner + F5-TTS Space Bridge)
  3. ✨ Google Gemini Audio Engine (Gemini 3.8 Flash TTS, Voice Design, Voice Replication, Gemini 3.5 Transcribe, Lyria 3.5 Music Gen)
  4. ⚡ OpenVINO Runtime & Device Status
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import gradio as gr

from config import GEMINI_API_KEY, OUTPUT_DIR, OV_DEVICE
from modules.analyzer import analyze
from modules.downloader import download_youtube
from modules.google_audio import (
    GOOGLE_PERSONALITY_PRESETS,
    GOOGLE_STUDIO_VOICES,
    google_design_voice,
    google_generate_music,
    google_replicate_voice,
    google_transcribe_or_understand,
    google_tts_synthesize,
    load_saved_google_voices,
)
from modules.hf_voice_cloner import (
    HF_PERSONALITIES,
    clone_via_hf_space,
    clone_voice_local_onnx,
    get_all_personality_choices,
    list_raw_kokoro_voices,
    load_cloned_personalities,
    synthesize_hf_tts,
)
from modules.openvino_engine import get_openvino_info
from modules.separator import separate

MODE_MAP = {
    "Vocal / Acapella Isolation (2-Stem: Vocals + Instrumental)": "vocals",
    "Full Band (4-Stem: Vocals, Drums, Bass, Other)": "4stem",
    "Extended (6-Stem: +Guitar, +Piano)": "6stem",
}

ENGINE_MAP = {
    "OpenVINO Accelerated HTDemucs (Recommended)": "openvino",
    "HTDemucs ONNX (CPU / Auto)": "htdemucs",
    "BS-RoFormer Studio Vocals (Highest Vocal SDR)": "roformer",
}


# ── Tab 1: Stem Separation Handler ────────────────────────────────────────────

def run_separation_ui(
    audio_file: Optional[str],
    youtube_url: str,
    mode_label: str,
    engine_label: str,
    ov_device: str,
    ov_hint: str,
    output_format: str,
    run_analysis: bool,
    progress=gr.Progress(),
):
    t0 = time.time()
    mode = MODE_MAP[mode_label]
    engine = ENGINE_MAP[engine_label]

    def _cb(pct: int, msg: str):
        progress(pct / 100.0, desc=msg)

    if audio_file:
        src_path = Path(audio_file)
    elif youtube_url and youtube_url.strip():
        progress(0.05, desc="Downloading audio from URL …")
        src_path = download_youtube(youtube_url.strip(), output_dir=OUTPUT_DIR / "_downloads", progress_cb=_cb)
    else:
        raise gr.Error("Please upload an audio track or paste a YouTube URL first.")

    out_dir = OUTPUT_DIR / f"{src_path.stem}_{mode}"
    stems = separate(
        audio_path=src_path,
        engine=engine,
        mode=mode,
        ov_device=ov_device,
        ov_hint=ov_hint,
        output_format=output_format,
        output_dir=out_dir,
        create_zip=True,
        progress_cb=_cb,
    )

    zip_path = str(stems.pop("_zip")) if "_zip" in stems else None

    analysis_md = "_Audio analysis skipped._"
    if run_analysis:
        progress(0.95, desc="Running BPM / Key / Chord analysis …")
        try:
            meta = analyze(src_path, output_dir=out_dir, save_json=True)
            chords_preview = ", ".join(c["chord"] for c in meta.get("chords", [])[:12]) or "N/A"
            analysis_md = (
                f"**Track:** `{src_path.name}`  \n"
                f"**BPM:** `{meta.get('bpm', 0):.1f}` · "
                f"**Key:** `{meta.get('key', 'N/A')}` · "
                f"**Time Signature:** `{meta.get('time_signature', 'N/A')}` · "
                f"**Duration:** `{meta.get('duration_sec', 0):.1f}s`  \n"
                f"**Opening Chords:** `{chords_preview}`"
            )
        except Exception as exc:
            analysis_md = f"_Analysis error: {exc}_"

    elapsed = time.time() - t0
    status = (
        f"### ✅ Separation Complete in {elapsed:.1f}s\n"
        f"- **Engine:** `{engine}` | **Mode:** `{mode}` | **OpenVINO Device:** `{ov_device}` (`{ov_hint}`)\n"
        f"- **Output Folder:** `{out_dir}`\n"
        f"- 💡 *Tip: Click **Send Isolated Vocals to Voice Cloner** below to clone this singer's voice!*\n\n"
        f"{analysis_md}"
    )

    def _stem_val(key: str):
        p = stems.get(key)
        return str(p) if p and Path(p).exists() else None

    return (
        status,
        _stem_val("vocals"),
        _stem_val("instrumental"),
        _stem_val("drums"),
        _stem_val("bass"),
        _stem_val("other"),
        _stem_val("guitar"),
        _stem_val("piano"),
        zip_path,
    )


# ── Tab 2: HuggingFace Voice Cloning & Personality TTS Handlers ───────────────

def get_personality_description_md(personality_label: str) -> str:
    if not personality_label:
        return ""
    if personality_label.startswith("🧬 [Cloned] "):
        c_name = personality_label.replace("🧬 [Cloned] ", "", 1).strip()
        reg = load_cloned_personalities()
        info = reg.get(c_name, {})
        blend_str = ", ".join(f"`{k}` ({v:.0%})" for k, v in info.get("prosody_blend", {}).items())
        return (
            f"**🧬 Cloned Voice Personality:** `{c_name}`  \n"
            f"- **Reference Pitch (F0):** `{info.get('f0_semitones', 'N/A')} semitones` · "
            f"**Language:** `{info.get('lang', 'en-us')}`  \n"
            f"- **Closest Prosody Match:** {blend_str or 'Custom Embedding'}  \n"
            f"- **Source Clip:** `{Path(info.get('source_audio', '')).name}`"
        )
    info = HF_PERSONALITIES.get(personality_label, {})
    desc = info.get("description", "Custom voice persona.")
    lang = info.get("lang", "en-us")
    spd = info.get("speed", 1.0)
    return f"**🎭 Personality Profile:** {desc} *(Default Lang: `{lang}`, Speed: `{spd}x`)*"


def run_hf_personality_tts_ui(
    text: str,
    personality_label: str,
    tts_backend: str,
    speed: float,
    lang_code: str,
    custom_blend: str,
    instant_ref_audio: Optional[str],
    ref_transcript: str,
    progress=gr.Progress(),
):
    if not text or not text.strip():
        raise gr.Error("Please enter some text to speak.")

    t0 = time.time()
    progress(0.15, desc="Synthesizing voice with selected personality …")
    lang_val = None if lang_code == "Auto (Match Personality)" else lang_code

    try:
        if tts_backend.startswith("Cloud HuggingFace Space"):
            if not instant_ref_audio:
                raise gr.Error("Please upload or record a Reference Audio clip below to use Cloud F5-TTS Zero-Shot Cloning.")
            progress(0.25, desc="Connecting to HuggingFace F5-TTS ZeroGPU Space …")
            wav_path = clone_via_hf_space(
                reference_audio_path=instant_ref_audio,
                target_text=text,
                reference_transcript=ref_transcript or "",
            )
            backend_used = "HuggingFace Space (`F5-TTS` / Local Fallback)"
        else:
            wav_path = synthesize_hf_tts(
                text=text,
                personality=personality_label,
                speed=speed,
                lang_override=lang_val,
                custom_blend_str=custom_blend if (custom_blend and custom_blend.strip()) else None,
                instant_ref_audio=instant_ref_audio if (instant_ref_audio and str(instant_ref_audio).strip()) else None,
            )
            backend_used = "Local HuggingFace `Kokoro-82M-v1.0-ONNX` + `inno-kokoro`"
    except Exception as exc:
        raise gr.Error(f"TTS Synthesis failed: {exc}")

    elapsed = time.time() - t0
    active_persona = (
        f"Instant Clone (`{Path(instant_ref_audio).name}`)"
        if instant_ref_audio
        else (f"Custom Blend (`{custom_blend}`)" if (custom_blend and custom_blend.strip()) else f"`{personality_label}`")
    )
    status = (
        f"### ✅ Speech Synthesized in {elapsed:.2f}s\n"
        f"- **Active Persona:** {active_persona}\n"
        f"- **Backend:** {backend_used}\n"
        f"- **Saved WAV:** `{wav_path}`"
    )
    return str(wav_path), status


def run_hf_voice_enroll_ui(
    ref_audio: Optional[str],
    voice_name: str,
    lang_code: str,
    preview_text: str,
    progress=gr.Progress(),
):
    if not ref_audio:
        raise gr.Error("Please upload or record a 3–30 second reference voice clip (or send isolated vocals from Tab 1).")
    if not voice_name or not voice_name.strip():
        raise gr.Error("Please give your cloned voice personality a name (e.g. 'Lead Singer', 'CyberNarrator').")

    t0 = time.time()
    progress(0.2, desc="Extracting speaker embedding & prosody via HuggingFace inno-kokoro ONNX …")
    try:
        label, npy_path, preview_wav, meta = clone_voice_local_onnx(
            reference_audio_path=ref_audio,
            voice_name=voice_name.strip(),
            lang=lang_code,
            preview_text=preview_text,
        )
    except Exception as exc:
        raise gr.Error(f"Voice cloning failed: {exc}")

    elapsed = time.time() - t0
    blend_fmt = ", ".join(f"`{k}`: {v:.0%}" for k, v in meta.get("prosody_blend", {}).items())
    status = (
        f"### 🧬 Voice Cloned & Added to Personalities in {elapsed:.2f}s!\n"
        f"- **New Personality:** `{label}`\n"
        f"- **Style Pack Tensor:** `{npy_path}` (`510 × 1 × 256 float32`)\n"
        f"- **Measured Pitch (F0 Mean):** `{meta.get('f0_semitones')} semitones`\n"
        f"- **Prosody Predictor Blend:** {blend_fmt}\n\n"
        f"✅ **Selected automatically in the Personality Dropdown on the left!**"
    )
    updated_choices = get_all_personality_choices()
    return (
        gr.update(choices=updated_choices, value=label),
        str(preview_wav) if preview_wav else None,
        status,
        get_personality_description_md(label),
    )


# ── Tab 3: Google Gemini Audio Engine Handlers ────────────────────────────────

def get_google_voice_choices() -> list[str]:
    custom = load_saved_google_voices()
    custom_labels = [f"🌟 [Custom Google Voice] {name}" for name in sorted(custom.keys())]
    return ["Auto (Match Personality)"] + custom_labels + list(GOOGLE_STUDIO_VOICES.keys())


def _resolve_google_ui_voice(voice_choice: str) -> str:
    if not voice_choice or voice_choice == "Auto (Match Personality)":
        return "Auto (Match Personality)"
    if voice_choice.startswith("🌟 [Custom Google Voice] "):
        name = voice_choice.replace("🌟 [Custom Google Voice] ", "", 1).strip()
        return name
    return GOOGLE_STUDIO_VOICES.get(voice_choice, voice_choice)


def run_google_tts_ui(
    text: str,
    personality_preset: str,
    voice_choice: str,
    custom_style: str,
    tts_model: str,
    api_key: str,
    progress=gr.Progress(),
):
    if not text or not text.strip():
        raise gr.Error("Please enter text or dialogue to synthesize with Google Gemini TTS.")
    t0 = time.time()
    progress(0.2, desc=f"Calling Google {tts_model} Interactions API …")
    try:
        resolved_voice = _resolve_google_ui_voice(voice_choice)
        preset = None if personality_preset == "None (Use Custom Style / Raw Studio Voice)" else personality_preset
        wav_path = google_tts_synthesize(
            text=text,
            voice=resolved_voice,
            personality_preset=preset,
            custom_style=custom_style,
            model=tts_model,
            api_key=api_key,
        )
    except Exception as exc:
        raise gr.Error(str(exc))

    elapsed = time.time() - t0
    status = (
        f"### ✅ Google Gemini TTS Complete in {elapsed:.2f}s\n"
        f"- **Model:** `{tts_model}`\n"
        f"- **Personality:** `{personality_preset}` | **Voice:** `{voice_choice}`\n"
        f"- **Saved WAV:** `{wav_path}`"
    )
    return str(wav_path), status


def run_google_voice_design_ui(
    display_name: str,
    description: str,
    api_key: str,
    progress=gr.Progress(),
):
    progress(0.2, desc="Creating custom voice persona via Google Voice Design API …")
    try:
        voice_id, sample_path = google_design_voice(
            display_name=display_name,
            description=description,
            api_key=api_key,
        )
    except Exception as exc:
        raise gr.Error(str(exc))

    new_label = f"🌟 [Custom Google Voice] {display_name.strip()}"
    status = (
        f"### 🌟 Custom Voice Designed!\n"
        f"- **Name:** `{display_name.strip()}`\n"
        f"- **Google Voice ID:** `{voice_id}`\n"
        f"- **Description:** _{description.strip()}_\n"
        f"- Added to the **Google Studio Voice** dropdown!"
    )
    return (
        gr.update(choices=get_google_voice_choices(), value=new_label),
        str(sample_path) if sample_path else None,
        status,
    )


def run_google_voice_replicate_ui(
    display_name: str,
    source_audio: Optional[str],
    consent_audio: Optional[str],
    store_server: bool,
    api_key: str,
    progress=gr.Progress(),
):
    if not display_name or not display_name.strip():
        raise gr.Error("Please enter a display name for the replicated voice.")
    if not source_audio or not consent_audio:
        raise gr.Error("Google Voice Replication requires both a Reference Audio sample and a Consent Audio recording.")

    progress(0.2, desc="Cloning speaker via Google Voice Replication endpoint …")
    try:
        voice_id = google_replicate_voice(
            display_name=display_name,
            source_audio_path=source_audio,
            consent_audio_path=consent_audio,
            store=store_server,
            api_key=api_key,
        )
    except Exception as exc:
        raise gr.Error(str(exc))

    new_label = f"🌟 [Custom Google Voice] {display_name.strip()}"
    mode_str = "Stateful Project ID (`voice_...`)" if store_server else "Stateless Encrypted Key (`voicekey_...`)"
    status = (
        f"### ✅ Google Voice Replicated!\n"
        f"- **Name:** `{display_name.strip()}` ({mode_str})\n"
        f"- **Identifier:** `{voice_id[:36]}...`\n"
        f"- Added to the **Google Studio Voice** dropdown!"
    )
    return gr.update(choices=get_google_voice_choices(), value=new_label), status


def run_google_audio_intel_ui(
    audio_file: Optional[str],
    task_label: str,
    custom_prompt: str,
    api_key: str,
    progress=gr.Progress(),
):
    if not audio_file:
        raise gr.Error("Please upload an audio file to transcribe or analyze.")
    task = "transcribe" if "Transcribe" in task_label else "analyze"
    progress(0.2, desc=f"Uploading & running Google Gemini Audio ({task}) …")
    try:
        text_out = google_transcribe_or_understand(
            audio_path=audio_file,
            task=task,
            custom_prompt=custom_prompt,
            api_key=api_key,
        )
    except Exception as exc:
        raise gr.Error(str(exc))
    return text_out


def run_google_music_ui(
    prompt: str,
    model_choice: str,
    api_key: str,
    progress=gr.Progress(),
):
    progress(0.2, desc=f"Generating music track with Google {model_choice} …")
    try:
        audio_path, notes = google_generate_music(
            prompt=prompt,
            model=model_choice,
            api_key=api_key,
        )
    except Exception as exc:
        raise gr.Error(str(exc))
    md = f"### 🎵 Google Lyria Music Generated (`{audio_path.name}`)\n\n{notes}"
    return str(audio_path), md


def get_system_status_json() -> str:
    info = get_openvino_info()
    info["cloned_hf_voices"] = list(load_cloned_personalities().keys())
    info["custom_google_voices"] = list(load_saved_google_voices().keys())
    info["gemini_api_key_configured"] = bool(GEMINI_API_KEY)
    return json.dumps(info, indent=2)


# ── Build Gradio Studio UI ────────────────────────────────────────────────────

def build_demo() -> gr.Blocks:
    initial_personalities = get_all_personality_choices()
    default_personality = initial_personalities[0] if initial_personalities else None
    raw_kokoro_list = ", ".join(list_raw_kokoro_voices()[:20]) + " …"

    with gr.Blocks(title="OpenVINO & Google Audio Vocal Studio") as demo:
        gr.Markdown(
            "# 🎛️ OpenVINO, HuggingFace & Google Gemini Audio Studio\n"
            "**1. Isolate Vocals & Stems (OpenVINO)** · **2. Clone Voices & Speak as Personalities (HuggingFace ONNX)** · **3. Google Gemini 3.8 TTS, Voice Replication, Transcription & Lyria Music**"
        )

        with gr.Tabs() as main_tabs:
            # ══════════════════════════════════════════════════════════════════
            # TAB 1: OPENVINO STEM SEPARATOR & VOCAL ISOLATOR
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("🎙️ 1. OpenVINO Stem Separator & Vocal Isolator", id="tab_sep"):
                with gr.Row():
                    with gr.Column(scale=1):
                        audio_in = gr.Audio(label="Upload Audio Track", type="filepath")
                        url_in = gr.Textbox(label="Or Paste YouTube URL", placeholder="https://youtube.com/watch?v=...")
                        mode_in = gr.Dropdown(
                            label="Separation Preset",
                            choices=list(MODE_MAP.keys()),
                            value="Vocal / Acapella Isolation (2-Stem: Vocals + Instrumental)",
                        )
                        engine_in = gr.Dropdown(
                            label="Inference Engine",
                            choices=list(ENGINE_MAP.keys()),
                            value="OpenVINO Accelerated HTDemucs (Recommended)",
                        )
                        with gr.Row():
                            device_in = gr.Dropdown(label="OpenVINO Device", choices=["AUTO", "CPU", "GPU", "NPU"], value=OV_DEVICE)
                            hint_in = gr.Dropdown(label="Performance Hint", choices=["LATENCY", "THROUGHPUT"], value="LATENCY")
                            fmt_in = gr.Dropdown(label="Export Format", choices=["wav", "flac", "mp3"], value="wav")
                        analyze_in = gr.Checkbox(label="Run BPM, Musical Key & Chord Analysis (Bitwig-Ready)", value=True)
                        run_btn = gr.Button("🚀 Separate Stems", variant="primary", size="lg")

                    with gr.Column(scale=1):
                        status_out = gr.Markdown("_Upload a track and click **Separate Stems** to begin._")
                        vocals_out = gr.Audio(label="🎤 Vocals (Isolated Acapella)", type="filepath")
                        send_to_cloner_btn = gr.Button("🧬 Send Isolated Vocals to HuggingFace Voice Cloner →", variant="secondary")
                        inst_out = gr.Audio(label="🎹 Instrumental (2-Stem Backing)", type="filepath")
                        with gr.Row():
                            drums_out = gr.Audio(label="🥁 Drums", type="filepath")
                            bass_out = gr.Audio(label="🎸 Bass", type="filepath")
                        other_out = gr.Audio(label="🎼 Other / Synths", type="filepath")
                        with gr.Row():
                            guitar_out = gr.Audio(label="🎸 Guitar (6-Stem)", type="filepath")
                            piano_out = gr.Audio(label="🎹 Piano (6-Stem)", type="filepath")
                        zip_out = gr.File(label="📦 Download All Stems (.zip)")

                run_btn.click(
                    fn=run_separation_ui,
                    inputs=[audio_in, url_in, mode_in, engine_in, device_in, hint_in, fmt_in, analyze_in],
                    outputs=[
                        status_out,
                        vocals_out,
                        inst_out,
                        drums_out,
                        bass_out,
                        other_out,
                        guitar_out,
                        piano_out,
                        zip_out,
                    ],
                )

            # ══════════════════════════════════════════════════════════════════
            # TAB 2: HUGGINGFACE VOICE CLONING & PERSONALITY TTS STUDIO
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("🧬 2. HuggingFace Voice Cloning & Personality TTS", id="tab_hf"):
                gr.Markdown(
                    "### 🎭 Select a Vocal Personality or Clone Any Voice Locally (100% Open-Source HuggingFace ONNX)\n"
                    "Powered locally by **`Kokoro-82M-v1.0-ONNX`** and **`remsky/kokoro-inno-clone-tuner`** (zero-shot speaker embedding + prosody matching in ~1 second on CPU, no API key required), plus optional **`F5-TTS`** cloud cloning."
                )
                with gr.Row():
                    # Left Column: Synthesize Speech with Personality Selector
                    with gr.Column(scale=1):
                        gr.Markdown("#### 🗣️ Step A: Speak with Selected Personality")
                        hf_personality_dd = gr.Dropdown(
                            label="Select Personality / Cloned Voice",
                            choices=initial_personalities,
                            value=default_personality,
                        )
                        hf_persona_desc = gr.Markdown(
                            value=get_personality_description_md(default_personality) if default_personality else ""
                        )
                        hf_text_in = gr.Textbox(
                            label="Text to Speak",
                            lines=4,
                            value="Welcome back to the studio. Everything you hear right now is generated locally using open-source Hugging Face models.",
                            placeholder="Type whatever you want the selected personality or cloned voice to say...",
                        )
                        with gr.Row():
                            hf_speed_in = gr.Slider(
                                label="Speaking Speed", minimum=0.6, maximum=1.6, step=0.05, value=1.0
                            )
                            hf_lang_in = gr.Dropdown(
                                label="Language / Accent",
                                choices=["Auto (Match Personality)", "en-us", "en-gb", "fr-fr", "es", "it", "ja", "cmn"],
                                value="Auto (Match Personality)",
                            )
                        hf_backend_in = gr.Radio(
                            label="Synthesis Backend",
                            choices=[
                                "Local ONNX (`Kokoro-82M` + `inno-kokoro` — Fast, Offline)",
                                "Cloud HuggingFace Space (`F5-TTS` ZeroGPU Flow-Matching)",
                            ],
                            value="Local ONNX (`Kokoro-82M` + `inno-kokoro` — Fast, Offline)",
                        )
                        with gr.Accordion("⚗️ Advanced: Custom Multi-Voice Blend or One-Shot Reference Override", open=False):
                            gr.Markdown(
                                f"**Mix multiple raw Kokoro voices** using `voice:weight` syntax (e.g. `af_heart:0.65, bf_emma:0.35`).  \n"
                                f"*Available raw voices:* `{raw_kokoro_list}`"
                            )
                            hf_custom_blend_in = gr.Textbox(
                                label="Custom Voice Blend Formula (Optional)",
                                placeholder="e.g. am_onyx:0.7, bm_george:0.3",
                            )
                            hf_instant_ref_in = gr.Audio(
                                label="One-Shot Reference Audio Override (Optional — required for Cloud F5-TTS)",
                                type="filepath",
                            )
                            hf_ref_transcript_in = gr.Textbox(
                                label="Reference Audio Transcript (Optional — only used by Cloud F5-TTS)",
                                placeholder="Leave blank for automatic transcription...",
                            )

                        hf_speak_btn = gr.Button("🎙️ Generate Speech with Personality", variant="primary", size="lg")
                        hf_tts_audio_out = gr.Audio(label="🔊 Generated Personality Speech (24-bit WAV)", type="filepath")
                        hf_tts_status_out = gr.Markdown()

                    # Right Column: Zero-Shot Voice Cloning Studio
                    with gr.Column(scale=1):
                        gr.Markdown(
                            "#### 🧬 Step B: Clone a New Voice into Your Personality List\n"
                            "Upload or record **3 to 30 seconds** of clean speech or isolated singing vocals (you can even send `vocals.wav` directly from Tab 1!). "
                            "The HuggingFace `inno-kokoro` ONNX tuner extracts the speaker's timbre, spectral tilt, pitch (F0), and syllable cadence into a reusable `.npy` personality."
                        )
                        hf_clone_audio_in = gr.Audio(
                            label="Upload or Record Reference Voice to Clone (3–30s WAV/MP3/FLAC)",
                            type="filepath",
                        )
                        with gr.Row():
                            hf_clone_name_in = gr.Textbox(
                                label="New Personality Name",
                                placeholder="e.g. My Voice, Track Lead Singer, Cyberpunk Host",
                            )
                            hf_clone_lang_in = gr.Dropdown(
                                label="Base Language",
                                choices=["en-us", "en-gb", "fr-fr", "es", "it", "ja", "cmn"],
                                value="en-us",
                            )
                        hf_clone_preview_in = gr.Textbox(
                            label="Audition Preview Sentence",
                            value="Hello! I have been cloned into a custom voice personality ready for your music and audio projects.",
                        )
                        hf_clone_btn = gr.Button("🧬 Clone Voice & Save to Personalities", variant="secondary", size="lg")
                        hf_clone_preview_out = gr.Audio(label="🎧 Cloned Voice Audition Preview", type="filepath")
                        hf_clone_status_out = gr.Markdown("_Upload a reference clip and click **Clone Voice**._")

                hf_personality_dd.change(
                    fn=get_personality_description_md,
                    inputs=[hf_personality_dd],
                    outputs=[hf_persona_desc],
                )

                hf_speak_btn.click(
                    fn=run_hf_personality_tts_ui,
                    inputs=[
                        hf_text_in,
                        hf_personality_dd,
                        hf_backend_in,
                        hf_speed_in,
                        hf_lang_in,
                        hf_custom_blend_in,
                        hf_instant_ref_in,
                        hf_ref_transcript_in,
                    ],
                    outputs=[hf_tts_audio_out, hf_tts_status_out],
                )

                hf_clone_btn.click(
                    fn=run_hf_voice_enroll_ui,
                    inputs=[hf_clone_audio_in, hf_clone_name_in, hf_clone_lang_in, hf_clone_preview_in],
                    outputs=[hf_personality_dd, hf_clone_preview_out, hf_clone_status_out, hf_persona_desc],
                )

                # Wire Tab 1 "Send Isolated Vocals to Voice Cloner" button
                send_to_cloner_btn.click(
                    fn=lambda v_path: (v_path, "Isolated_Vocal_Clone", gr.Tabs(selected="tab_hf")),
                    inputs=[vocals_out],
                    outputs=[hf_clone_audio_in, hf_clone_name_in, main_tabs],
                )

            # ══════════════════════════════════════════════════════════════════
            # TAB 3: GOOGLE GEMINI AUDIO ENGINE
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("✨ 3. Google Gemini Audio Engine", id="tab_google"):
                gr.Markdown(
                    "### ✨ Google Gemini 3.8 Audio Engine (`google-genai` Interactions API)\n"
                    "Includes **Gemini 3.8 Flash TTS** (30 Studio Voices + Personality Style Annotations + Inline Vocal Tags like `<laugh>`, `<sigh>`, `<short pause>`), "
                    "**Voice Design** (text-to-voice persona creation), **Voice Replication** (reference + consent cloning), "
                    "**Gemini 3.5 Transcribe & Producer Analysis**, and **Lyria 3.5 Music Generation**."
                )
                google_api_key_in = gr.Textbox(
                    label="🔑 Google Gemini API Key (Optional if GEMINI_API_KEY is set in .env)",
                    type="password",
                    value=GEMINI_API_KEY,
                    placeholder="AIzaSy... (Get a free key at https://aistudio.google.com/apikey)",
                )

                with gr.Tabs():
                    # Sub-tab 3A: Gemini 3.8 TTS & Personality Studio
                    with gr.Tab("🗣️ Gemini 3.8 Expressive TTS & Personalities"):
                        with gr.Row():
                            with gr.Column(scale=1):
                                g_personality_in = gr.Dropdown(
                                    label="Select Personality Delivery Preset",
                                    choices=["None (Use Custom Style / Raw Studio Voice)"] + list(GOOGLE_PERSONALITY_PRESETS.keys()),
                                    value="🎙️ Late-Night Radio DJ (Smooth, Charismatic, Warm)",
                                )
                                g_voice_in = gr.Dropdown(
                                    label="Google Studio Voice (30 Voices + Custom Designed/Replicated Voices)",
                                    choices=get_google_voice_choices(),
                                    value="Auto (Match Personality)",
                                )
                                g_style_in = gr.Textbox(
                                    label="Additional Style / Director Notes (`speech_metadata` annotation)",
                                    placeholder="e.g. speak with a conspiratorial whisper, building excitement at the end",
                                )
                                g_model_in = gr.Dropdown(
                                    label="Gemini TTS Model",
                                    choices=["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"],
                                    value="gemini-3.8-flash-tts",
                                )
                                g_text_in = gr.Textbox(
                                    label="Script / Transcript (Supports inline tags: <short pause>, <laugh>, <sigh>, <breath>)",
                                    lines=4,
                                    value="You're locked into the midnight frequency. <short pause> Take a deep breath, <sigh> let the bassline roll in, and enjoy the ride.",
                                )
                                g_tts_btn = gr.Button("✨ Synthesize with Google Gemini 3.8 TTS", variant="primary", size="lg")

                            with gr.Column(scale=1):
                                g_tts_audio_out = gr.Audio(label="🔊 Google Gemini 3.8 TTS Output (WAV)", type="filepath")
                                g_tts_status_out = gr.Markdown("_Configure your personality and click **Synthesize**._")

                        g_tts_btn.click(
                            fn=run_google_tts_ui,
                            inputs=[g_text_in, g_personality_in, g_voice_in, g_style_in, g_model_in, google_api_key_in],
                            outputs=[g_tts_audio_out, g_tts_status_out],
                        )

                    # Sub-tab 3B: Google Voice Design & Voice Replication
                    with gr.Tab("🧬 Google Voice Design & Voice Replication"):
                        with gr.Row():
                            with gr.Column(scale=1):
                                gr.Markdown(
                                    "#### 🎨 1. Google Voice Design (`type='prompted'`)\n"
                                    "Create a brand-new persistent voice persona purely from a natural-language description (no audio recording needed)."
                                )
                                g_vd_name = gr.Textbox(label="Custom Voice Name", placeholder="e.g. Cyberpunk Ship AI")
                                g_vd_desc = gr.Textbox(
                                    label="Vocal Timbre, Age, Accent & Delivery Description",
                                    lines=3,
                                    placeholder="e.g. A warm, mature British male voice with a calm and measured cadence, ideal for sci-fi narration.",
                                )
                                g_vd_btn = gr.Button("🎨 Create Voice Persona from Description", variant="primary")
                                g_vd_sample_out = gr.Audio(label="🎧 Audition Sample Returned by Google", type="filepath")
                                g_vd_status_out = gr.Markdown()

                            with gr.Column(scale=1):
                                gr.Markdown(
                                    "#### 🎙️ 2. Google Voice Replication (`type='replicated'`)\n"
                                    "Clone a real speaker via Google's Voices API. Requires a 10–30s reference clip and a consent recording from the same speaker."
                                )
                                g_vr_name = gr.Textbox(label="Replicated Voice Name", placeholder="e.g. Studio Vocalist Clone")
                                g_vr_src = gr.Audio(label="Reference Speaker Audio (10–30s WAV)", type="filepath")
                                g_vr_consent = gr.Audio(
                                    label="Speaker Consent Audio ('I am the owner of this voice and I consent to Google using this voice...')",
                                    type="filepath",
                                )
                                g_vr_store = gr.Checkbox(
                                    label="Store persistently in Google Cloud project (uncheck for zero-retention encrypted client key)",
                                    value=True,
                                )
                                g_vr_btn = gr.Button("🧬 Replicate Voice with Google", variant="secondary")
                                g_vr_status_out = gr.Markdown()

                        g_vd_btn.click(
                            fn=run_google_voice_design_ui,
                            inputs=[g_vd_name, g_vd_desc, google_api_key_in],
                            outputs=[g_voice_in, g_vd_sample_out, g_vd_status_out],
                        )

                        g_vr_btn.click(
                            fn=run_google_voice_replicate_ui,
                            inputs=[g_vr_name, g_vr_src, g_vr_consent, g_vr_store, google_api_key_in],
                            outputs=[g_voice_in, g_vr_status_out],
                        )

                    # Sub-tab 3C: Gemini 3.5 Transcribe & Producer Audio Analysis
                    with gr.Tab("📝 Gemini 3.5 Transcribe & Producer Audio Intelligence"):
                        with gr.Row():
                            with gr.Column(scale=1):
                                g_intel_audio = gr.Audio(label="Upload Audio Track or Vocal Stem", type="filepath")
                                g_intel_task = gr.Radio(
                                    label="Google Audio Task",
                                    choices=[
                                        "Producer Analysis & Lyrics Breakdown (`gemini-3.8-flash`)",
                                        "Verbatim / Diarized Speech Transcription (`gemini-3.5-transcribe`)",
                                    ],
                                    value="Producer Analysis & Lyrics Breakdown (`gemini-3.8-flash`)",
                                )
                                g_intel_prompt = gr.Textbox(
                                    label="Custom Question or Prompt (Optional)",
                                    placeholder="Leave blank for full producer breakdown (lyrics, genre, instrumentation, arrangement, mix notes)...",
                                )
                                g_intel_btn = gr.Button("🔍 Analyze / Transcribe with Google Gemini", variant="primary")
                            with gr.Column(scale=1):
                                g_intel_out = gr.Markdown("_Results will appear here._")

                        g_intel_btn.click(
                            fn=run_google_audio_intel_ui,
                            inputs=[g_intel_audio, g_intel_task, g_intel_prompt, google_api_key_in],
                            outputs=[g_intel_out],
                        )

                    # Sub-tab 3D: Google Lyria 3.5 Music & Loop Generator
                    with gr.Tab("🎵 Google Lyria 3.5 Music & Loop Generator"):
                        with gr.Row():
                            with gr.Column(scale=1):
                                g_music_prompt = gr.Textbox(
                                    label="Music / Loop Prompt",
                                    lines=3,
                                    value="126 BPM deep melodic house instrumental loop with warm analog synth chords, crisp hi-hats, and a rolling sub-bassline.",
                                )
                                g_music_model = gr.Dropdown(
                                    label="Google Lyria Model",
                                    choices=["lyria-3-clip-preview", "lyria-3.5"],
                                    value="lyria-3-clip-preview",
                                )
                                g_music_btn = gr.Button("🎵 Generate Music with Google Lyria", variant="primary")
                            with gr.Column(scale=1):
                                g_music_audio_out = gr.Audio(label="🎧 Generated Lyria Track (44.1kHz Stereo)", type="filepath")
                                g_music_notes_out = gr.Markdown()

                        g_music_btn.click(
                            fn=run_google_music_ui,
                            inputs=[g_music_prompt, g_music_model, google_api_key_in],
                            outputs=[g_music_audio_out, g_music_notes_out],
                        )

            # ══════════════════════════════════════════════════════════════════
            # TAB 4: OPENVINO RUNTIME & DEVICE INFO
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("⚡ 4. OpenVINO & Studio Status", id="tab_status"):
                sys_json = gr.Code(value=get_system_status_json, language="json", label="OpenVINO & Voice Registry Status")
                refresh_btn = gr.Button("🔄 Refresh Status")
                refresh_btn.click(fn=get_system_status_json, outputs=sys_json)

    return demo


def launch(server_name: str = "127.0.0.1", server_port: int = 7860, share: bool = False):
    demo = build_demo()
    demo.launch(server_name=server_name, server_port=server_port, share=share, theme=gr.themes.Soft())


if __name__ == "__main__":
    launch()
