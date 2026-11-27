#!/usr/bin/env python3
"""
AudioToolkit Browser Studio (Gradio)
────────────────────────────────────
Unified web application for:
  1. 🎙️ OpenVINO Stem Separator & Vocal Isolator (with Prominent BPM / Key / Camelot HUD + Live WebAudio Scope)
  2. 💎 Song DNA™ & Real-Time Spectrograph Lab (Flagship Premium Feature: 6-Axis Song DNA Radar, Harmonic & Melodic Contour, 4-Panel Spectrograph, Real-Time WebAudio Waterfall/Oscilloscope)
  3. 🧬 HuggingFace Voice Cloning & Personality TTS Studio (Kokoro-82M ONNX + inno-kokoro Zero-Shot Cloner)
  4. ✨ Google Gemini 3.8 Audio Engine (Gemini 3.8 Flash TTS, Voice Design, Voice Replication, Gemini 3.5 Transcribe, Lyria 3.5 Music)
  5. 🎛️ Dataset Curator & Genre-Crossover Style Remixer (e.g. RHCP Californication -> Tropical House)
  6. 📊 Artist Sonic Data Lab (Fleetwood Mac 'Rumours' 10-Feature Acoustic Engine + Custom Song Benchmark)
  7. 🎬 Audio-Reactive Video Visualizer Studio (Claude + Buffalo Spirit Guide Procedural Painted/Neon Skull & FFT Equalizer Video Generator)
  8. ⚡ OpenVINO Runtime & Studio Status
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import gradio as gr

from config import GEMINI_API_KEY, OUTPUT_DIR, OV_DEVICE
from modules.analyzer import analyze, format_prominent_bpm_key_banner
from modules.artist_data_lab import (
    NUMERIC_COLS,
    benchmark_custom_track_against_album,
    find_sonic_neighbours_and_correlation,
    get_album_kpi_summary_md,
    load_rumours_dataset,
    render_album_overview_and_quadrants,
)
from modules.dataset_builder import (
    TRAINING_PRESETS,
    build_music_dataset,
    list_curated_datasets,
)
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
from modules.spectral_scope import (
    get_realtime_webaudio_visualizer_html,
    get_realtime_webaudio_visualizer_js,
    render_song_dna_radar,
    render_spectrograph_suite,
)
from modules.style_remixer import (
    TARGET_GENRE_STYLES,
    build_crossover_prompt,
    generate_style_crossover,
    get_all_style_profile_choices,
)
from modules.video_visualizer import (
    DEFAULT_ARTIST,
    DEFAULT_TITLE,
    render_visualizer_frame_preview,
    render_visualizer_video,
)
from modules.daw_bridge import (
    LITE_MACRO_PRESETS,
    apply_lite_macro_rack_dsp,
    get_plugin_suite_status,
    install_daw_plugins,
    run_lite_quick_pipeline,
)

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


# ── Tab 1: Stem Separation Handler (with Prominent BPM/Key/DNA Banner) ────────

def run_separation_ui(
    audio_file: Optional[str],
    youtube_url: str,
    mode_label: str,
    engine_label: str,
    ov_device: str,
    ov_hint: str,
    output_format: str,
    run_analysis: bool,
    premium_dna: bool,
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

    banner_html = ""
    spec_img = None
    dna_img = None
    if run_analysis:
        progress(0.92, desc="Extracting Prominent BPM, Key, Harmonic/Melodic Contour & Song DNA™ …")
        try:
            meta = analyze(src_path, output_dir=out_dir, save_json=True)
            banner_html = format_prominent_bpm_key_banner(meta, is_premium=premium_dna)
            spec_img = str(render_spectrograph_suite(src_path, meta=meta, output_path=out_dir / "spectrograph.png"))
            dna_img = str(render_song_dna_radar(meta, output_path=out_dir / "song_dna_radar.png"))
        except Exception as exc:
            banner_html = f"<div style='color:#f87171;'>Analysis warning: {exc}</div>"

    elapsed = time.time() - t0
    status = (
        f"### ✅ Separation Complete in {elapsed:.1f}s\n"
        f"- **Engine:** `{engine}` | **Mode:** `{mode}` | **OpenVINO Device:** `{ov_device}` (`{ov_hint}`)\n"
        f"- **Output Folder:** `{out_dir}`"
    )

    def _stem_val(key: str):
        p = stems.get(key)
        return str(p) if p and Path(p).exists() else None

    return (
        banner_html,
        status,
        _stem_val("vocals"),
        _stem_val("instrumental"),
        _stem_val("drums"),
        _stem_val("bass"),
        _stem_val("other"),
        _stem_val("guitar"),
        _stem_val("piano"),
        spec_img,
        dna_img,
        zip_path,
    )


# ── Tab 2: Premium Song DNA™ & Spectrograph Lab Handler ───────────────────────

def run_song_dna_lab_ui(
    audio_file: Optional[str],
    youtube_url: str,
    max_spec_sec: float,
    premium_tier: bool,
    progress=gr.Progress(),
):
    if audio_file:
        src_path = Path(audio_file)
    elif youtube_url and youtube_url.strip():
        progress(0.1, desc="Downloading audio from URL …")
        src_path = download_youtube(youtube_url.strip(), output_dir=OUTPUT_DIR / "_downloads")
    else:
        raise gr.Error("Please upload an audio track or paste a YouTube URL to extract its Song DNA™.")

    progress(0.35, desc="Computing BPM, Key, Camelot, Roman Chords & Melodic Pitch Trajectory …")
    out_dir = OUTPUT_DIR / f"{src_path.stem}_dna"
    meta = analyze(src_path, output_dir=out_dir, save_json=True)
    banner_html = format_prominent_bpm_key_banner(meta, is_premium=premium_tier)

    progress(0.70, desc="Rendering 4-Panel Mel Spectrograph, Chromagram, HPSS & Euler Tonnetz …")
    spec_path = render_spectrograph_suite(src_path, meta=meta, max_duration_sec=float(max_spec_sec), output_path=out_dir / "spectrograph_suite.png")
    dna_path = render_song_dna_radar(meta, output_path=out_dir / "song_dna_radar.png")

    return (
        banner_html,
        str(dna_path),
        str(spec_path),
        json.dumps(meta, indent=2),
    )


# ── Tab 3: HuggingFace Voice Cloning & Personality TTS Handlers ───────────────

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


# ── Tab 4: Google Gemini Audio Engine Handlers ────────────────────────────────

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


# ── Tab 5: Dataset Curator & Genre-Crossover Style Remixer Handlers ───────────

def run_build_dataset_ui(
    dataset_name: str,
    uploaded_files: Optional[list[str]],
    local_folder: str,
    urls_text: str,
    artist_tag: str,
    genre_tags: str,
    preset_label: str,
    slicing_mode_label: str,
    bars_per_slice: int,
    fixed_seconds: float,
    overlap_ratio: float,
    stem_split_label: str,
    include_full_mix: bool,
    use_gemini_captions: bool,
    gemini_api_key: str,
    progress=gr.Progress(),
):
    if not dataset_name or not dataset_name.strip():
        raise gr.Error("Please give your dataset / style profile a name (e.g. 'RHCP_Californication').")

    urls = [line.strip() for line in (urls_text or "").splitlines() if line.strip()]
    if not uploaded_files and not (local_folder and local_folder.strip()) and not urls:
        raise gr.Error("Please upload audio files, specify a local folder path, or paste one or more URLs.")

    slicing_mode = "bars" if "Bar" in slicing_mode_label else "seconds"
    stem_mode_map = {
        "No Stem Split (Slice Full Mix Only — Fastest)": "none",
        "2-Stem (Vocals + Instrumental via OpenVINO)": "vocals",
        "4-Stem (Vocals, Drums, Bass, Other via OpenVINO)": "4stem",
        "6-Stem (+Guitar, +Piano via OpenVINO)": "6stem",
    }
    sep_mode = stem_mode_map.get(stem_split_label, "none")

    def _cb(pct: int, msg: str):
        progress(pct / 100.0, desc=msg)

    try:
        profile = build_music_dataset(
            dataset_name=dataset_name.strip(),
            audio_files=uploaded_files or [],
            folder_path=local_folder.strip() if local_folder else None,
            urls=urls,
            artist_or_style_tag=artist_tag.strip() or dataset_name.strip(),
            genre_tags=genre_tags.strip(),
            preset_label=preset_label,
            slicing_mode=slicing_mode,
            bars_per_slice=int(bars_per_slice),
            fixed_seconds=float(fixed_seconds),
            overlap_ratio=float(overlap_ratio),
            include_full_mix=include_full_mix,
            separate_stems_mode=sep_mode,
            normalize_audio=True,
            skip_silence=True,
            use_gemini_captions=use_gemini_captions,
            gemini_api_key=gemini_api_key,
            create_zip=True,
            progress_cb=_cb,
        )
    except Exception as exc:
        raise gr.Error(f"Dataset curation failed: {exc}")

    ds_dir = Path(profile["dataset_dir"])
    sample_wavs = sorted((ds_dir / "slices").rglob("*.wav"))
    first_slice = str(sample_wavs[0]) if sample_wavs else None
    zip_file = profile.get("zip_path")

    status = (
        f"### ✅ Training Dataset & Musical DNA Profile Created!\n"
        f"- **Dataset Folder:** `{profile['dataset_dir']}`\n"
        f"- **Training Manifest:** `{profile['metadata_jsonl']}`\n"
        f"- **Total Slices Created:** `{profile['num_total_slices']}` across `{profile['num_source_tracks']}` source song(s)\n"
        f"- **Extracted Musical DNA:** Median `{profile['median_bpm']} BPM` (Range `{profile['bpm_range'][0]}–{profile['bpm_range'][1]} BPM`) · "
        f"**Dominant Keys:** `{', '.join(profile['dominant_keys'])}` · **Signature Chords:** `{', '.join(profile['signature_chords'][:6])}`\n\n"
        f"✅ **Automatically added to the Genre-Crossover Source Style Profile dropdown on the right!**"
    )

    updated_profiles = get_all_style_profile_choices()
    selected_profile = updated_profiles[0] if updated_profiles else None
    return (
        status,
        first_slice,
        zip_file,
        gr.update(choices=updated_profiles, value=selected_profile),
    )


def preview_crossover_prompt_ui(
    source_profile_label: str,
    target_genre_label: str,
    custom_focus: str,
    target_bpm: float,
) -> str:
    bpm_override = target_bpm if target_bpm and target_bpm > 0 else None
    prompt, _ = build_crossover_prompt(
        source_profile_label=source_profile_label,
        target_genre_label=target_genre_label,
        custom_song_focus=custom_focus,
        target_bpm_override=bpm_override,
    )
    return prompt


def run_style_crossover_ui(
    source_profile_label: str,
    target_genre_label: str,
    backend_label: str,
    ref_audio_path: Optional[str],
    custom_focus: str,
    target_bpm: float,
    max_dur: float,
    gemini_api_key: str,
    progress=gr.Progress(),
):
    backend_map = {
        "Local OpenVINO Stem-Guided Genre Transformation (Re-Grooves & Time-Stretches Song/Dataset Stems — Works Offline!)": "local_stem_remix",
        "Google Lyria 3.5 Generative Music Engine (Generates New Track from Fused Musical DNA Prompt)": "google_lyria",
        "Auto (Use Local Stem Remix if Track/Dataset Provided, else Google Lyria)": "hybrid_auto",
    }
    backend = backend_map.get(backend_label, "hybrid_auto")
    bpm_override = target_bpm if target_bpm and target_bpm > 0 else None

    def _cb(pct: int, msg: str):
        progress(pct / 100.0, desc=msg)

    try:
        out_wav, report_md, meta = generate_style_crossover(
            source_profile_label=source_profile_label,
            target_genre_label=target_genre_label,
            generation_backend=backend,
            reference_track_path=ref_audio_path,
            custom_song_focus=custom_focus,
            target_bpm_override=bpm_override,
            max_duration_sec=float(max_dur),
            gemini_api_key=gemini_api_key,
            progress_cb=_cb,
        )
    except Exception as exc:
        raise gr.Error(str(exc))

    return str(out_wav), report_md, meta.get("fused_prompt", "")


# ── Tab 6: Artist Sonic Data Lab (Fleetwood Mac Rumours) Handlers ─────────────

def run_artist_lab_explore_ui(
    x_feat: str,
    y_feat: str,
    seed_track: str,
    k_val: int,
):
    p_heat, p_quad = render_album_overview_and_quadrants(x_feat=x_feat, y_feat=y_feat)
    neighbours_df, p_knn, p_corr = find_sonic_neighbours_and_correlation(seed_track=seed_track, k=int(k_val))
    return str(p_heat), str(p_quad), neighbours_df, str(p_knn), str(p_corr)


def run_artist_lab_custom_benchmark_ui(
    audio_file: Optional[str],
    youtube_url: str,
    progress=gr.Progress(),
):
    if audio_file:
        src_path = Path(audio_file)
    elif youtube_url and youtube_url.strip():
        progress(0.15, desc="Downloading track from URL …")
        src_path = download_youtube(youtube_url.strip(), output_dir=OUTPUT_DIR / "_downloads")
    else:
        raise gr.Error("Please upload an audio file or paste a YouTube URL to benchmark against Fleetwood Mac's 'Rumours'.")

    progress(0.5, desc="Extracting 10-D Acoustic Vector & running k-NN similarity against 'Rumours' …")
    summary_md, matches_df, cmp_png = benchmark_custom_track_against_album(src_path)
    return summary_md, matches_df, str(cmp_png)


# ── Tab 7: Claude + Buffalo Spirit Guide Video Visualizer Handlers ────────────

def run_visualizer_preview_ui(
    audio_file: Optional[str],
    art_label: str,
    preview_sec: float,
    res_choice: str,
    bpm_val: float,
    title_str: str,
    artist_str: str,
    profile_choice: str,
    show_spec: bool,
):
    art_map = {
        "Painted Southwestern Buffalo Skull + Medicine Wheel (`skull2.py`)": "painted",
        "Neon Ornamental Carved Skull + Rotating Mandala (`skull.py`)": "neon",
        "Shaggy Neon Buffalo Head + Mandala (`head.py`)": "shaggy_neon",
    }
    art = art_map.get(art_label, "painted")
    png_path = render_visualizer_frame_preview(
        audio_path=audio_file,
        preview_time_sec=float(preview_sec),
        art_style=art,
        resolution=res_choice,
        bpm=float(bpm_val) if bpm_val > 0 else 124.0,
        title=title_str,
        artist=artist_str,
        profile_mode=profile_choice,
        show_spectrum_bars=show_spec,
    )
    return str(png_path)


def run_visualizer_video_ui(
    audio_file: Optional[str],
    art_label: str,
    start_sec: float,
    dur_sec: float,
    res_choice: str,
    fps_val: int,
    bpm_val: float,
    title_str: str,
    artist_str: str,
    profile_choice: str,
    show_spec: bool,
    progress=gr.Progress(),
):
    if not audio_file:
        raise gr.Error("Please upload an audio track (or select one of your TBY / Remix bounces) to render a visualizer video.")
    art_map = {
        "Painted Southwestern Buffalo Skull + Medicine Wheel (`skull2.py`)": "painted",
        "Neon Ornamental Carved Skull + Rotating Mandala (`skull.py`)": "neon",
        "Shaggy Neon Buffalo Head + Mandala (`head.py`)": "shaggy_neon",
    }
    art = art_map.get(art_label, "painted")

    def _cb(pct: int, msg: str):
        progress(pct / 100.0, desc=msg)

    mp4_path, png_path = render_visualizer_video(
        audio_path=audio_file,
        art_style=art,
        start_sec=float(start_sec),
        duration_sec=float(dur_sec),
        resolution=res_choice,
        fps=int(fps_val),
        bpm=float(bpm_val) if bpm_val > 0 else None,
        title=title_str,
        artist=artist_str,
        profile_mode=profile_choice,
        show_spectrum_bars=show_spec,
        progress_cb=_cb,
    )
    status = (
        f"### 🎬 Audio-Reactive Visualizer Video Rendered!\n"
        f"- **Video File (H.264 + 320k AAC):** `{mp4_path}`\n"
        f"- **Art Style:** `{art}` · **Resolution:** `{res_choice}` @ `{fps_val} fps` · **Duration:** `{dur_sec}s`"
    )
    return str(mp4_path), str(png_path), status


def get_system_status_json() -> str:
    info = get_openvino_info()
    info["cloned_hf_voices"] = list(load_cloned_personalities().keys())
    info["custom_google_voices"] = list(load_saved_google_voices().keys())
    info["curated_music_datasets"] = list(list_curated_datasets().keys())
    info["gemini_api_key_configured"] = bool(GEMINI_API_KEY)
    info["daw_plugin_suite"] = get_plugin_suite_status()
    return json.dumps(info, indent=2)


# ── Tab 8 & 9: Lite Edition 8-Macro Rack & Multi-DAW Plugin Suite Handlers ────

def load_lite_macro_preset_ui(preset_name: str):
    p = LITE_MACRO_PRESETS.get(preset_name, LITE_MACRO_PRESETS["Balanced Studio Default"])
    m = p["macros"]
    desc = f"**🎛️ Active Macro Preset:** `{preset_name}` — _{p['description']}_"
    return (
        m["vocal_focus"],
        m["inst_width"],
        m["drum_punch"],
        m["bass_weight"],
        m["dna_tilt"],
        m["crossover_pump"],
        m["voice_warmth"],
        m["master_gain"],
        desc,
    )


def run_lite_edition_pipeline_ui(
    audio_file: Optional[str],
    preset_name: str,
    m1_vocal: float,
    m2_width: float,
    m3_punch: float,
    m4_bass: float,
    m5_tilt: float,
    m6_pump: float,
    m7_warmth: float,
    m8_gain: float,
    split_2stem: bool,
    progress=gr.Progress(),
):
    if not audio_file:
        raise gr.Error("Please upload an audio track to process through the Lite 8-Macro Rack.")

    progress(0.15, desc="Analyzing Prominent BPM, Key, Camelot & Song DNA™ …")
    res = run_lite_quick_pipeline(
        audio_path=audio_file,
        preset_name=preset_name,
        vocal_focus=float(m1_vocal),
        inst_width=float(m2_width),
        drum_punch=float(m3_punch),
        bass_weight=float(m4_bass),
        dna_tilt=float(m5_tilt),
        crossover_pump=float(m6_pump),
        voice_warmth=float(m7_warmth),
        master_gain=float(m8_gain),
        isolate_vocals_2stem=bool(split_2stem),
    )
    meta = res["analysis"]
    banner_html = format_prominent_bpm_key_banner(meta, is_premium=True)
    rm = res["rack_metrics"]
    report_md = (
        f"### ⚡ Lite Edition 8-Macro DSP Rack Complete\n"
        f"- **Preset:** `{preset_name}` · **Peak:** `{rm['peak_dbfs']} dBFS` · **RMS:** `{rm['rms_dbfs']} dBFS` (`{rm['delta_rms_db']:+.2f} dB` delta)\n"
        f"- **Macro 1 (Vocal Focus):** `{m1_vocal:.0f}%` · **Macro 2 (Inst Width):** `{m2_width:.0f}%` · **Macro 3 (Drum Punch):** `{m3_punch:.0f}%` · **Macro 4 (Bass Weight):** `{m4_bass:.0f}%`\n"
        f"- **Macro 5 (DNA Tilt):** `{m5_tilt:.0f}%` · **Macro 6 (Sidechain Pump):** `{m6_pump:.0f}%` · **Macro 7 (Voice Warmth):** `{m7_warmth:.0f}%` · **Macro 8 (Master Gain):** `{m8_gain:.0f}%`\n"
        f"- **Output File:** `{res['processed_master']}`"
    )
    return (
        banner_html,
        res["processed_master"],
        res.get("vocals_stem"),
        res.get("instrumental_stem"),
        report_md,
    )


def format_plugin_status_markdown(st: dict) -> str:
    lines = [
        "### 🔌 Multi-DAW Plugin Suite Readiness Matrix",
        "| Status | Format | Plugin / Target | Installed Path | Size | DAW Activation |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in st.get("plugins", []):
        badge = "✅ **Ready**" if r["installed"] else "⚠️ **Not Installed**"
        lines.append(
            f"| {badge} | `{r['format']}` | **{r['plugin']}** | `{r['path']}` | `{r['size']}` | {r['daw_instructions']} |"
        )
    return "\n".join(lines)


def run_install_daw_plugins_ui(progress=gr.Progress()):
    progress(0.2, desc="Compiling 64-bit CLAP & VST3 binaries (Full & Lite) + Installing Bitwig / Ableton / Logic / Pro Tools targets …")
    install_res = install_daw_plugins(compile_first=True)
    st = get_plugin_suite_status()
    md = format_plugin_status_markdown(st)
    summary = (
        f"### ✅ Installed {install_res['installed_count']} DAW Plugin Targets & Created Multi-DAW Bundle (`{install_res['zip_size_kb']} KB`)\n\n"
        + md
    )
    return summary, install_res.get("zip_bundle")


# ── Build Gradio Studio UI ────────────────────────────────────────────────────

def build_demo() -> gr.Blocks:
    initial_personalities = get_all_personality_choices()
    default_personality = initial_personalities[0] if initial_personalities else None
    raw_kokoro_list = ", ".join(list_raw_kokoro_voices()[:20]) + " …"
    initial_style_profiles = get_all_style_profile_choices()
    rumours_df, _, _ = load_rumours_dataset()
    rumours_tracks = rumours_df["Track"].unique().tolist()

    with gr.Blocks(title="OpenVINO, Song DNA™, HuggingFace & Google Gemini Audio Studio") as demo:
        gr.Markdown(
            "# 🎛️ OpenVINO, Song DNA™, HuggingFace & Google Gemini Audio Studio\n"
            "**1. Stem Separator (Prominent BPM/Key HUD)** · **2. 💎 Song DNA™ & Live Spectrograph Lab** · **3. 🧬 HuggingFace Voice Cloner** · "
            "**4. ✨ Google Gemini 3.8 Audio** · **5. 🎛️ Dataset Slicer & Genre-Crossover Remixer** · **6. 📊 Artist Sonic Data Lab (*Rumours*)** · **7. 🎬 Automated Video Visualizer**"
        )

        # Global Real-Time WebAudio Oscilloscope, Waterfall Spectrograph & 64-Band FFT Spectrum Bar
        gr.HTML(
            value=get_realtime_webaudio_visualizer_html(),
            js_on_load=get_realtime_webaudio_visualizer_js(),
        )

        with gr.Tabs() as main_tabs:
            # ══════════════════════════════════════════════════════════════════
            # TAB 1: OPENVINO STEM SEPARATOR & VOCAL ISOLATOR
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("🎙️ 1. OpenVINO Stem Separator", id="tab_sep"):
                sep_banner_out = gr.HTML(
                    value="<div style='background:#090d16;border:1px dashed #334155;border-radius:10px;padding:12px;text-align:center;color:#94a3b8;font-size:13px;'>⚡ Prominent <b>BPM</b>, <b>Musical Key</b>, <b>Camelot Code</b>, <b>Harmonic Chord Loop</b>, <b>Melodic Range</b> & <b>💎 Premium Song DNA™</b> will appear here upon separation.</div>"
                )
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
                        with gr.Row():
                            analyze_in = gr.Checkbox(label="Run Prominent BPM, Key, Harmonic & Melodic Analysis", value=True)
                            premium_dna_in = gr.Checkbox(label="💎 Unlock Premium Song DNA™ Profile & Spectrograph", value=True)
                        run_btn = gr.Button("🚀 Separate Stems & Extract Song DNA™", variant="primary", size="lg")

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

                with gr.Accordion("📈 Spectrograph Suite & 💎 Song DNA™ Radar Charts (Auto-Generated)", open=False):
                    with gr.Row():
                        sep_dna_img_out = gr.Image(label="💎 Song DNA™ 6-Axis Radar & Scale-Degree Profile", type="filepath")
                        sep_spec_img_out = gr.Image(label="📈 4-Panel Mel Spectrograph, Chromagram, HPSS & Tonnetz", type="filepath")

                run_btn.click(
                    fn=run_separation_ui,
                    inputs=[audio_in, url_in, mode_in, engine_in, device_in, hint_in, fmt_in, analyze_in, premium_dna_in],
                    outputs=[
                        sep_banner_out,
                        status_out,
                        vocals_out,
                        inst_out,
                        drums_out,
                        bass_out,
                        other_out,
                        guitar_out,
                        piano_out,
                        sep_spec_img_out,
                        sep_dna_img_out,
                        zip_out,
                    ],
                )

            # ══════════════════════════════════════════════════════════════════
            # TAB 2: PREMIUM SONG DNA™ & SPECTROGRAPH LAB
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("💎 2. Song DNA™ & Spectrograph Lab", id="tab_dna"):
                gr.Markdown(
                    "### 💎 Flagship Premium Feature: Song DNA™ Profile, Harmonic/Melodic Intelligence & 4-Panel Spectrograph\n"
                    "Extracts a song's **Prominent BPM (with Half/Double-Time)**, **Musical Key & Camelot Wheel Code**, **Functional Roman Numeral Chord Progression**, "
                    "**Modal Flavor (Dorian, Aeolian, Mixolydian, Ionian, Phrygian)**, **Lead Melodic Pitch Trajectory (`Hz` & Note Span)**, **6-Axis Song DNA™ Radar**, and **4-Panel Spectrograph Suite**."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        dna_audio_in = gr.Audio(label="Upload Any Track or Stem for Deep Song DNA™ Analysis", type="filepath")
                        dna_url_in = gr.Textbox(label="Or Paste YouTube URL", placeholder="https://youtube.com/watch?v=...")
                        with gr.Row():
                            dna_dur_in = gr.Slider(label="Spectrograph Analysis Window (Seconds)", minimum=15, maximum=120, step=5, value=60)
                            dna_tier_in = gr.Checkbox(label="💎 Enable Premium Song DNA™ Tier View", value=True)
                        dna_run_btn = gr.Button("💎 Extract Song DNA™ & Render Spectrograph Suite", variant="primary", size="lg")
                    with gr.Column(scale=2):
                        dna_banner_out = gr.HTML()

                with gr.Row():
                    dna_radar_out = gr.Image(label="💎 Song DNA™ 6-Axis Radar & 12-Tone Scale Profile", type="filepath")
                    dna_spec_out = gr.Image(label="📈 4-Panel Mel Spectrograph + Pitch Contour + CQT Chromagram + HPSS + Tonnetz", type="filepath")

                with gr.Accordion("📄 Raw Song DNA™ JSON Telemetry (Bitwig / DAW / Training Ready)", open=False):
                    dna_json_out = gr.Code(language="json", label="Song DNA™ JSON")

                dna_run_btn.click(
                    fn=run_song_dna_lab_ui,
                    inputs=[dna_audio_in, dna_url_in, dna_dur_in, dna_tier_in],
                    outputs=[dna_banner_out, dna_radar_out, dna_spec_out, dna_json_out],
                )

            # ══════════════════════════════════════════════════════════════════
            # TAB 3: HUGGINGFACE VOICE CLONING & PERSONALITY TTS STUDIO
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("🧬 3. HuggingFace Voice Cloner & Personalities", id="tab_hf"):
                gr.Markdown(
                    "### 🎭 Select a Vocal Personality or Clone Any Voice Locally (100% Open-Source HuggingFace ONNX)\n"
                    "Powered locally by **`Kokoro-82M-v1.0-ONNX`** and **`remsky/kokoro-inno-clone-tuner`** (zero-shot speaker embedding + prosody matching in ~1 second on CPU, no API key required), plus optional **`F5-TTS`** cloud cloning."
                )
                with gr.Row():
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
                        )
                        with gr.Row():
                            hf_speed_in = gr.Slider(label="Speaking Speed", minimum=0.6, maximum=1.6, step=0.05, value=1.0)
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
                            hf_custom_blend_in = gr.Textbox(label="Custom Voice Blend Formula (Optional)", placeholder="e.g. am_onyx:0.7, bm_george:0.3")
                            hf_instant_ref_in = gr.Audio(label="One-Shot Reference Audio Override (Optional)", type="filepath")
                            hf_ref_transcript_in = gr.Textbox(label="Reference Audio Transcript (Optional — for Cloud F5-TTS)")

                        hf_speak_btn = gr.Button("🎙️ Generate Speech with Personality", variant="primary", size="lg")
                        hf_tts_audio_out = gr.Audio(label="🔊 Generated Personality Speech (24-bit WAV)", type="filepath")
                        hf_tts_status_out = gr.Markdown()

                    with gr.Column(scale=1):
                        gr.Markdown(
                            "#### 🧬 Step B: Clone a New Voice into Your Personality List\n"
                            "Upload or record **3 to 30 seconds** of clean speech or isolated singing vocals (or send `vocals.wav` directly from Tab 1!)."
                        )
                        hf_clone_audio_in = gr.Audio(label="Upload or Record Reference Voice to Clone (3–30s WAV/MP3/FLAC)", type="filepath")
                        with gr.Row():
                            hf_clone_name_in = gr.Textbox(label="New Personality Name", placeholder="e.g. My Voice, Track Lead Singer")
                            hf_clone_lang_in = gr.Dropdown(label="Base Language", choices=["en-us", "en-gb", "fr-fr", "es", "it", "ja", "cmn"], value="en-us")
                        hf_clone_preview_in = gr.Textbox(
                            label="Audition Preview Sentence",
                            value="Hello! I have been cloned into a custom voice personality ready for your music and audio projects.",
                        )
                        hf_clone_btn = gr.Button("🧬 Clone Voice & Save to Personalities", variant="secondary", size="lg")
                        hf_clone_preview_out = gr.Audio(label="🎧 Cloned Voice Audition Preview", type="filepath")
                        hf_clone_status_out = gr.Markdown("_Upload a reference clip and click **Clone Voice**._")

                hf_personality_dd.change(fn=get_personality_description_md, inputs=[hf_personality_dd], outputs=[hf_persona_desc])
                hf_speak_btn.click(
                    fn=run_hf_personality_tts_ui,
                    inputs=[hf_text_in, hf_personality_dd, hf_backend_in, hf_speed_in, hf_lang_in, hf_custom_blend_in, hf_instant_ref_in, hf_ref_transcript_in],
                    outputs=[hf_tts_audio_out, hf_tts_status_out],
                )
                hf_clone_btn.click(
                    fn=run_hf_voice_enroll_ui,
                    inputs=[hf_clone_audio_in, hf_clone_name_in, hf_clone_lang_in, hf_clone_preview_in],
                    outputs=[hf_personality_dd, hf_clone_preview_out, hf_clone_status_out, hf_persona_desc],
                )
                send_to_cloner_btn.click(
                    fn=lambda v_path: (v_path, "Isolated_Vocal_Clone", gr.Tabs(selected="tab_hf")),
                    inputs=[vocals_out],
                    outputs=[hf_clone_audio_in, hf_clone_name_in, main_tabs],
                )

            # ══════════════════════════════════════════════════════════════════
            # TAB 4: GOOGLE GEMINI AUDIO ENGINE
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("✨ 4. Google Gemini Audio Engine", id="tab_google"):
                gr.Markdown(
                    "### ✨ Google Gemini 3.8 Audio Engine (`google-genai` Interactions API)\n"
                    "Includes **Gemini 3.8 Flash TTS**, **Voice Design**, **Voice Replication**, **Gemini 3.5 Transcribe & Producer Analysis**, and **Lyria 3.5 Music Generation**."
                )
                google_api_key_in = gr.Textbox(
                    label="🔑 Google Gemini API Key (Optional if GEMINI_API_KEY is set in .env)",
                    type="password",
                    value=GEMINI_API_KEY,
                    placeholder="AIzaSy... (Get a free key at https://aistudio.google.com/apikey)",
                )

                with gr.Tabs():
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
                                g_style_in = gr.Textbox(label="Additional Style / Director Notes (`speech_metadata` annotation)")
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

                    with gr.Tab("🧬 Google Voice Design & Voice Replication"):
                        with gr.Row():
                            with gr.Column(scale=1):
                                gr.Markdown("#### 🎨 1. Google Voice Design (`type='prompted'`)")
                                g_vd_name = gr.Textbox(label="Custom Voice Name", placeholder="e.g. Cyberpunk Ship AI")
                                g_vd_desc = gr.Textbox(label="Vocal Timbre, Age, Accent & Delivery Description", lines=3)
                                g_vd_btn = gr.Button("🎨 Create Voice Persona from Description", variant="primary")
                                g_vd_sample_out = gr.Audio(label="🎧 Audition Sample Returned by Google", type="filepath")
                                g_vd_status_out = gr.Markdown()

                            with gr.Column(scale=1):
                                gr.Markdown("#### 🎙️ 2. Google Voice Replication (`type='replicated'`)")
                                g_vr_name = gr.Textbox(label="Replicated Voice Name", placeholder="e.g. Studio Vocalist Clone")
                                g_vr_src = gr.Audio(label="Reference Speaker Audio (10–30s WAV)", type="filepath")
                                g_vr_consent = gr.Audio(label="Speaker Consent Audio", type="filepath")
                                g_vr_store = gr.Checkbox(label="Store persistently in Google Cloud project", value=True)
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
                                g_intel_prompt = gr.Textbox(label="Custom Question or Prompt (Optional)")
                                g_intel_btn = gr.Button("🔍 Analyze / Transcribe with Google Gemini", variant="primary")
                            with gr.Column(scale=1):
                                g_intel_out = gr.Markdown("_Results will appear here._")

                        g_intel_btn.click(
                            fn=run_google_audio_intel_ui,
                            inputs=[g_intel_audio, g_intel_task, g_intel_prompt, google_api_key_in],
                            outputs=[g_intel_out],
                        )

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
            # TAB 5: DATASET CURATOR & GENRE-CROSSOVER STYLE REMIXER
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("🎛️ 5. Dataset Curator & Genre-Crossover", id="tab_dataset"):
                gr.Markdown(
                    "### 📀 Trainable Dataset Slicer & Genre-Crossover Generator (e.g. *Red Hot Chili Peppers — Californication* → *Tropical House*)\n"
                    "Slice songs/albums/URLs on **exact musical bar boundaries** for LoRA / AudioCraft / RVC training, and re-groove or generate genre-crossover tracks."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("#### 🔪 Step A: Curate & Slice Songs/Albums into a Training Dataset")
                        ds_name_in = gr.Textbox(label="Dataset / Style Profile Name", value="RHCP_Californication_Style")
                        ds_files_in = gr.File(label="Upload Songs / Album Tracks", file_count="multiple", type="filepath")
                        ds_folder_in = gr.Textbox(label="Or Local Folder Path Containing Tracks/Album", placeholder="/home/Chasen/Music/Downloaded Music")
                        ds_urls_in = gr.Textbox(label="Or Paste URLs (One per line — YouTube, SoundCloud, Bandcamp, Suno)", lines=2)
                        with gr.Row():
                            ds_artist_in = gr.Textbox(label="Artist / Album Trigger Tag", value="Red Hot Chili Peppers, Californication era")
                            ds_genre_in = gr.Textbox(label="Base Genre / Instrument Tags", value="melodic Californian alternative funk rock, clean Stratocaster guitar")
                        ds_preset_in = gr.Dropdown(label="Target Training Architecture Preset", choices=list(TRAINING_PRESETS.keys()), value=next(iter(TRAINING_PRESETS.keys())))
                        with gr.Row():
                            ds_slice_mode_in = gr.Radio(
                                label="Chopping Mode",
                                choices=["Beat/Bar-Aligned Slicing (Musical Downbeats)", "Fixed Duration Windows (Seconds)"],
                                value="Beat/Bar-Aligned Slicing (Musical Downbeats)",
                            )
                            ds_bars_in = gr.Slider(label="Bars per Slice", minimum=2, maximum=16, step=2, value=8)
                            ds_sec_in = gr.Slider(label="Seconds (if Fixed)", minimum=4.0, maximum=30.0, step=1.0, value=15.0)
                        with gr.Row():
                            ds_overlap_in = gr.Slider(label="Slice Overlap Ratio", minimum=0.0, maximum=0.5, step=0.1, value=0.0)
                            ds_stems_in = gr.Dropdown(
                                label="OpenVINO Stem Separation During Slicing",
                                choices=[
                                    "No Stem Split (Slice Full Mix Only — Fastest)",
                                    "2-Stem (Vocals + Instrumental via OpenVINO)",
                                    "4-Stem (Vocals, Drums, Bass, Other via OpenVINO)",
                                    "6-Stem (+Guitar, +Piano via OpenVINO)",
                                ],
                                value="No Stem Split (Slice Full Mix Only — Fastest)",
                            )
                        with gr.Row():
                            ds_fullmix_in = gr.Checkbox(label="Include Full Mix Slices", value=True)
                            ds_gemini_cap_in = gr.Checkbox(label="Enrich Slice Captions with Google Gemini 3.8 Flash", value=False)

                        ds_build_btn = gr.Button("🔪 Chop Audio, Extract Musical DNA & Build Training Dataset", variant="primary", size="lg")
                        ds_status_out = gr.Markdown()
                        ds_sample_out = gr.Audio(label="🎧 Audition Sample Slice from Dataset", type="filepath")
                        ds_zip_out = gr.File(label="📦 Download Complete Training Dataset (.zip)")

                    with gr.Column(scale=1):
                        gr.Markdown("#### 🌴 Step B: Genre-Crossover Generator & Stem-Guided Style Remixer")
                        rx_source_in = gr.Dropdown(
                            label="1. Select Source Artist / Album / Curated Dataset DNA",
                            choices=initial_style_profiles,
                            value="🌶️ Red Hot Chili Peppers — Californication (1999 Album DNA)",
                        )
                        rx_genre_in = gr.Dropdown(
                            label="2. Select Target Crossover Genre Blueprint",
                            choices=list(TARGET_GENRE_STYLES.keys()),
                            value="🌴 Tropical House (Kygo / Thomas Jack — 114 BPM Sun-Drenched Marimbas & Plucked Synths)",
                        )
                        rx_focus_in = gr.Textbox(
                            label="3. Specific Song / Motif Focus (Optional)",
                            value="Californication & Scar Tissue clean guitar arpeggios and melodic bassline",
                        )
                        rx_track_in = gr.Audio(label="4. Reference Song to Transform Locally (Optional)", type="filepath")
                        with gr.Row():
                            rx_bpm_in = gr.Slider(label="Target Genre BPM (0 = Auto)", minimum=0, maximum=185, step=1, value=114)
                            rx_dur_in = gr.Slider(label="Max Remix Preview Duration (Seconds)", minimum=10, maximum=60, step=5, value=25)
                        rx_backend_in = gr.Radio(
                            label="Crossover Generation Engine",
                            choices=[
                                "Auto (Use Local Stem Remix if Track/Dataset Provided, else Google Lyria)",
                                "Local OpenVINO Stem-Guided Genre Transformation (Re-Grooves & Time-Stretches Song/Dataset Stems — Works Offline!)",
                                "Google Lyria 3.5 Generative Music Engine (Generates New Track from Fused Musical DNA Prompt)",
                            ],
                            value="Auto (Use Local Stem Remix if Track/Dataset Provided, else Google Lyria)",
                        )
                        rx_prompt_preview = gr.Textbox(
                            label="🧬 Auto-Fused Musical DNA + Target Genre Production Prompt",
                            lines=4,
                            value=preview_crossover_prompt_ui(
                                "🌶️ Red Hot Chili Peppers — Californication (1999 Album DNA)",
                                "🌴 Tropical House (Kygo / Thomas Jack — 114 BPM Sun-Drenched Marimbas & Plucked Synths)",
                                "Californication & Scar Tissue clean guitar arpeggios and melodic bassline",
                                114,
                            ),
                        )
                        rx_run_btn = gr.Button("🌴 Generate Genre-Crossover Track / Stem Remix", variant="primary", size="lg")
                        rx_audio_out = gr.Audio(label="🔊 Generated Genre-Crossover Track (24-bit WAV)", type="filepath")
                        rx_report_out = gr.Markdown()

                for ctrl in (rx_source_in, rx_genre_in, rx_focus_in, rx_bpm_in):
                    ctrl.change(fn=preview_crossover_prompt_ui, inputs=[rx_source_in, rx_genre_in, rx_focus_in, rx_bpm_in], outputs=[rx_prompt_preview])

                ds_build_btn.click(
                    fn=run_build_dataset_ui,
                    inputs=[ds_name_in, ds_files_in, ds_folder_in, ds_urls_in, ds_artist_in, ds_genre_in, ds_preset_in, ds_slice_mode_in, ds_bars_in, ds_sec_in, ds_overlap_in, ds_stems_in, ds_fullmix_in, ds_gemini_cap_in, google_api_key_in],
                    outputs=[ds_status_out, ds_sample_out, ds_zip_out, rx_source_in],
                )
                rx_run_btn.click(
                    fn=run_style_crossover_ui,
                    inputs=[rx_source_in, rx_genre_in, rx_backend_in, rx_track_in, rx_focus_in, rx_bpm_in, rx_dur_in, google_api_key_in],
                    outputs=[rx_audio_out, rx_report_out, rx_prompt_preview],
                )

            # ══════════════════════════════════════════════════════════════════
            # TAB 6: ARTIST SONIC DATA LAB (FLEETWOOD MAC RUMOURS ENGINE)
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("📊 6. Artist Sonic Data Lab (Rumours)", id="tab_artist_lab"):
                gr.Markdown(get_album_kpi_summary_md())
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("#### 🔬 1. Explore Album Heatmaps, Mood Quadrants & k-NN Similarity")
                        al_x_in = gr.Dropdown(label="Mood Quadrant X-Axis Feature", choices=NUMERIC_COLS, value="Tonal Dissonance (Tonnetz)")
                        al_y_in = gr.Dropdown(label="Mood Quadrant Y-Axis Feature", choices=NUMERIC_COLS, value="Intensity")
                        al_seed_in = gr.Dropdown(label="k-NN Similarity Seed Track", choices=rumours_tracks, value=rumours_tracks[0])
                        al_k_in = gr.Slider(label="Number of Nearest Sonic Neighbours (k)", minimum=2, maximum=9, step=1, value=3)
                        al_explore_btn = gr.Button("📊 Render Album Heatmaps, Mood Quadrants & k-NN Lab", variant="primary")
                        al_knn_table = gr.Dataframe(label="k-Nearest Sonic Neighbours (Standardized 10-D Z-Space)")

                    with gr.Column(scale=1):
                        gr.Markdown("#### 🎯 2. Benchmark Any Custom Song or YouTube Track Against *Rumours*")
                        al_custom_audio = gr.Audio(label="Upload Any Track to Compare Against Fleetwood Mac's 'Rumours'", type="filepath")
                        al_custom_url = gr.Textbox(label="Or Paste YouTube URL", placeholder="https://youtube.com/watch?v=...")
                        al_bench_btn = gr.Button("🎯 Benchmark Track vs. Fleetwood Mac — Rumours", variant="secondary", size="lg")
                        al_bench_md = gr.Markdown()
                        al_bench_table = gr.Dataframe(label="Closest Track Matches on Fleetwood Mac 'Rumours'")

                with gr.Row():
                    al_heat_img = gr.Image(label="Album Z-Scored Acoustic Fingerprint Heatmap", type="filepath")
                    al_quad_img = gr.Image(label="Mood Quadrants Scatter Explorer", type="filepath")
                with gr.Row():
                    al_knn_img = gr.Image(label="Seed Track Fingerprint & Nearest Neighbours Heatmap", type="filepath")
                    al_corr_img = gr.Image(label="10-Feature Pearson Correlation Matrix", type="filepath")
                al_bench_img = gr.Image(label="Custom Track vs. Fleetwood Mac 'Rumours' Z-Score & Bar Benchmark", type="filepath")

                al_explore_btn.click(
                    fn=run_artist_lab_explore_ui,
                    inputs=[al_x_in, al_y_in, al_seed_in, al_k_in],
                    outputs=[al_heat_img, al_quad_img, al_knn_table, al_knn_img, al_corr_img],
                )
                al_bench_btn.click(
                    fn=run_artist_lab_custom_benchmark_ui,
                    inputs=[al_custom_audio, al_custom_url],
                    outputs=[al_bench_md, al_bench_table, al_bench_img],
                )

            # ══════════════════════════════════════════════════════════════════
            # TAB 7: CLAUDE + BUFFALO SPIRIT GUIDE VIDEO VISUALIZER STUDIO
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("🎬 7. Audio-Reactive Video Visualizer", id="tab_visualizer"):
                gr.Markdown(
                    "### 🎬 Automated Audio-Reactive Music Video & Visualizer Studio (Buffalo Spirit Guide Engine)\n"
                    "Integrates your procedural **Painted Southwestern Buffalo Skull + Rotating Medicine Wheel (`skull2.py`)**, "
                    "**Neon Carved Skull + Mandala (`skull.py`)**, and **Shaggy Neon Buffalo Head (`head.py`)** with **Kick/Bass/High FFT envelope tracking**, "
                    "**scrolling perspective neon synth-grid**, **beat-synced shockwave rings**, **starfield particles**, and **32-band FFT spectrum equalizer bars**."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        vis_audio_in = gr.Audio(label="Upload Audio Track (WAV/MP3/FLAC — e.g. TBY Bounce, Remix, or Any Song)", type="filepath")
                        vis_art_in = gr.Dropdown(
                            label="Procedural Artwork & Visualizer Theme",
                            choices=[
                                "Painted Southwestern Buffalo Skull + Medicine Wheel (`skull2.py`)",
                                "Neon Ornamental Carved Skull + Rotating Mandala (`skull.py`)",
                                "Shaggy Neon Buffalo Head + Mandala (`head.py`)",
                            ],
                            value="Painted Southwestern Buffalo Skull + Medicine Wheel (`skull2.py`)",
                        )
                        with gr.Row():
                            vis_title_in = gr.Textbox(label="Track Title Overlay", value=DEFAULT_TITLE)
                            vis_artist_in = gr.Textbox(label="Artist Name Overlay", value=DEFAULT_ARTIST)
                        with gr.Row():
                            vis_start_in = gr.Number(label="Start Time (s)", value=0.0)
                            vis_dur_in = gr.Slider(label="Video Clip Duration (s)", minimum=5, maximum=120, step=5, value=15)
                            vis_bpm_in = gr.Number(label="BPM (0 = Auto-Detect)", value=124.0)
                        with gr.Row():
                            vis_res_in = gr.Dropdown(label="Video Resolution", choices=["854x480", "1280x720", "1920x1080"], value="1280x720")
                            vis_fps_in = gr.Dropdown(label="Frame Rate (FPS)", choices=[24, 30], value=24)
                            vis_profile_in = gr.Dropdown(
                                label="Energy / Section Curve",
                                choices=["auto_dynamic", "tby2", "tby3"],
                                value="auto_dynamic",
                            )
                        vis_spec_in = gr.Checkbox(label="Overlay 32-Band Audio-Reactive FFT Spectrum Equalizer Bars", value=True)
                        with gr.Row():
                            vis_prev_btn = gr.Button("🖼️ Render Instant Frame Preview (PNG)", variant="secondary")
                            vis_render_btn = gr.Button("🎬 Render Audio-Reactive Video (MP4)", variant="primary", size="lg")

                    with gr.Column(scale=1):
                        vis_video_out = gr.Video(label="🎬 Rendered Audio-Reactive Visualizer Video (MP4)")
                        vis_img_out = gr.Image(label="🖼️ High-Res Visualizer Frame Preview", type="filepath")
                        vis_status_out = gr.Markdown("_Click **Render Instant Frame Preview** to test the artwork or **Render Audio-Reactive Video (MP4)** to generate a video._")

                vis_prev_btn.click(
                    fn=run_visualizer_preview_ui,
                    inputs=[vis_audio_in, vis_art_in, vis_start_in, vis_res_in, vis_bpm_in, vis_title_in, vis_artist_in, vis_profile_in, vis_spec_in],
                    outputs=[vis_img_out],
                )
                vis_render_btn.click(
                    fn=run_visualizer_video_ui,
                    inputs=[vis_audio_in, vis_art_in, vis_start_in, vis_dur_in, vis_res_in, vis_fps_in, vis_bpm_in, vis_title_in, vis_artist_in, vis_profile_in, vis_spec_in],
                    outputs=[vis_video_out, vis_img_out, vis_status_out],
                )

            # ══════════════════════════════════════════════════════════════════
            # TAB 8: LITE EDITION (8-MACRO PERFORMANCE RACK & ESSENTIAL TOOLS)
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("⚡ 8. Lite Edition (8-Macro Rack)", id="tab_lite"):
                gr.Markdown(
                    "### ⚡ Audio Toolkit Studio — Lite Edition (Main Modules & 8-Macro Performance Rack)\n"
                    "Mirrors the exact zero-latency DSP architecture of **`AudioToolkitStudio_Lite.clap`** and **`AudioToolkitStudio_Lite.vst3`**: "
                    "**Prominent BPM/Key/Camelot Song DNA™**, **Fast 2-Stem OpenVINO Vocal/Instrumental Isolation**, **Quick Voice Personality TTS**, "
                    "and the **8-Macro Performance Rack** mapped directly to Bitwig Studio Remote Controls, Ableton Live 8-Macro Racks, Logic Pro Smart Controls, and Pro Tools AAX Page Tables."
                )
                lite_banner_out = gr.HTML(
                    value="<div style='background:#090d16;border:1px dashed #38bdf8;border-radius:10px;padding:12px;text-align:center;color:#94a3b8;font-size:13px;'>⚡ Load a track and run the <b>8-Macro Lite Rack</b> to display Prominent BPM, Key, Camelot Wheel & Song DNA™ + audition the 8 plugin macros.</div>"
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        lite_audio_in = gr.Audio(label="Upload Track or Stem for Lite 8-Macro Processing", type="filepath")
                        lite_preset_dd = gr.Dropdown(
                            label="🎛️ 8-Macro Performance Preset",
                            choices=list(LITE_MACRO_PRESETS.keys()),
                            value="Tropical House Crossover",
                        )
                        lite_preset_desc = gr.Markdown(
                            value=f"**🎛️ Active Macro Preset:** `Tropical House Crossover` — _{LITE_MACRO_PRESETS['Tropical House Crossover']['description']}_"
                        )
                        gr.Markdown("#### 🎚️ The 8 Plugin Macros (Identical to Bitwig / CLAP / VST3 / Ableton / Logic / Pro Tools)")
                        with gr.Row():
                            m1_vocal_in = gr.Slider(label="Macro 1: Vocal Stem Focus (%)", minimum=0, maximum=100, step=1, value=64)
                            m2_width_in = gr.Slider(label="Macro 2: Instrumental Width (%)", minimum=0, maximum=100, step=1, value=78)
                        with gr.Row():
                            m3_punch_in = gr.Slider(label="Macro 3: Drum Transient Punch (%)", minimum=0, maximum=100, step=1, value=62)
                            m4_bass_in = gr.Slider(label="Macro 4: Bass & Sub Weight (%)", minimum=0, maximum=100, step=1, value=58)
                        with gr.Row():
                            m5_tilt_in = gr.Slider(label="Macro 5: Song DNA Spectral Tilt (%)", minimum=0, maximum=100, step=1, value=65)
                            m6_pump_in = gr.Slider(label="Macro 6: Crossover Sidechain Pump (%)", minimum=0, maximum=100, step=1, value=45)
                        with gr.Row():
                            m7_warmth_in = gr.Slider(label="Macro 7: Voice Clone Formant Warmth (%)", minimum=0, maximum=100, step=1, value=32)
                            m8_gain_in = gr.Slider(label="Macro 8: Master Output Gain (%)", minimum=0, maximum=100, step=1, value=54)

                        lite_split_in = gr.Checkbox(
                            label="🎤 Also Run Fast 2-Stem OpenVINO Vocal / Instrumental Split",
                            value=False,
                        )
                        lite_run_btn = gr.Button("⚡ Process Audio Through 8-Macro Lite Rack + Extract Song DNA™", variant="primary", size="lg")

                    with gr.Column(scale=1):
                        lite_master_out = gr.Audio(label="🔊 8-Macro Processed Master Output (24-bit WAV)", type="filepath")
                        lite_vocals_out = gr.Audio(label="🎤 Lite 2-Stem Isolated Vocals (if enabled)", type="filepath")
                        lite_inst_out = gr.Audio(label="🎹 Lite 2-Stem Isolated Instrumental (if enabled)", type="filepath")
                        lite_report_out = gr.Markdown("_Adjust the 8 macros or pick a preset and click **Process Audio**._")

                        with gr.Accordion("🗣️ Quick Lite Voice Personality TTS Drop-In Generator", open=True):
                            lite_tts_persona = gr.Dropdown(
                                label="Quick Personality Voice",
                                choices=initial_personalities,
                                value=default_personality,
                            )
                            lite_tts_text = gr.Textbox(
                                label="Producer Tag / Vocal Drop Line",
                                value="Buffalo Spirit Guide inside the mix.",
                            )
                            lite_tts_btn = gr.Button("🎙️ Generate Quick Vocal Drop", variant="secondary")
                            lite_tts_out = gr.Audio(label="🔊 Vocal Drop WAV (Drag directly into Bitwig / Ableton / Logic / Pro Tools)", type="filepath")

                lite_preset_dd.change(
                    fn=load_lite_macro_preset_ui,
                    inputs=[lite_preset_dd],
                    outputs=[
                        m1_vocal_in,
                        m2_width_in,
                        m3_punch_in,
                        m4_bass_in,
                        m5_tilt_in,
                        m6_pump_in,
                        m7_warmth_in,
                        m8_gain_in,
                        lite_preset_desc,
                    ],
                )
                lite_run_btn.click(
                    fn=run_lite_edition_pipeline_ui,
                    inputs=[
                        lite_audio_in,
                        lite_preset_dd,
                        m1_vocal_in,
                        m2_width_in,
                        m3_punch_in,
                        m4_bass_in,
                        m5_tilt_in,
                        m6_pump_in,
                        m7_warmth_in,
                        m8_gain_in,
                        lite_split_in,
                    ],
                    outputs=[lite_banner_out, lite_master_out, lite_vocals_out, lite_inst_out, lite_report_out],
                )
                lite_tts_btn.click(
                    fn=lambda txt, p: str(synthesize_hf_tts(text=txt, personality=p)),
                    inputs=[lite_tts_text, lite_tts_persona],
                    outputs=[lite_tts_out],
                )

            # ══════════════════════════════════════════════════════════════════
            # TAB 9: MULTI-DAW PLUGIN SUITE (BITWIG / CLAP / VST3 / ABLETON / LOGIC / PRO TOOLS)
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("🔌 9. DAW Plugin Suite (Bitwig / CLAP / VST3)", id="tab_plugins"):
                gr.Markdown(
                    "### 🔌 Multi-DAW Native Plugin Ecosystem (Full Studio & 8-Macro Lite Editions)\n"
                    "Includes native 64-bit **CLAP** (`AudioToolkitStudio.clap` & `AudioToolkitStudio_Lite.clap`), "
                    "64-bit **VST3** (`AudioToolkitStudio.vst3` & `AudioToolkitStudio_Lite.vst3`), "
                    "**Bitwig Studio 6.1 Open Controller API Extension** (`AudioToolkitStudio.control.js`), "
                    "**Ableton Live 11/12 Control Surface Script** (`AudioToolkitRemote`), "
                    "**Logic Pro AU / Scripter 8-Macro Smart Controls Preset**, and "
                    "**Avid Pro Tools 64-Bit AAX Native Target**."
                )
                with gr.Row():
                    plug_install_btn = gr.Button(
                        "🔌 1-Click Compile & Install Plugins to System (~/.clap, ~/.vst3, ~/Bitwig Studio/Controller Scripts)",
                        variant="primary",
                        size="lg",
                    )
                    plug_refresh_btn = gr.Button("🔄 Refresh Plugin Installation Matrix", variant="secondary")

                plug_status_md = gr.Markdown(value=lambda: format_plugin_status_markdown(get_plugin_suite_status()))
                plug_zip_out = gr.File(
                    label="📦 Download Complete Multi-DAW Plugin Suite Bundle (.zip — CLAP, VST3, Bitwig, Ableton, Logic Pro, Pro Tools)",
                    value=lambda: get_plugin_suite_status().get("zip_bundle"),
                )

                with gr.Accordion("📘 Quick Setup Guide for Bitwig Studio 6.1, Ableton Live, Logic Pro & Avid Pro Tools", open=True):
                    gr.Markdown(
                        "1. **Bitwig Studio 6.1 (CLAP + Open Controller API)**:\n"
                        "   - **CLAP & VST3 Plugins**: Installed directly into `~/.clap/` and `~/.vst3/`. In Bitwig Browser → **Devices**, search **`Audio Toolkit Studio`** (Full) or **`Audio Toolkit Studio Lite`** (8-Macro Edition).\n"
                        "   - **Bitwig Open Controller API Script**: Installed to `~/Bitwig Studio/Controller Scripts/AudioToolkitStudio/AudioToolkitStudio.control.js`. Open **Bitwig Settings → Controllers → + Add Controller → Buffalo Spirit Guide → Audio Toolkit Studio & Lite Bridge** for bi-directional tempo/transport sync, 8 remote control macros, and studio action triggers.\n"
                        "2. **Ableton Live 11 / 12 (VST3 + Control Surface Remote Script)**:\n"
                        "   - Load **`AudioToolkitStudio.vst3`** or **`AudioToolkitStudio_Lite.vst3`** from your VST3 plug-in folder, and copy `plugins/ableton/AudioToolkitRemote` into your Ableton `User Library/Remote Scripts/` folder to bind Blue-Hand 8-Macro rack control.\n"
                        "3. **Apple Logic Pro (Audio Unit + Logic Scripter Smart Controls)**:\n"
                        "   - Load `plugins/logic_au/AudioToolkit_LogicScripter.pst.js` into Logic Pro's **Scripter** MIDI FX plug-in (or build the native `.component` AU via `plugins/CMakeLists.txt`) to map Logic's 8 Smart Controls directly to the 8 Audio Toolkit Macros.\n"
                        "4. **Avid Pro Tools (AAX Native 64-Bit)**:\n"
                        "   - Uses `plugins/protools_aax/audiotoolkit_aax_descriptor.cpp` (`ATKS` Full / `ATKL` Lite, Manufacturer `BSGM`) and `plugins/CMakeLists.txt` with the Avid AAX SDK to build 64-bit `.aaxplugin` bundles with EuCon / S1 / S4 / S6 8-encoder control surface page tables."
                    )

                plug_install_btn.click(
                    fn=run_install_daw_plugins_ui,
                    inputs=[],
                    outputs=[plug_status_md, plug_zip_out],
                )
                plug_refresh_btn.click(
                    fn=lambda: format_plugin_status_markdown(get_plugin_suite_status()),
                    inputs=[],
                    outputs=[plug_status_md],
                )

            # ══════════════════════════════════════════════════════════════════
            # TAB 10: OPENVINO RUNTIME & DEVICE INFO
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("⚙️ 10. OpenVINO & Studio Status", id="tab_status"):
                sys_json = gr.Code(value=get_system_status_json, language="json", label="OpenVINO, DAW Plugins, Datasets & Voice Registry Status")
                refresh_btn = gr.Button("🔄 Refresh Status")
                refresh_btn.click(fn=get_system_status_json, outputs=sys_json)

    return demo


def launch(server_name: str = "127.0.0.1", server_port: int = 7860, share: bool = False):
    demo = build_demo()
    demo.launch(server_name=server_name, server_port=server_port, share=share, theme=gr.themes.Soft())


if __name__ == "__main__":
    launch()
