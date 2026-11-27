#!/usr/bin/env python3
"""
AudioToolkit CLI — OpenVINO Stem Separation, Song DNA™, Spectrograph Suite, Artist Sonic Data Lab,
Automated Audio-Reactive Video Visualizer, Google Gemini Audio Engine & HuggingFace Voice Cloner.

Examples:
  python cli.py devices
  python cli.py separate song.wav --mode vocals --engine openvino --analyze
  python cli.py song-dna song.mp3
  python cli.py artist-lab --track song.mp3
  python cli.py visualizer song.wav --art painted --dur 15 --res 1280x720
  python cli.py build-dataset --name "RHCP_Californication" --folder ~/Music/Californication --bars 8
  python cli.py remix --source "🌶️ Red Hot Chili Peppers — Californication (1999 Album DNA)" --genre "🌴 Tropical House (Kygo / Thomas Jack — 114 BPM Sun-Drenched Marimbas & Plucked Synths)" --track song.mp3
  python cli.py tts "Hello from the studio!" --engine hf
  python cli.py clone-voice vocals.wav --name "MySingerClone"
  python cli.py web --port 7860
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from config import OUTPUT_DIR, OV_DEVICE
from modules.openvino_engine import get_openvino_info
from modules.separator import separate

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aif", ".aiff", ".opus"}


def _is_url(s: str) -> bool:
    return s.startswith("http://") or s.startswith("https://")


def _cli_progress(pct: int, msg: str) -> None:
    print(f"  [{pct:3d}%] {msg}", flush=True)


def cmd_devices(_args: argparse.Namespace) -> int:
    info = get_openvino_info()
    print("\n=== OpenVINO Runtime & Device Status ===")
    print(json.dumps(info, indent=2))
    return 0


def cmd_separate(args: argparse.Namespace) -> int:
    target = args.input
    if _is_url(target):
        from modules.downloader import download_youtube
        print(f"Downloading audio from URL: {target}")
        audio_path = download_youtube(target, output_dir=OUTPUT_DIR / "_downloads", progress_cb=_cli_progress)
    else:
        audio_path = Path(target).expanduser().resolve()
        if not audio_path.exists():
            print(f"Error: File not found: {audio_path}", file=sys.stderr)
            return 1

    out_dir = Path(args.output).expanduser().resolve() if args.output else (OUTPUT_DIR / audio_path.stem)
    print(f"\nSeparating: {audio_path.name}")
    print(f"  Engine: {args.engine} | Mode: {args.mode} | Device: {args.device} | Format: {args.format}")

    stems = separate(
        audio_path=audio_path,
        engine=args.engine,
        mode=args.mode,
        model=args.model,
        ov_device=args.device,
        ov_hint=args.hint,
        ov_ir_path=args.ir_model,
        output_format=args.format,
        output_dir=out_dir,
        create_zip=args.zip,
        progress_cb=_cli_progress,
    )

    print("\nIsolated Stems:")
    for name, path in stems.items():
        print(f"  - {name:14s} -> {path}")

    if args.analyze:
        from modules.analyzer import analyze
        from modules.spectral_scope import render_song_dna_radar, render_spectrograph_suite
        print("\nRunning Prominent BPM / Key / Harmonic / Melodic & Song DNA™ Analysis …")
        meta = analyze(audio_path, output_dir=out_dir, save_json=True)
        harm = meta.get("harmonic_analysis", {})
        mel = meta.get("melodic_analysis", {})
        dna = meta.get("song_dna", {})
        print(f"  ⚡ BPM       : {meta.get('bpm', 0):.1f} BPM (Half: {meta.get('half_time_bpm')} / Double: {meta.get('double_time_bpm')})")
        print(f"  🎵 KEY       : {meta.get('key', 'N/A')} | Camelot: {meta.get('camelot_code')} | OpenKey: {meta.get('open_key_code')}")
        print(f"  🎼 HARMONY   : {harm.get('signature_chord_loop')} ({harm.get('dominant_roman_progression')}) | {harm.get('modal_character')}")
        print(f"  📈 MELODY    : {mel.get('lowest_note')} -> {mel.get('highest_note')} ({mel.get('span_semitones')} st) | {mel.get('contour_archetype')}")
        print(f"  💎 SONG DNA™ : {dna.get('dna_hex_signature')} | Mood: {dna.get('mood_archetype')}")
        spec_png = render_spectrograph_suite(audio_path, meta=meta, output_path=out_dir / "spectrograph_suite.png")
        dna_png = render_song_dna_radar(meta, output_path=out_dir / "song_dna_radar.png")
        print(f"  Saved analysis -> {out_dir / 'analysis.json'}")
        print(f"  Spectrograph   -> {spec_png}")
        print(f"  Song DNA Radar -> {dna_png}")

    return 0


def cmd_song_dna(args: argparse.Namespace) -> int:
    from modules.analyzer import analyze
    from modules.spectral_scope import render_song_dna_radar, render_spectrograph_suite

    audio_path = Path(args.audio).expanduser().resolve()
    out_dir = Path(args.output).expanduser().resolve() if args.output else (OUTPUT_DIR / f"{audio_path.stem}_dna")
    meta = analyze(audio_path, output_dir=out_dir, save_json=True)
    spec_png = render_spectrograph_suite(audio_path, meta=meta, output_path=out_dir / "spectrograph_suite.png")
    dna_png = render_song_dna_radar(meta, output_path=out_dir / "song_dna_radar.png")

    harm = meta["harmonic_analysis"]
    mel = meta["melodic_analysis"]
    dna = meta["song_dna"]
    print("\n========================================================")
    print(f"  💎 PREMIUM SONG DNA™ PROFILE — {audio_path.name}")
    print("========================================================")
    print(f"  ⚡ TEMPO / BPM     : {meta['bpm']:.1f} BPM (Half: {meta['half_time_bpm']} / Double: {meta['double_time_bpm']})")
    print(f"  🎵 MUSICAL KEY     : {meta['key']} (Relative: {meta['relative_key']})")
    print(f"  🧭 CAMELOT / MIX   : {meta['camelot_code']} (OpenKey: {meta['open_key_code']}) | Meter: {meta['time_signature']}")
    print(f"  🎼 CHORD LOOP      : {harm['signature_chord_loop']} ({harm['dominant_roman_progression']})")
    print(f"  🎹 MODAL COLOR     : {harm['modal_character']}")
    print(f"  📈 MELODIC RANGE   : {mel['lowest_note']} -> {mel['highest_note']} ({mel['span_semitones']} semitones) | {mel['contour_archetype']}")
    print(f"  🧬 DNA SIGNATURE   : {dna['dna_hex_signature']} | Mood: {dna['mood_archetype']}")
    print(f"  📊 6-AXIS SCORES   : {dna['radar_scores_0_100']}")
    print(f"  📈 Spectrograph    : {spec_png}")
    print(f"  🎯 DNA Radar Plot  : {dna_png}")
    return 0


def cmd_artist_lab(args: argparse.Namespace) -> int:
    from modules.artist_data_lab import (
        benchmark_custom_track_against_album,
        find_sonic_neighbours_and_correlation,
        render_album_overview_and_quadrants,
    )

    p1, p2 = render_album_overview_and_quadrants()
    neighbours_df, p3, p4 = find_sonic_neighbours_and_correlation(seed_track=args.seed, k=args.k)
    print("\n=== Fleetwood Mac · Rumours Sonic Analysis Lab ===")
    print(f"  Z-Score Heatmap   -> {p1}")
    print(f"  Mood Quadrants    -> {p2}")
    print(f"  k-NN Fingerprint  -> {p3}")
    print(f"  Correlation Lab   -> {p4}")
    print(f"\nTop {args.k} Sonic Neighbours for '{args.seed}':")
    print(neighbours_df.to_string(index=False))

    if args.track:
        summary_md, matches_df, cmp_png = benchmark_custom_track_against_album(Path(args.track).expanduser().resolve())
        print("\n" + summary_md)
        print(matches_df.to_string(index=False))
        print(f"  Comparison Chart  -> {cmp_png}")
    return 0


def cmd_visualizer(args: argparse.Namespace) -> int:
    from modules.video_visualizer import render_visualizer_video

    audio_path = Path(args.audio).expanduser().resolve()
    out_path = Path(args.output).expanduser().resolve() if args.output else None
    mp4_path, png_path = render_visualizer_video(
        audio_path=audio_path,
        art_style=args.art,
        start_sec=args.start,
        duration_sec=args.dur,
        resolution=args.res,
        fps=args.fps,
        bpm=args.bpm,
        title=args.title,
        artist=args.artist,
        profile_mode=args.profile,
        show_spectrum_bars=not args.no_spectrum,
        output_path=out_path,
        progress_cb=_cli_progress,
    )
    print(f"\n🎬 Audio-Reactive Visualizer MP4 -> {mp4_path}")
    print(f"🖼️ Thumbnail Frame Preview PNG   -> {png_path}")
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    folder = Path(args.folder).expanduser().resolve()
    if not folder.is_dir():
        print(f"Error: Not a directory: {folder}", file=sys.stderr)
        return 1

    tracks = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    if not tracks:
        print(f"No audio files found in {folder}")
        return 1

    print(f"Batch separating {len(tracks)} track(s) with OpenVINO THROUGHPUT hint …")
    for idx, track in enumerate(tracks, 1):
        print(f"\n[{idx}/{len(tracks)}] {track.name}")
        out_dir = (Path(args.output).expanduser().resolve() / track.stem) if args.output else (OUTPUT_DIR / track.stem)
        stems = separate(
            audio_path=track,
            engine=args.engine,
            mode=args.mode,
            model=args.model,
            ov_device=args.device,
            ov_hint="THROUGHPUT",
            output_format=args.format,
            output_dir=out_dir,
            progress_cb=_cli_progress,
        )
        print(f"  -> Wrote {len(stems)} stems to {out_dir}")
    return 0


def cmd_build_dataset(args: argparse.Namespace) -> int:
    from modules.dataset_builder import TRAINING_PRESETS, build_music_dataset

    preset_map = {v["id"]: k for k, v in TRAINING_PRESETS.items()}
    preset_label = preset_map.get(args.preset, next(iter(TRAINING_PRESETS.keys())))

    profile = build_music_dataset(
        dataset_name=args.name,
        audio_files=args.files or [],
        folder_path=args.folder,
        urls=args.urls or [],
        artist_or_style_tag=args.artist or args.name,
        genre_tags=args.genre or "",
        preset_label=preset_label,
        slicing_mode=args.slicing,
        bars_per_slice=args.bars,
        fixed_seconds=args.seconds,
        overlap_ratio=args.overlap,
        include_full_mix=not args.stems_only,
        separate_stems_mode=args.separate_stems,
        normalize_audio=True,
        skip_silence=True,
        use_gemini_captions=args.gemini_captions,
        create_zip=not args.no_zip,
        progress_cb=_cli_progress,
    )
    print("\n=== Dataset & Musical DNA Profile Created ===")
    print(f"  Dataset Folder   : {profile['dataset_dir']}")
    print(f"  Manifest JSONL   : {profile['metadata_jsonl']}")
    print(f"  Total Slices     : {profile['num_total_slices']} across {profile['num_source_tracks']} track(s)")
    print(f"  Median BPM       : {profile['median_bpm']} BPM (Range: {profile['bpm_range']})")
    print(f"  Dominant Keys    : {profile['dominant_keys']}")
    print(f"  Signature Chords : {profile['signature_chords']}")
    if profile.get("zip_path"):
        print(f"  Training ZIP     : {profile['zip_path']}")
    return 0


def cmd_remix(args: argparse.Namespace) -> int:
    from modules.style_remixer import generate_style_crossover

    out_wav, report, meta = generate_style_crossover(
        source_profile_label=args.source,
        target_genre_label=args.genre,
        generation_backend=args.backend,
        reference_track_path=args.track,
        custom_song_focus=args.focus or "",
        target_bpm_override=args.bpm,
        max_duration_sec=args.duration,
        progress_cb=_cli_progress,
    )
    print("\n" + report)
    print(f"\nSaved Genre-Crossover Audio -> {out_wav}")
    return 0


def cmd_tts(args: argparse.Namespace) -> int:
    out_path = Path(args.output).expanduser().resolve() if args.output else None
    if args.engine == "google":
        from modules.google_audio import google_tts_synthesize
        wav = google_tts_synthesize(
            text=args.text,
            voice=args.voice or "Kore",
            personality_preset=args.personality,
            custom_style=args.style,
            output_path=out_path,
        )
        print(f"Google Gemini 3.8 TTS synthesized -> {wav}")
    else:
        from modules.hf_voice_cloner import synthesize_hf_tts
        wav = synthesize_hf_tts(
            text=args.text,
            personality=args.personality,
            speed=args.speed,
            custom_blend_str=args.blend,
            instant_ref_audio=args.ref_audio,
            output_path=out_path,
        )
        print(f"HuggingFace Kokoro ONNX TTS synthesized -> {wav}")
    return 0


def cmd_clone_voice(args: argparse.Namespace) -> int:
    from modules.hf_voice_cloner import clone_voice_local_onnx
    ref = Path(args.reference_audio).expanduser().resolve()
    label, npy_path, preview_path, meta = clone_voice_local_onnx(
        reference_audio_path=ref,
        voice_name=args.name,
        lang=args.lang,
        preview_text=args.preview,
    )
    print(f"\nCloned Voice Personality: {label}")
    print(f"  Saved Voice Pack : {npy_path}")
    print(f"  Pitch F0 Mean    : {meta.get('f0_semitones')} st")
    print(f"  Prosody Blend    : {meta.get('prosody_blend')}")
    if preview_path:
        print(f"  Preview WAV      : {preview_path}")
    return 0


def cmd_google_audio(args: argparse.Namespace) -> int:
    from modules.google_audio import google_transcribe_or_understand
    res = google_transcribe_or_understand(
        audio_path=Path(args.audio).expanduser().resolve(),
        task=args.task,
        custom_prompt=args.prompt,
    )
    print("\n=== Google Gemini Audio Intelligence ===\n")
    print(res)
    return 0


def cmd_google_music(args: argparse.Namespace) -> int:
    from modules.google_audio import google_generate_music
    out_path = Path(args.output).expanduser().resolve() if args.output else None
    audio_path, notes = google_generate_music(
        prompt=args.prompt,
        model=args.model,
        output_path=out_path,
    )
    print(f"\nGoogle Lyria Music Generated -> {audio_path}")
    print(f"Notes:\n{notes}")
    return 0


def cmd_plugins(args: argparse.Namespace) -> int:
    from modules.daw_bridge import (
        LITE_MACRO_PRESETS,
        apply_lite_macro_rack_dsp,
        get_plugin_suite_status,
        install_daw_plugins,
        run_lite_quick_pipeline,
    )

    if args.install:
        print("\n🔌 Compiling & Installing Multi-DAW Plugin Ecosystem (Bitwig, CLAP, VST3, Ableton, Logic, Pro Tools) …")
        res = install_daw_plugins(compile_first=True)
        for p in res["installed_plugins"]:
            print(f"  ✅ [{p['format']:34s}] {p['name']:36s} -> {p['path']} ({p['size_kb']})")
        print(f"\n📦 Multi-DAW Distributable Bundle: {res['zip_bundle']} ({res['zip_size_kb']} KB)")

    if args.status or (not args.install and not args.lite_rack):
        st = get_plugin_suite_status()
        print("\n=== DAW Plugin Ecosystem Status ===")
        for row in st["plugins"]:
            badge = "✅ INSTALLED" if row["installed"] else "❌ MISSING"
            print(f"  {badge:12s} | {row['format']:28s} | {row['plugin']}")
            print(f"               Path: {row['path']} ({row['size']})")
        if st.get("zip_bundle"):
            print(f"\n  📦 Multi-DAW Bundle ZIP: {st['zip_bundle']}")

    if args.lite_rack:
        audio_path = Path(args.lite_rack).expanduser().resolve()
        preset = LITE_MACRO_PRESETS.get(args.preset, LITE_MACRO_PRESETS["Tropical House Crossover"])
        m = preset["macros"]
        print(f"\n⚡ Running AudioToolkit Lite Edition 8-Macro Rack on: {audio_path.name} (Preset: {args.preset})")
        res = run_lite_quick_pipeline(
            audio_path=str(audio_path),
            preset_name=args.preset,
            vocal_focus=m["vocal_focus"],
            inst_width=m["inst_width"],
            drum_punch=m["drum_punch"],
            bass_weight=m["bass_weight"],
            dna_tilt=m["dna_tilt"],
            crossover_pump=m["crossover_pump"],
            voice_warmth=m["voice_warmth"],
            master_gain=m["master_gain"],
            isolate_vocals_2stem=args.split_vocals,
        )
        print(f"  🔊 Processed 8-Macro Master -> {res['processed_master']}")
        if res.get("vocals_stem"):
            print(f"  🎤 Isolated 2-Stem Vocals   -> {res['vocals_stem']}")
        if res.get("instrumental_stem"):
            print(f"  🎹 Isolated Instrumental    -> {res['instrumental_stem']}")
        ana = res.get("analysis", {})
        print(f"  ⚡ BPM: {ana.get('bpm')} | 🎵 Key: {ana.get('key')} ({ana.get('camelot_code')}) | 💎 Song DNA: {ana.get('song_dna', {}).get('dna_hex_signature')}")
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    from web_app import launch
    launch(server_name=args.host, server_port=args.port, share=args.share)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="audio-toolkit",
        description="OpenVINO Stem Separation, Song DNA™, Spectrograph Suite, Artist Data Lab, Video Visualizer, Google Gemini Audio & HuggingFace Voice Cloner",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("devices", help="Inspect OpenVINO runtime version, devices, and cached models")

    p_sep = sub.add_parser("separate", help="Separate a local audio track or YouTube URL into stems")
    p_sep.add_argument("input", help="Path to audio file (WAV/MP3/FLAC/M4A) or YouTube URL")
    p_sep.add_argument("--mode", choices=["vocals", "4stem", "6stem"], default="4stem", help="Separation preset (default: 4stem)")
    p_sep.add_argument("--engine", choices=["openvino", "htdemucs", "roformer"], default="openvino", help="Inference engine (default: openvino)")
    p_sep.add_argument("--model", default=None, help="Explicit model override (e.g. htdemucs_ft, htdemucs, htdemucs_6s, bs_roformer_vocals)")
    p_sep.add_argument("--device", default=OV_DEVICE, help="OpenVINO device: AUTO, CPU, GPU, NPU (default: AUTO)")
    p_sep.add_argument("--hint", choices=["LATENCY", "THROUGHPUT"], default="LATENCY", help="OpenVINO performance hint")
    p_sep.add_argument("--ir-model", default=None, help="Optional path to local OpenVINO IR (.xml) model")
    p_sep.add_argument("--format", choices=["wav", "flac", "mp3"], default="wav", help="Output audio format (default: wav 24-bit)")
    p_sep.add_argument("--output", "-o", default=None, help="Output directory")
    p_sep.add_argument("--analyze", action="store_true", help="Also run BPM, Key, Harmonic, Melodic & Song DNA analysis")
    p_sep.add_argument("--zip", action="store_true", help="Also bundle all stems into a .zip archive")

    p_dna = sub.add_parser("song-dna", help="Run Premium Song DNA™, Harmonic/Melodic Analysis & 4-Panel Spectrograph Suite")
    p_dna.add_argument("audio", help="Path to audio file")
    p_dna.add_argument("--output", "-o", default=None, help="Output directory")

    p_lab = sub.add_parser("artist-lab", help="Run the Fleetwood Mac 'Rumours' Sonic Analysis Engine & k-NN Track Benchmark")
    p_lab.add_argument("--seed", default="The Chain", help="Seed track on Rumours for k-NN similarity")
    p_lab.add_argument("--k", type=int, default=3, help="Number of nearest sonic neighbours")
    p_lab.add_argument("--track", default=None, help="Optional custom audio file to benchmark against Rumours")

    p_vis = sub.add_parser("visualizer", help="Render an automated audio-reactive Buffalo Spirit Guide music visualizer video (MP4)")
    p_vis.add_argument("audio", help="Path to audio file")
    p_vis.add_argument("--art", choices=["painted", "neon", "shaggy_neon"], default="painted", help="Visualizer art style")
    p_vis.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    p_vis.add_argument("--dur", type=float, default=15.0, help="Duration to render in seconds (default: 15s)")
    p_vis.add_argument("--res", choices=["854x480", "1280x720", "1920x1080"], default="1280x720")
    p_vis.add_argument("--fps", type=int, default=24)
    p_vis.add_argument("--bpm", type=float, default=None, help="Optional BPM override (auto-detected if omitted)")
    p_vis.add_argument("--title", default="f: (\u2212\u221e, \u221e) \u2192 \u211d")
    p_vis.add_argument("--artist", default="BUFFALO SPIRIT GUIDE")
    p_vis.add_argument("--profile", choices=["auto_dynamic", "tby2", "tby3"], default="auto_dynamic")
    p_vis.add_argument("--no-spectrum", action="store_true", help="Disable 32-band FFT spectrum bar overlay")
    p_vis.add_argument("--output", "-o", default=None, help="Output MP4 file path")

    p_batch = sub.add_parser("batch", help="Batch-separate all audio files in a folder")
    p_batch.add_argument("folder", help="Folder containing audio files")
    p_batch.add_argument("--mode", choices=["vocals", "4stem", "6stem"], default="4stem")
    p_batch.add_argument("--engine", choices=["openvino", "htdemucs", "roformer"], default="openvino")
    p_batch.add_argument("--model", default=None)
    p_batch.add_argument("--device", default=OV_DEVICE)
    p_batch.add_argument("--format", choices=["wav", "flac", "mp3"], default="wav")
    p_batch.add_argument("--output", "-o", default=None)

    p_ds = sub.add_parser("build-dataset", help="Curate, stem-split, and chop songs/albums/URLs into bar-aligned training datasets & style profiles")
    p_ds.add_argument("--name", required=True, help="Dataset / Style Profile name (e.g. 'RHCP_Californication')")
    p_ds.add_argument("--files", nargs="*", help="One or more local audio file paths")
    p_ds.add_argument("--folder", default=None, help="Local directory containing album/artist audio tracks")
    p_ds.add_argument("--urls", nargs="*", help="One or more YouTube / SoundCloud / Suno URLs")
    p_ds.add_argument("--artist", default="", help="Artist or album trigger tag")
    p_ds.add_argument("--genre", default="", help="Genre/instrument tags")
    p_ds.add_argument("--preset", choices=["ace_step_lora", "musicgen_audiocraft", "rvc_svc_vocal", "bitwig_bar_loops"], default="ace_step_lora")
    p_ds.add_argument("--slicing", choices=["bars", "seconds"], default="bars")
    p_ds.add_argument("--bars", type=int, default=8)
    p_ds.add_argument("--seconds", type=float, default=15.0)
    p_ds.add_argument("--overlap", type=float, default=0.0)
    p_ds.add_argument("--separate-stems", choices=["none", "vocals", "4stem", "6stem"], default="none")
    p_ds.add_argument("--stems-only", action="store_true")
    p_ds.add_argument("--gemini-captions", action="store_true")
    p_ds.add_argument("--no-zip", action="store_true")

    p_rx = sub.add_parser("remix", help="Generate a Genre-Crossover track (e.g. RHCP Californication -> Tropical House)")
    p_rx.add_argument("--source", default="🌶️ Red Hot Chili Peppers — Californication (1999 Album DNA)")
    p_rx.add_argument("--genre", default="🌴 Tropical House (Kygo / Thomas Jack — 114 BPM Sun-Drenched Marimbas & Plucked Synths)")
    p_rx.add_argument("--track", default=None)
    p_rx.add_argument("--backend", choices=["hybrid_auto", "local_stem_remix", "google_lyria"], default="hybrid_auto")
    p_rx.add_argument("--focus", default="")
    p_rx.add_argument("--bpm", type=float, default=None)
    p_rx.add_argument("--duration", type=float, default=30.0)

    p_tts = sub.add_parser("tts", help="Synthesize speech using HuggingFace Personality/Cloned Voices or Google Gemini 3.8 TTS")
    p_tts.add_argument("text", help="Text to synthesize")
    p_tts.add_argument("--engine", choices=["hf", "google"], default="hf")
    p_tts.add_argument("--personality", default=None)
    p_tts.add_argument("--voice", default="Kore")
    p_tts.add_argument("--style", default=None)
    p_tts.add_argument("--blend", default=None)
    p_tts.add_argument("--ref-audio", default=None)
    p_tts.add_argument("--speed", type=float, default=None)
    p_tts.add_argument("--output", "-o", default=None)

    p_clone = sub.add_parser("clone-voice", help="Clone any speaker's voice locally from a 3-30s audio clip via HuggingFace inno-kokoro ONNX")
    p_clone.add_argument("reference_audio", help="Path to reference voice audio")
    p_clone.add_argument("--name", required=True)
    p_clone.add_argument("--lang", default="en-us")
    p_clone.add_argument("--preview", default="Hello! This is my newly cloned voice personality.")

    p_ga = sub.add_parser("google-audio", help="Transcribe or analyze an audio file with Google Gemini 3.5 Transcribe / 3.8 Flash")
    p_ga.add_argument("audio", help="Path to audio file")
    p_ga.add_argument("--task", choices=["transcribe", "analyze"], default="analyze")
    p_ga.add_argument("--prompt", default=None)

    p_gm = sub.add_parser("google-music", help="Generate music loops or full tracks with Google Lyria")
    p_gm.add_argument("prompt", help="Music generation prompt")
    p_gm.add_argument("--model", default="lyria-3-clip-preview", choices=["lyria-3-clip-preview", "lyria-3.5"])
    p_gm.add_argument("--output", "-o", default=None)

    p_plug = sub.add_parser(
        "plugins",
        help="Build, install, inspect, or run the DAW Plugin Suite (Bitwig Open API, CLAP 64-bit, VST3 64-bit, Ableton, Logic AU, Pro Tools AAX & 8-Macro Lite Rack)",
    )
    p_plug.add_argument("--install", action="store_true", help="Compile & install CLAP, VST3, and Bitwig Controller Extension to system folders")
    p_plug.add_argument("--status", action="store_true", help="Show installation status of all DAW plugins")
    p_plug.add_argument("--lite-rack", default=None, help="Process an audio file through the 8-Macro Lite Edition DSP Rack + Song DNA")
    p_plug.add_argument("--preset", default="Tropical House Crossover", help="8-Macro preset name for --lite-rack")
    p_plug.add_argument("--split-vocals", action="store_true", help="Also run fast 2-stem OpenVINO vocal isolation in Lite mode")

    p_web = sub.add_parser("web", help="Launch the Gradio browser audio studio")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=7860)
    p_web.add_argument("--share", action="store_true")

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    handlers = {
        "devices": cmd_devices,
        "separate": cmd_separate,
        "song-dna": cmd_song_dna,
        "artist-lab": cmd_artist_lab,
        "visualizer": cmd_visualizer,
        "batch": cmd_batch,
        "build-dataset": cmd_build_dataset,
        "remix": cmd_remix,
        "tts": cmd_tts,
        "clone-voice": cmd_clone_voice,
        "google-audio": cmd_google_audio,
        "google-music": cmd_google_music,
        "plugins": cmd_plugins,
        "web": cmd_web,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
