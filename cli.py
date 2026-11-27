#!/usr/bin/env python3
"""
AudioToolkit CLI — OpenVINO Stem Separation, Google Gemini Audio Engine & HuggingFace Voice Cloner.

Examples:
  python cli.py devices
  python cli.py separate song.wav --mode vocals --engine openvino --analyze
  python cli.py tts "Hello from the studio!" --engine hf --personality "🎬 Deep Movie Trailer Voice — Onyx & George Blend (Cinematic Baritone)"
  python cli.py tts "Welcome to the show! <laugh>" --engine google --voice Kore --personality "🎙️ Late-Night Radio DJ (Smooth, Charismatic, Warm)"
  python cli.py clone-voice vocals.wav --name "MySingerClone" --preview "Testing my newly cloned voice!"
  python cli.py google-audio song.mp3 --task analyze
  python cli.py google-music "128 BPM melodic techno synth arpeggio with deep sub bass"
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
        print("\nRunning BPM / Key / Chord Analysis …")
        meta = analyze(audio_path, output_dir=out_dir, save_json=True)
        print(f"  BPM: {meta.get('bpm', 0):.1f} | Key: {meta.get('key', 'N/A')} | Time Sig: {meta.get('time_signature', 'N/A')}")
        print(f"  Saved analysis -> {out_dir / 'analysis.json'}")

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


def cmd_web(args: argparse.Namespace) -> int:
    from web_app import launch
    launch(server_name=args.host, server_port=args.port, share=args.share)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="audio-toolkit",
        description="OpenVINO Stem Separation, Google Gemini Audio Engine & HuggingFace Voice Cloning Studio",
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
    p_sep.add_argument("--analyze", action="store_true", help="Also run BPM, Key & Chord analysis")
    p_sep.add_argument("--zip", action="store_true", help="Also bundle all stems into a .zip archive")

    p_batch = sub.add_parser("batch", help="Batch-separate all audio files in a folder")
    p_batch.add_argument("folder", help="Folder containing audio files")
    p_batch.add_argument("--mode", choices=["vocals", "4stem", "6stem"], default="4stem")
    p_batch.add_argument("--engine", choices=["openvino", "htdemucs", "roformer"], default="openvino")
    p_batch.add_argument("--model", default=None)
    p_batch.add_argument("--device", default=OV_DEVICE)
    p_batch.add_argument("--format", choices=["wav", "flac", "mp3"], default="wav")
    p_batch.add_argument("--output", "-o", default=None)

    p_tts = sub.add_parser("tts", help="Synthesize speech using HuggingFace Personality/Cloned Voices or Google Gemini 3.8 TTS")
    p_tts.add_argument("text", help="Text to synthesize")
    p_tts.add_argument("--engine", choices=["hf", "google"], default="hf", help="TTS engine: 'hf' (local Kokoro ONNX) or 'google' (Gemini 3.8 TTS)")
    p_tts.add_argument("--personality", default=None, help="Personality label or cloned voice name")
    p_tts.add_argument("--voice", default="Kore", help="Google Studio voice (e.g. Kore, Puck, Charon, Fenrir)")
    p_tts.add_argument("--style", default=None, help="Custom delivery style instructions for Google TTS")
    p_tts.add_argument("--blend", default=None, help="Custom Kokoro voice blend (e.g. 'af_heart:0.7,bf_emma:0.3')")
    p_tts.add_argument("--ref-audio", default=None, help="Instant zero-shot reference audio file to clone on the fly")
    p_tts.add_argument("--speed", type=float, default=None, help="Speech speed multiplier (0.5 - 2.0)")
    p_tts.add_argument("--output", "-o", default=None, help="Output WAV path")

    p_clone = sub.add_parser("clone-voice", help="Clone any speaker's voice locally from a 3-30s audio clip via HuggingFace inno-kokoro ONNX")
    p_clone.add_argument("reference_audio", help="Path to reference voice audio (WAV/MP3/FLAC, e.g. isolated vocals.wav)")
    p_clone.add_argument("--name", required=True, help="Name for the new cloned voice personality")
    p_clone.add_argument("--lang", default="en-us", help="Language code (en-us, en-gb, fr-fr, es, ja, etc.)")
    p_clone.add_argument("--preview", default="Hello! This is my newly cloned voice personality.", help="Optional preview sentence to synthesize immediately")

    p_ga = sub.add_parser("google-audio", help="Transcribe or analyze an audio file with Google Gemini 3.5 Transcribe / 3.8 Flash")
    p_ga.add_argument("audio", help="Path to audio file")
    p_ga.add_argument("--task", choices=["transcribe", "analyze"], default="analyze")
    p_ga.add_argument("--prompt", default=None, help="Optional custom analysis prompt")

    p_gm = sub.add_parser("google-music", help="Generate music loops or full tracks with Google Lyria (lyria-3-clip-preview / lyria-3.5)")
    p_gm.add_argument("prompt", help="Music generation prompt")
    p_gm.add_argument("--model", default="lyria-3-clip-preview", choices=["lyria-3-clip-preview", "lyria-3.5"])
    p_gm.add_argument("--output", "-o", default=None)

    p_web = sub.add_parser("web", help="Launch the Gradio browser audio studio")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=7860)
    p_web.add_argument("--share", action="store_true", help="Create a public Gradio share link")

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    handlers = {
        "devices": cmd_devices,
        "separate": cmd_separate,
        "batch": cmd_batch,
        "tts": cmd_tts,
        "clone-voice": cmd_clone_voice,
        "google-audio": cmd_google_audio,
        "google-music": cmd_google_music,
        "web": cmd_web,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
