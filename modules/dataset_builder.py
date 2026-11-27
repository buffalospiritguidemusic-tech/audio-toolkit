"""
modules/dataset_builder.py
──────────────────────────
Automated Music Dataset Curator, Beat-Synchronous Bar Slicer & LoRA Training Package Exporter.

Workflow:
  1. Multi-Source Audio Ingestion:
     • Local tracks or entire album/artist folders (WAV, MP3, FLAC, M4A, OGG)
     • URL lists (YouTube / SoundCloud / Bandcamp / Beatport previews / Suno links via `yt-dlp`)
  2. Optional OpenVINO Stem Separation:
     • Automatically splits tracks into `full_mix`, `vocals`, `instrumental`, `drums`, `bass`, `other`
       so you can train stem-specific LoRAs, vocal RVC models, or full-mix diffusion generators.
  3. Training Target Presets & Beat/Bar-Aligned Slicing:
     • `ace_step_lora` / `stable_audio_lora`: 44.1 kHz Stereo, 8-bar or 15s–30s chunks + rich text prompt `.txt` + `metadata.jsonl`
     • `musicgen_audiocraft`: 32 kHz Stereo, 15s–30s chunks + AudioCraft `.json` sidecars (`key`, `bpm`, `chords`, `description`)
     • `rvc_svc_vocal`: 40 kHz Mono, 4s–10s voiced vocal phrases (silence stripped) for singing voice cloning
     • `bitwig_bar_loops`: 44.1 kHz Stereo, exact 4-bar or 8-bar beat-synced loops named with BPM & Key
  4. Automatic Musical DNA Extraction (`style_profile.json`):
     • Aggregates median/mean BPM, dominant musical keys, chord progressions, spectral brightness,
       and auto-captions every slice (or enriches captions via Google Gemini 3.8 Flash).
"""
from __future__ import annotations

import json
import logging
import shutil
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

import librosa
import numpy as np
import soundfile as sf

from config import DATASETS_DIR
from modules.analyzer import analyze
from modules.downloader import download_youtube
from modules.separator import separate

logger = logging.getLogger(__name__)

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aif", ".aiff", ".opus"}

TRAINING_PRESETS: dict[str, dict] = {
    "ACE-Step / Stable Audio Open LoRA (44.1kHz Stereo, 8-Bar / 20s Chunks + .txt & metadata.jsonl)": {
        "id": "ace_step_lora",
        "sample_rate": 44100,
        "mono": False,
        "default_bars": 8,
        "default_sec": 20.0,
        "min_sec": 4.0,
        "max_sec": 30.0,
        "description": "Ideal for fine-tuning Stable Audio Open, ACE-Step, or Riffusion LoRAs on an artist, album, or genre.",
    },
    "MusicGen / AudioCraft Fine-Tuning (32kHz Stereo, 15s Chunks + AudioCraft JSON Sidecars)": {
        "id": "musicgen_audiocraft",
        "sample_rate": 32000,
        "mono": False,
        "default_bars": 8,
        "default_sec": 15.0,
        "min_sec": 5.0,
        "max_sec": 30.0,
        "description": "Matches Meta AudioCraft / MusicGen training specs with per-chunk JSON metadata (bpm, key, chords, description).",
    },
    "RVC / Singing Voice Conversion Dataset (40kHz Mono, 4–10s Isolated Vocal Phrases)": {
        "id": "rvc_svc_vocal",
        "sample_rate": 40000,
        "mono": True,
        "default_bars": 4,
        "default_sec": 7.0,
        "min_sec": 2.5,
        "max_sec": 12.0,
        "description": "Isolates vocals via OpenVINO, strips silent bars, and slices 4–10s singing phrases for RVC v2 / So-VITS-SVC / Diff-SVC.",
    },
    "Bitwig Studio / DAW Bar-Locked Stem Loops (44.1kHz Stereo, Exact 4 or 8 Bar Loops)": {
        "id": "bitwig_bar_loops",
        "sample_rate": 44100,
        "mono": False,
        "default_bars": 8,
        "default_sec": 16.0,
        "min_sec": 2.0,
        "max_sec": 60.0,
        "description": "Slices songs and stems on exact downbeat bar boundaries so every loop drops cleanly onto the Bitwig timeline.",
    },
}


def _slugify(text: str) -> str:
    s = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in text.strip())
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_") or "dataset"


def _normalize_lufs_approx(audio: np.ndarray, target_rms_db: float = -14.0, peak_ceiling_db: float = -1.0) -> np.ndarray:
    """
    RMS-normalize an audio array (channels, samples) or (samples,) to `target_rms_db`
    with a hard peak limiter at `peak_ceiling_db` so training slices have consistent loudness.
    """
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < 1e-6:
        return audio
    target_rms = 10.0 ** (target_rms_db / 20.0)
    gain = min(target_rms / rms, 10.0)  # cap max boost at +20 dB
    out = audio * gain
    peak_ceiling = 10.0 ** (peak_ceiling_db / 20.0)
    peak = float(np.max(np.abs(out)))
    if peak > peak_ceiling:
        out = out * (peak_ceiling / peak)
    return out.astype(np.float32)


def _is_silent_chunk(audio: np.ndarray, min_rms_db: float = -42.0) -> bool:
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms <= 1e-8:
        return True
    db = 20.0 * np.log10(rms)
    return db < min_rms_db


def _compute_slice_intervals(
    total_samples: int,
    sr: int,
    beats_sec: list[float],
    time_sig: str,
    slicing_mode: str,
    bars_per_slice: int,
    fixed_sec: float,
    overlap_ratio: float,
    min_sec: float,
    max_sec: float,
) -> list[tuple[int, int, str]]:
    """
    Return a list of (start_sample, end_sample, slice_label) intervals.
    If `slicing_mode == "bars"` and enough beats were detected, slices on exact bar boundaries!
    """
    beats_per_bar = 3 if time_sig == "3/4" else 4
    beats_per_chunk = max(4, bars_per_slice * beats_per_bar)

    intervals: list[tuple[int, int, str]] = []
    if slicing_mode == "bars" and len(beats_sec) >= beats_per_chunk + 1:
        step_beats = max(beats_per_bar, int(round(beats_per_chunk * (1.0 - overlap_ratio))))
        bar_idx = 1
        for i in range(0, len(beats_sec) - beats_per_chunk, step_beats):
            t0 = beats_sec[i]
            t1 = beats_sec[min(i + beats_per_chunk, len(beats_sec) - 1)]
            dur = t1 - t0
            if dur < min_sec or dur > max_sec * 1.35:
                continue
            s0 = max(0, int(round(t0 * sr)))
            s1 = min(total_samples, int(round(t1 * sr)))
            if s1 > s0:
                intervals.append((s0, s1, f"bars_{bar_idx:03d}_{bar_idx + bars_per_slice - 1:03d}"))
            bar_idx += max(1, step_beats // beats_per_bar)

    if not intervals:
        # Fallback or explicit fixed-seconds slicing
        chunk_samples = int(round(fixed_sec * sr))
        hop_samples = max(1, int(round(chunk_samples * (1.0 - overlap_ratio))))
        min_samples = int(round(min_sec * sr))
        idx = 1
        for s0 in range(0, max(1, total_samples - min_samples), hop_samples):
            s1 = min(total_samples, s0 + chunk_samples)
            if (s1 - s0) >= min_samples:
                intervals.append((s0, s1, f"chunk_{idx:03d}"))
                idx += 1
            if s1 >= total_samples:
                break

    return intervals


def _spectral_descriptors(audio_mono: np.ndarray, sr: int) -> dict[str, str]:
    """Compute lightweight spectral mood/timbre tags for training prompts."""
    try:
        centroid = float(np.mean(librosa.feature.spectral_centroid(y=audio_mono, sr=sr)))
        rms = float(np.sqrt(np.mean(audio_mono ** 2)))
        tone = "bright, crisp high-end" if centroid > 2600 else ("warm, mid-focused" if centroid > 1400 else "deep, dark low-end")
        energy = "high-energy dynamic" if rms > 0.14 else ("moderate groove" if rms > 0.06 else "intimate atmospheric")
        return {"timbre": tone, "energy": energy, "centroid_hz": round(centroid, 1)}
    except Exception:
        return {"timbre": "balanced studio timbre", "energy": "steady groove", "centroid_hz": 1800.0}


def build_music_dataset(
    dataset_name: str,
    audio_files: list[str | Path] | None = None,
    folder_path: str | Path | None = None,
    urls: list[str] | None = None,
    artist_or_style_tag: str = "",
    genre_tags: str = "",
    preset_label: str = next(iter(TRAINING_PRESETS.keys())),
    slicing_mode: str = "bars",
    bars_per_slice: int = 8,
    fixed_seconds: float = 15.0,
    overlap_ratio: float = 0.0,
    include_full_mix: bool = True,
    separate_stems_mode: str = "none",
    stems_to_include: list[str] | None = None,
    normalize_audio: bool = True,
    skip_silence: bool = True,
    use_gemini_captions: bool = False,
    gemini_api_key: Optional[str] = None,
    create_zip: bool = True,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict:
    """
    Ingest songs (local files, folder, or URLs), analyze BPM/Key/Chords, optionally split stems
    with OpenVINO, chop into bar-aligned or fixed-second training chunks, generate `.txt` captions
    and `metadata.jsonl` manifests, and save a reusable `style_profile.json` for Genre-Crossover generation.
    """
    slug = _slugify(dataset_name or artist_or_style_tag or f"dataset_{int(time.time())}")
    ds_dir = DATASETS_DIR / slug
    raw_dl_dir = ds_dir / "_raw_downloads"
    stems_cache_dir = ds_dir / "_stems"
    slices_dir = ds_dir / "slices"
    slices_dir.mkdir(parents=True, exist_ok=True)

    preset = TRAINING_PRESETS.get(preset_label) or next(iter(TRAINING_PRESETS.values()))
    target_sr = int(preset["sample_rate"])
    target_mono = bool(preset["mono"])
    min_sec = float(preset["min_sec"])
    max_sec = float(preset["max_sec"])

    # RVC preset forces vocal separation if user left stems on "none"
    if preset["id"] == "rvc_svc_vocal" and separate_stems_mode == "none":
        separate_stems_mode = "vocals"
        include_full_mix = False
        stems_to_include = ["vocals"]

    # 1. Gather all input audio tracks
    source_tracks: list[Path] = []
    if audio_files:
        for f in audio_files:
            p = Path(f).expanduser().resolve()
            if p.exists() and p.is_file():
                source_tracks.append(p)

    if folder_path and str(folder_path).strip():
        fp = Path(folder_path).expanduser().resolve()
        if fp.is_dir():
            for p in sorted(fp.rglob("*")):
                if p.is_file() and p.suffix.lower() in AUDIO_EXTS and "_stems" not in p.parts and "slices" not in p.parts:
                    source_tracks.append(p)
        elif fp.is_file() and fp.suffix.lower() in AUDIO_EXTS:
            source_tracks.append(fp)

    if urls:
        clean_urls = [u.strip() for u in urls if u and u.strip()]
        raw_dl_dir.mkdir(parents=True, exist_ok=True)
        for u_idx, url in enumerate(clean_urls, 1):
            if progress_cb:
                progress_cb(5, f"Downloading URL {u_idx}/{len(clean_urls)}: {url} …")
            try:
                dl_path = download_youtube(url, output_dir=raw_dl_dir, audio_format="wav")
                source_tracks.append(dl_path)
            except Exception as exc:
                logger.warning("Failed to download URL '%s': %s", url, exc)

    # Deduplicate while preserving order
    seen_paths: set[Path] = set()
    unique_tracks: list[Path] = []
    for p in source_tracks:
        if p not in seen_paths:
            seen_paths.add(p)
            unique_tracks.append(p)

    if not unique_tracks:
        raise ValueError("No valid audio files or URLs were found to build the dataset.")

    all_slice_records: list[dict] = []
    track_summaries: list[dict] = []
    bpms: list[float] = []
    keys_counter: Counter = Counter()
    chords_counter: Counter = Counter()
    timbre_counter: Counter = Counter()

    for t_idx, track_path in enumerate(unique_tracks, 1):
        base_pct = 10 + int(75 * (t_idx - 1) / len(unique_tracks))
        if progress_cb:
            progress_cb(base_pct, f"[{t_idx}/{len(unique_tracks)}] Analyzing BPM, Key & Chords: {track_path.name} …")

        # Run musical analysis on the original song
        meta = analyze(track_path, output_dir=ds_dir / "_analysis" / _slugify(track_path.stem), save_json=True)
        bpm = float(meta.get("bpm", 120.0))
        key_str = str(meta.get("key", "C Major"))
        time_sig = str(meta.get("time_signature", "4/4"))
        beats_sec = meta.get("beats_sec", [])
        track_chords = [c["chord"] for c in meta.get("chords", []) if c.get("chord") and c["chord"] != "N/A"]

        bpms.append(bpm)
        keys_counter[key_str] += 1
        for ch in track_chords[:32]:
            chords_counter[ch] += 1

        # Optional Gemini 3.8 Flash track-level style description
        gemini_track_caption = ""
        if use_gemini_captions:
            try:
                from modules.google_audio import google_transcribe_or_understand
                gemini_track_caption = google_transcribe_or_understand(
                    track_path,
                    task="analyze",
                    custom_prompt=(
                        "Write a concise 2-sentence music training caption for this track describing "
                        "its exact genre, groove, guitar/synth/drum tone, vocal style, and production vibe. "
                        "Do not include markdown bullets."
                    ),
                    api_key=gemini_api_key,
                ).strip().replace("\n", " ")
            except Exception as exc:
                logger.warning("Gemini captioning skipped for %s: %s", track_path.name, exc)

        # Determine which audio layers (full_mix + separated stems) to slice for this track
        layers_to_slice: dict[str, Path] = {}
        if include_full_mix:
            layers_to_slice["full_mix"] = track_path

        if separate_stems_mode in ("vocals", "4stem", "6stem"):
            if progress_cb:
                progress_cb(base_pct + 5, f"[{t_idx}/{len(unique_tracks)}] Separating stems ({separate_stems_mode}) via OpenVINO …")
            stem_out_dir = stems_cache_dir / _slugify(track_path.stem)
            separated = separate(
                audio_path=track_path,
                engine="openvino",
                mode=separate_stems_mode,  # type: ignore[arg-type]
                output_format="wav",
                output_dir=stem_out_dir,
            )
            for s_name, s_path in separated.items():
                if s_name.startswith("_"):
                    continue
                if stems_to_include is None or s_name in stems_to_include:
                    layers_to_slice[s_name] = s_path

        if not layers_to_slice:
            layers_to_slice["full_mix"] = track_path

        # Load reference layer to compute sample intervals
        ref_audio, _ = librosa.load(str(track_path), sr=target_sr, mono=True)
        intervals = _compute_slice_intervals(
            total_samples=len(ref_audio),
            sr=target_sr,
            beats_sec=beats_sec,
            time_sig=time_sig,
            slicing_mode=slicing_mode,
            bars_per_slice=bars_per_slice,
            fixed_sec=fixed_seconds,
            overlap_ratio=overlap_ratio,
            min_sec=min_sec,
            max_sec=max_sec,
        )

        track_slice_count = 0
        for layer_name, layer_path in layers_to_slice.items():
            y, _ = librosa.load(str(layer_path), sr=target_sr, mono=target_mono)
            # Ensure shape is (samples, channels) for soundfile writing
            if y.ndim == 1:
                y_write = y
                y_mono = y
            else:
                y_write = y.T
                y_mono = y.mean(axis=0)

            layer_dir = slices_dir / layer_name
            layer_dir.mkdir(parents=True, exist_ok=True)

            for s0, s1, slice_tag in intervals:
                chunk_mono = y_mono[s0:s1]
                if skip_silence and _is_silent_chunk(chunk_mono):
                    continue

                chunk_data = y_write[s0:s1] if y_write.ndim == 1 else y_write[s0:s1, :]
                if normalize_audio:
                    chunk_data = _normalize_lufs_approx(chunk_data)

                t_start_sec = round(s0 / target_sr, 2)
                t_end_sec = round(s1 / target_sr, 2)
                dur_sec = round((s1 - s0) / target_sr, 2)

                # Extract chords active during this slice window
                slice_chords = [
                    c["chord"]
                    for c in meta.get("chords", [])
                    if t_start_sec <= float(c.get("time_sec", 0.0)) <= t_end_sec and c.get("chord") != "N/A"
                ]
                # Deduplicate consecutive identical chords
                compact_chords: list[str] = []
                for ch in slice_chords:
                    if not compact_chords or compact_chords[-1] != ch:
                        compact_chords.append(ch)
                chord_prog_str = " - ".join(compact_chords[:8]) if compact_chords else (" - ".join(track_chords[:4]) or "N/A")

                spec_info = _spectral_descriptors(chunk_mono, target_sr)
                timbre_counter[spec_info["timbre"]] += 1

                clean_bpm = int(round(bpm))
                clean_key = key_str.replace(" ", "").replace("/", "-")
                fname_base = f"{_slugify(track_path.stem)}_{layer_name}_{slice_tag}_{clean_bpm}bpm_{clean_key}"
                wav_path = layer_dir / f"{fname_base}.wav"
                sf.write(str(wav_path), chunk_data, target_sr, subtype="PCM_24")

                # Build rich training prompt caption
                prompt_parts = []
                if artist_or_style_tag and artist_or_style_tag.strip():
                    prompt_parts.append(artist_or_style_tag.strip())
                if genre_tags and genre_tags.strip():
                    prompt_parts.append(genre_tags.strip())
                layer_label = "full mix" if layer_name == "full_mix" else f"isolated {layer_name} stem"
                prompt_parts.append(f"{layer_label}")
                prompt_parts.append(f"{bpm:.1f} BPM")
                prompt_parts.append(f"key of {key_str}")
                prompt_parts.append(f"{time_sig} time")
                if chord_prog_str != "N/A":
                    prompt_parts.append(f"chords {chord_prog_str}")
                prompt_parts.append(f"{spec_info['timbre']}")
                prompt_parts.append(f"{spec_info['energy']}")
                if gemini_track_caption:
                    prompt_parts.append(gemini_track_caption)

                caption_text = ", ".join(prompt_parts)

                # Write sidecar .txt (used by ACE-Step / Stable Audio / Kohya / HuggingFace trainers)
                txt_path = layer_dir / f"{fname_base}.txt"
                txt_path.write_text(caption_text, encoding="utf-8")

                record = {
                    "file_name": str(wav_path.relative_to(ds_dir)),
                    "audio_path": str(wav_path),
                    "text": caption_text,
                    "prompt": caption_text,
                    "source_track": track_path.name,
                    "stem_layer": layer_name,
                    "slice_tag": slice_tag,
                    "start_sec": t_start_sec,
                    "end_sec": t_end_sec,
                    "duration_sec": dur_sec,
                    "sample_rate": target_sr,
                    "channels": 1 if target_mono else 2,
                    "bpm": bpm,
                    "key": key_str,
                    "time_signature": time_sig,
                    "chords": compact_chords[:12],
                    "chord_progression": chord_prog_str,
                    "timbre": spec_info["timbre"],
                    "energy": spec_info["energy"],
                    "artist_style_tag": artist_or_style_tag.strip(),
                    "genre_tags": genre_tags.strip(),
                }
                all_slice_records.append(record)
                track_slice_count += 1

                # If MusicGen / AudioCraft preset, also write sidecar .json next to .wav
                if preset["id"] == "musicgen_audiocraft":
                    ac_json = {
                        "key": key_str,
                        "artist": artist_or_style_tag.strip() or "Unknown",
                        "sample_rate": target_sr,
                        "file_extension": "wav",
                        "description": caption_text,
                        "keywords": genre_tags.strip(),
                        "duration": dur_sec,
                        "bpm": bpm,
                        "chords": chord_prog_str,
                    }
                    (layer_dir / f"{fname_base}.json").write_text(json.dumps(ac_json, indent=2), encoding="utf-8")

        track_summaries.append(
            {
                "track_name": track_path.name,
                "bpm": bpm,
                "key": key_str,
                "time_signature": time_sig,
                "opening_chords": track_chords[:8],
                "gemini_caption": gemini_track_caption,
                "slices_created": track_slice_count,
            }
        )

    # 2. Write HuggingFace AudioFolder `metadata.jsonl` at dataset root
    jsonl_path = ds_dir / "metadata.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in all_slice_records:
            f.write(json.dumps(rec) + "\n")

    # 3. Compute aggregate Musical DNA `style_profile.json` for Genre-Crossover Remixing
    median_bpm = round(float(np.median(bpms)), 1) if bpms else 120.0
    bpm_range = [round(float(min(bpms)), 1), round(float(max(bpms)), 1)] if bpms else [120.0, 120.0]
    top_keys = [k for k, _ in keys_counter.most_common(4)]
    top_chords = [c for c, _ in chords_counter.most_common(8)]
    top_timbres = [t for t, _ in timbre_counter.most_common(3)]

    style_profile = {
        "dataset_name": dataset_name or slug,
        "slug": slug,
        "artist_or_style_tag": artist_or_style_tag.strip() or dataset_name or slug,
        "genre_tags": genre_tags.strip(),
        "training_preset": preset["id"],
        "sample_rate": target_sr,
        "channels": 1 if target_mono else 2,
        "num_source_tracks": len(unique_tracks),
        "num_total_slices": len(all_slice_records),
        "median_bpm": median_bpm,
        "bpm_range": bpm_range,
        "dominant_keys": top_keys,
        "signature_chords": top_chords,
        "dominant_timbres": top_timbres,
        "tracks": track_summaries,
        "created_at": int(time.time()),
        "dataset_dir": str(ds_dir),
        "metadata_jsonl": str(jsonl_path),
    }

    profile_path = ds_dir / "style_profile.json"
    profile_path.write_text(json.dumps(style_profile, indent=2), encoding="utf-8")

    # 4. Optionally bundle slices + metadata into a portable training .zip archive
    zip_path: Optional[Path] = None
    if create_zip and all_slice_records:
        if progress_cb:
            progress_cb(92, "Packaging training slices & metadata.jsonl into ZIP archive …")
        zip_path = ds_dir / f"{slug}_training_dataset.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(jsonl_path, arcname="metadata.jsonl")
            zf.write(profile_path, arcname="style_profile.json")
            for p in sorted(slices_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=str(p.relative_to(ds_dir)))
        style_profile["zip_path"] = str(zip_path)
        profile_path.write_text(json.dumps(style_profile, indent=2), encoding="utf-8")

    if progress_cb:
        progress_cb(100, f"Dataset '{slug}' ready ({len(all_slice_records)} slices across {len(unique_tracks)} track(s))!")

    return style_profile


def list_curated_datasets() -> dict[str, dict]:
    """Return all curated dataset style profiles stored in `datasets/*/style_profile.json`."""
    profiles: dict[str, dict] = {}
    if not DATASETS_DIR.exists():
        return profiles
    for p in sorted(DATASETS_DIR.glob("*/style_profile.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            label = f"📀 [Dataset] {data.get('dataset_name', p.parent.name)} ({data.get('num_total_slices', 0)} slices · {data.get('median_bpm', 120)} BPM · {', '.join(data.get('dominant_keys', [])[:2])})"
            profiles[label] = data
        except Exception:
            continue
    return profiles
