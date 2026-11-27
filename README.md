# 🎛️ OpenVINO, HuggingFace & Google Gemini Audio Studio (`audio-toolkit`)

A unified Python CLI and Gradio Browser Studio for hardware-accelerated stem separation, vocal isolation, zero-shot voice cloning, expressive personality text-to-speech, automated LoRA/AudioCraft music dataset curation, and genre-crossover style remixing.

---

## ✨ Features

### 1. 🎙️ OpenVINO Stem Separator & Vocal Isolator (`modules/separator.py`, `modules/openvino_engine.py`)
- **Accelerated Inference**: Runs **HTDemucs** (`htdemucs_ft` 4-stem, `htdemucs` fast, `htdemucs_6s` 6-stem) via `onnxruntime-openvino` (`OpenVINOExecutionProvider`) or native OpenVINO IR (`.xml`/`.bin`) overlap-add inference, plus optional **BS-RoFormer** studio vocal models.
- **Fast 2-Stem Vocal Mode**: Runs only the `vocals` specialist model (`htdemucs_ft_vocals.onnx`) and computes phase-aligned `instrumental = mix - vocals` (4× faster).
- **DAW / Bitwig-Ready Audio Analysis (`modules/analyzer.py`)**: Detects **BPM**, **Musical Key** (`musetric/skey-onnx` Deezer ChromaNet + Krumhansl-Schmuckler), **Beat-Synchronous Chords**, and **Time Signature**.

### 2. 🧬 HuggingFace Voice Cloning & Personality TTS (`modules/hf_voice_cloner.py`)
- **100% Local ONNX TTS**: Powered by **`Kokoro-82M-v1.0-ONNX`** (`24 kHz` output, 54 voices across English, French, Spanish, Italian, Japanese, Mandarin).
- **Curated Personality Selector**: 13 built-in personalities including historical/iconic HuggingFace cloned voices (*Vincent Price*, *Jane Goodall*, *Amelia Earhart*) and multi-voice weighted blends (*Deep Movie Trailer Baritone*, *Warm Studio Narrator*, *British Royal Broadcaster*, *Gritty Noir Detective*, *Cyberpunk Synth/EDM Vocalist*, *Late-Night Lo-Fi Guide*, etc.).
- **Zero-Shot Voice Cloning (`inno-kokoro` ONNX)**: Clone any speaker's voice locally in ~1 second from a 3–30s reference audio clip (or directly from an isolated `vocals.wav` stem!) with zero PyTorch or GPU requirement.

### 3. ✨ Google Gemini 3.8 Audio Engine (`modules/google_audio.py`)
Built on the official **`google-genai`** SDK (`Interactions API v1beta`):
- **Gemini 3.8 Flash TTS (`gemini-3.8-flash-tts`, `gemini-3.8-flash-lite-tts`)**: 30 Google Studio Voices, 10 Personality Delivery Presets via `speech_metadata` annotations, and inline vocal tags (`<short pause>`, `<laugh>`, `<sigh>`, `<breath>`).
- **Google Voice Design & Voice Replication (`client.voices.create`)**: Create custom voices from natural language prompts or replicate voices from reference + consent audio.
- **Gemini 3.5 Transcribe & Producer Intelligence**: Multi-speaker transcription (`gemini-3.5-transcribe`) and producer mix/arrangement/lyric analysis (`gemini-3.8-flash`).
- **Google Lyria 3.5 Music Generator**: Generate 44.1 kHz stereo loops (`lyria-3-clip-preview`) or full tracks (`lyria-3.5`).

### 4. 🎛️ Music Dataset Curator & Genre-Crossover Style Remixer (`modules/dataset_builder.py`, `modules/style_remixer.py`)
- **Automated Training Dataset Builder & Beat/Bar Slicer**:
  - Ingests local songs, entire album folders, or URLs (YouTube, SoundCloud, Bandcamp, Suno via `yt-dlp`).
  - Slices audio on **exact musical bar/downbeat boundaries** (e.g. 4-bar or 8-bar loops) or fixed second windows, normalizes loudness, strips silent bars, optionally splits stems via OpenVINO, and exports training packages for **ACE-Step / Stable Audio Open LoRA** (`.wav` + `.txt` + `metadata.jsonl`), **Meta AudioCraft / MusicGen** (`32 kHz` + JSON sidecars), **RVC / Singing Voice Conversion** (`40 kHz` mono vocal phrases), or **Bitwig Studio Bar Loops**.
- **Musical DNA Extraction & Genre-Crossover Remixer**:
  - Aggregates an album or artist's **Musical DNA** (`style_profile.json`: median BPM, dominant keys, signature chord progressions, spectral timbre) and includes built-in blueprints like **🌶️ Red Hot Chili Peppers — Californication (1999 Album DNA)**.
  - Crosses any Source DNA with any Target Genre (**🌴 Tropical House**, **🌌 Melodic Techno**, **🥁 Liquid Drum & Bass**, **🌆 80s Synthwave**, **☕ Lo-Fi Boom-Bap**, **🕺 Nu-Disco**, **🔥 Afro House**) via either **Local OpenVINO Stem-Guided Genre Transformation** (time-stretching harmonic/vocal stems + beat-locked target genre percussion, marimba plucks & sidechain groove) or **Google Lyria 3.5**.

---

## 🚀 Quickstart

```bash
# 1. Create and populate virtual environment
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. (Optional) Configure API keys in .env
cp .env.example .env

# 3. Launch the Gradio Web Studio (http://127.0.0.1:7860)
.venv/bin/python cli.py web
```

### CLI Examples

```bash
# Chop an album/folder into 8-bar LoRA training slices + metadata.jsonl + Musical DNA profile
.venv/bin/python cli.py build-dataset --name "RHCP_Californication" \
  --folder ~/Music/Californication --artist "Red Hot Chili Peppers, Californication style" \
  --genre "melodic funk rock, clean Stratocaster" --bars 8

# Reimagine RHCP Californication as a 114 BPM Tropical House track
.venv/bin/python cli.py remix \
  --source "🌶️ Red Hot Chili Peppers — Californication (1999 Album DNA)" \
  --genre "🌴 Tropical House (Kygo / Thomas Jack — 114 BPM Sun-Drenched Marimbas & Plucked Synths)" \
  --track "/path/to/song.mp3" --duration 25
```
