# 🎛️ OpenVINO, HuggingFace & Google Gemini Audio Studio (`audio-toolkit`)

A unified Python CLI and Gradio Browser Studio for hardware-accelerated stem separation, vocal isolation, zero-shot voice cloning, expressive personality text-to-speech, and musical analysis.

---

## ✨ Features

### 1. 🎙️ OpenVINO Stem Separator & Vocal Isolator (`modules/separator.py`, `modules/openvino_engine.py`)
- **Accelerated Inference**: Runs **HTDemucs** (`htdemucs_ft` 4-stem, `htdemucs` fast, `htdemucs_6s` 6-stem) via `onnxruntime-openvino` (`OpenVINOExecutionProvider`) or native OpenVINO IR (`.xml`/`.bin`) overlap-add inference, plus optional **BS-RoFormer** studio vocal models.
- **Fast 2-Stem Vocal Mode**: Runs only the `vocals` specialist model (`htdemucs_ft_vocals.onnx`) and computes phase-aligned `instrumental = mix - vocals` (4× faster).
- **DAW / Bitwig-Ready Audio Analysis (`modules/analyzer.py`)**: Detects **BPM**, **Musical Key** (`musetric/skey-onnx` Deezer ChromaNet + Krumhansl-Schmuckler), **Beat-Synchronous Chords**, and **Time Signature**.
- **YouTube & Real-Debrid Downloader (`modules/downloader.py`)**: Paste any YouTube URL to extract highest-quality WAV audio and separate stems directly.

### 2. 🧬 HuggingFace Voice Cloning & Personality TTS (`modules/hf_voice_cloner.py`)
- **100% Local ONNX TTS**: Powered by **`Kokoro-82M-v1.0-ONNX`** (`24 kHz` output, 54 voices across English, French, Spanish, Italian, Japanese, Mandarin).
- **Curated Personality Selector**: 13 built-in personalities including historical/iconic HuggingFace cloned voices (*Vincent Price*, *Jane Goodall*, *Amelia Earhart*) and multi-voice weighted blends (*Deep Movie Trailer Baritone*, *Warm Studio Narrator*, *British Royal Broadcaster*, *Gritty Noir Detective*, *Cyberpunk Synth/EDM Vocalist*, *Late-Night Lo-Fi Guide*, etc.).
- **Zero-Shot Voice Cloning (`inno-kokoro` ONNX)**: Clone any speaker's voice locally in ~1 second from a 3–30s reference audio clip (or directly from an isolated `vocals.wav` stem!) with zero PyTorch or GPU requirement.
- **Cloud F5-TTS Bridge**: Optional 1-click zero-shot flow-matching voice cloning via public HuggingFace Spaces (`gradio_client`).

### 3. ✨ Google Gemini 3.8 Audio Engine (`modules/google_audio.py`)
Built on the official **`google-genai`** SDK (`Interactions API v1beta`):
- **Gemini 3.8 Flash TTS (`gemini-3.8-flash-tts`, `gemini-3.8-flash-lite-tts`)**: 30 Google Studio Voices (`Kore`, `Puck`, `Charon`, `Fenrir`, `Aoede`, `Zephyr`, `Leda`, `Orus`, etc.), 10 Personality Delivery Presets via `speech_metadata` annotations, and inline vocal tags (`<short pause>`, `<laugh>`, `<sigh>`, `<breath>`).
- **Google Voice Design & Voice Replication (`client.voices.create`)**:
  - **Voice Design (`type="prompted"`)**: Create persistent custom voice personas from a text description.
  - **Voice Replication (`type="replicated"`)**: Clone a speaker using reference + consent audio.
- **Gemini 3.5 Transcribe & Producer Intelligence**: Multi-speaker transcription (`gemini-3.5-transcribe`) and producer mix/arrangement/lyric analysis (`gemini-3.8-flash`).
- **Google Lyria 3.5 Music Generator**: Generate 44.1 kHz stereo loops (`lyria-3-clip-preview`) or full tracks (`lyria-3.5`) from text prompts.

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
# Inspect OpenVINO runtime & devices
.venv/bin/python cli.py devices

# Isolate Vocals + Instrumental with OpenVINO & run BPM/Key/Chord analysis
.venv/bin/python cli.py separate song.mp3 --mode vocals --engine openvino --analyze

# Speak using a HuggingFace Personality (Local ONNX)
.venv/bin/python cli.py tts "Welcome back to the studio!" --engine hf \
  --personality "🎬 Deep Movie Trailer Voice — Onyx & George Blend (Cinematic Baritone)"

# Clone any voice clip (or isolated vocals.wav) into a new persistent personality
.venv/bin/python cli.py clone-voice output/song/vocals.wav --name "LeadSinger" \
  --preview "Testing my newly cloned vocal personality!"

# Synthesize expressive speech with Google Gemini 3.8 Flash TTS
.venv/bin/python cli.py tts "You're locked into the midnight frequency. <short pause> Enjoy the ride." \
  --engine google --personality "🎙️ Late-Night Radio DJ (Smooth, Charismatic, Warm)"
```
