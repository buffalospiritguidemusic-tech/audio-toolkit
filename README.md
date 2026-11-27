# 🎛️ OpenVINO, Song DNA™, HuggingFace & Google Gemini Audio Studio (`audio-toolkit`)

A unified 8-tab Gradio Browser Studio and Python CLI for hardware-accelerated stem separation, vocal isolation, **💎 Premium Song DNA™ harmonic/melodic intelligence**, real-time WebAudio spectrographs, zero-shot voice cloning, expressive personality text-to-speech, LoRA/AudioCraft dataset curation, genre-crossover style remixing, the **Fleetwood Mac *Rumours* Artist Sonic Data Lab**, and the **Buffalo Spirit Guide Automated Audio-Reactive Video Visualizer**.

---

## ✨ Studio Modules & Tabs

### 1. 🎙️ OpenVINO Stem Separator & Prominent BPM/Key HUD (`modules/separator.py`, `modules/openvino_engine.py`)
- **Accelerated Inference**: Runs **HTDemucs** (`htdemucs_ft` 4-stem, `htdemucs` fast, `htdemucs_6s` 6-stem) via `onnxruntime-openvino` (`OpenVINOExecutionProvider`) or native OpenVINO IR (`.xml`/`.bin`) overlap-add inference, plus optional **BS-RoFormer** studio vocal models.
- **Prominent Studio HUD Banner**: Highlights **BPM** (plus Half-Time & Double-Time), **Musical Key**, **Camelot Wheel & OpenKey DJ Mix Codes**, **Functional Roman Numeral Chord Loop**, and **Melodic Vocal/Lead Range**.

### 2. 💎 Flagship Premium Feature: Song DNA™ & Spectrograph Lab (`modules/analyzer.py`, `modules/spectral_scope.py`)
- **Deep Harmonic & Melodic Intelligence**:
  - **Harmonic Architecture**: Beat-synchronous chord loops, functional Roman numerals (`i - VI - III - VII`), **Modal Character** detection (*Dorian*, *Aeolian*, *Harmonic Minor*, *Mixolydian*, *Lydian*, *Ionian*, *Phrygian*), HPSS Harmonic-to-Percussive energy ratio, and 6-D Euler Tonnetz tension.
  - **Melodic Pitch Contour**: Extracts lead/vocal fundamental frequency trajectory (`Hz` & MIDI notes), lowest-to-highest note span in semitones, phrase arch direction (*Arch*, *Ascending*, *Descending*, *Undulating Wave*, *Hypnotic Ostinato*), and stepwise vs. leap interval percentages.
  - **6-Axis Song DNA™ Polar Radar & Hex Signature**: Scores *Groove & Drive*, *Spectral Brightness*, *Harmonic Richness*, *Melodic Expressiveness*, *Dynamic Punch*, and *Rhythmic Syncopation* (`0–100`) and generates a deterministic ID (e.g. `DNA-8A-124BPM-MIN-2140HZ`).
- **4-Panel Spectrograph Suite & Real-Time WebAudio Scope**:
  - **Static 4-Panel Spectrograph**: Mel-Frequency Spectrogram (dB) with overlaid cyan F0 Melodic Pitch Contour, Constant-Q Harmonic Chromagram, HPSS Harmonic vs. Percussive Waveform + Beat Grid, and 6-D Euler Tonnetz.
  - **Live Browser WebAudio Visualizer**: Always-on top bar featuring a real-time **64-Band FFT Spectrum Analyzer**, **Scrolling Waterfall Spectrograph**, and **Phase/Waveform Oscilloscope** that auto-attaches whenever any audio player on the page plays (or via **🎙️ Live Mic Input**).

### 3. 🧬 HuggingFace Voice Cloning & Personality TTS (`modules/hf_voice_cloner.py`)
- **100% Local ONNX TTS**: Powered by **`Kokoro-82M-v1.0-ONNX`** (`24 kHz` output, 54 voices) + **13 Curated Personalities** (*Vincent Price*, *Jane Goodall*, *Amelia Earhart*, *Deep Movie Trailer Baritone*, *British Royal Broadcaster*, *Noir Detective*, etc.).
- **Zero-Shot Voice Cloning (`inno-kokoro` ONNX)**: Clone any voice locally in ~1 second from a 3–30s clip (or send `vocals.wav` directly from Tab 1!).

### 4. ✨ Google Gemini 3.8 Audio Engine (`modules/google_audio.py`)
- **Gemini 3.8 Flash TTS (`gemini-3.8-flash-tts`, `gemini-3.8-flash-lite-tts`)**: 30 Google Studio Voices, 10 Personality Delivery Presets via `speech_metadata` annotations, and inline vocal tags (`<short pause>`, `<laugh>`, `<sigh>`, `<breath>`).
- **Voice Design & Voice Replication (`client.voices.create`)**, **Gemini 3.5 Transcribe (`gemini-3.5-transcribe`)**, **Producer Analysis (`gemini-3.8-flash`)**, and **Google Lyria 3.5 Music Generation (`lyria-3-clip-preview`, `lyria-3.5`)**.

### 5. 🎛️ Music Dataset Curator & Genre-Crossover Style Remixer (`modules/dataset_builder.py`, `modules/style_remixer.py`)
- **Bar-Aligned LoRA / AudioCraft / RVC Slicer**: Ingests local songs, album folders, or URLs, slices on exact 4-bar / 8-bar downbeats, normalizes loudness, strips silence, and exports `.wav` + `.txt` + `metadata.jsonl` + `style_profile.json`.
- **Genre-Crossover Remixer**: Crosses any Artist/Album DNA (e.g. *🌶️ Red Hot Chili Peppers — Californication*) with any Target Genre (*🌴 Tropical House*, *🌌 Melodic Techno*, *🥁 Liquid D&B*, *🌆 Synthwave*, *☕ Lo-Fi Boom-Bap*, *🕺 Nu-Disco*, *🔥 Afro House*) via Local OpenVINO Stem-Guided Re-Grooving or Google Lyria 3.5.

### 6. 📊 Artist Sonic Data Lab — Fleetwood Mac *Rumours* Engine (`modules/artist_data_lab.py`)
- Integrates the **Fleetwood Mac *Rumours* (1977)** 10-feature acoustic dataset (`rumours_analysis_results.csv`):
  - **Z-Scored Acoustic Fingerprint Heatmaps**, **Mood Quadrants Scatter Explorer**, **k-Nearest-Neighbours (`k-NN`) Sonic Similarity Recommender**, and **Pearson Correlation Matrix**.
  - **Custom Track Benchmark**: Upload any song or paste a YouTube link to benchmark its 10-D acoustic vector directly against *Rumours* and find its closest sonic neighbours on the album.

### 7. 🎬 Automated Audio-Reactive Video Visualizer Studio (`modules/video_visualizer.py`, `modules/bsg_*.py`)
- Integrates the **Claude + Buffalo Spirit Guide** procedural audio-reactive video engine:
  - **3 Procedural Art Styles**: *Painted Southwestern Buffalo Skull + Rotating Medicine Wheel (`bsg_skull2.py`)*, *Neon Ornamental Carved Skull + Mandala (`bsg_skull.py`)*, and *Shaggy Neon Buffalo Head (`bsg_head.py`)*.
  - **Audio-Reactive Visuals**: Tracks FFT Kick (`30–120 Hz`), Bass (`120–400 Hz`), Highs (`3–14 kHz`), and 32-band EQ spectrum to drive skull scale, spirit-eye glow, medicine wheel / mandala rotation, scrolling perspective synth-grid, beat shockwave rings, starfield particles, and 32-band FFT spectrum equalizer bars.
  - **Instant PNG Frame Preview & Full H.264 + 320k AAC MP4 Video Rendering**.

---

## 🚀 Quickstart & CLI Commands

```bash
# Launch the 8-Tab Gradio Web Studio (http://127.0.0.1:7860)
.venv/bin/python cli.py web

# Run Premium Song DNA™, Harmonic/Melodic Analysis & 4-Panel Spectrograph Suite
.venv/bin/python cli.py song-dna song.mp3

# Run the Fleetwood Mac 'Rumours' Sonic Data Lab & benchmark your own track against it
.venv/bin/python cli.py artist-lab --seed "The Chain" --track song.mp3

# Render an automated audio-reactive Buffalo Spirit Guide visualizer video (MP4)
.venv/bin/python cli.py visualizer song.wav --art painted --dur 15 --res 1280x720
```
