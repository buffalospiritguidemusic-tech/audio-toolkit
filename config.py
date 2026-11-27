"""
Central configuration for AudioToolkit (OpenVINO Stem Separation + Analysis).
All secrets are read from environment variables (or a .env file).
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from the project root if present
load_dotenv(Path(__file__).parent / ".env")

# ── Project paths ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "output"
MODELS_DIR = BASE_DIR / "models"
OV_CACHE_DIR = MODELS_DIR / "openvino_cache"
VOICES_DIR = MODELS_DIR / "cloned_voices"
DATASETS_DIR = BASE_DIR / "datasets"

OUTPUT_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
VOICES_DIR.mkdir(parents=True, exist_ok=True)
DATASETS_DIR.mkdir(parents=True, exist_ok=True)

# Ensure Matplotlib has a writable cache directory inside the workspace
os.environ.setdefault("MPLCONFIGDIR", str(MODELS_DIR / ".mplconfig"))
(MODELS_DIR / ".mplconfig").mkdir(parents=True, exist_ok=True)

# ── Google Gemini Audio Engine ─────────────────────────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
GEMINI_TTS_MODEL: str = os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts")
GEMINI_TRANSCRIBE_MODEL: str = os.getenv("GEMINI_TRANSCRIBE_MODEL", "gemini-3.5-transcribe")
GEMINI_AUDIO_MODEL: str = os.getenv("GEMINI_AUDIO_MODEL", "gemini-3.8-flash")
GEMINI_MUSIC_MODEL: str = os.getenv("GEMINI_MUSIC_MODEL", "lyria-3-clip-preview")

# ── HuggingFace Open-Source TTS & Voice Cloning ────────────────────────────────
HF_TOKEN: str = os.getenv("HF_TOKEN", "")
KOKORO_MODEL_REPO: str = os.getenv("KOKORO_MODEL_REPO", "onnx-community/Kokoro-82M-v1.0-ONNX")
KOKORO_MODEL_FILE: str = os.getenv("KOKORO_MODEL_FILE", "onnx/model_quantized.onnx")
KOKORO_VOICES_REPO: str = os.getenv("KOKORO_VOICES_REPO", "fastrtc/kokoro-onnx")
KOKORO_VOICES_FILE: str = os.getenv("KOKORO_VOICES_FILE", "voices-v1.0.bin")

# ── OpenVINO Runtime Settings ──────────────────────────────────────────────────
# Device: "AUTO" | "CPU" | "GPU" | "NPU"
OV_DEVICE: str = os.getenv("OV_DEVICE", "AUTO")
# Hint: "LATENCY" (interactive single track) | "THROUGHPUT" (batch folder)
OV_PERFORMANCE_HINT: str = os.getenv("OV_PERFORMANCE_HINT", "LATENCY")
# 0 = let OpenVINO choose optimal thread count for your CPU
OV_NUM_THREADS: int = int(os.getenv("OV_NUM_THREADS", "0"))
# Optional path to a local pre-converted OpenVINO IR (.xml) HTDemucs model
OV_LOCAL_IR_PATH: str = os.getenv("OV_LOCAL_IR_PATH", "")

# ── Real-Debrid ────────────────────────────────────────────────────────────────
RD_API_KEY: str = os.getenv("RD_API_KEY", "")
RD_BASE_URL: str = "https://api.real-debrid.com/rest/1.0"
RD_POLL_INTERVAL: int = 5   # seconds between status polls
RD_MAX_WAIT: int = 600       # seconds before giving up on a torrent

# ── Spotify ────────────────────────────────────────────────────────────────────
SPOTIFY_CLIENT_ID: str = os.getenv("SPOTIFY_CLIENT_ID", "")
SPOTIFY_CLIENT_SECRET: str = os.getenv("SPOTIFY_CLIENT_SECRET", "")

# ── Stem Separation ────────────────────────────────────────────────────────────
# Model choices: "htdemucs_ft" (4-stem, best), "htdemucs" (4-stem, faster),
#                "htdemucs_6s" (6-stem: +guitar/piano)
DEFAULT_MODEL: str = "htdemucs_ft"

# Execution provider: "openvino" | "auto" | "cpu" | "cuda" | "dml"
DEFAULT_PROVIDER: str = os.getenv("DEFAULT_PROVIDER", "openvino")

# ── Audio download ─────────────────────────────────────────────────────────────
YT_AUDIO_FORMAT: str = "bestaudio/best"
YT_OUTPUT_TEMPLATE: str = "%(title)s.%(ext)s"

# ── Misc ───────────────────────────────────────────────────────────────────────
KEY_NAMES = [
    "C", "C#/Db", "D", "D#/Eb", "E", "F",
    "F#/Gb", "G", "G#/Ab", "A", "A#/Bb", "B",
]
