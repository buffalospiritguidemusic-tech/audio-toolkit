"""
modules/separator.py
────────────────────
Unified OpenVINO-accelerated stem separation & vocal isolation router:

  Engine 1 — "openvino" (Default):
    • If a local OpenVINO IR (.xml/.bin) model is configured/cached, runs native
      OpenVINO 2026 chunked overlap-add inference via `modules/openvino_engine.py`.
    • Otherwise runs HTDemucs ONNX accelerated via `onnxruntime-openvino`
      (`OpenVINOExecutionProvider`) with automatic CPU fallback.

  Engine 2 — "htdemucs":
    • HTDemucs via `demucs-onnx` (`htdemucs_ft` 4-stem, `htdemucs` fast,
      `htdemucs_6s` 6-stem: drums, bass, other, vocals, guitar, piano).

  Engine 3 — "roformer":
    • BS-RoFormer / MelBand RoFormer (highest vocal isolation SDR: 12.97 dB).

Supports 2-stem vocal/instrumental isolation, 4-stem, and 6-stem separation,
24-bit WAV / FLAC / 320k MP3 export, and ZIP packaging for browser download.
"""
from __future__ import annotations

import logging
import subprocess
import zipfile
from pathlib import Path
from typing import Callable, Literal, Optional

import numpy as np
import soundfile as sf

from config import (
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    OUTPUT_DIR,
    OV_DEVICE,
    OV_LOCAL_IR_PATH,
    OV_NUM_THREADS,
    OV_PERFORMANCE_HINT,
)
from modules.openvino_engine import (
    is_openvino_available,
    is_ort_openvino_available,
    separate_with_openvino_ir,
)

logger = logging.getLogger(__name__)

# ── Type aliases ───────────────────────────────────────────────────────────────
Engine = Literal["openvino", "htdemucs", "roformer"]
Mode = Literal["vocals", "4stem", "6stem"]
OutputFormat = Literal["wav", "flac", "mp3"]

HTDEMUCS_STEMS_4 = ("drums", "bass", "other", "vocals")
HTDEMUCS_STEMS_6 = ("drums", "bass", "other", "vocals", "guitar", "piano")

ROFORMER_MODEL_MAP = {
    "bs_roformer_vocals":        ("AEmotionStudio/roformer-models", "bs_roformer/vocals_viperx/model.safetensors",  "bs_roformer/vocals_viperx/config.yaml"),
    "melband_roformer_vocals":   ("AEmotionStudio/roformer-models", "mel_band_roformer/vocals_kj/model.safetensors", "mel_band_roformer/vocals_kj/config.yaml"),
    "melband_roformer_dereverb": ("AEmotionStudio/roformer-models", "mel_band_roformer/dereverb/model.safetensors",  "mel_band_roformer/dereverb/config.yaml"),
    "melband_roformer_denoise":  ("AEmotionStudio/roformer-models", "mel_band_roformer/denoise/model.safetensors",   "mel_band_roformer/denoise/config.yaml"),
}


# ── Public API ─────────────────────────────────────────────────────────────────

def separate(
    audio_path: str | Path,
    engine: Engine = "openvino",
    mode: Mode = "4stem",
    model: Optional[str] = None,
    stems: list[str] | None = None,
    two_stem: bool = False,
    provider: str = DEFAULT_PROVIDER,
    ov_device: str = OV_DEVICE,
    ov_hint: str = OV_PERFORMANCE_HINT,
    ov_ir_path: Optional[str | Path] = None,
    output_format: OutputFormat = "wav",
    output_dir: Path | None = None,
    create_zip: bool = False,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict[str, Path]:
    """
    Separate an audio file into isolated stems.

    Parameters
    ----------
    audio_path    : path to input audio file (WAV, MP3, FLAC, M4A, OGG)
    engine        : "openvino" (default), "htdemucs", or "roformer"
    mode          : "vocals" (2-stem), "4stem" (vocals/drums/bass/other), "6stem" (+guitar/piano)
    model         : explicit model name override; auto-selected from `mode` if None
    stems         : optional subset of stems to return
    two_stem      : collapse non-vocal stems into "instrumental" (auto-True if mode=="vocals")
    provider      : ONNX execution provider ("openvino", "auto", "cpu", "cuda")
    ov_device     : OpenVINO target device ("AUTO", "CPU", "GPU", "NPU")
    ov_hint       : OpenVINO PERFORMANCE_HINT ("LATENCY" or "THROUGHPUT")
    ov_ir_path    : optional explicit path to a local OpenVINO IR (.xml) model
    output_format : "wav" (24-bit PCM), "flac", or "mp3" (320k via ffmpeg)
    output_dir    : output directory (default: OUTPUT_DIR/<song_stem>/)
    create_zip    : if True, also write `stems.zip` and include `"_zip"` in returned dict
    progress_cb   : optional callable(pct: int, msg: str)
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if mode == "vocals":
        two_stem = True
        if stems is None and engine in ("openvino", "htdemucs"):
            stems = ["vocals"]

    if model is None:
        if engine == "roformer":
            model = "bs_roformer_vocals"
        elif mode == "6stem":
            model = "htdemucs_6s"
        else:
            model = DEFAULT_MODEL

    song_name = audio_path.stem
    if output_dir is None:
        output_dir = OUTPUT_DIR / song_name
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check if native OpenVINO IR model is available when engine == "openvino"
    ir_candidate = Path(ov_ir_path) if ov_ir_path else (Path(OV_LOCAL_IR_PATH) if OV_LOCAL_IR_PATH else None)
    if engine == "openvino" and ir_candidate and ir_candidate.exists() and is_openvino_available():
        stem_names = HTDEMUCS_STEMS_6 if mode == "6stem" else HTDEMUCS_STEMS_4
        stem_arrays, sr = separate_with_openvino_ir(
            audio_path,
            ir_xml_path=ir_candidate,
            stem_names=stem_names,
            device=ov_device,
            performance_hint=ov_hint,
            num_threads=OV_NUM_THREADS,
            progress_cb=progress_cb,
        )
        result = _write_stems(stem_arrays, sr, output_dir, two_stem, output_format, progress_cb)
    elif engine in ("openvino", "htdemucs"):
        effective_provider: str | list[str] = provider
        if engine == "openvino" or provider == "openvino":
            effective_provider = (
                ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
                if is_ort_openvino_available()
                else ["CPUExecutionProvider"]
            )
        result = _separate_htdemucs(
            audio_path,
            model=model,
            stems=stems,
            two_stem=two_stem,
            provider=effective_provider,
            output_format=output_format,
            output_dir=output_dir,
            progress_cb=progress_cb,
        )
    elif engine == "roformer":
        result = _separate_roformer(
            audio_path,
            model=model,
            output_format=output_format,
            output_dir=output_dir,
            progress_cb=progress_cb,
        )
    else:
        raise ValueError(f"Unknown engine '{engine}'. Choose 'openvino', 'htdemucs', or 'roformer'.")

    if create_zip and result:
        zip_path = output_dir / f"{song_name}_stems.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for stem_path in result.values():
                zf.write(stem_path, arcname=stem_path.name)
        result["_zip"] = zip_path

    return result


# ── Engine A: HTDemucs via demucs-onnx (+ OpenVINO Execution Provider) ─────────

def _separate_htdemucs(
    audio_path: Path,
    model: str,
    stems: list[str] | None,
    two_stem: bool,
    provider: str,
    output_format: OutputFormat,
    output_dir: Path,
    progress_cb,
) -> dict[str, Path]:
    """
    Uses demucs-onnx with OpenVINOExecutionProvider (when onnxruntime-openvino is
    installed) or automatic CPU fallback.
    """
    try:
        from demucs_onnx import separate as _demucs_separate
    except ImportError:
        raise ImportError(
            "demucs-onnx is not installed. Run inside your venv:\n"
            "  pip install demucs-onnx onnxruntime-openvino"
        )

    if progress_cb:
        progress_cb(10, f"Loading HTDemucs '{model}' (provider={provider}) …")

    try:
        stem_arrays: dict[str, np.ndarray] = _demucs_separate(
            audio_path,
            output_dir=None,
            model=model,
            stems=stems,
            providers=provider,
        )
    except Exception as exc:
        if provider != "cpu":
            logger.warning("Provider '%s' failed (%s); retrying on CPU …", provider, exc)
            if progress_cb:
                progress_cb(15, f"Provider '{provider}' unavailable, running on CPU …")
            stem_arrays = _demucs_separate(
                audio_path,
                output_dir=None,
                model=model,
                stems=stems,
                providers="cpu",
            )
        else:
            raise

    # Read original mix and sample rate so 2-stem vocal mode can compute instrumental = mix - vocals
    try:
        orig_audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        if orig_audio.shape[1] == 1:
            orig_audio = np.repeat(orig_audio, 2, axis=1)
        elif orig_audio.shape[1] > 2:
            orig_audio = orig_audio[:, :2]
        orig_mix = orig_audio.T
    except Exception:
        orig_mix = None
        sr = 44100

    return _write_stems(stem_arrays, sr, output_dir, two_stem, output_format, progress_cb, orig_mix=orig_mix)


# ── Engine B: BS-RoFormer ──────────────────────────────────────────────────────

def _separate_roformer(
    audio_path: Path,
    model: str,
    output_format: OutputFormat,
    output_dir: Path,
    progress_cb,
) -> dict[str, Path]:
    """Uses bs-roformer with weights from AEmotionStudio/roformer-models."""
    try:
        import torch
        import yaml
        from bs_roformer import BSRoformer, MelBandRoformer
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file as load_safetensors
    except ImportError as e:
        raise ImportError(
            f"Missing dependency for BS-RoFormer: {e}\n"
            "Install with: pip install bs-roformer safetensors torch huggingface-hub pyyaml"
        ) from e

    if model not in ROFORMER_MODEL_MAP:
        raise ValueError(f"Unknown RoFormer model '{model}'. Choose from: {list(ROFORMER_MODEL_MAP)}")

    repo_id, weights_file, config_file = ROFORMER_MODEL_MAP[model]

    if progress_cb:
        progress_cb(5, f"Downloading RoFormer weights '{model}' …")

    weights_path = hf_hub_download(repo_id=repo_id, filename=weights_file)
    config_path = hf_hub_download(repo_id=repo_id, filename=config_file)

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    if progress_cb:
        progress_cb(20, "Loading BS-RoFormer model …")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_cfg = cfg.get("model", {})
    net = MelBandRoformer(**model_cfg) if model.startswith("melband") else BSRoformer(**model_cfg)
    state = load_safetensors(weights_path, device=device)
    net.load_state_dict(state, strict=False)
    net.eval().to(device)

    if progress_cb:
        progress_cb(35, "Running RoFormer vocal isolation …")

    audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    mix = torch.from_numpy(audio.T).unsqueeze(0).to(device)

    with torch.no_grad():
        primary = net(mix)

    if primary.dim() == 4:
        primary = primary[0]
        stem_names = _roformer_stem_names(model, primary.shape[0])
        stem_arrays = {name: primary[i].cpu().numpy() for i, name in enumerate(stem_names)}
    else:
        primary_np = primary[0].cpu().numpy()
        residual_np = audio.T - primary_np
        stem_names = _roformer_stem_names(model, 2)
        stem_arrays = {stem_names[0]: primary_np, stem_names[1]: residual_np}

    return _write_stems(stem_arrays, sr, output_dir, two_stem=False, output_format=output_format, progress_cb=progress_cb)


# ── Audio Writer & Helpers ─────────────────────────────────────────────────────

def _write_stems(
    stem_arrays: dict[str, np.ndarray],
    sr: int,
    output_dir: Path,
    two_stem: bool,
    output_format: OutputFormat,
    progress_cb,
    orig_mix: np.ndarray | None = None,
) -> dict[str, Path]:
    if progress_cb:
        progress_cb(85, f"Exporting stems ({output_format.upper()}) …")

    if two_stem and "vocals" in stem_arrays:
        vocals_arr = stem_arrays["vocals"]
        non_vocal = [v for k, v in stem_arrays.items() if k != "vocals" and v is not None]
        if non_vocal:
            inst_arr = sum(non_vocal)
        elif orig_mix is not None and orig_mix.shape[0] == vocals_arr.shape[0]:
            min_len = min(orig_mix.shape[1], vocals_arr.shape[1])
            inst_arr = orig_mix[:, :min_len] - vocals_arr[:, :min_len]
        else:
            inst_arr = np.zeros_like(vocals_arr)
        stems_to_write = {
            "vocals": vocals_arr,
            "instrumental": inst_arr,
        }
    else:
        stems_to_write = stem_arrays

    result: dict[str, Path] = {}
    for name, arr in stems_to_write.items():
        if arr is None:
            continue
        wav_dest = output_dir / f"{name}.wav"
        data = arr.T if arr.ndim == 2 and arr.shape[0] <= 2 else arr

        if output_format == "wav":
            sf.write(str(wav_dest), data, sr, subtype="PCM_24")
            result[name] = wav_dest
        elif output_format == "flac":
            flac_dest = output_dir / f"{name}.flac"
            sf.write(str(flac_dest), data, sr, format="FLAC", subtype="PCM_24")
            result[name] = flac_dest
        elif output_format == "mp3":
            sf.write(str(wav_dest), data, sr, subtype="PCM_24")
            mp3_dest = output_dir / f"{name}.mp3"
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(wav_dest), "-b:a", "320k", str(mp3_dest)],
                capture_output=True,
                check=True,
            )
            wav_dest.unlink(missing_ok=True)
            result[name] = mp3_dest
        else:
            raise ValueError(f"Unsupported output_format: {output_format}")

    if progress_cb:
        progress_cb(100, f"Done — {len(result)} stems written to {output_dir}")

    return result


def _roformer_stem_names(model: str, n_stems: int) -> list[str]:
    if "vocals" in model:
        return ["vocals", "instrumental"][:n_stems]
    if "dereverb" in model:
        return ["dry", "reverb"][:n_stems]
    if "denoise" in model:
        return ["clean", "noise"][:n_stems]
    return [f"stem_{i}" for i in range(n_stems)]


def list_stems(output_dir: Path) -> dict[str, Path]:
    """Return all stem audio files already written in a directory."""
    stems: dict[str, Path] = {}
    for ext in ("*.wav", "*.flac", "*.mp3"):
        for p in sorted(Path(output_dir).glob(ext)):
            stems[p.stem] = p
    return stems
