"""
modules/openvino_engine.py
──────────────────────────
Modern OpenVINO (2025/2026) runtime helper and native IR stem-separation engine.

Capabilities:
  1. Runtime & hardware inspection via `openvino.Core()` (CPU / GPU / NPU).
  2. Persistent compiled-model caching (`CACHE_DIR`) + `PERFORMANCE_HINT`
     (`LATENCY` for single-track interactive runs, `THROUGHPUT` for batch).
  3. Direct ONNX -> OpenVINO IR conversion via `ov.convert_model()` & `ov.save_model()`.
  4. Native chunked overlap-add inference for OpenVINO IR (`.xml` + `.bin`)
     audio separation models (e.g., Intel Audacity HTDemucs IR or converted ONNX).
  5. `OpenVINOExecutionProvider` session configuration for `onnxruntime-openvino`.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import soundfile as sf

from config import OV_CACHE_DIR, OV_DEVICE, OV_NUM_THREADS, OV_PERFORMANCE_HINT

logger = logging.getLogger(__name__)


def is_openvino_available() -> bool:
    try:
        import openvino  # noqa: F401
        return True
    except ImportError:
        return False


def is_ort_openvino_available() -> bool:
    try:
        import onnxruntime as ort
        return "OpenVINOExecutionProvider" in ort.get_available_providers()
    except ImportError:
        return False


def get_openvino_info() -> dict:
    """Return runtime version, available devices, CPU capabilities, and cached IR models."""
    info: dict = {
        "openvino_installed": False,
        "version": None,
        "available_devices": [],
        "device_names": {},
        "ort_openvino_ep": is_ort_openvino_available(),
        "cache_dir": str(OV_CACHE_DIR),
        "cached_ir_models": sorted(str(p) for p in OV_CACHE_DIR.rglob("*.xml")),
    }
    try:
        import openvino as ov

        core = ov.Core()
        info["openvino_installed"] = True
        info["version"] = ov.get_version()
        devices = list(core.available_devices)
        info["available_devices"] = devices
        for dev in devices:
            try:
                info["device_names"][dev] = core.get_property(dev, "FULL_DEVICE_NAME")
            except Exception:
                info["device_names"][dev] = dev
    except Exception as exc:
        info["error"] = str(exc)
    return info


def resolve_ov_device(requested: str = OV_DEVICE) -> str:
    """Resolve requested device (AUTO/CPU/GPU/NPU) against actually available OpenVINO devices."""
    req = (requested or "AUTO").upper()
    info = get_openvino_info()
    avail = info.get("available_devices", [])
    if not avail:
        return "CPU"
    if req == "AUTO":
        # OpenVINO's AUTO meta-device automatically picks best available accelerator
        return "AUTO"
    if req in avail:
        return req
    logger.warning("Requested OpenVINO device '%s' not in %s; falling back to CPU", req, avail)
    return "CPU"


def build_ov_compile_config(
    performance_hint: str = OV_PERFORMANCE_HINT,
    num_threads: int = OV_NUM_THREADS,
    cache_dir: Path = OV_CACHE_DIR,
) -> dict:
    """Build OpenVINO 2025/2026 compile_model config dictionary."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg: dict = {
        "CACHE_DIR": str(cache_dir),
        "PERFORMANCE_HINT": performance_hint.upper(),
    }
    if num_threads and num_threads > 0:
        cfg["INFERENCE_NUM_THREADS"] = int(num_threads)
    return cfg


def convert_to_openvino_ir(
    source_model_path: str | Path,
    output_xml_path: str | Path,
    compress_to_fp16: bool = True,
) -> Path:
    """Convert an ONNX or PyTorch model to OpenVINO IR (.xml + .bin) using ov.convert_model()."""
    import openvino as ov

    source_model_path = Path(source_model_path)
    output_xml_path = Path(output_xml_path)
    output_xml_path.parent.mkdir(parents=True, exist_ok=True)

    ov_model = ov.convert_model(str(source_model_path))
    ov.save_model(ov_model, str(output_xml_path), compress_to_fp16=compress_to_fp16)
    logger.info("Saved OpenVINO IR model to %s", output_xml_path)
    return output_xml_path


def separate_with_openvino_ir(
    audio_path: str | Path,
    ir_xml_path: str | Path,
    stem_names: tuple[str, ...] = ("drums", "bass", "other", "vocals"),
    device: str = OV_DEVICE,
    performance_hint: str = OV_PERFORMANCE_HINT,
    num_threads: int = OV_NUM_THREADS,
    chunk_seconds: float = 7.8,
    overlap: float = 0.25,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> tuple[dict[str, np.ndarray], int]:
    """
    Run native OpenVINO IR (.xml/.bin) audio separation using chunked overlap-add
    with Hann crossfade blending so tracks of any duration separate smoothly without OOM.

    Expects a standard waveform-in / multi-stem-out model:
      Input:  (1, 2, chunk_samples) float32
      Output: (1, n_stems, 2, chunk_samples) float32
    """
    import openvino as ov

    audio_path = Path(audio_path)
    ir_xml_path = Path(ir_xml_path)
    if not ir_xml_path.exists():
        raise FileNotFoundError(f"OpenVINO IR model not found: {ir_xml_path}")

    if progress_cb:
        progress_cb(5, f"Compiling OpenVINO IR ({ir_xml_path.name}) on {device} …")

    core = ov.Core()
    ov_model = core.read_model(str(ir_xml_path))
    target_device = resolve_ov_device(device)
    compile_cfg = build_ov_compile_config(performance_hint, num_threads)
    compiled = core.compile_model(ov_model, target_device, compile_cfg)
    infer_req = compiled.create_infer_request()

    if progress_cb:
        progress_cb(15, f"Loading audio {audio_path.name} …")

    audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    # Ensure stereo (channels, samples)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    mix = audio.T  # (2, total_samples)
    total_samples = mix.shape[1]

    # Inspect static input length if model has fixed chunk size
    in_shape = compiled.input(0).partial_shape
    if in_shape.rank.is_static and len(in_shape) == 3 and in_shape[2].is_static:
        chunk_samples = int(in_shape[2].get_length())
    else:
        chunk_samples = int(sr * chunk_seconds)

    hop = max(1, int(chunk_samples * (1.0 - overlap)))
    window = np.hanning(chunk_samples).astype(np.float32)
    window = np.clip(window, 1e-4, 1.0)

    n_stems = len(stem_names)
    acc = np.zeros((n_stems, 2, total_samples), dtype=np.float32)
    weight_acc = np.zeros((1, 1, total_samples), dtype=np.float32)

    starts = list(range(0, max(1, total_samples - chunk_samples + hop), hop))
    if not starts or starts[-1] + chunk_samples < total_samples:
        starts.append(max(0, total_samples - chunk_samples))

    for idx, start in enumerate(starts):
        end = min(start + chunk_samples, total_samples)
        seg = mix[:, start:end]
        pad = chunk_samples - seg.shape[1]
        if pad > 0:
            seg = np.pad(seg, ((0, 0), (0, pad)), mode="constant")

        inp = np.expand_dims(seg, axis=0).astype(np.float32)  # (1, 2, T)
        out = infer_req.infer({0: inp})[compiled.output(0)]
        # Expected shape (1, n_stems, 2, T) or (n_stems, 2, T)
        if out.ndim == 4:
            out = out[0]
        valid = end - start
        w = window[:valid]
        acc[:, :, start:end] += out[:n_stems, :, :valid] * w[None, None, :]
        weight_acc[:, :, start:end] += w[None, None, :]

        if progress_cb:
            pct = 20 + int(65 * (idx + 1) / len(starts))
            progress_cb(pct, f"OpenVINO chunk {idx + 1}/{len(starts)} ({target_device}) …")

    acc /= np.maximum(weight_acc, 1e-6)
    stems = {name: acc[i] for i, name in enumerate(stem_names)}
    return stems, sr
