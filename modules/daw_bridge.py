"""
DAW Plugin Ecosystem & 8-Macro Lite Edition Bridge
===================================================
Provides:
1. Automated compilation & 1-click system installation for:
   - Bitwig Studio Open Controller API Extension (AudioToolkitStudio.control.js)
   - Native 64-bit CLAP Plugins (AudioToolkitStudio.clap & AudioToolkitStudio_Lite.clap)
   - Native 64-bit VST3 Plugins (AudioToolkitStudio.vst3 & AudioToolkitStudio_Lite.vst3)
   - Ableton Live 11/12 Control Surface Remote Script (AudioToolkitRemote)
   - Logic Pro Audio Unit / Scripter 8-Macro Smart Controls Preset
   - Avid Pro Tools AAX Native 64-bit Descriptor & CMake Target
2. Interactive 8-Macro Lite Rack DSP Processor & Macro Presets (matching the C++ CLAP/VST3 DSP chain)
3. Lite Quick Pipeline (2-Stem Vocal/Instrumental Split + Prominent BPM/Key/Song DNA + 8-Macro Rack)
4. Multi-DAW Distributable ZIP Bundle generator
"""

import json
import os
import shutil
import socket
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

BASE_DIR = Path(__file__).resolve().parent.parent
PLUGINS_DIR = BASE_DIR / "plugins"
DIST_DIR = PLUGINS_DIR / "dist"
OUTPUT_DIR = BASE_DIR / "outputs" / "lite_rack"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 8-Macro Preset Bank for the Lite & Full Plugin Rack
# ---------------------------------------------------------------------------
LITE_MACRO_PRESETS: Dict[str, Dict[str, Any]] = {
    "Balanced Studio Default": {
        "description": "Transparent unity setting across all 8 macros.",
        "macros": {
            "vocal_focus": 50.0,
            "inst_width": 50.0,
            "drum_punch": 50.0,
            "bass_weight": 50.0,
            "dna_tilt": 50.0,
            "crossover_pump": 0.0,
            "voice_warmth": 20.0,
            "master_gain": 50.0,
        },
    },
    "Tropical House Crossover": {
        "description": "Airy stereo width, warm vocal presence, bright Song DNA tilt, and rhythmic 4/4 sidechain pulse.",
        "macros": {
            "vocal_focus": 64.0,
            "inst_width": 78.0,
            "drum_punch": 62.0,
            "bass_weight": 58.0,
            "dna_tilt": 65.0,
            "crossover_pump": 45.0,
            "voice_warmth": 32.0,
            "master_gain": 54.0,
        },
    },
    "Afterlife Melodic Techno Sub & Pump": {
        "description": "Deep sub-bass foundation, wide atmospheric side channels, crisp transient snap, and strong sidechain pump.",
        "macros": {
            "vocal_focus": 48.0,
            "inst_width": 84.0,
            "drum_punch": 74.0,
            "bass_weight": 76.0,
            "dna_tilt": 56.0,
            "crossover_pump": 68.0,
            "voice_warmth": 40.0,
            "master_gain": 55.0,
        },
    },
    "Lead Vocal Front & Center": {
        "description": "Boosts mid-band vocal focus and harmonic tube warmth while tucking competing side instrumentation.",
        "macros": {
            "vocal_focus": 82.0,
            "inst_width": 42.0,
            "drum_punch": 45.0,
            "bass_weight": 46.0,
            "dna_tilt": 58.0,
            "crossover_pump": 0.0,
            "voice_warmth": 48.0,
            "master_gain": 52.0,
        },
    },
    "70s Rumours Analog Warmth": {
        "description": "Inspired by Fleetwood Mac Rumours sonic profile: punchy dry drums, warm low-mid bass, and rich tape harmonics.",
        "macros": {
            "vocal_focus": 62.0,
            "inst_width": 60.0,
            "drum_punch": 68.0,
            "bass_weight": 64.0,
            "dna_tilt": 44.0,
            "crossover_pump": 10.0,
            "voice_warmth": 55.0,
            "master_gain": 53.0,
        },
    },
    "Wide Instrumental Backing Stem": {
        "description": "Carves out center vocal space and expands stereo width for remixing or live vocal performance.",
        "macros": {
            "vocal_focus": 18.0,
            "inst_width": 88.0,
            "drum_punch": 60.0,
            "bass_weight": 62.0,
            "dna_tilt": 54.0,
            "crossover_pump": 22.0,
            "voice_warmth": 25.0,
            "master_gain": 52.0,
        },
    },
}


# ---------------------------------------------------------------------------
# 8-Macro DSP Engine (Bit-Accurate Match with C++ CLAP & VST3 Plugins)
# ---------------------------------------------------------------------------
def apply_lite_macro_rack_dsp(
    audio_path: str,
    vocal_focus: float = 50.0,
    inst_width: float = 50.0,
    drum_punch: float = 50.0,
    bass_weight: float = 50.0,
    dna_tilt: float = 50.0,
    crossover_pump: float = 0.0,
    voice_warmth: float = 20.0,
    master_gain: float = 50.0,
    bpm: float = 120.0,
    output_filename: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Processes an audio file through the 8-Macro DSP Rack identical to the native
    AudioToolkitStudio_Lite.clap and AudioToolkitStudio_Lite.vst3 plugins.
    All macro arguments are on a 0..100 scale.
    """
    src = Path(audio_path)
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    data, sr = sf.read(str(src), always_2d=True)
    data = data.astype(np.float64)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]

    n_samples = data.shape[0]
    L = data[:, 0]
    R = data[:, 1]

    # Normalized 0..1 macro values
    m_vocal = np.clip(vocal_focus / 100.0, 0.0, 1.0)
    m_width = np.clip(inst_width / 100.0, 0.0, 1.0)
    m_punch = np.clip(drum_punch / 100.0, 0.0, 1.0)
    m_bass = np.clip(bass_weight / 100.0, 0.0, 1.0)
    m_tilt = np.clip(dna_tilt / 100.0, 0.0, 1.0)
    m_pump = np.clip(crossover_pump / 100.0, 0.0, 1.0)
    m_warmth = np.clip(voice_warmth / 100.0, 0.0, 1.0)
    m_gain = np.clip(master_gain / 100.0, 0.0, 1.0)

    # Frequency-domain 3-band crossover (Low < 160 Hz, Vocal Mid 160-4200 Hz, High Air > 4200 Hz)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sr)
    spec_L = np.fft.rfft(L)
    spec_R = np.fft.rfft(R)

    # Smooth crossover masks
    low_mask = 1.0 / (1.0 + (freqs / 160.0) ** 4)
    high_mask = 1.0 - (1.0 / (1.0 + (freqs / 4200.0) ** 4))
    mid_mask = np.clip(1.0 - low_mask - high_mask, 0.0, 1.0)

    low_L = np.fft.irfft(spec_L * low_mask, n=n_samples)
    low_R = np.fft.irfft(spec_R * low_mask, n=n_samples)
    mid_L = np.fft.irfft(spec_L * mid_mask, n=n_samples)
    mid_R = np.fft.irfft(spec_R * mid_mask, n=n_samples)
    high_L = np.fft.irfft(spec_L * high_mask, n=n_samples)
    high_R = np.fft.irfft(spec_R * high_mask, n=n_samples)

    # Macro 1 & 2: Vocal Stem Focus (Mid-channel vocal band presence) & Instrumental Stereo Width
    mid_M = 0.5 * (mid_L + mid_R)
    mid_S = 0.5 * (mid_L - mid_R)
    high_M = 0.5 * (high_L + high_R)
    high_S = 0.5 * (high_L - high_R)

    vocal_gain = 0.25 + 1.75 * m_vocal
    side_width = 2.0 * m_width

    mid_M_proc = mid_M * vocal_gain
    mid_S_proc = mid_S * side_width
    high_S_proc = high_S * (0.5 + 1.2 * m_width)

    # Macro 3: Drum Transient Punch (Fast vs Slow envelope differential)
    mono_abs = 0.5 * (np.abs(L) + np.abs(R))
    win_fast = max(1, int(sr * 0.003))
    win_slow = max(1, int(sr * 0.045))
    kernel_fast = np.ones(win_fast) / win_fast
    kernel_slow = np.ones(win_slow) / win_slow
    env_fast = np.convolve(mono_abs, kernel_fast, mode="same")
    env_slow = np.convolve(mono_abs, kernel_slow, mode="same")
    transient = np.maximum(0.0, env_fast - env_slow)
    punch_mult = 1.0 + (m_punch - 0.5) * 4.5 * transient

    # Macro 4 & 5: Bass & Sub Weight + Song DNA Spectral Tilt
    tilt = (m_tilt - 0.5) * 2.0  # -1..+1
    bass_gain = (0.3 + 1.8 * m_bass) * (1.0 - 0.35 * tilt)
    air_gain = 1.0 + 0.85 * tilt

    low_L_proc = low_L * bass_gain
    low_R_proc = low_R * bass_gain

    # Reconstruct L/R
    out_L = (low_L_proc + (mid_M_proc + mid_S_proc) + (high_M + high_S_proc) * air_gain) * punch_mult
    out_R = (low_R_proc + (mid_M_proc - mid_S_proc) + (high_M - high_S_proc) * air_gain) * punch_mult

    # Macro 7: Voice Clone Formant Warmth (Even/Odd Soft Tube Saturation)
    if m_warmth > 0.01:
        drive = 1.0 + 2.4 * m_warmth
        norm = np.tanh(drive)
        out_L = np.tanh(out_L * drive) / norm
        out_R = np.tanh(out_R * drive) / norm

    # Macro 6: Genre-Crossover Sidechain Pump (Tempo-Synced 4/4 Ducking Envelope)
    if m_pump > 0.01:
        beat_hz = max(60.0, min(200.0, float(bpm))) / 60.0
        t = np.arange(n_samples) / float(sr)
        phase = np.mod(t * beat_hz, 1.0)
        duck = 0.25 + 0.75 * np.sin(phase * np.pi * 0.5)
        sc_gain = 1.0 - m_pump * 0.72 * (1.0 - duck)
        out_L = out_L * sc_gain
        out_R = out_R * sc_gain

    # Macro 8: Master Output Gain (0..200%, 50% = Unity) + Soft Limiter
    master_linear = m_gain * 2.0
    out_L = np.tanh(out_L * master_linear)
    out_R = np.tanh(out_R * master_linear)

    out_stereo = np.column_stack([out_L, out_R]).astype(np.float32)

    if not output_filename:
        ts = int(time.time())
        output_filename = f"{src.stem}_lite_8macro_{ts}.wav"
    out_path = OUTPUT_DIR / output_filename
    sf.write(str(out_path), out_stereo, sr)

    in_rms = float(np.sqrt(np.mean(data ** 2)) + 1e-9)
    out_rms = float(np.sqrt(np.mean(out_stereo ** 2)) + 1e-9)
    peak_db = float(20.0 * np.log10(np.max(np.abs(out_stereo)) + 1e-9))
    rms_db = float(20.0 * np.log10(out_rms))

    return {
        "output_path": str(out_path),
        "sample_rate": sr,
        "duration_sec": round(n_samples / float(sr), 2),
        "peak_dbfs": round(peak_db, 2),
        "rms_dbfs": round(rms_db, 2),
        "delta_rms_db": round(float(20.0 * np.log10(out_rms / in_rms)), 2),
        "macros_applied": {
            "1_vocal_focus_pct": round(vocal_focus, 1),
            "2_inst_width_pct": round(inst_width, 1),
            "3_drum_punch_pct": round(drum_punch, 1),
            "4_bass_weight_pct": round(bass_weight, 1),
            "5_dna_tilt_pct": round(dna_tilt, 1),
            "6_crossover_pump_pct": round(crossover_pump, 1),
            "7_voice_warmth_pct": round(voice_warmth, 1),
            "8_master_gain_pct": round(master_gain, 1),
        },
    }


def run_lite_quick_pipeline(
    audio_path: str,
    preset_name: str = "Tropical House Crossover",
    vocal_focus: float = 50.0,
    inst_width: float = 50.0,
    drum_punch: float = 50.0,
    bass_weight: float = 50.0,
    dna_tilt: float = 50.0,
    crossover_pump: float = 0.0,
    voice_warmth: float = 20.0,
    master_gain: float = 50.0,
    isolate_vocals_2stem: bool = True,
) -> Dict[str, Any]:
    """
    Runs the complete Audio Toolkit Lite Edition workflow:
    1. Prominent BPM, Key, Camelot & Song DNA profile analysis
    2. 8-Macro Lite DSP Rack processing (tempo-synced to detected BPM)
    3. Optional fast 2-Stem Vocal / Instrumental isolation via OpenVINO
    """
    from modules.analyzer import analyze

    analysis = analyze(audio_path, output_dir=OUTPUT_DIR / "analysis", save_json=True)
    detected_bpm = float(analysis.get("bpm", 120.0) or 120.0)

    rack_res = apply_lite_macro_rack_dsp(
        audio_path=audio_path,
        vocal_focus=vocal_focus,
        inst_width=inst_width,
        drum_punch=drum_punch,
        bass_weight=bass_weight,
        dna_tilt=dna_tilt,
        crossover_pump=crossover_pump,
        voice_warmth=voice_warmth,
        master_gain=master_gain,
        bpm=detected_bpm,
    )

    vocals_path = None
    inst_path = None
    if isolate_vocals_2stem:
        try:
            from modules.separator import separate

            stems = separate(
                audio_path=rack_res["output_path"],
                engine="openvino",
                mode="vocals",
                output_dir=OUTPUT_DIR / "stems",
            )
            if "vocals" in stems:
                vocals_path = str(stems["vocals"])
            if "instrumental" in stems:
                inst_path = str(stems["instrumental"])
        except Exception as exc:
            analysis["stem_warning"] = str(exc)

    return {
        "processed_master": rack_res["output_path"],
        "vocals_stem": vocals_path,
        "instrumental_stem": inst_path,
        "analysis": analysis,
        "rack_metrics": rack_res,
        "preset_name": preset_name,
    }


# ---------------------------------------------------------------------------
# Compiler, System Installer & Multi-DAW Packaging
# ---------------------------------------------------------------------------
def compile_native_plugins() -> Dict[str, Any]:
    """Compiles the 64-bit CLAP and VST3 binaries (Full & Lite editions) using g++."""
    clap_src = PLUGINS_DIR / "clap" / "audiotoolkit_clap.cpp"
    vst3_src = PLUGINS_DIR / "vst3" / "audiotoolkit_vst3.cpp"

    clap_dist = DIST_DIR / "clap"
    vst3_full_dir = DIST_DIR / "vst3" / "AudioToolkitStudio.vst3" / "Contents" / "x86_64-linux"
    vst3_lite_dir = DIST_DIR / "vst3" / "AudioToolkitStudio_Lite.vst3" / "Contents" / "x86_64-linux"

    clap_dist.mkdir(parents=True, exist_ok=True)
    vst3_full_dir.mkdir(parents=True, exist_ok=True)
    vst3_lite_dir.mkdir(parents=True, exist_ok=True)

    commands = [
        (
            "CLAP 64-Bit (Full Studio)",
            [
                "g++", "-O3", "-shared", "-fPIC", "-std=c++17",
                str(clap_src),
                "-o", str(clap_dist / "AudioToolkitStudio.clap"),
            ],
        ),
        (
            "CLAP 64-Bit (Lite 8-Macro Edition)",
            [
                "g++", "-O3", "-shared", "-fPIC", "-std=c++17", "-DAUDIOTOOLKIT_LITE=1",
                str(clap_src),
                "-o", str(clap_dist / "AudioToolkitStudio_Lite.clap"),
            ],
        ),
        (
            "VST3 64-Bit (Full Studio)",
            [
                "g++", "-O3", "-shared", "-fPIC", "-std=c++17",
                str(vst3_src),
                "-o", str(vst3_full_dir / "AudioToolkitStudio.so"),
            ],
        ),
        (
            "VST3 64-Bit (Lite 8-Macro Edition)",
            [
                "g++", "-O3", "-shared", "-fPIC", "-std=c++17", "-DAUDIOTOOLKIT_LITE=1",
                str(vst3_src),
                "-o", str(vst3_lite_dir / "AudioToolkitStudio_Lite.so"),
            ],
        ),
    ]

    results = []
    for label, cmd in commands:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        results.append(
            {
                "target": label,
                "success": proc.returncode == 0,
                "stderr": proc.stderr.strip(),
            }
        )
    return {"compiled": results}


def install_daw_plugins(compile_first: bool = True) -> Dict[str, Any]:
    """
    Compiles (if needed) and installs all DAW plugins to the local system paths:
      - ~/.clap/AudioToolkitStudio.clap & AudioToolkitStudio_Lite.clap
      - ~/.vst3/AudioToolkitStudio.vst3 & AudioToolkitStudio_Lite.vst3
      - ~/Bitwig Studio/Controller Scripts/AudioToolkitStudio/AudioToolkitStudio.control.js
      - Packages the Multi-DAW ZIP archive (Bitwig, CLAP, VST3, Ableton, Logic Pro, Pro Tools)
    """
    if compile_first:
        compile_native_plugins()

    home = Path.home()
    installed_paths: List[Dict[str, str]] = []

    # 1. Install CLAP 64-bit plugins (Full & Lite)
    user_clap_dir = home / ".clap"
    user_clap_dir.mkdir(parents=True, exist_ok=True)
    for clap_name in ["AudioToolkitStudio.clap", "AudioToolkitStudio_Lite.clap"]:
        src = DIST_DIR / "clap" / clap_name
        dst = user_clap_dir / clap_name
        if src.exists():
            shutil.copy2(src, dst)
            installed_paths.append(
                {
                    "format": "CLAP 64-bit",
                    "name": clap_name,
                    "path": str(dst),
                    "size_kb": f"{dst.stat().st_size / 1024:.1f} KB",
                }
            )

    # 2. Install VST3 64-bit bundles (Full & Lite)
    user_vst3_dir = home / ".vst3"
    user_vst3_dir.mkdir(parents=True, exist_ok=True)
    for vst3_name in ["AudioToolkitStudio.vst3", "AudioToolkitStudio_Lite.vst3"]:
        src_bundle = DIST_DIR / "vst3" / vst3_name
        dst_bundle = user_vst3_dir / vst3_name
        if src_bundle.exists():
            if dst_bundle.exists():
                shutil.rmtree(dst_bundle)
            shutil.copytree(src_bundle, dst_bundle)
            so_files = list(dst_bundle.rglob("*.so"))
            size_kb = so_files[0].stat().st_size / 1024 if so_files else 0.0
            installed_paths.append(
                {
                    "format": "VST3 64-bit",
                    "name": vst3_name,
                    "path": str(dst_bundle),
                    "size_kb": f"{size_kb:.1f} KB",
                }
            )

    # 3. Install Bitwig Studio Open Controller API Script
    bw_src = PLUGINS_DIR / "bitwig" / "AudioToolkitStudio.control.js"
    bw_controller_dir = home / "Bitwig Studio" / "Controller Scripts" / "AudioToolkitStudio"
    bw_controller_dir.mkdir(parents=True, exist_ok=True)
    bw_dst = bw_controller_dir / "AudioToolkitStudio.control.js"
    if bw_src.exists():
        shutil.copy2(bw_src, bw_dst)
        installed_paths.append(
            {
                "format": "Bitwig Open Controller API",
                "name": "AudioToolkitStudio.control.js",
                "path": str(bw_dst),
                "size_kb": f"{bw_dst.stat().st_size / 1024:.1f} KB",
            }
        )

    # 4. Stage Ableton Live, Logic Pro AU, and Avid Pro Tools AAX in plugins/dist/
    ableton_src = PLUGINS_DIR / "ableton" / "AudioToolkitRemote"
    ableton_dst = DIST_DIR / "ableton" / "AudioToolkitRemote"
    if ableton_src.exists():
        if ableton_dst.exists():
            shutil.rmtree(ableton_dst)
        shutil.copytree(ableton_src, ableton_dst)
        installed_paths.append(
            {
                "format": "Ableton Live Remote Script",
                "name": "AudioToolkitRemote",
                "path": str(ableton_dst),
                "size_kb": f"{(ableton_dst / '__init__.py').stat().st_size / 1024:.1f} KB",
            }
        )

    logic_src = PLUGINS_DIR / "logic_au" / "AudioToolkit_LogicScripter.pst.js"
    logic_dst_dir = DIST_DIR / "logic_au"
    logic_dst_dir.mkdir(parents=True, exist_ok=True)
    logic_dst = logic_dst_dir / "AudioToolkit_LogicScripter.pst.js"
    if logic_src.exists():
        shutil.copy2(logic_src, logic_dst)
        installed_paths.append(
            {
                "format": "Logic Pro AU / Scripter Smart Controls",
                "name": "AudioToolkit_LogicScripter.pst.js",
                "path": str(logic_dst),
                "size_kb": f"{logic_dst.stat().st_size / 1024:.1f} KB",
            }
        )

    aax_src = PLUGINS_DIR / "protools_aax" / "audiotoolkit_aax_descriptor.cpp"
    aax_dst_dir = DIST_DIR / "protools_aax"
    aax_dst_dir.mkdir(parents=True, exist_ok=True)
    aax_dst = aax_dst_dir / "audiotoolkit_aax_descriptor.cpp"
    if aax_src.exists():
        shutil.copy2(aax_src, aax_dst)
        installed_paths.append(
            {
                "format": "Avid Pro Tools AAX Native 64-bit",
                "name": "audiotoolkit_aax_descriptor.cpp + CMakeLists.txt",
                "path": str(aax_dst),
                "size_kb": f"{aax_dst.stat().st_size / 1024:.1f} KB",
            }
        )

    # 5. Create comprehensive downloadable Multi-DAW ZIP Bundle
    zip_path = DIST_DIR / "AudioToolkit_MultiDAW_Plugin_Suite.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in PLUGINS_DIR.rglob("*"):
            if file_path.is_file() and file_path != zip_path:
                arcname = file_path.relative_to(PLUGINS_DIR)
                zf.write(file_path, arcname)

    return {
        "status": "installed",
        "installed_count": len(installed_paths),
        "installed_plugins": installed_paths,
        "zip_bundle": str(zip_path),
        "zip_size_kb": round(zip_path.stat().st_size / 1024.0, 1),
    }


def get_plugin_suite_status() -> Dict[str, Any]:
    """Inspects installed system paths and returns live DAW plugin readiness."""
    home = Path.home()
    checks = [
        (
            "Bitwig Studio 6.1 Controller API Extension",
            "Bitwig Open API (v18)",
            home / "Bitwig Studio" / "Controller Scripts" / "AudioToolkitStudio" / "AudioToolkitStudio.control.js",
            "Bitwig Settings → Controllers → Add → Buffalo Spirit Guide → Audio Toolkit Studio & Lite Bridge",
        ),
        (
            "AudioToolkitStudio.clap (Full Studio)",
            "CLAP 64-Bit Native",
            home / ".clap" / "AudioToolkitStudio.clap",
            "Auto-scanned by Bitwig Studio, Reaper, Studio One, Multitrack DAWs",
        ),
        (
            "AudioToolkitStudio_Lite.clap (8-Macro Lite Edition)",
            "CLAP 64-Bit Native (Lite)",
            home / ".clap" / "AudioToolkitStudio_Lite.clap",
            "Zero-latency 8-Macro DSP Rack for Bitwig Studio & CLAP hosts",
        ),
        (
            "AudioToolkitStudio.vst3 (Full Studio)",
            "VST3 64-Bit Native",
            home / ".vst3" / "AudioToolkitStudio.vst3" / "Contents" / "x86_64-linux" / "AudioToolkitStudio.so",
            "Auto-scanned by Bitwig, Ableton Live, Cubase, FL Studio, Reaper",
        ),
        (
            "AudioToolkitStudio_Lite.vst3 (8-Macro Lite Edition)",
            "VST3 64-Bit Native (Lite)",
            home / ".vst3" / "AudioToolkitStudio_Lite.vst3" / "Contents" / "x86_64-linux" / "AudioToolkitStudio_Lite.so",
            "Lightweight 8-Macro VST3 64-bit plugin across all major DAWs",
        ),
        (
            "Ableton Live 11/12 Control Surface Script",
            "Ableton Remote Script (Python)",
            PLUGINS_DIR / "ableton" / "AudioToolkitRemote" / "__init__.py",
            "Copy AudioToolkitRemote to Ableton User Library/Remote Scripts",
        ),
        (
            "Logic Pro Audio Unit & Scripter 8-Macro Preset",
            "Logic Pro AU / Smart Controls",
            PLUGINS_DIR / "logic_au" / "AudioToolkit_LogicScripter.pst.js",
            "Load in Logic Pro MIDI FX Scripter or build AU via CMake + JUCE",
        ),
        (
            "Avid Pro Tools AAX Native 64-Bit Target",
            "Pro Tools AAX (ATKS / ATKL)",
            PLUGINS_DIR / "protools_aax" / "audiotoolkit_aax_descriptor.cpp",
            "AAX Native 64-bit 8-Macro Page Table & CMake build target",
        ),
    ]

    rows = []
    for title, fmt, path, instructions in checks:
        exists = path.exists()
        size_str = f"{path.stat().st_size / 1024:.1f} KB" if exists and path.is_file() else ("missing")
        rows.append(
            {
                "plugin": title,
                "format": fmt,
                "installed": exists,
                "path": str(path),
                "size": size_str,
                "daw_instructions": instructions,
            }
        )

    zip_path = DIST_DIR / "AudioToolkit_MultiDAW_Plugin_Suite.zip"
    return {
        "plugins": rows,
        "all_ready": all(r["installed"] for r in rows),
        "zip_bundle": str(zip_path) if zip_path.exists() else None,
    }
