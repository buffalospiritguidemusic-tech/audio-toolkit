"""
modules/spectral_Scope.py
─────────────────────────
High-Resolution Spectrograph Suite, Song DNA Radar Chart & Real-Time Interactive WebAudio Visual Scope.

Capabilities:
  1. Multi-Panel High-Resolution Spectrograph Figure (`render_spectrograph_suite`):
     • Panel 1: Mel-Frequency Spectrogram (dB scale, magma colormap) + overlaid Melodic F0 Pitch Contour (cyan)
     • Panel 2: Constant-Q Chromagram (12 pitch classes C..B showing harmonic chord evolution)
     • Panel 3: Harmonic vs Percussive Waveform Envelope + Beat/Downbeat Grid
     • Panel 4: 6-D Tonnetz Harmonic Space & Spectral Centroid Brightness Curve
  2. Premium Song DNA Polar Radar & Pitch-Class Fingerprint Figure (`render_song_dna_radar`):
     • Polar 6-Axis Song DNA Radar Chart + 12-Tone Scale Degree Distribution Bar Plot
  3. Real-Time Browser WebAudio Oscilloscope, Waterfall Spectrograph & 64-Band FFT Spectrum Analyzer:
     • Self-contained HTML5 Canvas + WebAudio API real-time visualizer that hooks automatically
       into every `<audio>` player on the Gradio page AND supports live microphone input!
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import OUTPUT_DIR


def render_spectrograph_suite(
    audio_path: str | Path,
    meta: Optional[dict[str, Any]] = None,
    max_duration_sec: float = 60.0,
    output_path: Optional[Path] = None,
) -> Path:
    """
    Generate a 4-panel studio spectrograph & harmonic/melodic analysis figure (PNG).
    """
    audio_path = Path(audio_path)
    y, sr = librosa.load(str(audio_path), sr=22050, mono=True, duration=max_duration_sec)
    y_harm, y_perc = librosa.effects.hpss(y)

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(13, 10), dpi=130, facecolor="#090d16")
    gs = fig.add_gridspec(4, 1, height_ratios=[1.5, 1.15, 0.95, 0.95], hspace=0.38)

    bpm_str = f"{meta.get('bpm', 0):.1f} BPM" if meta else ""
    key_str = f"Key: {meta.get('key', 'N/A')} ({meta.get('camelot_code', '')})" if meta else ""
    title_hdr = f"Spectrograph, Harmonic Chromagram & Melodic Contour — {audio_path.name}"
    if bpm_str or key_str:
        title_hdr += f"  [{bpm_str} · {key_str}]"
    fig.suptitle(title_hdr, fontsize=13, fontweight="bold", color="#f8fafc", y=0.98)

    # ── Panel 1: Mel Spectrogram + Melodic Pitch Trajectory ──────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor("#0f172a")
    S_mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=sr // 2)
    S_db = librosa.power_to_db(S_mel, ref=np.max)
    img1 = librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="mel", cmap="magma", ax=ax1)
    fig.colorbar(img1, ax=ax1, format="%+2.0f dB", pad=0.015)

    # Overlay predominant melodic F0 trajectory
    pitches, magnitudes = librosa.piptrack(y=y_harm, sr=sr, fmin=80.0, fmax=1200.0)
    times = librosa.times_like(pitches, sr=sr)
    mag_thresh = float(np.percentile(magnitudes, 78)) * 0.4
    f0_t, f0_hz = [], []
    for idx in range(pitches.shape[1]):
        b = int(np.argmax(magnitudes[:, idx]))
        if magnitudes[b, idx] > mag_thresh and pitches[b, idx] > 0:
            f0_t.append(times[idx])
            f0_hz.append(pitches[b, idx])
    if f0_t:
        ax1.scatter(f0_t, f0_hz, s=6, color="#38bdf8", alpha=0.85, label="Melodic Pitch Contour (F0)")
        ax1.legend(loc="upper right", fontsize=8, framealpha=0.5)
    ax1.set_title("1. Mel-Frequency Spectrograph (dB) + Lead Melodic Pitch Trajectory (Hz)", fontsize=10, color="#38bdf8", loc="left")

    # ── Panel 2: Constant-Q Harmonic Chromagram (12 Pitch Classes) ───────────
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor("#0f172a")
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr)
    img2 = librosa.display.specshow(chroma, sr=sr, x_axis="time", y_axis="chroma", cmap="coolwarm", ax=ax2)
    fig.colorbar(img2, ax=ax2, pad=0.015)
    ax2.set_title("2. Harmonic Pitch-Class Chromagram (CQT — Chord & Scale Evolution)", fontsize=10, color="#c084fc", loc="left")

    # ── Panel 3: Harmonic vs Percussive Waveform & Beat Grid ─────────────────
    ax3 = fig.add_subplot(gs[2])
    ax3.set_facecolor("#0f172a")
    t_wave = np.linspace(0, len(y) / sr, len(y))
    ax3.plot(t_wave, y_harm, color="#38bdf8", alpha=0.75, linewidth=0.5, label="Harmonic Component (Chords/Melodies)")
    ax3.plot(t_wave, y_perc, color="#f43f5e", alpha=0.65, linewidth=0.5, label="Percussive Transients (Drums/Groove)")
    if meta and meta.get("beats_sec"):
        for bt in meta["beats_sec"]:
            if bt <= t_wave[-1]:
                ax3.axvline(bt, color="#facc15", alpha=0.22, linewidth=0.6)
    ax3.set_xlim(0, t_wave[-1])
    ax3.set_ylabel("Amplitude")
    ax3.legend(loc="upper right", fontsize=8, framealpha=0.5)
    ax3.set_title("3. Harmonic vs. Percussive Waveform Separation (HPSS) & Beat Grid", fontsize=10, color="#34d399", loc="left")
    # dummy colorbar spacer for horizontal alignment
    cb3 = fig.colorbar(img2, ax=ax3, pad=0.015)
    cb3.ax.set_visible(False)

    # ── Panel 4: Tonnetz Harmonic Space (6-D Tonal Centroids) ────────────────
    ax4 = fig.add_subplot(gs[3])
    ax4.set_facecolor("#0f172a")
    tonnetz = librosa.feature.tonnetz(y=y_harm, sr=sr)
    img4 = librosa.display.specshow(tonnetz, sr=sr, x_axis="time", y_axis="tonnetz", cmap="twilight_shifted", ax=ax4)
    fig.colorbar(img4, ax=ax4, pad=0.015)
    ax4.set_title("4. 6-Dimensional Euler Tonnetz (Fifths, Minor Thirds & Major Thirds Harmonic Tension)", fontsize=10, color="#f59e0b", loc="left")

    if output_path is None:
        out_dir = OUTPUT_DIR / "_spectrographs"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = out_dir / f"{audio_path.stem}_spectrograph.png"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def render_song_dna_radar(
    meta: dict[str, Any],
    output_path: Optional[Path] = None,
) -> Path:
    """
    Render the Premium Song DNA 6-Axis Polar Radar Chart + 12-Tone Scale Degree Profile.
    """
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(11, 4.8), dpi=130, facecolor="#090d16")

    dna = meta.get("song_dna", {})
    scores = dna.get("radar_scores_0_100", {
        "Groove & Drive": 75,
        "Spectral Brightness": 68,
        "Harmonic Richness": 82,
        "Melodic Expressiveness": 74,
        "Dynamic Punch": 79,
        "Rhythmic Syncopation": 65,
    })
    labels = list(scores.keys())
    values = [float(scores[k]) for k in labels]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    values_closed = values + [values[0]]
    angles_closed = angles + [angles[0]]

    # Left subplot: Polar Song DNA Radar
    ax1 = fig.add_subplot(1, 2, 1, polar=True)
    ax1.set_facecolor("#0f172a")
    ax1.plot(angles_closed, values_closed, color="#38bdf8", linewidth=2.4)
    ax1.fill(angles_closed, values_closed, color="#a855f7", alpha=0.35)
    ax1.set_xticks(angles)
    ax1.set_xticklabels(labels, fontsize=9, color="#e2e8f0", fontweight="bold")
    ax1.set_ylim(0, 100)
    ax1.set_yticks([25, 50, 75, 100])
    ax1.set_yticklabels(["25", "50", "75", "100"], fontsize=7, color="#64748b")
    ax1.set_title(
        f"Song DNA (TM) 6-Axis Fingerprint\n{dna.get('dna_hex_signature', '')}",
        fontsize=10.5,
        fontweight="bold",
        color="#f8fafc",
        pad=16,
    )

    # Right subplot: 12-Tone Harmonic Scale Degree Distribution
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.set_facecolor("#0f172a")
    harm = meta.get("harmonic_analysis", {})
    pc_dist = harm.get("pitch_class_distribution", {n: 0.08 for n in ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]})
    notes = list(pc_dist.keys())
    weights = [float(pc_dist[n]) * 100.0 for n in notes]
    colors = ["#f43f5e" if i == 0 else ("#a855f7" if i in (3, 4, 7) else "#38bdf8") for i in range(len(notes))]
    bars = ax2.bar(notes, weights, color=colors, edgecolor="#e2e8f0", linewidth=0.7)
    for bar, w in zip(bars, weights):
        if w > 3.0:
            ax2.text(bar.get_x() + bar.get_width() / 2, w + 0.5, f"{w:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#cbd5e1")
    ax2.set_ylabel("Harmonic Energy Share (%)")
    ax2.set_title(
        f"Harmonic Scale-Degree Profile (Tonic: {meta.get('key', 'N/A')})\nModal Flavor: {harm.get('modal_character', '').split('(')[0].strip()}",
        fontsize=10.5,
        fontweight="bold",
        color="#c084fc",
    )
    ax2.grid(axis="y", alpha=0.2)

    if output_path is None:
        out_dir = OUTPUT_DIR / "_spectrographs"
        out_dir.mkdir(parents=True, exist_ok=True)
        tname = Path(meta.get("track_name", "track")).stem
        output_path = out_dir / f"{tname}_song_dna_radar.png"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def get_realtime_webaudio_visualizer_html() -> str:
    """HTML markup for the Real-Time WebAudio Spectrograph, FFT Spectrum & Oscilloscope."""
    return """
    <div style="background:#090d16;border:1px solid #1e293b;border-radius:12px;padding:14px;margin:8px 0;color:#f8fafc;font-family:system-ui,sans-serif;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:10px;">
        <div>
          <span style="font-size:14px;font-weight:800;color:#38bdf8;">📈 REAL-TIME WEBAUDIO SPECTROGRAPH, FFT SPECTRUM & OSCILLOSCOPE</span>
          <span id="ov-rt-status" style="font-size:12px;color:#94a3b8;margin-left:10px;">(Auto-attaches when you play any audio track on this page, or click Live Mic)</span>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button type="button" onclick="window.ovSetVisMode && window.ovSetVisMode('all')" style="background:#1e293b;color:#38bdf8;border:1px solid #334155;border-radius:6px;padding:4px 10px;font-size:12px;cursor:pointer;font-weight:600;">All 3 Scopes</button>
          <button type="button" onclick="window.ovSetVisMode && window.ovSetVisMode('spectrum')" style="background:#1e293b;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:4px 10px;font-size:12px;cursor:pointer;">FFT Spectrum</button>
          <button type="button" onclick="window.ovSetVisMode && window.ovSetVisMode('waterfall')" style="background:#1e293b;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:4px 10px;font-size:12px;cursor:pointer;">Live Spectrograph</button>
          <button type="button" onclick="window.ovSetVisMode && window.ovSetVisMode('scope')" style="background:#1e293b;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:4px 10px;font-size:12px;cursor:pointer;">Oscilloscope</button>
          <button type="button" onclick="window.ovStartMic && window.ovStartMic()" style="background:linear-gradient(90deg,#ec4899,#8b5cf6);color:#fff;border:none;border-radius:6px;padding:4px 12px;font-size:12px;cursor:pointer;font-weight:700;">🎙️ Use Live Mic Input</button>
        </div>
      </div>
      <canvas id="ov-realtime-canvas" width="1100" height="220" style="width:100%;height:220px;background:#050811;border-radius:8px;border:1px solid #1e293b;display:block;"></canvas>
    </div>
    """


def get_realtime_webaudio_visualizer_js() -> str:
    """JavaScript initializer for the Real-Time WebAudio Spectrograph, FFT Spectrum & Oscilloscope."""
    return """
      (function(){
        if (window._ovVisInitialized) return;
        window._ovVisInitialized = true;
        let audioCtx = null, analyser = null, dataFreq = null, dataTime = null;
        let connectedEls = new WeakSet();
        let visMode = 'all';
        let waterfallCanvas = document.createElement('canvas');
        waterfallCanvas.width = 360;
        waterfallCanvas.height = 200;
        let wfCtx = waterfallCanvas.getContext('2d');

        window.ovSetVisMode = function(m) { visMode = m; };

        function ensureCtx() {
          if (!audioCtx) {
            const AC = window.AudioContext || window.webkitAudioContext;
            audioCtx = new AC();
            analyser = audioCtx.createAnalyser();
            analyser.fftSize = 1024;
            analyser.smoothingTimeConstant = 0.80;
            dataFreq = new Uint8Array(analyser.frequencyBinCount);
            dataTime = new Uint8Array(analyser.fftSize);
          }
          if (audioCtx.state === 'suspended') audioCtx.resume();
        }

        function attachAudioElement(el) {
          if (connectedEls.has(el)) return;
          try {
            ensureCtx();
            const src = audioCtx.createMediaElementSource(el);
            src.connect(analyser);
            analyser.connect(audioCtx.destination);
            connectedEls.add(el);
            const st = document.getElementById('ov-rt-status');
            if (st) st.textContent = '🟢 Live Audio Stream Connected';
          } catch (e) {}
        }

        window.ovStartMic = async function() {
          try {
            ensureCtx();
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            const src = audioCtx.createMediaStreamSource(stream);
            src.connect(analyser);
            const st = document.getElementById('ov-rt-status');
            if (st) st.textContent = '🎙️ Live Microphone Stream Active';
          } catch (err) {
            alert('Microphone access error: ' + err.message);
          }
        };

        document.addEventListener('play', function(e) {
          if (e.target && e.target.tagName === 'AUDIO') {
            attachAudioElement(e.target);
          }
        }, true);

        function draw() {
          requestAnimationFrame(draw);
          const canvas = document.getElementById('ov-realtime-canvas');
          if (!canvas) return;
          const ctx = canvas.getContext('2d');
          const W = canvas.width, H = canvas.height;
          ctx.fillStyle = '#050811';
          ctx.fillRect(0, 0, W, H);

          if (!analyser) {
            ctx.fillStyle = '#475569';
            ctx.font = '13px system-ui, sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText('Press Play ▶ on any audio player or click "Use Live Mic Input" to activate real-time scopes', W/2, H/2);
            return;
          }

          analyser.getByteFrequencyData(dataFreq);
          analyser.getByteTimeDomainData(dataTime);

          const wfW = waterfallCanvas.width, wfH = waterfallCanvas.height;
          wfCtx.drawImage(waterfallCanvas, -2, 0);
          for (let y = 0; y < wfH; y++) {
            const bin = Math.floor((1 - y / wfH) * (dataFreq.length * 0.65));
            const v = dataFreq[bin] || 0;
            const r = Math.min(255, v * 1.4);
            const g = v > 128 ? (v - 128) * 1.8 : v * 0.25;
            const b = v < 140 ? v * 1.2 : 255 - v;
            wfCtx.fillStyle = 'rgb(' + Math.floor(r) + ',' + Math.floor(g) + ',' + Math.floor(b) + ')';
            wfCtx.fillRect(wfW - 2, y, 2, 1);
          }

          function drawSpectrum(x0, w0) {
            const bars = 64;
            const bw = (w0 - 16) / bars;
            for (let i = 0; i < bars; i++) {
              const bin = Math.floor(Math.pow(i / bars, 1.6) * (dataFreq.length * 0.75));
              const val = dataFreq[bin] / 255.0;
              const bh = Math.max(2, val * (H - 36));
              const grad = ctx.createLinearGradient(0, H - 18, 0, 16);
              grad.addColorStop(0, '#0284c7');
              grad.addColorStop(0.55, '#a855f7');
              grad.addColorStop(1, '#f43f5e');
              ctx.fillStyle = grad;
              ctx.fillRect(x0 + 8 + i * bw, H - 18 - bh, Math.max(1, bw - 2), bh);
            }
            ctx.fillStyle = '#94a3b8';
            ctx.font = '11px monospace';
            ctx.textAlign = 'left';
            ctx.fillText('FFT SPECTRUM (20Hz - 16kHz)', x0 + 10, 15);
          }

          function drawWaterfall(x0, w0) {
            ctx.drawImage(waterfallCanvas, x0 + 6, 22, w0 - 12, H - 36);
            ctx.strokeStyle = '#1e293b';
            ctx.strokeRect(x0 + 6, 22, w0 - 12, H - 36);
            ctx.fillStyle = '#c084fc';
            ctx.font = '11px monospace';
            ctx.textAlign = 'left';
            ctx.fillText('REAL-TIME WATERFALL SPECTROGRAPH', x0 + 10, 15);
          }

          function drawScope(x0, w0) {
            ctx.strokeStyle = '#34d399';
            ctx.lineWidth = 2;
            ctx.beginPath();
            const slice = (w0 - 16) / dataTime.length;
            for (let i = 0; i < dataTime.length; i++) {
              const v = dataTime[i] / 128.0;
              const y = (v * (H - 40)) / 2 + 20;
              const x = x0 + 8 + i * slice;
              if (i === 0) ctx.moveTo(x, y);
              else ctx.lineTo(x, y);
            }
            ctx.stroke();
            ctx.fillStyle = '#34d399';
            ctx.font = '11px monospace';
            ctx.textAlign = 'left';
            ctx.fillText('PHASE / WAVEFORM OSCILLOSCOPE', x0 + 10, 15);
          }

          if (visMode === 'spectrum') drawSpectrum(0, W);
          else if (visMode === 'waterfall') drawWaterfall(0, W);
          else if (visMode === 'scope') drawScope(0, W);
          else {
            const third = Math.floor(W / 3);
            drawSpectrum(0, third);
            drawWaterfall(third, third);
            drawScope(third * 2, W - third * 2);
          }
        }
        requestAnimationFrame(draw);
      })();
    """
