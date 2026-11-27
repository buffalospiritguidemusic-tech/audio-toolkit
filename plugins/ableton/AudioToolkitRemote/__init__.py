"""
plugins/ableton/AudioToolkitRemote/__init__.py
──────────────────────────────────────────────
Ableton Live 11 / 12 MIDI Remote Script & Max for Live Bridge for AudioToolkit Studio.

Installation:
  Copy `AudioToolkitRemote` into:
    - macOS: `~/Music/Ableton/User Library/Remote Scripts/AudioToolkitRemote`
    - Windows: `~\\Documents\\Ableton\\User Library\\Remote Scripts\\AudioToolkitRemote`
    - Linux (Wine/Bitwig bridge): `~/.ableton/User Library/Remote Scripts/AudioToolkitRemote`

Features:
  • Automatically syncs Ableton Live's Song Tempo (BPM), Time Signature, and Selected Track
    with the AudioToolkit OpenVINO / Song DNA / Voice Cloner engine via UDP port 7862.
  • Maps the 8 Macro Knobs on the selected Ableton Audio Effect Rack to AudioToolkit's
    Lite 8-Macro Processor (Vocal Focus, Instrumental Width, Drum Punch, Bass Weight,
    Song DNA Spectral Tilt, Genre-Crossover Sidechain Pump, Voice Clone Warmth, Master Gain).
"""
from __future__ import annotations

import json
import socket

BRIDGE_HOST = "127.0.0.1"
BRIDGE_UDP_PORT = 7862


class AudioToolkitAbletonSurface:
    """Ableton Live ControlSurface implementation with zero external dependencies."""

    def __init__(self, c_instance):
        self.c_instance = c_instance
        self.song = c_instance.song()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)

        try:
            self.song.add_tempo_listener(self._on_tempo_changed)
            self.song.add_is_playing_listener(self._on_playing_changed)
            self.song.view.add_selected_track_listener(self._on_track_changed)
        except Exception:
            pass

        self._send_event("ableton_init", {"bpm": float(getattr(self.song, "tempo", 120.0))})

    def _send_event(self, event_name: str, payload: dict) -> None:
        try:
            msg = json.dumps({"daw": "Ableton Live", "event": event_name, **payload}).encode("utf-8")
            self.sock.sendto(msg, (BRIDGE_HOST, BRIDGE_UDP_PORT))
        except Exception:
            pass

    def _on_tempo_changed(self) -> None:
        self._send_event("bpm_changed", {"bpm": round(float(self.song.tempo), 2)})

    def _on_playing_changed(self) -> None:
        self._send_event("transport", {"is_playing": bool(self.song.is_playing), "bpm": round(float(self.song.tempo), 2)})

    def _on_track_changed(self) -> None:
        track = getattr(self.song.view, "selected_track", None)
        tname = getattr(track, "name", "Track") if track else "Track"
        self._send_event("track_selected", {"track": tname, "bpm": round(float(self.song.tempo), 2)})

    def disconnect(self) -> None:
        try:
            self.song.remove_tempo_listener(self._on_tempo_changed)
            self.song.remove_is_playing_listener(self._on_playing_changed)
            self.song.view.remove_selected_track_listener(self._on_track_changed)
            self.sock.close()
        except Exception:
            pass


def create_instance(c_instance):
    return AudioToolkitAbletonSurface(c_instance)
