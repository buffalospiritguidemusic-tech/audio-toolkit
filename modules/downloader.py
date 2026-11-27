"""
modules/downloader.py
─────────────────────
Two download backends:
  1. YouTube (and any yt-dlp-supported site) — highest-quality audio → WAV
  2. Real-Debrid — unrestrict hoster links or download via magnet/torrent

Real-Debrid API docs: https://api.real-debrid.com/
"""
from __future__ import annotations

import time
import json
import subprocess
from pathlib import Path
from typing import Optional

import requests
from tqdm import tqdm

from config import (
    OUTPUT_DIR,
    RD_API_KEY,
    RD_BASE_URL,
    RD_POLL_INTERVAL,
    RD_MAX_WAIT,
    YT_AUDIO_FORMAT,
    YT_OUTPUT_TEMPLATE,
)


# ── YouTube ────────────────────────────────────────────────────────────────────

def download_youtube(
    url: str,
    output_dir: Path = OUTPUT_DIR,
    audio_format: str = "wav",
    progress_cb=None,
) -> Path:
    """
    Download audio from a YouTube (or any yt-dlp-supported) URL.

    Returns the path to the downloaded WAV file.
    Requires ffmpeg on PATH.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    out_template = str(output_dir / "%(title)s.%(ext)s")

    cmd = [
        "yt-dlp",
        "--no-playlist",          # single track by default
        "-x",                     # extract audio
        "--audio-format", audio_format,
        "--audio-quality", "0",   # best quality
        "--output", out_template,
        "--no-mtime",
        url,
    ]

    if progress_cb:
        progress_cb(0, "Starting yt-dlp …")

    proc = subprocess.run(cmd, capture_output=True, text=True)

    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp failed:\n{proc.stderr.strip()}")

    # Find the file that was just written
    # yt-dlp prints "[ExtractAudio] Destination: <path>" on success
    for line in reversed(proc.stdout.splitlines()):
        if "Destination:" in line:
            path = Path(line.split("Destination:")[-1].strip())
            if path.exists():
                if progress_cb:
                    progress_cb(100, f"Downloaded: {path.name}")
                return path

    # Fallback: return most-recently-modified WAV in output_dir
    wavs = sorted(output_dir.glob(f"*.{audio_format}"), key=lambda p: p.stat().st_mtime)
    if wavs:
        return wavs[-1]

    raise FileNotFoundError("yt-dlp completed but no output file was found.")


def download_youtube_playlist(
    url: str,
    output_dir: Path = OUTPUT_DIR,
    audio_format: str = "wav",
) -> list[Path]:
    """Download every track in a YouTube playlist. Returns list of paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_template = str(output_dir / "%(playlist_index)s - %(title)s.%(ext)s")

    cmd = [
        "yt-dlp",
        "-x",
        "--audio-format", audio_format,
        "--audio-quality", "0",
        "--output", out_template,
        "--no-mtime",
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp playlist failed:\n{proc.stderr.strip()}")

    return sorted(output_dir.glob(f"*.{audio_format}"), key=lambda p: p.name)


# ── Real-Debrid helpers ────────────────────────────────────────────────────────

def _rd_headers() -> dict:
    if not RD_API_KEY:
        raise ValueError(
            "RD_API_KEY is not set. Add it to your .env file.\n"
            "Get your token at https://real-debrid.com/apitoken"
        )
    return {"Authorization": f"Bearer {RD_API_KEY}"}


def _rd_get(endpoint: str, **params) -> dict:
    r = requests.get(f"{RD_BASE_URL}{endpoint}", headers=_rd_headers(), params=params)
    r.raise_for_status()
    return r.json()


def _rd_post(endpoint: str, data: dict) -> dict:
    r = requests.post(f"{RD_BASE_URL}{endpoint}", headers=_rd_headers(), data=data)
    r.raise_for_status()
    return r.json()


# ── Real-Debrid: unrestrict a direct hoster link ───────────────────────────────

def rd_unrestrict_link(hoster_url: str) -> str:
    """
    Unrestrict a premium hoster link (Mega, 1Fichier, etc.) via Real-Debrid
    and return a direct download URL.

    API ref: POST /unrestrict/link
    """
    result = _rd_post("/unrestrict/link", {"link": hoster_url})
    direct_url = result.get("download")
    if not direct_url:
        raise ValueError(f"Real-Debrid returned no download URL: {result}")
    return direct_url


# ── Real-Debrid: magnet / torrent workflow ─────────────────────────────────────

def rd_add_magnet(magnet: str) -> str:
    """Submit a magnet link to Real-Debrid. Returns the torrent ID."""
    result = _rd_post("/torrents/addMagnet", {"magnet": magnet})
    torrent_id = result.get("id")
    if not torrent_id:
        raise ValueError(f"Real-Debrid returned no torrent ID: {result}")
    return torrent_id


def rd_select_files(torrent_id: str, file_ids: str = "all") -> None:
    """Select torrent files to start downloading. 'all' selects everything."""
    requests.post(
        f"{RD_BASE_URL}/torrents/selectFiles/{torrent_id}",
        headers=_rd_headers(),
        data={"files": file_ids},
    ).raise_for_status()


def rd_wait_for_torrent(torrent_id: str, progress_cb=None) -> dict:
    """
    Poll torrent status until 'downloaded'. Returns the torrent info dict.
    Raises TimeoutError if RD_MAX_WAIT seconds elapse.
    """
    elapsed = 0
    while elapsed < RD_MAX_WAIT:
        info = _rd_get(f"/torrents/info/{torrent_id}")
        status = info.get("status", "")
        pct = info.get("progress", 0)

        if progress_cb:
            progress_cb(pct, f"Real-Debrid: {status} ({pct}%)")

        if status == "downloaded":
            return info
        if status in ("error", "magnet_error", "virus", "dead"):
            raise RuntimeError(f"Real-Debrid torrent failed with status: {status}")

        # If waiting for file selection, auto-select all files
        if status == "waiting_files_selection":
            rd_select_files(torrent_id)

        time.sleep(RD_POLL_INTERVAL)
        elapsed += RD_POLL_INTERVAL

    raise TimeoutError(f"Real-Debrid torrent did not complete within {RD_MAX_WAIT}s")


def download_via_magnet(
    magnet: str,
    output_dir: Path = OUTPUT_DIR,
    progress_cb=None,
) -> list[Path]:
    """
    Full magnet → Real-Debrid → local file(s) workflow.

    1. Adds the magnet to Real-Debrid
    2. Waits for RD to cache/download it
    3. Unrestricts each link
    4. Downloads the file(s) locally

    Returns list of downloaded file paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb(0, "Submitting magnet to Real-Debrid …")

    torrent_id = rd_add_magnet(magnet)
    info = rd_wait_for_torrent(torrent_id, progress_cb=progress_cb)

    links = info.get("links", [])
    if not links:
        raise ValueError("Real-Debrid returned no download links for this torrent.")

    downloaded = []
    for i, hoster_link in enumerate(links):
        if progress_cb:
            progress_cb(50 + (i / len(links)) * 50, f"Unrestricting link {i+1}/{len(links)} …")
        direct_url = rd_unrestrict_link(hoster_link)
        path = _http_download(direct_url, output_dir, progress_cb=progress_cb)
        downloaded.append(path)

    return downloaded


def download_via_rd_link(
    hoster_url: str,
    output_dir: Path = OUTPUT_DIR,
    progress_cb=None,
) -> Path:
    """
    Unrestrict a single hoster link via Real-Debrid and download it.
    e.g. a 1Fichier or Mega link.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb(0, "Unrestricting link via Real-Debrid …")
    direct_url = rd_unrestrict_link(hoster_url)
    return _http_download(direct_url, output_dir, progress_cb=progress_cb)


# ── Generic HTTP downloader ────────────────────────────────────────────────────

def _http_download(url: str, output_dir: Path, progress_cb=None) -> Path:
    """Stream-download a URL into output_dir with a tqdm progress bar."""
    r = requests.get(url, stream=True, timeout=30)
    r.raise_for_status()

    # Derive filename from Content-Disposition or URL
    cd = r.headers.get("Content-Disposition", "")
    if "filename=" in cd:
        filename = cd.split("filename=")[-1].strip().strip('"')
    else:
        filename = url.split("/")[-1].split("?")[0] or "download"

    dest = output_dir / filename
    total = int(r.headers.get("Content-Length", 0))

    with open(dest, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc=filename, leave=False
    ) as bar:
        for chunk in r.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                bar.update(len(chunk))
                if progress_cb and total:
                    progress_cb(int(bar.n / total * 100), f"Downloading {filename} …")

    return dest
