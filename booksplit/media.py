"""ffmpeg/ffprobe/ffplay wrappers for probing, cover art, splitting, and preview."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


class ToolMissingError(RuntimeError):
    """Raised when ffmpeg or ffprobe is not available on PATH."""


@dataclass(frozen=True)
class EmbeddedChapter:
    start: float
    end: float
    title: str


@dataclass(frozen=True)
class MediaInfo:
    path: Path
    duration: float
    format_name: str
    tags: dict[str, str] = field(default_factory=dict)
    audio_stream_index: int = 0
    cover_stream_index: int | None = None
    cover_codec: str | None = None
    chapters: list[EmbeddedChapter] = field(default_factory=list)


def install_hint(tool: str = "ffmpeg") -> str:
    """Return OS-specific install instructions for ffmpeg/ffprobe/ffplay."""
    if sys.platform == "win32":
        return (
            f"Install {tool} on Windows:\n"
            "  winget install Gyan.FFmpeg\n"
            "  (or: choco install ffmpeg / scoop install ffmpeg)\n"
            "Then reopen your terminal so PATH refreshes."
        )
    if sys.platform == "darwin":
        return f"Install {tool} on macOS:\n  brew install ffmpeg"
    return (
        f"Install {tool} on Linux:\n"
        "  Debian/Ubuntu: sudo apt update && sudo apt install ffmpeg\n"
        "  Fedora:        sudo dnf install ffmpeg\n"
        "  Arch:          sudo pacman -S ffmpeg"
    )


def require_ffmpeg_tools() -> tuple[str, str]:
    """Return (ffmpeg_path, ffprobe_path) or raise ToolMissingError with install steps."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    missing: list[str] = []
    if not ffmpeg:
        missing.append("ffmpeg")
    if not ffprobe:
        missing.append("ffprobe")
    if missing:
        raise ToolMissingError(
            f"Missing required tool(s): {', '.join(missing)}\n\n{install_hint('ffmpeg')}"
        )
    assert ffmpeg is not None and ffprobe is not None
    return ffmpeg, ffprobe


def find_ffplay() -> str | None:
    return shutil.which("ffplay")


def probe_media(path: Path, ffprobe_bin: str | None = None) -> MediaInfo:
    """Probe container metadata, streams, cover art, and embedded chapters."""
    ffprobe = ffprobe_bin or require_ffmpeg_tools()[1]
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-show_chapters",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if res.returncode != 0:
        detail = res.stderr.strip() or f"exit code {res.returncode}"
        raise RuntimeError(f"ffprobe failed on '{path.name}': {detail}")

    data: dict[str, Any] = json.loads(res.stdout)
    fmt = data.get("format", {}) or {}
    streams: list[dict[str, Any]] = data.get("streams", []) or []
    raw_chapters: list[dict[str, Any]] = data.get("chapters", []) or []

    duration = float(fmt.get("duration") or 0.0)
    if duration <= 0.0:
        for st in streams:
            if st.get("codec_type") == "audio" and st.get("duration"):
                duration = float(st["duration"])
                break

    audio_idx = 0
    cover_idx: int | None = None
    cover_codec: str | None = None
    for st in streams:
        idx = int(st.get("index", 0))
        ctype = st.get("codec_type")
        if ctype == "audio" and audio_idx == 0:
            audio_idx = idx
        disp = st.get("disposition") or {}
        if ctype == "video" and disp.get("attached_pic") == 1 and cover_idx is None:
            cover_idx = idx
            cover_codec = str(st.get("codec_name") or "mjpeg").lower()

    tags_raw = fmt.get("tags") or {}
    tags = {str(k).lower(): str(v) for k, v in tags_raw.items()}

    chapters: list[EmbeddedChapter] = []
    for ch in raw_chapters:
        try:
            start = float(ch.get("start_time", 0.0))
            end = float(ch.get("end_time", 0.0))
        except (TypeError, ValueError):
            continue
        ch_tags = {str(k).lower(): str(v) for k, v in (ch.get("tags") or {}).items()}
        title = ch_tags.get("title", "").strip()
        if end > start:
            chapters.append(EmbeddedChapter(start=start, end=end, title=title))

    return MediaInfo(
        path=path,
        duration=duration,
        format_name=str(fmt.get("format_name") or ""),
        tags=tags,
        audio_stream_index=audio_idx,
        cover_stream_index=cover_idx,
        cover_codec=cover_codec,
        chapters=chapters,
    )


def has_usable_embedded_chapters(info: MediaInfo) -> bool:
    """Return True if embedded chapters look genuinely usable (>= 2 real chapters)."""
    if len(info.chapters) < 2 or info.duration <= 0:
        return False
    prev_end = -0.1
    covered = 0.0
    for ch in info.chapters:
        if ch.start < prev_end - 1.0 or ch.end <= ch.start:
            return False
        covered += ch.end - ch.start
        prev_end = ch.end
    # Chapters should span at least 80% of the file
    return covered >= info.duration * 0.80


def extract_cover_art(
    info: MediaInfo,
    dest_dir: Path,
    ffmpeg_bin: str | None = None,
) -> Path | None:
    """Extract embedded cover art once into dest_dir; returns path or None."""
    if info.cover_stream_index is None:
        return None
    ffmpeg = ffmpeg_bin or require_ffmpeg_tools()[0]
    ext = ".png" if info.cover_codec == "png" else ".jpg"
    dest = dest_dir / f"cover{ext}"
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(info.path),
        "-map",
        f"0:{info.cover_stream_index}",
        "-c:v",
        "copy",
        str(dest),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if res.returncode == 0 and dest.is_file() and dest.stat().st_size > 0:
        return dest
    return None


def split_chapter(
    *,
    src: Path,
    out_path: Path,
    start: float,
    end: float,
    is_last: bool,
    title: str,
    track_number: int,
    total_tracks: int,
    cover_path: Path | None = None,
    audio_stream_index: int = 0,
    ffmpeg_bin: str | None = None,
) -> None:
    """Split one chapter via lossless stream copy, preserving metadata and cover art."""
    ffmpeg = ffmpeg_bin or require_ffmpeg_tools()[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_ext = out_path.suffix.lower()
    duration = max(0.01, end - start)
    track_tag = f"{track_number}/{total_tracks}" if track_number > 0 else f"0/{total_tracks}"

    cmd: list[str] = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{max(0.0, start):.3f}",
        "-i",
        str(src),
    ]
    if cover_path is not None and cover_path.is_file():
        cmd.extend(["-i", str(cover_path)])
    if not is_last:
        cmd.extend(["-t", f"{duration:.3f}"])

    cmd.extend(["-map", f"0:{audio_stream_index}"])
    if cover_path is not None and cover_path.is_file():
        cmd.extend(
            [
                "-map",
                "1:v:0",
                "-c:v",
                "copy",
                "-disposition:v:0",
                "attached_pic",
            ]
        )
        if out_ext == ".mp3":
            cmd.extend(
                [
                    "-metadata:s:v",
                    "title=Album cover",
                    "-metadata:s:v",
                    "comment=Cover (front)",
                ]
            )

    cmd.extend(
        [
            "-c:a",
            "copy",
            "-map_chapters",
            "-1",
            "-map_metadata",
            "0",
            "-metadata",
            f"title={title}",
            "-metadata",
            f"track={track_tag}",
        ]
    )
    if out_ext == ".mp3":
        cmd.extend(["-id3v2_version", "3"])
    elif out_ext == ".m4a":
        cmd.extend(["-movflags", "+faststart"])

    cmd.append(str(out_path))

    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if res.returncode != 0:
        detail = res.stderr.strip() or f"exit code {res.returncode}"
        raise RuntimeError(f"ffmpeg split failed for '{out_path.name}': {detail}")


def extract_audio_clip(
    *,
    src: Path,
    start: float,
    duration: float,
    out_wav: Path,
    ffmpeg_bin: str | None = None,
) -> None:
    """Extract a short 16 kHz mono WAV clip for transcription."""
    ffmpeg = ffmpeg_bin or require_ffmpeg_tools()[0]
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{max(0.0, start):.3f}",
        "-i",
        str(src),
        "-t",
        f"{max(0.5, duration):.3f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if res.returncode != 0 or not out_wav.is_file():
        detail = res.stderr.strip() or f"exit code {res.returncode}"
        raise RuntimeError(f"ffmpeg clip extraction failed: {detail}")


def play_preview(src: Path, start: float, duration: float = 10.0) -> bool:
    """Play a short audio preview using ffplay if installed."""
    ffplay = find_ffplay()
    if not ffplay:
        print(f"ffplay is not installed, cannot play preview.\n{install_hint('ffplay')}")
        return False
    cmd = [
        ffplay,
        "-nodisp",
        "-autoexit",
        "-loglevel",
        "quiet",
        "-ss",
        f"{max(0.0, start):.3f}",
        "-t",
        f"{duration:.3f}",
        str(src),
    ]
    try:
        subprocess.run(cmd, check=False)
        return True
    except KeyboardInterrupt:
        return True


def probe_duration(path: Path, ffprobe_bin: str | None = None) -> float:
    ffprobe = ffprobe_bin or require_ffmpeg_tools()[1]
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "csv=p=0",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if res.returncode != 0 or not res.stdout.strip():
        return 0.0
    try:
        return float(res.stdout.strip())
    except ValueError:
        return 0.0
