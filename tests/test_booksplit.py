"""Tests for booksplit using ffmpeg-generated test audio and mocked transcribers."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from booksplit.chapters import build_chapters_from_breaks, merge_dropped_breaks
from booksplit.cli import main as cli_main
from booksplit.csv_io import read_chapters_csv, write_chapters_csv
from booksplit.media import extract_cover_art, probe_duration, probe_media, split_chapter
from booksplit.naming import (
    format_chapter_filename,
    format_timestamp,
    parse_timestamp,
    sanitize_filename,
    words_to_int,
)
from booksplit.review import review_chapters
from booksplit.silence import (
    SilenceInterval,
    compute_cutoff,
    parse_silencedetect_lines,
    select_breaks,
)
from booksplit.transcribe import analyze_with_transcription, parse_announcement
from booksplit.config import TranscriberConfig
from booksplit.subtitles import detect_chapters_from_subtitles, find_sidecar_subtitle


def _require_ffmpeg() -> tuple[str, str]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("ffmpeg/ffprobe not installed")
    return ffmpeg, ffprobe


def _generate_tone_book(
    out_path: Path,
    segments: list[tuple[str, float]],
    *,
    with_cover: bool = False,
    title: str = "Test Book",
    artist: str = "Test Author",
    album: str = "Test Album",
) -> Path:
    """Generate an audio file with alternating tones ('tone') and silences ('sil')."""
    ffmpeg, _ = _require_ffmpeg()
    inputs: list[str] = []
    filter_parts: list[str] = []
    for i, (kind, dur) in enumerate(segments):
        if kind == "tone":
            inputs.extend(["-f", "lavfi", "-t", f"{dur:.3f}", "-i", "sine=frequency=440:sample_rate=44100"])
        else:
            inputs.extend(["-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=r=44100:cl=mono"])
        filter_parts.append(f"[{i}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=mono[a{i}]")

    concat_inputs = "".join(f"[a{i}]" for i in range(len(segments)))
    filter_complex = ";".join(filter_parts) + f";{concat_inputs}concat=n={len(segments)}:v=0:a=1[aout]"

    cover_input_args: list[str] = []
    cover_map_args: list[str] = []
    tmp_cover = out_path.parent / "_tmp_cover.png"
    if with_cover:
        subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "color=c=blue:s=64x64:d=1",
                "-frames:v", "1", str(tmp_cover),
            ],
            check=True,
        )
        cover_idx = len(segments)
        cover_input_args = ["-i", str(tmp_cover)]
        cover_map_args = [
            "-map", f"{cover_idx}:v:0",
            "-c:v", "png" if out_path.suffix.lower() == ".m4a" else "mjpeg",
            "-disposition:v:0", "attached_pic",
        ]

    codec = "libmp3lame" if out_path.suffix.lower() == ".mp3" else "aac"
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        *inputs,
        *cover_input_args,
        "-filter_complex", filter_complex,
        "-map", "[aout]",
        *cover_map_args,
        "-c:a", codec,
        "-metadata", f"title={title}",
        "-metadata", f"artist={artist}",
        "-metadata", f"album={album}",
        str(out_path),
    ]
    if out_path.suffix.lower() == ".mp3":
        cmd.extend(["-id3v2_version", "3"])
    subprocess.run(cmd, check=True)
    if tmp_cover.exists():
        tmp_cover.unlink()
    return out_path


# ---------------------------------------------------------------------------
# Naming & number words
# ---------------------------------------------------------------------------

def test_sanitize_filename_windows_safe() -> None:
    assert sanitize_filename('Chapter 1: "The Boy?" <Live>/Test\\*') == "Chapter 1 - The Boy Live Test"
    assert sanitize_filename("CON") == "_CON"
    assert sanitize_filename("nul.txt") == "_nul.txt"
    assert sanitize_filename("trailing dots... ") == "trailing dots"
    assert sanitize_filename("Harry Potter’s Stone") == "Harry Potter’s Stone"
    assert sanitize_filename("   ") == "untitled"


def test_format_chapter_filename() -> None:
    assert format_chapter_filename(3, "Chapter 3: The Letters", ".mp3", 17) == "03 - Chapter 3 - The Letters.mp3"
    assert format_chapter_filename(0, "Opening", ".m4a", 12) == "00 - Opening.m4a"
    assert format_chapter_filename(5, "Chapter 5", ".m4a", 120) == "005 - Chapter 5.m4a"


def test_words_to_int() -> None:
    assert words_to_int("5") == 5
    assert words_to_int("21st") == 21
    assert words_to_int("one") == 1
    assert words_to_int("Twenty-One") == 21
    assert words_to_int("thirty four") == 34
    assert words_to_int("one hundred and twelve") == 112
    assert words_to_int("first") == 1
    assert words_to_int("twelfth") == 12
    assert words_to_int("IV", allow_roman=True) == 4
    assert words_to_int("XIV", allow_roman=True) == 14
    assert words_to_int("IIII", allow_roman=True) is None
    assert words_to_int("hello") is None


def test_timestamp_roundtrip() -> None:
    assert format_timestamp(3661.25) == "01:01:01.250"
    assert parse_timestamp("01:01:01.250") == pytest.approx(3661.25)
    assert parse_timestamp("05:30") == pytest.approx(330.0)
    assert parse_timestamp("42.5") == pytest.approx(42.5)


# ---------------------------------------------------------------------------
# Silence parsing & cutoff selection
# ---------------------------------------------------------------------------

def test_parse_silencedetect_lines() -> None:
    lines = [
        "[silencedetect @ 0x1] silence_start: -0.0005",
        "[silencedetect @ 0x1] silence_end: 1.25 | silence_duration: 1.2505",
        "[silencedetect @ 0x1] silence_start: 10.0",
        "[silencedetect @ 0x1] silence_end: 13.5 | silence_duration: 3.5",
        "[silencedetect @ 0x1] silence_start: 98.0",
    ]
    out = parse_silencedetect_lines(lines, total_duration=100.0)
    assert len(out) == 3
    assert out[0].start == pytest.approx(0.0)
    assert out[0].end == pytest.approx(1.25)
    assert out[1].duration == pytest.approx(3.5)
    assert out[1].cut_point(0.5) == pytest.approx(13.0)
    assert out[2].start == pytest.approx(98.0)
    assert out[2].end == pytest.approx(100.0)


def test_cutoff_selection_separates_normal_pauses_from_chapter_breaks() -> None:
    # 100 normal pauses between 0.7s and 1.4s, plus 4 chapter breaks around 3.2-4.5s
    silences: list[SilenceInterval] = []
    t = 10.0
    for i in range(100):
        dur = 0.7 + (i % 8) * 0.1
        silences.append(SilenceInterval(t, t + dur))
        t += 15.0
    for idx, brk_dur in enumerate((3.2, 3.6, 4.0, 4.5)):
        pos = 600.0 * (idx + 1)
        silences.append(SilenceInterval(pos, pos + brk_dur))
    silences.sort(key=lambda s: s.start)

    cutoff_info = compute_cutoff(silences, total_duration=3000.0, min_chapter_seconds=180.0)
    assert 1.4 < cutoff_info.cutoff < 3.2

    selected, _, _ = select_breaks(silences, total_duration=3000.0, min_chapter_seconds=180.0)
    assert len(selected) == 4


def test_expected_parts_picks_strongest_breaks() -> None:
    silences = [
        SilenceInterval(200.0, 202.0),   # 2.0s
        SilenceInterval(500.0, 504.0),   # 4.0s (keep)
        SilenceInterval(800.0, 801.5),   # 1.5s
        SilenceInterval(1100.0, 1105.0), # 5.0s (keep)
        SilenceInterval(1400.0, 1402.5), # 2.5s
    ]
    selected, info, next_best = select_breaks(
        silences, total_duration=1700.0, min_chapter_seconds=180.0, expected_parts=3
    )
    assert info.method == "expected"
    assert [s.duration for s in selected] == [4.0, 5.0]
    assert next_best == pytest.approx(2.5)


def test_review_drop_and_edit() -> None:
    breaks = [SilenceInterval(200.0, 203.0), SilenceInterval(400.0, 403.0)]
    chapters = build_chapters_from_breaks(breaks, 600.0)
    chapters[1].confidence = "doubtful"
    chapters[1].reason = "close to cutoff"
    chapters[2].confidence = "doubtful"
    chapters[2].reason = "close to cutoff"

    answers = iter(["d", "e", "Final Part", "k"])
    reviewed = review_chapters(
        chapters,
        Path("dummy.mp3"),
        input_fn=lambda _: next(answers),
        play_fn=lambda *_: True,
    )
    assert reviewed is not None
    assert len(reviewed) == 2
    assert reviewed[0].end == pytest.approx(402.5)
    assert reviewed[1].title == "Final Part"


# ---------------------------------------------------------------------------
# End-to-end audio tests with ffmpeg
# ---------------------------------------------------------------------------

def test_end_to_end_split_csv_and_durations_mp3(tmp_path: Path) -> None:
    src = _generate_tone_book(
        tmp_path / "Sample Book — Test.mp3",
        [
            ("tone", 10.0),
            ("sil", 0.9),
            ("tone", 10.0),
            ("sil", 3.5),  # break 1
            ("tone", 10.0),
            ("sil", 0.9),
            ("tone", 10.0),
            ("sil", 3.8),  # break 2
            ("tone", 12.0),
        ],
        with_cover=True,
        title="Whole Book",
        artist="Jane Doe",
        album="Sample Series",
    )
    src_dur = probe_duration(src)
    assert src_dur > 50.0

    # Dry run first
    rc = cli_main([
        str(src),
        "--dry-run",
        "--min-chapter", "10s",
        "--no-transcribe",
        "--no-cache",
    ])
    assert rc == 0

    out_dir = tmp_path / "Sample Book — Test - chapters"
    csv_path = out_dir / "chapters.csv"
    assert csv_path.is_file()

    rows = read_chapters_csv(csv_path)
    assert len(rows) == 3

    # Edit title in CSV and re-split with --from-csv
    rows[1].title = "Chapter 2: Custom Title?"
    write_chapters_csv(rows, csv_path)

    rc2 = cli_main([
        str(src),
        "--from-csv", str(csv_path),
        "--yes",
        "--force",
    ])
    assert rc2 == 0

    parts = sorted(out_dir.glob("*.mp3"))
    assert len(parts) == 3
    assert "Chapter 2 - Custom Title" in parts[1].name

    # Verify total duration matches source within frame rounding tolerance
    total_parts_dur = sum(probe_duration(p) for p in parts)
    assert abs(total_parts_dur - src_dur) < 0.35

    # Verify metadata & cover art survived stream copy
    part_info = probe_media(parts[1])
    assert part_info.tags.get("artist") == "Jane Doe"
    assert part_info.tags.get("album") == "Sample Series"
    assert part_info.tags.get("title") == "Chapter 2: Custom Title?"
    assert part_info.cover_stream_index is not None
    assert part_info.chapters == []


def test_m4b_outputs_m4a_and_keeps_cover(tmp_path: Path) -> None:
    # Create an M4A with cover art and rename to .m4b
    m4a_tmp = _generate_tone_book(
        tmp_path / "book_tmp.m4a",
        [
            ("tone", 10.0),
            ("sil", 3.5),
            ("tone", 12.0),
        ],
        with_cover=True,
        artist="M4B Author",
        album="M4B Album",
    )
    src = tmp_path / "My Book.m4b"
    m4a_tmp.rename(src)
    src_dur = probe_duration(src)

    rc = cli_main([
        str(src),
        "--yes",
        "--min-chapter", "5s",
        "--no-transcribe",
        "--no-cache",
    ])
    assert rc == 0

    out_dir = tmp_path / "My Book - chapters"
    parts = sorted(out_dir.glob("*.m4a"))
    assert len(parts) == 2
    assert not list(out_dir.glob("*.m4b"))

    total_parts_dur = sum(probe_duration(p) for p in parts)
    assert abs(total_parts_dur - src_dur) < 0.35

    info0 = probe_media(parts[0])
    assert info0.cover_stream_index is not None
    assert info0.tags.get("artist") == "M4B Author"
    assert info0.tags.get("album") == "M4B Album"


# ---------------------------------------------------------------------------
# Transcription & announced mode (mocked transcriber)
# ---------------------------------------------------------------------------

def test_parse_announcement_variants() -> None:
    a1 = parse_announcement("Chapter 5. Diagon Alley. Harry woke up early.")
    assert a1 is not None
    assert a1.kind == "chapter" and a1.number == 5 and a1.title == "Diagon Alley"
    assert a1.full_title == "Chapter 5 - Diagon Alley"

    a2 = parse_announcement("Chapter Twenty-One: One two three four five six seven eight nine ten.")
    assert a2 is not None
    assert a2.number == 21
    assert len(a2.title.split()) == 8

    a3 = parse_announcement("Part Two — The Chamber.")
    assert a3 is not None and a3.kind == "part" and a3.number == 2

    a4 = parse_announcement("Part 2. Why should you sleep? Chapter 6. Benefits of sleep.")
    assert a4 is not None and a4.kind == "chapter" and a4.number == 6

    a5 = parse_announcement("CHAPTER VII. Too extreme for the book.")
    assert a5 is not None and a5.kind == "chapter" and a5.number == 7

    assert parse_announcement("Prologue. A long time ago.").label == "Prologue"
    assert parse_announcement("Epilogue").full_title == "Epilogue"
    assert parse_announcement("Introduction: Welcome.").label == "Introduction"
    assert parse_announcement("Preface.").label == "Preface"

    # Must NOT match mid-sentence mentions
    assert parse_announcement("Later in the chapter five wizards entered.") is None
    assert parse_announcement("He opened the book to chapter three.") is None


def test_announced_mode_opening_and_backfill(tmp_path: Path) -> None:
    dummy = tmp_path / "book.mp3"
    dummy.write_bytes(b"fake")
    all_silences = [
        SilenceInterval(120.0, 124.0),   # long break -> Ch 1 (creates 00 - Opening)
        SilenceInterval(600.0, 604.0),   # long break -> Ch 2
        SilenceInterval(1000.0, 1001.8), # shorter silence -> hidden Ch 3!
        SilenceInterval(1500.0, 1504.0), # long break -> Ch 4
        SilenceInterval(2000.0, 2004.0), # long break -> no announcement (doubtful)
    ]
    breaks = [all_silences[0], all_silences[1], all_silences[3], all_silences[4]]

    transcripts = {
        "t_0000000": "Welcome to our audiobook production.",
        "t_0001235": "Chapter One. The Boy Who Lived.",
        "t_0006035": "Chapter Two. The Vanishing Glass.",
        "t_0010013": "Chapter Three. The Letters from No One.",
        "t_0015035": "Chapter Four. The Keeper of the Keys.",
        "t_0020035": "He walked silently through the corridor.",
    }

    def fake_tx(clips: list[tuple[str, float]]) -> dict[str, str]:
        return {cid: transcripts.get(cid, "") for cid, _ in clips}

    mode, chapters, _ = analyze_with_transcription(
        src=dummy,
        breaks=breaks,
        all_silences=all_silences,
        total_duration=2400.0,
        cfg=TranscriberConfig(),
        ffmpeg_bin="ffmpeg",
        cache_dir=tmp_path / "cache",
        use_cache=False,
        transcribe_fn=fake_tx,
    )
    assert mode == "announced"
    assert chapters[0].number == 0 and chapters[0].title == "Opening"
    assert chapters[1].title == "Chapter 1 - The Boy Who Lived"
    assert chapters[2].title == "Chapter 2 - The Vanishing Glass"
    assert chapters[3].title == "Chapter 3 - The Letters from No One"
    assert chapters[4].title == "Chapter 4 - The Keeper of the Keys"
    # Long silence with no announcement must be flagged doubtful
    assert chapters[5].confidence == "doubtful"
    assert "no announcement" in chapters[5].reason


def test_announced_mode_falls_back_to_silence_when_no_sequence(tmp_path: Path) -> None:
    dummy = tmp_path / "book.mp3"
    dummy.write_bytes(b"fake")
    breaks = [SilenceInterval(300.0, 304.0), SilenceInterval(600.0, 604.0)]

    def fake_tx(clips: list[tuple[str, float]]) -> dict[str, str]:
        return {cid: "Just normal narration here." for cid, _ in clips}

    mode, chapters, words = analyze_with_transcription(
        src=dummy,
        breaks=breaks,
        all_silences=breaks,
        total_duration=900.0,
        cfg=TranscriberConfig(),
        ffmpeg_bin="ffmpeg",
        use_cache=False,
        transcribe_fn=fake_tx,
    )
    assert mode == "silence"
    assert chapters == []
    assert words["t_0003035"] == "Just normal narration here."


def test_missing_transcriber_warns_and_falls_back(tmp_path: Path, monkeypatch, capsys) -> None:
    src = _generate_tone_book(
        tmp_path / "Fallback.mp3",
        [("tone", 8.0), ("sil", 0.9), ("tone", 8.0), ("sil", 3.5), ("tone", 10.0)],
    )
    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text(
        '[transcriber]\nenabled = true\n'
        '[transcriber.linux]\nproject_dir = "/nonexistent/tx"\npython = "/nonexistent/py"\n'
        '[transcriber.windows]\nproject_dir = "Z:/nonexistent"\npython = "Z:/nonexistent/py.exe"\n',
        encoding="utf-8",
    )
    rc = cli_main([
        str(src),
        "--config", str(bad_cfg),
        "--dry-run",
        "--min-chapter", "5s",
        "--no-cache",
    ])
    assert rc == 0
    err = capsys.readouterr().err
    assert "Warning: transcription unavailable" in err


def test_subtitle_sidecar_detection_and_sequence_filtering(tmp_path: Path) -> None:
    audio = tmp_path / "My Book.m4a"
    audio.write_bytes(b"fake")
    vtt = tmp_path / "My Book.en.vtt"
    vtt.write_text(
        "WEBVTT\n\n"
        "00:00:00.200 --> 00:00:04.000\n"
        "Chapter<00:00:00.500><c> 1.</c>\n\n"
        "00:00:04.000 --> 00:00:07.000\n"
        "Chapter 1.\nThe Worst Birthday.\n\n"
        "00:10:00.000 --> 00:10:03.000\n"
        "Chapter 2. Dobby's Warning.\n\n"
        "00:10:03.000 --> 00:10:05.000\n"
        "Chapter 2. Dobby's Warning.\n\n"
        "00:15:00.000 --> 00:15:03.000\n"
        "state in chapter 12 that my ideal\n\n"
        "00:20:00.000 --> 00:20:03.000\n"
        "Chapter 3.\n\n"
        "00:20:03.000 --> 00:20:05.000\n"
        "Chapter 3.\nThe Burrow.\n",
        encoding="utf-8",
    )
    assert find_sidecar_subtitle(audio) == vtt
    sils = [
        SilenceInterval(597.0, 599.2),
        SilenceInterval(1196.5, 1199.0),
    ]
    chapters = detect_chapters_from_subtitles(vtt, sils, total_duration=1800.0, lead_in=0.5)
    assert len(chapters) == 3
    assert chapters[0].start == pytest.approx(0.0)
    assert chapters[0].title == "Chapter 1 - The Worst Birthday"
    assert chapters[1].start == pytest.approx(598.7)
    assert chapters[1].title == "Chapter 2 - Dobby's Warning"
    assert chapters[2].start == pytest.approx(1198.5)
    assert chapters[2].title == "Chapter 3 - The Burrow"
    assert all(ch.confidence == "high" for ch in chapters)


