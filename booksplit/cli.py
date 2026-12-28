"""CLI entry point for booksplit."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

from booksplit import __version__
from booksplit.chapters import Chapter, build_chapters_from_breaks
from booksplit.config import SUPPORTED_EXTENSIONS, load_config
from booksplit.csv_io import read_chapters_csv, write_chapters_csv
from booksplit.media import (
    MediaInfo,
    ToolMissingError,
    extract_cover_art,
    has_usable_embedded_chapters,
    probe_media,
    require_ffmpeg_tools,
    split_chapter,
)
from booksplit.naming import (
    format_chapter_filename,
    format_short_time,
    output_extension_for,
    sanitize_filename,
)
from booksplit.review import review_chapters
from booksplit.silence import detect_silences, select_breaks
from booksplit.subtitles import detect_chapters_from_subtitles, find_sidecar_subtitle
from booksplit.transcribe import analyze_with_transcription


def _parse_duration_arg(value: str) -> float:
    text = value.strip().lower()
    if text.endswith("m"):
        return float(text[:-1]) * 60.0
    if text.endswith("s"):
        return float(text[:-1])
    return float(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="booksplit",
        description="Split a full audiobook (MP3, M4B, M4A) into chapter files.",
    )
    parser.add_argument("input", type=Path, help="Path to the audiobook file.")
    parser.add_argument(
        "--version",
        action="version",
        version=f"booksplit {__version__}",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a custom TOML config file.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write chapters.csv only; do not split audio files.",
    )
    parser.add_argument(
        "--from-csv",
        type=Path,
        default=None,
        metavar="CSV",
        help="Split using an edited chapters.csv instead of detecting breaks.",
    )
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Accept all suggestions without interactive review.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output files in the chapters folder.",
    )
    parser.add_argument(
        "--ignore-embedded",
        action="store_true",
        help="Ignore embedded chapters and run detection.",
    )
    parser.add_argument(
        "--noise-db",
        type=float,
        default=None,
        help="Starting silencedetect noise threshold in dB (default: -35).",
    )
    parser.add_argument(
        "--min-silence",
        type=float,
        default=None,
        help="Minimum silence duration in seconds (default: 0.7).",
    )
    parser.add_argument(
        "--min-chapter",
        type=_parse_duration_arg,
        default=None,
        help="Minimum chapter length in seconds or e.g. '3m' (default: 180s).",
    )
    parser.add_argument(
        "--expected",
        type=int,
        default=None,
        metavar="N",
        help="Expected number of output parts (picks the N-1 strongest breaks).",
    )
    parser.add_argument(
        "--no-transcribe",
        action="store_true",
        help="Skip transcription and use embedded chapters or silence only.",
    )
    parser.add_argument(
        "--no-subtitles",
        action="store_true",
        help="Skip sidecar .vtt/.srt chapter detection.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore cached silence/transcript results and recompute.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional explicit output directory.",
    )
    return parser


def _print_chapter_table(chapters: list[Chapter]) -> None:
    print(f"\nPlanned chapters ({len(chapters)}):")
    for ch in chapters:
        flag = " [?]" if ch.confidence == "doubtful" else "    "
        dur_m = ch.duration / 60.0
        extra = f" | sil={ch.silence_duration:.2f}s" if ch.silence_duration > 0 else ""
        reason = f" ({ch.reason})" if ch.reason and ch.confidence == "doubtful" else ""
        print(
            f"  {ch.number:02d}{flag} {format_short_time(ch.start)} -> "
            f"{format_short_time(ch.end)} ({dur_m:5.1f}m) | {ch.title}{extra}{reason}"
        )


def _chapters_from_embedded(info: MediaInfo) -> list[Chapter]:
    chapters: list[Chapter] = []
    for idx, ch in enumerate(info.chapters, 1):
        title = ch.title or f"Chapter {idx}"
        chapters.append(
            Chapter(
                number=idx,
                start=ch.start,
                end=ch.end,
                title=title,
                confidence="high",
                reason="embedded",
            )
        )
    return chapters


def _write_splits(
    *,
    src: Path,
    info: MediaInfo,
    chapters: list[Chapter],
    out_dir: Path,
    ffmpeg_bin: str,
    force: bool,
) -> list[Path]:
    out_ext = output_extension_for(src.suffix)
    total_parts = len(chapters)
    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="booksplit_cover_") as tmp_dir:
        cover_path = extract_cover_art(info, Path(tmp_dir), ffmpeg_bin=ffmpeg_bin)
        if info.cover_stream_index is not None and cover_path is not None:
            print(f"Preserving embedded cover art ({cover_path.name}).")

        for idx, ch in enumerate(chapters):
            fname = format_chapter_filename(ch.number, ch.title, out_ext, total_parts)
            out_path = out_dir / fname
            if out_path.exists() and not force:
                print(f"  Skipping existing: {fname} (use --force to overwrite)")
                written.append(out_path)
                continue
            is_last = idx == total_parts - 1
            split_chapter(
                src=src,
                out_path=out_path,
                start=ch.start,
                end=ch.end,
                is_last=is_last,
                title=ch.title,
                track_number=ch.number,
                total_tracks=total_parts,
                cover_path=cover_path,
                audio_stream_index=info.audio_stream_index,
                ffmpeg_bin=ffmpeg_bin,
            )
            written.append(out_path)
            print(f"  Wrote {fname} ({ch.duration / 60:.1f}m)")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    src: Path = args.input
    if not src.is_file():
        print(f"Error: file not found: {src}", file=sys.stderr)
        return 1
    if src.suffix.lower() not in SUPPORTED_EXTENSIONS:
        print(
            f"Error: unsupported file type '{src.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
            file=sys.stderr,
        )
        return 1
    if args.expected is not None and args.expected < 1:
        print("Error: --expected must be at least 1.", file=sys.stderr)
        return 1

    try:
        cfg = load_config(args.config)
    except Exception as exc:
        print(f"Error loading config: {exc}", file=sys.stderr)
        return 1

    try:
        ffmpeg_bin, ffprobe_bin = require_ffmpeg_tools()
    except ToolMissingError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    noise_db = args.noise_db if args.noise_db is not None else cfg.silence.noise_db
    min_silence = args.min_silence if args.min_silence is not None else cfg.silence.min_silence
    min_chapter = (
        args.min_chapter if args.min_chapter is not None else cfg.silence.min_chapter_seconds
    )

    try:
        info = probe_media(src, ffprobe_bin=ffprobe_bin)
    except Exception as exc:
        print(f"Error probing audiobook: {exc}", file=sys.stderr)
        return 1

    if info.duration <= 0:
        print(f"Error: could not determine duration of '{src.name}'.", file=sys.stderr)
        return 1

    folder_name = f"{sanitize_filename(src.stem)}{cfg.output.folder_suffix}"
    out_dir = args.out_dir if args.out_dir is not None else src.parent / folder_name
    csv_path = out_dir / cfg.output.csv_name

    print(
        f"Source: {src.name} ({format_short_time(info.duration)}, "
        f"{info.duration / 60:.1f} min, output -> {out_dir.name})"
    )

    chapters: list[Chapter]
    if args.from_csv is not None:
        try:
            chapters = read_chapters_csv(args.from_csv)
        except Exception as exc:
            print(f"Error reading CSV: {exc}", file=sys.stderr)
            return 1
        print(f"Loaded {len(chapters)} chapter(s) from {args.from_csv}.")
    elif not args.ignore_embedded and has_usable_embedded_chapters(info):
        chapters = _chapters_from_embedded(info)
        print(f"Using {len(chapters)} embedded chapter(s) (pass --ignore-embedded to detect).")
    else:
        det = detect_silences(
            ffmpeg_bin=ffmpeg_bin,
            src=src,
            total_duration=info.duration,
            noise_db=noise_db,
            min_silence=min_silence,
            use_cache=not args.no_cache,
            progress_cb=print,
        )
        cache_note = " (cached)" if det.from_cache else ""
        print(
            f"Detected {len(det.silences)} silence(s) at {det.noise_db:g} dB, "
            f"min {det.min_silence:g}s{cache_note}."
        )

        # Sidecar subtitle (.vtt / .srt) detection snapped to cached silences
        sub_chapters: list[Chapter] = []
        if not args.no_subtitles and args.expected is None:
            sub_path = find_sidecar_subtitle(src)
            if sub_path is not None:
                sub_chapters = detect_chapters_from_subtitles(
                    sub_path,
                    det.silences,
                    info.duration,
                    lead_in=cfg.silence.lead_in_seconds,
                )
                if sub_chapters:
                    print(
                        f"Using {len(sub_chapters)} chapter(s) from sidecar subtitle "
                        f"'{sub_path.name}' snapped to silences."
                    )

        if sub_chapters:
            chapters = sub_chapters
        else:
            breaks, cutoff_info, next_best = select_breaks(
                det.silences,
                info.duration,
                min_chapter_seconds=min_chapter,
                lead_in=cfg.silence.lead_in_seconds,
                expected_parts=args.expected,
            )
            print(
                f"Silence stats: median={cutoff_info.median:.2f}s, "
                f"cutoff={cutoff_info.cutoff:.2f}s ({cutoff_info.method}), "
                f"selected {len(breaks)} break(s)."
            )
            chapters = build_chapters_from_breaks(
                breaks,
                info.duration,
                lead_in=cfg.silence.lead_in_seconds,
                cutoff_info=cutoff_info,
                margin_ratio=cfg.silence.cutoff_margin_ratio,
                next_best_dropped=next_best,
                source_label="silence",
            )

            # Optional transcription (unless --no-transcribe or disabled in config)
            use_tx = (not args.no_transcribe) and cfg.transcriber.enabled and bool(breaks)
            if use_tx:
                try:
                    mode, tx_chapters, words_by_cut = analyze_with_transcription(
                        src=src,
                        breaks=breaks,
                        all_silences=det.silences,
                        total_duration=info.duration,
                        cfg=cfg.transcriber,
                        ffmpeg_bin=ffmpeg_bin,
                        lead_in=cfg.silence.lead_in_seconds,
                        cutoff_info=cutoff_info,
                        use_cache=not args.no_cache,
                        progress_cb=print,
                    )
                    if mode == "announced" and tx_chapters:
                        print(
                            f"Using announced mode ({len(tx_chapters)} chapter(s) from announcements)."
                        )
                        chapters = tx_chapters
                    else:
                        print(
                            "Announcements did not form a clear sequence; keeping silence-only mode."
                        )
                        for ch in chapters:
                            key = f"t_{round(max(0.0, ch.start) * 10):07d}"
                            if key in words_by_cut and not ch.words_heard:
                                ch.words_heard = words_by_cut[key]
                except Exception as exc:
                    print(
                        f"Warning: transcription unavailable ({exc}); continuing with silence only.",
                        file=sys.stderr,
                    )

        # Interactive review only when doubtful chapters exist and not --dry-run / --yes
        if not args.dry_run and not args.yes:
            reviewed = review_chapters(chapters, src, auto_accept=False)
            if reviewed is None:
                return 130
            chapters = reviewed

    _print_chapter_table(chapters)
    write_chapters_csv(chapters, csv_path)
    print(f"\nWrote {csv_path}")

    if args.dry_run:
        print("Dry run complete. Edit chapters.csv if needed and re-run with --from-csv.")
        return 0

    existing_audio = (
        list(out_dir.glob(f"*{output_extension_for(src.suffix)}")) if out_dir.is_dir() else []
    )
    if existing_audio and not args.force:
        print(
            f"Note: {len(existing_audio)} output file(s) already exist in '{out_dir.name}'. "
            "Existing files will be skipped (use --force to overwrite)."
        )

    _write_splits(
        src=src,
        info=info,
        chapters=chapters,
        out_dir=out_dir,
        ffmpeg_bin=ffmpeg_bin,
        force=args.force,
    )
    print(f"\nDone! Split into {len(chapters)} file(s) in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
