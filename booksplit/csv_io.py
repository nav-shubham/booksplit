"""Reading and writing chapters.csv."""

from __future__ import annotations

import csv
from pathlib import Path

from booksplit.chapters import Chapter
from booksplit.naming import format_timestamp, parse_timestamp

CSV_COLUMNS = ("number", "start", "end", "title", "confidence", "reason")


def write_chapters_csv(chapters: list[Chapter], csv_path: Path) -> Path:
    """Write chapters metadata to CSV with UTF-8 encoding."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)
        for ch in chapters:
            writer.writerow(
                [
                    ch.number,
                    format_timestamp(ch.start),
                    format_timestamp(ch.end),
                    ch.title,
                    ch.confidence,
                    ch.reason,
                ]
            )
    return csv_path


def read_chapters_csv(csv_path: Path) -> list[Chapter]:
    """Load chapters from an edited chapters.csv."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    chapters: list[Chapter] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"CSV file is empty: {csv_path}")
        lower_map = {name.strip().lower(): name for name in reader.fieldnames}
        required = ("number", "start", "end", "title")
        missing = [c for c in required if c not in lower_map]
        if missing:
            raise ValueError(
                f"CSV is missing required column(s): {', '.join(missing)}"
            )

        for row_idx, row in enumerate(reader, 2):
            raw_num = (row.get(lower_map["number"]) or "").strip()
            raw_start = (row.get(lower_map["start"]) or "").strip()
            raw_end = (row.get(lower_map["end"]) or "").strip()
            raw_title = (row.get(lower_map["title"]) or "").strip()
            if not raw_start and not raw_end and not raw_title:
                continue
            try:
                number = int(raw_num) if raw_num else len(chapters) + 1
                start = parse_timestamp(raw_start)
                end = parse_timestamp(raw_end)
            except ValueError as exc:
                raise ValueError(f"Invalid value in {csv_path.name} line {row_idx}: {exc}") from exc
            if end <= start:
                raise ValueError(
                    f"Invalid chapter range on line {row_idx} of {csv_path.name}: "
                    f"end ({end}) must be greater than start ({start})"
                )
            confidence = (
                (row.get(lower_map["confidence"]) or "manual").strip()
                if "confidence" in lower_map
                else "manual"
            )
            reason = (
                (row.get(lower_map["reason"]) or "").strip()
                if "reason" in lower_map
                else ""
            )
            chapters.append(
                Chapter(
                    number=number,
                    start=start,
                    end=end,
                    title=raw_title or f"Chapter {number}",
                    confidence=confidence,
                    reason=reason,
                )
            )

    if not chapters:
        raise ValueError(f"No chapters found in {csv_path}")
    return chapters
