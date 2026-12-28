"""Chapter data model and confidence evaluation for silence and announced modes."""

from __future__ import annotations

from dataclasses import dataclass, field
import statistics

from booksplit.silence import CutoffResult, SilenceInterval


@dataclass
class Chapter:
    number: int
    start: float
    end: float
    title: str
    confidence: str = "high"  # "high" | "doubtful"
    reason: str = ""
    silence_duration: float = 0.0  # silence leading into this chapter
    words_heard: str = ""
    break_action: str = "keep"  # used during review: "keep" | "drop"
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def build_chapters_from_breaks(
    breaks: list[SilenceInterval],
    total_duration: float,
    *,
    lead_in: float = 0.5,
    cutoff_info: CutoffResult | None = None,
    margin_ratio: float = 0.20,
    next_best_dropped: float | None = None,
    titles: list[str] | None = None,
    words_list: list[str] | None = None,
    source_label: str = "silence",
) -> list[Chapter]:
    """Convert selected silence breaks into contiguous Chapter records covering [0, duration]."""
    sorted_breaks = sorted(breaks, key=lambda s: s.start)
    cuts = [s.cut_point(lead_in) for s in sorted_breaks]
    boundaries = [0.0, *cuts, total_duration]

    chapters: list[Chapter] = []
    for idx in range(len(boundaries) - 1):
        start = boundaries[idx]
        end = boundaries[idx + 1]
        num = idx + 1
        title = titles[idx] if titles and idx < len(titles) else f"Chapter {num}"
        sil_dur = sorted_breaks[idx - 1].duration if idx > 0 else 0.0
        heard = words_list[idx] if words_list and idx < len(words_list) else ""
        chapters.append(
            Chapter(
                number=num,
                start=start,
                end=end,
                title=title,
                confidence="high",
                reason=source_label,
                silence_duration=sil_dur,
                words_heard=heard,
            )
        )

    evaluate_silence_confidence(
        chapters,
        cutoff_info=cutoff_info,
        margin_ratio=margin_ratio,
        next_best_dropped=next_best_dropped,
    )
    return chapters


def evaluate_silence_confidence(
    chapters: list[Chapter],
    *,
    cutoff_info: CutoffResult | None = None,
    margin_ratio: float = 0.20,
    next_best_dropped: float | None = None,
) -> None:
    """Flag doubtful chapters in silence mode (close to cutoff or outlier length)."""
    if not chapters:
        return
    durations = [ch.duration for ch in chapters]
    med_dur = float(statistics.median(durations)) if durations else 0.0

    for idx, ch in enumerate(chapters):
        reasons: list[str] = []

        if idx > 0 and cutoff_info is not None and ch.silence_duration > 0:
            cutoff = cutoff_info.cutoff
            if cutoff_info.method == "expected" and next_best_dropped is not None:
                if next_best_dropped > 0 and ch.silence_duration <= next_best_dropped * (
                    1.0 + margin_ratio
                ):
                    reasons.append(
                        f"silence {ch.silence_duration:.2f}s close to next dropped {next_best_dropped:.2f}s"
                    )
            elif cutoff > 0 and abs(ch.silence_duration - cutoff) <= cutoff * margin_ratio:
                reasons.append(
                    f"silence {ch.silence_duration:.2f}s close to cutoff {cutoff:.2f}s"
                )

        if len(chapters) >= 3 and med_dur > 0:
            if ch.duration < med_dur / 3.0:
                reasons.append(
                    f"short chapter ({ch.duration / 60:.1f}m vs median {med_dur / 60:.1f}m)"
                )
            elif ch.duration > med_dur * 3.0:
                reasons.append(
                    f"long chapter ({ch.duration / 60:.1f}m vs median {med_dur / 60:.1f}m)"
                )

        if reasons:
            ch.confidence = "doubtful"
            ch.reason = "; ".join(reasons)
        else:
            ch.confidence = "high"
            if not ch.reason:
                ch.reason = "silence"


def merge_dropped_breaks(chapters: list[Chapter], renumber: bool = True) -> list[Chapter]:
    """Merge any chapter whose break_action == 'drop' into the previous chapter."""
    if not chapters:
        return []
    merged: list[Chapter] = []
    for idx, ch in enumerate(chapters):
        if idx > 0 and ch.break_action == "drop":
            prev = merged[-1]
            prev.end = ch.end
            continue
        merged.append(
            Chapter(
                number=ch.number,
                start=ch.start,
                end=ch.end,
                title=ch.title,
                confidence=ch.confidence,
                reason=ch.reason,
                silence_duration=ch.silence_duration,
                words_heard=ch.words_heard,
                break_action="keep",
            )
        )
    if renumber:
        renumber_chapters(merged)
    return merged


def renumber_chapters(chapters: list[Chapter]) -> None:
    """Assign sequential track numbers, keeping an 'Opening' chapter at 00."""
    has_opening = bool(chapters) and (
        chapters[0].number == 0 or chapters[0].title.strip().lower() == "opening"
    )
    start_idx = 1 if has_opening else 0
    if has_opening:
        chapters[0].number = 0
        chapters[0].title = "Opening"
    for offset, ch in enumerate(chapters[start_idx:], 1):
        old_num = ch.number
        ch.number = offset
        if ch.title.strip().lower() == f"chapter {old_num}":
            ch.title = f"Chapter {offset}"
