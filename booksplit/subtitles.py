"""Sidecar subtitle (.vtt / .srt) chapter detection snapped to audio silences."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from booksplit.chapters import Chapter
from booksplit.naming import words_to_int
from booksplit.silence import SilenceInterval
from booksplit.transcribe import Announcement, _extract_subtitle

_TIMESTAMP_LINE_RE = re.compile(
    r"^\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_INLINE_TAG_RE = re.compile(r"<(?:(\d{1,2}):)?(\d{2}):(\d{2})\.(\d{3})>")
_ANY_TAG_RE = re.compile(r"<[^>]+>")

_NUM_WORDS_PATTERN = (
    r"(?:"
    r"\d+(?:st|nd|rd|th)?"
    r"|(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[\s\-]+(?:one|two|three|four|five|six|seven|eight|nine))?)"
    r"|(?:ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|one|two|three|four|five|six|seven|eight|nine)"
    r"|(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|twentieth)"
    r"|[IVXLC]{1,7}"
    r")"
)

_LINE_ANN_RE = re.compile(
    rf"^\s*(?:[\"'\u201c\u201d\u2018\u2019]*)?(?:(?P<kind>chapter|part)\s+(?P<num>{_NUM_WORDS_PATTERN})(?=\b|[.,:;!\?\-\u2014])(?P<rest>.*)|(?P<special>prologue|epilogue|introduction|preface)(?=\b|[.,:;!\?\-\u2014])(?P<srest>.*))$",
    flags=re.IGNORECASE,
)

# Secondary pattern: announcement right after sentence-ending punctuation inside a cue
_MID_SENTENCE_END_ANN_RE = re.compile(
    rf"[.!?]\s+(?P<kind>chapter|part)\s+(?P<num>{_NUM_WORDS_PATTERN})(?=\b|[.,:;!\?\-\u2014])(?P<rest>.*)$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class SubtitleCue:
    start: float
    end: float
    text: str
    raw_lines: tuple[str, ...] = ()


@dataclass(frozen=True)
class SubtitleHit:
    timestamp: float
    announcement: Announcement


def _to_seconds(h: str | None, m: str, s: str, ms: str) -> float:
    return (int(h) if h else 0) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def find_sidecar_subtitle(src: Path) -> Path | None:
    """Find a matching English/default .vtt or .srt subtitle file beside src."""
    parent = src.parent
    if not parent.is_dir():
        return None
    stem_lower = src.stem.lower()
    candidates: list[tuple[int, Path]] = []

    for p in parent.iterdir():
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext not in (".vtt", ".srt"):
            continue
        name_lower = p.name.lower()
        # Exact stem match with optional language tag: <stem>.vtt, <stem>.en.vtt, <stem>.en-US.vtt
        base_no_ext = name_lower[: -len(ext)]
        if base_no_ext == stem_lower:
            prio = 2 if ext == ".vtt" else 3
            candidates.append((prio, p))
        elif base_no_ext.startswith(stem_lower + "."):
            lang_part = base_no_ext[len(stem_lower) + 1 :]
            if lang_part == "en" or lang_part.startswith("en-") or lang_part.startswith("en_"):
                prio = 0 if ext == ".vtt" else 1
                candidates.append((prio, p))

    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1].name.lower()))
    return candidates[0][1]


def parse_subtitle_cues(sub_path: Path) -> list[SubtitleCue]:
    """Parse VTT or SRT subtitle file into SubtitleCue objects."""
    content = sub_path.read_text(encoding="utf-8-sig", errors="replace")
    blocks = re.split(r"\r?\n\r?\n+", content)
    cues: list[SubtitleCue] = []

    for blk in blocks:
        lines = blk.splitlines()
        if not lines:
            continue
        ts_idx: int | None = None
        m_ts = None
        for i, line in enumerate(lines[:3]):
            m = _TIMESTAMP_LINE_RE.match(line)
            if m:
                ts_idx = i
                m_ts = m
                break
        if ts_idx is None or m_ts is None:
            continue
        start = _to_seconds(m_ts.group(1), m_ts.group(2), m_ts.group(3), m_ts.group(4))
        end = _to_seconds(m_ts.group(5), m_ts.group(6), m_ts.group(7), m_ts.group(8))
        raw_text_lines = tuple(l.strip() for l in lines[ts_idx + 1 :] if l.strip())
        if not raw_text_lines:
            continue
        # Skip tiny 0.01s rolling-caption duplicate transitions if empty after stripping tags
        clean_lines = [
            re.sub(r"\s+", " ", _ANY_TAG_RE.sub("", l)).strip()
            for l in raw_text_lines
        ]
        clean_lines = [l for l in clean_lines if l]
        if not clean_lines:
            continue
        cues.append(
            SubtitleCue(
                start=start,
                end=end,
                text=" ".join(clean_lines),
                raw_lines=raw_text_lines,
            )
        )
    return cues


def _match_line_announcement(line: str) -> Announcement | None:
    """Match an announcement at the start of a subtitle line (or after sentence end)."""
    clean = re.sub(r"\s+", " ", _ANY_TAG_RE.sub("", line)).strip()
    if not clean:
        return None
    m = _LINE_ANN_RE.match(clean)
    if m:
        if m.group("special"):
            kind = m.group("special").lower()
            sub = _extract_subtitle(m.group("srest") or "", max_words=8)
            return Announcement(kind=kind, number=None, title=sub, raw_text=clean)
        kind = m.group("kind").lower()
        raw_num = m.group("num").strip()
        allow_roman = raw_num.isupper() and raw_num.isalpha()
        num = words_to_int(raw_num, allow_roman=allow_roman)
        if num is not None and 1 <= num <= 999:
            sub = _extract_subtitle(m.group("rest") or "", max_words=8)
            return Announcement(kind=kind, number=num, title=sub, raw_text=clean)

    m2 = _MID_SENTENCE_END_ANN_RE.search(clean)
    if m2:
        kind = m2.group("kind").lower()
        raw_num = m2.group("num").strip()
        allow_roman = raw_num.isupper() and raw_num.isalpha()
        num = words_to_int(raw_num, allow_roman=allow_roman)
        if num is not None and 1 <= num <= 999:
            sub = _extract_subtitle(m2.group("rest") or "", max_words=8)
            return Announcement(kind=kind, number=num, title=sub, raw_text=clean)

    return None


def _exact_word_timestamp(cue: SubtitleCue, raw_line: str, keyword: str) -> float:
    """Refine cue start time using YouTube inline word timestamps if present."""
    idx_kw = raw_line.lower().find(keyword.lower())
    if idx_kw <= 0:
        return cue.start
    # Find the last inline timestamp tag strictly before the keyword
    prefix = raw_line[:idx_kw]
    matches = list(_INLINE_TAG_RE.finditer(prefix))
    if matches:
        m = matches[-1]
        return _to_seconds(m.group(1), m.group(2), m.group(3), m.group(4))
    return cue.start


def _peek_next_title(cues: list[SubtitleCue], idx: int, base_time: float) -> str:
    """When a subtitle cue is just 'Chapter 8.', grab the short title from the next cue."""
    base_clean = cues[idx].text.lower()
    for j in range(idx + 1, min(len(cues), idx + 6)):
        nxt = cues[j]
        if nxt.start - base_time > 6.0:
            break
        # Check each line in the next cue for a fresh non-duplicate line
        for line in nxt.raw_lines:
            clean = re.sub(r"\s+", " ", _ANY_TAG_RE.sub("", line)).strip()
            if not clean or clean.lower() == base_clean:
                continue
            if _match_line_announcement(clean) is not None:
                return ""
            # Avoid grabbing a long story sentence; chapter titles are short
            words = clean.split()
            if 1 <= len(words) <= 9:
                return _extract_subtitle(clean, max_words=8)
            return ""
    return ""


def _filter_best_chapter_sequence(hits: list[SubtitleHit]) -> list[SubtitleHit]:
    """Keep the longest believable monotonic chapter/part sequence, dropping stray mentions."""
    if not hits:
        return []

    # Separate numbered chapters from specials (prologue/epilogue/etc.)
    chapter_hits = [h for h in hits if h.announcement.kind == "chapter" and h.announcement.number is not None]
    special_hits = [h for h in hits if h.announcement.kind in ("prologue", "epilogue", "introduction", "preface")]

    if len(chapter_hits) < 2:
        return hits

    # Longest strictly increasing subsequence on chapter numbers (preferring step == 1)
    # Using simple O(n^2) DP since audiobooks have < 200 chapter hits.
    n = len(chapter_hits)
    dp: list[tuple[int, int]] = [(1, 0)] * n  # (length, -gap_penalty)
    prev: list[int] = [-1] * n

    for i in range(n):
        ni = chapter_hits[i].announcement.number
        assert ni is not None
        for j in range(i):
            nj = chapter_hits[j].announcement.number
            assert nj is not None
            diff = ni - nj
            if 1 <= diff <= 3 and chapter_hits[i].timestamp - chapter_hits[j].timestamp >= 30.0:
                cand_score = (dp[j][0] + 1, dp[j][1] - (diff - 1))
                if cand_score > dp[i]:
                    dp[i] = cand_score
                    prev[i] = j

    best_end = max(range(n), key=lambda i: dp[i])
    seq_indices: list[int] = []
    cur = best_end
    while cur != -1:
        seq_indices.append(cur)
        cur = prev[cur]
    seq_indices.reverse()

    chosen = [chapter_hits[i] for i in seq_indices]
    # Re-attach valid specials (e.g. prologue before ch 1, epilogue after last ch)
    if special_hits and chosen:
        first_t = chosen[0].timestamp
        last_t = chosen[-1].timestamp
        pre = [s for s in special_hits if s.timestamp < first_t - 20.0]
        post = [s for s in special_hits if s.timestamp > last_t + 20.0]
        chosen = pre + chosen + post
    return chosen


def detect_chapters_from_subtitles(
    sub_path: Path,
    silences: list[SilenceInterval],
    total_duration: float,
    *,
    lead_in: float = 0.5,
) -> list[Chapter]:
    """Extract a verified chapter sequence from a sidecar VTT/SRT file.

    Returns an empty list if no believable sequential announcements are found.
    """
    cues = parse_subtitle_cues(sub_path)
    if not cues:
        return []

    raw_hits: list[SubtitleHit] = []
    for idx, cue in enumerate(cues):
        for raw_line in cue.raw_lines:
            ann = _match_line_announcement(raw_line)
            if ann is None:
                continue
            kw = ann.kind
            ts = _exact_word_timestamp(cue, raw_line, kw)
            # Deduplicate rolling-caption repeats of the same announcement within 15s
            if (
                raw_hits
                and raw_hits[-1].announcement.kind == ann.kind
                and raw_hits[-1].announcement.number == ann.number
                and abs(ts - raw_hits[-1].timestamp) < 15.0
            ):
                # Prefer a version that already captured a subtitle title
                if not raw_hits[-1].announcement.title and ann.title:
                    raw_hits[-1] = SubtitleHit(timestamp=raw_hits[-1].timestamp, announcement=ann)
                continue

            if not ann.title and ann.kind in ("chapter", "part"):
                peeked = _peek_next_title(cues, idx, ts)
                if peeked:
                    ann = Announcement(
                        kind=ann.kind,
                        number=ann.number,
                        title=peeked,
                        raw_text=ann.raw_text,
                    )
            raw_hits.append(SubtitleHit(timestamp=ts, announcement=ann))

    seq = _filter_best_chapter_sequence(raw_hits)
    # Require a genuinely believable sequence (>= 3 hits, majority step +1/+2)
    numbered = [
        h.announcement.number
        for h in seq
        if h.announcement.kind == "chapter" and h.announcement.number is not None
    ]
    if len(seq) < 3 or (
        len(numbered) >= 2
        and sum(1 for a, b in zip(numbered, numbered[1:]) if 1 <= b - a <= 2)
        < max(1, len(numbered) - 2)
    ):
        return []

    # Snap each timestamp to the longest silence ending in [ts - 10s, ts + 2s]
    snapped: list[tuple[float, float, Announcement]] = []
    for i, hit in enumerate(seq):
        if i == 0 and hit.timestamp <= 15.0:
            snapped.append((0.0, 0.0, hit.announcement))
            continue
        nearby = [s for s in silences if hit.timestamp - 10.0 <= s.end <= hit.timestamp + 2.0]
        if nearby:
            best_sil = max(nearby, key=lambda s: s.duration)
            cut_t = best_sil.cut_point(lead_in)
            snapped.append((cut_t, best_sil.duration, hit.announcement))
        else:
            snapped.append((hit.timestamp, 0.0, hit.announcement))

    chapters: list[Chapter] = []
    # If the first chapter starts after 15s, keep the intro as 00 - Opening
    if snapped[0][0] > 15.0:
        chapters.append(
            Chapter(
                number=0,
                start=0.0,
                end=snapped[0][0],
                title="Opening",
                confidence="high",
                reason="intro before Chapter 1 (subtitle)",
            )
        )

    prev_num: int | None = None
    for idx, (start_t, sil_dur, ann) in enumerate(snapped):
        end_t = snapped[idx + 1][0] if idx + 1 < len(snapped) else total_duration
        if end_t <= start_t:
            continue
        reasons: list[str] = []
        if ann.kind == "chapter" and ann.number is not None:
            if prev_num is not None and ann.number != prev_num + 1:
                reasons.append(f"skipped chapter ({prev_num} -> {ann.number})")
            prev_num = ann.number
        conf = "doubtful" if reasons else "high"
        reason = (
            "; ".join(reasons)
            if reasons
            else (f"subtitle+silence({sil_dur:.2f}s)" if sil_dur > 0 else "subtitle")
        )
        chapters.append(
            Chapter(
                number=idx + 1,
                start=start_t,
                end=end_t,
                title=ann.full_title,
                confidence=conf,
                reason=reason,
                silence_duration=sil_dur,
                words_heard=ann.raw_text,
            )
        )

    return chapters
