"""Batch clip transcription via external faster-whisper CLI and announcement parsing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Callable

from booksplit.cache import file_fingerprint, load_json_cache, make_cache_key, save_json_cache
from booksplit.chapters import Chapter
from booksplit.config import TranscriberConfig
from booksplit.media import extract_audio_clip
from booksplit.naming import words_to_int
from booksplit.silence import CutoffResult, SilenceInterval

# Number token matching digits, English number words, or uppercase Roman numerals.
_NUM_WORDS_PATTERN = (
    r"(?:"
    r"\d+(?:st|nd|rd|th)?"
    r"|(?:(?:one|two|three|four|five|six|seven|eight|nine)\s+hundred(?:\s+(?:and\s+)?(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[\s\-]+(?:one|two|three|four|five|six|seven|eight|nine))?|(?:ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|one|two|three|four|five|six|seven|eight|nine)))?)"
    r"|(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[\s\-]+(?:one|two|three|four|five|six|seven|eight|nine))?)"
    r"|(?:ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|one|two|three|four|five|six|seven|eight|nine|zero)"
    r"|(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|twentieth|thirtieth|fortieth|fiftieth)"
    r"|[IVXLC]{1,7}"
    r")"
)

_NUMBERED_RE = re.compile(
    rf"^\s*(?:now\s+)?(?P<kind>chapter|part)\s+(?P<num>{_NUM_WORDS_PATTERN})(?=\b|[.,:;!\?\-—])(?P<rest>.*)$",
    flags=re.IGNORECASE | re.DOTALL,
)

_SPECIAL_RE = re.compile(
    r"^\s*(?:now\s+)?(?P<kind>prologue|epilogue|introduction|preface)(?=\b|[.,:;!\?\-—])(?P<rest>.*)$",
    flags=re.IGNORECASE | re.DOTALL,
)

_EMBEDDED_CHAPTER_RE = re.compile(
    rf"\bchapter\s+(?P<num>{_NUM_WORDS_PATTERN})(?=\b|[.,:;!\?\-—])(?P<rest>.*)$",
    flags=re.IGNORECASE | re.DOTALL,
)

_BARE_NUM_RE = re.compile(
    r"^\s*(?P<num>\d{1,3})\s*[.:—\-]\s+(?P<rest>[A-Z].*)$",
    flags=re.DOTALL,
)

_JUNK_TITLES = frozenset({"music", "applause", "laughter", "silence", "inaudible", "blank audio"})


@dataclass(frozen=True)
class Announcement:
    kind: str  # "chapter" | "part" | "prologue" | "epilogue" | "introduction" | "preface"
    number: int | None
    title: str  # Subtitle after the announcement (<= 8 words), may be empty
    raw_text: str

    @property
    def label(self) -> str:
        if self.kind in ("chapter", "part") and self.number is not None:
            return f"{self.kind.title()} {self.number}"
        return self.kind.title()

    @property
    def full_title(self) -> str:
        if self.title:
            return f"{self.label} - {self.title}"
        return self.label


TranscribeFn = Callable[[list[tuple[str, float]]], dict[str, str]]


def _extract_subtitle(rest: str, max_words: int = 8) -> str:
    """Take words after an announcement up to the first sentence end, max 8 words."""
    s = rest.strip()
    # Strip leading separators like ": ", "- ", ". ", ", "
    s = re.sub(r"^[\s.,:;!?\-—–\"'()\[\]]+", "", s)
    if not s:
        return ""

    # Stop at the first sentence-ending punctuation
    m_end = re.search(r"[.!?]+", s)
    if m_end:
        s = s[: m_end.start()]

    # Remove bracketed Whisper annotations like [music] or (laughter)
    s = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", s)
    words = [w.strip(" ,;:\"'—–-") for w in s.split()]
    words = [w for w in words if w]
    if not words:
        return ""
    if len(words) > max_words:
        words = words[:max_words]

    subtitle = " ".join(words).strip(" .,:;!?'\"-—–")
    if not subtitle or subtitle.lower() in _JUNK_TITLES:
        return ""
    if not re.search(r"[A-Za-z0-9]", subtitle):
        return ""
    return subtitle


def parse_announcement(text: str) -> Announcement | None:
    """Parse a chapter/part/section announcement ONLY at the start of a clip transcript."""
    if not text or not text.strip():
        return None
    # Flatten newlines and strip leading quote/punctuation artifacts
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = re.sub(r'^[\s"\'“”‘’\[\](.,:;—–\-]+', "", cleaned)
    if not cleaned:
        return None

    m_num = _NUMBERED_RE.match(cleaned)
    if m_num:
        kind = m_num.group("kind").lower()
        raw_num = m_num.group("num").strip()
        # Allow Roman numerals only when uppercase in original text
        allow_roman = raw_num.isupper() and raw_num.isalpha()
        number = words_to_int(raw_num, allow_roman=allow_roman)
        # Guard against single-letter false positives like "Chapter a" or weird Roman "I" lowercase
        if number is not None and 1 <= number <= 999:
            rest = m_num.group("rest")
            # If a "Part N" heading immediately precedes "Chapter M" in the same clip,
            # prefer the Chapter announcement so chapter numbering stays contiguous.
            if kind == "part":
                m_ch = _EMBEDDED_CHAPTER_RE.search(rest[:120])
                if m_ch:
                    raw_ch_num = m_ch.group("num").strip()
                    allow_ch_roman = raw_ch_num.isupper() and raw_ch_num.isalpha()
                    ch_num = words_to_int(raw_ch_num, allow_roman=allow_ch_roman)
                    if ch_num is not None and 1 <= ch_num <= 999:
                        part_sub = _extract_subtitle(rest[: m_ch.start()], max_words=6)
                        ch_sub = _extract_subtitle(m_ch.group("rest"), max_words=8)
                        combined = ch_sub or part_sub
                        return Announcement(
                            kind="chapter",
                            number=ch_num,
                            title=combined,
                            raw_text=cleaned,
                        )
            subtitle = _extract_subtitle(rest, max_words=8)
            return Announcement(
                kind=kind,
                number=number,
                title=subtitle,
                raw_text=cleaned,
            )

    m_spec = _SPECIAL_RE.match(cleaned)
    if m_spec:
        kind = m_spec.group("kind").lower()
        subtitle = _extract_subtitle(m_spec.group("rest"), max_words=8)
        return Announcement(
            kind=kind,
            number=None,
            title=subtitle,
            raw_text=cleaned,
        )

    return None


def _clip_cache_key(
    fingerprint: dict[str, object],
    cfg: TranscriberConfig,
) -> str:
    return make_cache_key(
        fingerprint,
        "transcripts",
        {
            "model": cfg.model,
            "language": cfg.language,
            "beam_size": cfg.beam_size,
            "clip_seconds": round(cfg.clip_seconds, 2),
        },
    )


def _run_external_transcriber(
    *,
    src: Path,
    clips: list[tuple[str, float]],
    cfg: TranscriberConfig,
    ffmpeg_bin: str,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, str]:
    """Extract ~15s WAV clips and transcribe them all in a single transcriber CLI run."""
    proj_dir, python_exe = cfg.current_os_paths()
    if proj_dir is None or python_exe is None:
        raise RuntimeError("Transcriber paths are not configured for this OS.")
    if not proj_dir.is_dir():
        raise RuntimeError(f"Transcriber project directory not found: {proj_dir}")
    if not python_exe.is_file():
        raise RuntimeError(f"Transcriber Python executable not found: {python_exe}")

    if progress_cb:
        progress_cb(
            f"Transcribing {len(clips)} clip(s) with {proj_dir.name} ({cfg.model})..."
        )

    results: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="booksplit_tx_") as tmp_dir:
        tmp = Path(tmp_dir)
        clips_dir = tmp / "clips"
        out_dir = tmp / "out"
        log_path = tmp / "transcriber.log"
        clips_dir.mkdir()
        out_dir.mkdir()

        for clip_id, start_s in clips:
            wav_path = clips_dir / f"{clip_id}.wav"
            extract_audio_clip(
                src=src,
                start=start_s,
                duration=cfg.clip_seconds,
                out_wav=wav_path,
                ffmpeg_bin=ffmpeg_bin,
            )

        cmd = [
            str(python_exe),
            "-m",
            "transcriber.cli",
            str(clips_dir),
            "-o",
            str(out_dir),
            "-m",
            cfg.model,
            "-l",
            cfg.language,
            "--beam-size",
            str(cfg.beam_size),
            "--overwrite",
            "--log",
            str(log_path),
        ]
        res = subprocess.run(
            cmd,
            cwd=str(proj_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(f"Transcriber exited with code {res.returncode}: {detail[-400:]}")

        for clip_id, _ in clips:
            txt_path = out_dir / f"{clip_id}.txt"
            if txt_path.is_file():
                text = txt_path.read_text(encoding="utf-8", errors="replace").strip()
                results[clip_id] = re.sub(r"\s+", " ", text)
            else:
                results[clip_id] = ""

    return results


def transcribe_timestamps(
    *,
    src: Path,
    timestamps: list[float],
    cfg: TranscriberConfig,
    ffmpeg_bin: str,
    cache_dir: Path | None = None,
    use_cache: bool = True,
    transcribe_fn: TranscribeFn | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, str]:
    """Transcribe clips at the given timestamps (rounded to 0.1s), reusing cache."""
    fp = file_fingerprint(src)
    key = _clip_cache_key(fp, cfg)
    cached: dict[str, str] = {}
    if use_cache:
        loaded = load_json_cache("transcripts", key, base_dir=cache_dir)
        if isinstance(loaded, dict):
            cached = {str(k): str(v) for k, v in loaded.items()}

    def _ts_id(t: float) -> str:
        return f"t_{round(max(0.0, t) * 10):07d}"

    needed: list[tuple[str, float]] = []
    seen: set[str] = set()
    for t in timestamps:
        cid = _ts_id(t)
        if cid in seen:
            continue
        seen.add(cid)
        if cid not in cached:
            needed.append((cid, max(0.0, t)))

    if needed:
        if transcribe_fn is not None:
            new_tx = transcribe_fn(needed)
        else:
            new_tx = _run_external_transcriber(
                src=src,
                clips=needed,
                cfg=cfg,
                ffmpeg_bin=ffmpeg_bin,
                progress_cb=progress_cb,
            )
        for cid, _ in needed:
            cached[cid] = new_tx.get(cid, "")
        if use_cache:
            save_json_cache("transcripts", key, cached, base_dir=cache_dir)
    elif progress_cb:
        progress_cb(f"Reusing cached transcripts for {len(timestamps)} clip(s).")

    return {_ts_id(t): cached.get(_ts_id(t), "") for t in timestamps}


def _ts_key(t: float) -> str:
    return f"t_{round(max(0.0, t) * 10):07d}"


def is_believable_sequence(
    announcements: list[Announcement | None],
) -> bool:
    """Decide whether parsed announcements form a believable audiobook chapter sequence."""
    found = [a for a in announcements if a is not None]
    if not found:
        return False

    numbered = [a.number for a in found if a.kind in ("chapter", "part") and a.number is not None]
    specials = [a for a in found if a.kind in ("prologue", "epilogue", "introduction", "preface")]

    if len(found) == 1:
        return False

    if len(numbered) >= 2:
        good_steps = 0
        total_steps = len(numbered) - 1
        for prev, curr in zip(numbered, numbered[1:]):
            if 1 <= curr - prev <= 3:
                good_steps += 1
        ratio = good_steps / total_steps
        # Believable if majority of transitions step forward by 1-3, and at least one good step
        if good_steps >= 1 and ratio >= 0.5:
            return True

    # Small book or prologue+chapter+epilogue mix
    if len(specials) >= 1 and len(numbered) >= 1:
        return True
    if len(found) >= 2 and len(found) / max(len(announcements), 1) >= 0.6:
        return True

    return False


def _find_missing_gaps(
    items: list[tuple[float, float, Announcement | None]],
    kind_filter: str = "chapter",
) -> list[tuple[float, float, set[int]]]:
    """Return (start_t, end_t, missing_numbers) for small gaps like Chapter 4 -> 6."""
    numbered_items = [
        (t, a.number)
        for t, _, a in items
        if a is not None and a.kind == kind_filter and a.number is not None
    ]
    gaps: list[tuple[float, float, set[int]]] = []
    for (t1, n1), (t2, n2) in zip(numbered_items, numbered_items[1:]):
        if 1 < n2 - n1 <= 5:
            missing = set(range(n1 + 1, n2))
            gaps.append((t1, t2, missing))
    return gaps


def _build_announced_chapters(
    items: list[tuple[float, float, str, Announcement | None]],
    total_duration: float,
    *,
    lead_in: float = 0.5,
) -> list[Chapter]:
    """Build chapters in announced mode with confidence flags and optional 00 - Opening."""
    # Sort by cut point
    ordered = sorted(items, key=lambda x: x[0])
    # Deduplicate any identical cut timestamps
    deduped: list[tuple[float, float, str, Announcement | None]] = []
    for entry in ordered:
        if deduped and abs(entry[0] - deduped[-1][0]) < 1.0:
            # Prefer the entry with an announcement
            if deduped[-1][3] is None and entry[3] is not None:
                deduped[-1] = entry
            continue
        deduped.append(entry)

    # Determine if there is an intro before Chapter 1 / Prologue (at t > 5s)
    boundaries: list[tuple[float, float, str, Announcement | None, bool]] = []
    start_entry = deduped[0] if deduped and deduped[0][0] < 5.0 else None
    rest = deduped[1:] if start_entry is not None else deduped

    first_break_ann = rest[0][3] if rest else None
    first_break_is_chapter_start = first_break_ann is not None and (
        first_break_ann.kind in ("prologue", "introduction", "preface")
        or (first_break_ann.kind in ("chapter", "part") and first_break_ann.number == 1)
    )

    if start_entry is not None and start_entry[3] is None and first_break_is_chapter_start:
        boundaries.append((0.0, 0.0, start_entry[2], None, True))
    elif start_entry is not None:
        boundaries.append((start_entry[0], start_entry[1], start_entry[2], start_entry[3], False))
    elif first_break_is_chapter_start:
        boundaries.append((0.0, 0.0, "", None, True))
    else:
        boundaries.append((0.0, 0.0, "", None, False))

    for cut_t, sil_dur, heard, ann in rest:
        boundaries.append((cut_t, sil_dur, heard, ann, False))

    chapters: list[Chapter] = []
    last_numbered: dict[str, int] = {}
    seen_numbered: dict[str, set[int]] = {}
    next_fallback_num = 1

    for idx, (start_t, sil_dur, heard, ann, is_opening) in enumerate(boundaries):
        end_t = boundaries[idx + 1][0] if idx + 1 < len(boundaries) else total_duration
        if end_t <= start_t:
            continue

        if is_opening:
            chapters.append(
                Chapter(
                    number=0,
                    start=start_t,
                    end=end_t,
                    title="Opening",
                    confidence="high",
                    reason="intro before Chapter 1",
                    silence_duration=sil_dur,
                    words_heard=heard,
                )
            )
            continue

        reasons: list[str] = []
        if ann is not None:
            title = ann.full_title
            num = next_fallback_num
            next_fallback_num += 1
            if ann.kind in ("chapter", "part") and ann.number is not None:
                prev = last_numbered.get(ann.kind)
                seen = seen_numbered.setdefault(ann.kind, set())
                if ann.number in seen:
                    reasons.append(f"repeated {ann.kind} number ({ann.number})")
                elif prev is not None:
                    if ann.number < prev:
                        reasons.append(f"{ann.kind} number went backwards ({prev} -> {ann.number})")
                    elif ann.number > prev + 1:
                        reasons.append(
                            f"skipped {ann.kind} number ({prev} -> {ann.number})"
                        )
                seen.add(ann.number)
                last_numbered[ann.kind] = ann.number
        else:
            num = next_fallback_num
            next_fallback_num += 1
            title = f"Chapter {num}"
            if idx > 0 or sil_dur > 0:
                reasons.append("no announcement heard after long silence")

        conf = "doubtful" if reasons else "high"
        reason = "; ".join(reasons) if reasons else "announced"
        chapters.append(
            Chapter(
                number=num,
                start=start_t,
                end=end_t,
                title=title,
                confidence=conf,
                reason=reason,
                silence_duration=sil_dur,
                words_heard=heard,
            )
        )

    return chapters


def analyze_with_transcription(
    *,
    src: Path,
    breaks: list[SilenceInterval],
    all_silences: list[SilenceInterval],
    total_duration: float,
    cfg: TranscriberConfig,
    ffmpeg_bin: str,
    lead_in: float = 0.5,
    cutoff_info: CutoffResult | None = None,
    cache_dir: Path | None = None,
    use_cache: bool = True,
    transcribe_fn: TranscribeFn | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[str, list[Chapter], dict[str, str]]:
    """Run batch transcription on break candidates and decide announced vs silence mode.

    Returns (mode, chapters_or_empty_if_silence_mode, words_by_break_timestamp).
    When mode == 'silence', the caller keeps its silence-mode chapters (with words_heard attached).
    """
    # Include t=0.0 (or just after leading silence) to catch Chapter 1 / Prologue at start
    start_clip_t = 0.0
    for s in all_silences:
        if s.start < 1.0:
            start_clip_t = max(start_clip_t, s.end)
            break

    candidates: list[tuple[float, float, float]] = [(0.0, 0.0, start_clip_t)]
    for brk in sorted(breaks, key=lambda s: s.start):
        cut_t = brk.cut_point(lead_in)
        candidates.append((cut_t, brk.duration, cut_t))

    tx_times = [c[2] for c in candidates]
    tx_map = transcribe_timestamps(
        src=src,
        timestamps=tx_times,
        cfg=cfg,
        ffmpeg_bin=ffmpeg_bin,
        cache_dir=cache_dir,
        use_cache=use_cache,
        transcribe_fn=transcribe_fn,
        progress_cb=progress_cb,
    )

    items: list[tuple[float, float, str, Announcement | None]] = []
    words_by_cut: dict[str, str] = {}
    for cut_t, sil_dur, clip_t in candidates:
        heard = tx_map.get(_ts_key(clip_t), "")
        ann = parse_announcement(heard)
        items.append((cut_t, sil_dur, heard, ann))
        words_by_cut[_ts_key(cut_t)] = heard

    if not is_believable_sequence([x[3] for x in items]):
        return "silence", [], words_by_cut

    # In announced mode, recover breaks where Whisper dropped the word "Chapter"
    # and emitted only a bare leading number like "5. Title..."
    known_nums = {
        x[3].number
        for x in items
        if x[3] is not None and x[3].kind == "chapter" and x[3].number is not None
    }
    if known_nums:
        max_reasonable = max(known_nums) + 5
        for idx, (cut_t, sil_dur, heard, ann) in enumerate(items):
            if ann is not None or not heard or (idx == 0 and cut_t < 5.0):
                continue
            m_bare = _BARE_NUM_RE.match(heard.strip())
            if m_bare:
                num = int(m_bare.group("num"))
                if 1 <= num <= max_reasonable and num not in known_nums:
                    subtitle = _extract_subtitle(m_bare.group("rest"), max_words=8)
                    items[idx] = (
                        cut_t,
                        sil_dur,
                        heard,
                        Announcement(
                            kind="chapter",
                            number=num,
                            title=subtitle,
                            raw_text=heard,
                        ),
                    )
                    known_nums.add(num)

    # Backfill missing chapter/part numbers by checking shorter silences between them
    existing_cuts = {round(x[0], 1) for x in items}
    for kind in ("chapter", "part"):
        gaps = _find_missing_gaps([(x[0], x[1], x[3]) for x in items], kind_filter=kind)
        if not gaps:
            continue
        backfill_cands: list[SilenceInterval] = []
        for t1, t2, missing in gaps:
            in_gap = [
                s
                for s in all_silences
                if t1 + 15.0 < s.end < t2 - 15.0
                and round(s.cut_point(lead_in), 1) not in existing_cuts
            ]
            # Check up to 4 * missing_count longest shorter silences in this gap
            in_gap.sort(key=lambda s: -s.duration)
            limit = min(16, max(4, len(missing) * 4))
            backfill_cands.extend(in_gap[:limit])

        if backfill_cands:
            if progress_cb:
                progress_cb(
                    f"Checking {len(backfill_cands)} shorter silence(s) for missing {kind} number(s)..."
                )
            bf_times = [s.cut_point(lead_in) for s in backfill_cands]
            bf_tx = transcribe_timestamps(
                src=src,
                timestamps=bf_times,
                cfg=cfg,
                ffmpeg_bin=ffmpeg_bin,
                cache_dir=cache_dir,
                use_cache=use_cache,
                transcribe_fn=transcribe_fn,
                progress_cb=progress_cb,
            )
            wanted_by_gap = [(t1, t2, set(missing)) for t1, t2, missing in gaps]
            for s in backfill_cands:
                cut_t = s.cut_point(lead_in)
                heard = bf_tx.get(_ts_key(cut_t), "")
                ann = parse_announcement(heard)
                if ann is not None and ann.kind == kind and ann.number is not None:
                    for t1, t2, missing_set in wanted_by_gap:
                        if t1 < cut_t < t2 and ann.number in missing_set:
                            items.append((cut_t, s.duration, heard, ann))
                            missing_set.discard(ann.number)
                            existing_cuts.add(round(cut_t, 1))
                            words_by_cut[_ts_key(cut_t)] = heard
                            if progress_cb:
                                progress_cb(
                                    f"  Found missing {ann.label} at {cut_t / 60:.1f}m "
                                    f"(silence {s.duration:.2f}s)!"
                                )
                            break

    chapters = _build_announced_chapters(items, total_duration, lead_in=lead_in)
    return "announced", chapters, words_by_cut
