"""ffmpeg silencedetect runner, caching, auto-adjustment, and adaptive cutoff."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import statistics
import subprocess
from typing import Callable

from booksplit.cache import file_fingerprint, load_json_cache, make_cache_key, save_json_cache

_START_RE = re.compile(r"silence_start:\s*(-?\d+(?:\.\d+)?)")
_END_RE = re.compile(r"silence_end:\s*(-?\d+(?:\.\d+)?)")
_DUR_RE = re.compile(r"silence_duration:\s*(-?\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class SilenceInterval:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def cut_point(self, lead_in: float = 0.5) -> float:
        """Cut lead_in seconds before speech resumes, clamped within the silence."""
        return max(self.start, self.end - lead_in)


@dataclass(frozen=True)
class SilenceDetectionResult:
    silences: list[SilenceInterval]
    noise_db: float
    min_silence: float
    attempts: int
    from_cache: bool = False


@dataclass(frozen=True)
class CutoffResult:
    cutoff: float
    method: str
    median: float
    mad: float
    gap_ratio: float = 1.0


def parse_silencedetect_lines(
    lines: list[str] | tuple[str, ...],
    total_duration: float = 0.0,
) -> list[SilenceInterval]:
    """Parse ffmpeg silencedetect stderr lines into SilenceInterval objects."""
    intervals: list[SilenceInterval] = []
    pending_start: float | None = None

    for line in lines:
        m_start = _START_RE.search(line)
        if m_start:
            pending_start = max(0.0, float(m_start.group(1)))
            continue

        m_end = _END_RE.search(line)
        if m_end:
            end = max(0.0, float(m_end.group(1)))
            m_dur = _DUR_RE.search(line)
            if pending_start is not None:
                start = pending_start
            elif m_dur:
                start = max(0.0, end - float(m_dur.group(1)))
            else:
                start = end
            if end > start:
                intervals.append(SilenceInterval(start=start, end=end))
            pending_start = None

    if pending_start is not None and total_duration > pending_start:
        intervals.append(SilenceInterval(start=pending_start, end=total_duration))

    return intervals


def _run_silencedetect_once(
    ffmpeg_bin: str,
    src: Path,
    noise_db: float,
    min_silence: float,
    total_duration: float,
    progress_cb: Callable[[str], None] | None = None,
) -> list[SilenceInterval]:
    """Run ffmpeg silencedetect streaming stderr line-by-line (constant memory)."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostats",
        "-i",
        str(src),
        "-vn",
        "-af",
        f"silencedetect=noise={noise_db:g}dB:d={min_silence:g}",
        "-f",
        "null",
        "-",
    ]
    if progress_cb:
        progress_cb(f"Scanning silences at {noise_db:g} dB, min {min_silence:g}s...")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stderr is not None
    lines: list[str] = []
    err_tail: list[str] = []
    for line in proc.stderr:
        if "silence_start:" in line or "silence_end:" in line:
            lines.append(line)
        else:
            err_tail.append(line)
            if len(err_tail) > 20:
                err_tail.pop(0)
    ret = proc.wait()
    if ret != 0:
        detail = "".join(err_tail).strip() or f"exit code {ret}"
        raise RuntimeError(f"ffmpeg silencedetect failed: {detail}")

    return parse_silencedetect_lines(lines, total_duration=total_duration)


def _density_bounds(total_duration: float) -> tuple[int, int]:
    """Return (min_expected, max_expected) silence counts for auto-adjusting noise."""
    if total_duration < 300.0:
        return (1, 1000)
    hours = max(total_duration / 3600.0, 0.25)
    low = max(4, int(hours * 10))
    high = max(600, int(hours * 3500))
    return (low, high)


def detect_silences(
    *,
    ffmpeg_bin: str,
    src: Path,
    total_duration: float,
    noise_db: float = -35.0,
    min_silence: float = 0.7,
    cache_dir: Path | None = None,
    use_cache: bool = True,
    progress_cb: Callable[[str], None] | None = None,
) -> SilenceDetectionResult:
    """Detect silences with caching and automatic noise-threshold retry."""
    fp = file_fingerprint(src)
    settings = {"noise_db": round(noise_db, 2), "min_silence": round(min_silence, 3)}
    key = make_cache_key(fp, "silence", settings)

    if use_cache:
        cached = load_json_cache("silence", key, base_dir=cache_dir)
        if isinstance(cached, dict) and "silences" in cached:
            silences = [
                SilenceInterval(start=float(item[0]), end=float(item[1]))
                for item in cached["silences"]
            ]
            return SilenceDetectionResult(
                silences=silences,
                noise_db=float(cached.get("noise_db", noise_db)),
                min_silence=float(cached.get("min_silence", min_silence)),
                attempts=int(cached.get("attempts", 1)),
                from_cache=True,
            )

    low, high = _density_bounds(total_duration)
    target_mid = math.sqrt(max(low, 1) * max(high, 1))

    attempts = 0
    best_noise = noise_db
    best_silences: list[SilenceInterval] = []
    best_score = float("inf")

    def _try(db: float) -> list[SilenceInterval]:
        nonlocal attempts, best_noise, best_silences, best_score
        attempts += 1
        found = _run_silencedetect_once(
            ffmpeg_bin, src, db, min_silence, total_duration, progress_cb=progress_cb
        )
        n = len(found)
        if low <= n <= high:
            score = 0.0
        elif n == 0:
            score = 1e6
        else:
            score = abs(math.log(max(n, 1) / target_mid))
        if score < best_score:
            best_score = score
            best_noise = db
            best_silences = found
        return found

    current = _try(noise_db)
    n = len(current)
    if n < low:
        for step in (5.0, 10.0, 15.0, 20.0):
            cand_db = noise_db + step
            if cand_db > -15.0:
                break
            if progress_cb:
                progress_cb(
                    f"Only {n} silence(s) at {best_noise:g} dB; retrying at {cand_db:g} dB..."
                )
            current = _try(cand_db)
            n = len(current)
            if n >= low:
                break
    elif n > high:
        for step in (5.0, 10.0, 15.0, 20.0, 25.0):
            cand_db = noise_db - step
            if cand_db < -60.0:
                break
            if progress_cb:
                progress_cb(
                    f"Too many silences ({n}) at {best_noise:g} dB; retrying at {cand_db:g} dB..."
                )
            current = _try(cand_db)
            n = len(current)
            if n <= high:
                break

    save_json_cache(
        "silence",
        key,
        {
            "noise_db": best_noise,
            "min_silence": min_silence,
            "attempts": attempts,
            "total_duration": total_duration,
            "silences": [[round(s.start, 4), round(s.end, 4)] for s in best_silences],
        },
        base_dir=cache_dir,
    )
    return SilenceDetectionResult(
        silences=best_silences,
        noise_db=best_noise,
        min_silence=min_silence,
        attempts=attempts,
        from_cache=False,
    )


def interior_silences(
    silences: list[SilenceInterval],
    total_duration: float,
    edge_margin: float = 1.0,
) -> list[SilenceInterval]:
    """Exclude leading/trailing book-edge silences."""
    return [
        s
        for s in silences
        if s.start >= edge_margin and s.end <= total_duration - edge_margin
    ]


def compute_cutoff(
    silences: list[SilenceInterval],
    total_duration: float,
    min_chapter_seconds: float = 180.0,
) -> CutoffResult:
    """Derive a chapter-break silence cutoff from this book's own pause distribution."""
    candidates = interior_silences(silences, total_duration)
    if not candidates:
        return CutoffResult(cutoff=2.5, method="fallback_empty", median=0.0, mad=0.0)

    durs = sorted(s.duration for s in candidates)
    med = float(statistics.median(durs))
    abs_devs = [abs(d - med) for d in durs]
    mad = float(statistics.median(abs_devs))
    sigma = 1.4826 * mad

    # Robust floor relative to the book's typical pause length
    robust_floor = max(med + 3.0 * sigma, med * 2.0)

    # For very small sample sizes (e.g., unit test fixtures with few pauses)
    if len(durs) < 40:
        if len(durs) <= 2:
            # With only 1-2 silences total, use a sensible absolute floor
            return CutoffResult(cutoff=2.0, method="small_sample", median=med, mad=mad)
        best_ratio = 1.0
        best_cut = robust_floor
        for i in range(len(durs) - 1):
            a, b = durs[i], durs[i + 1]
            if a <= 0 or b < 1.5:
                continue
            ratio = b / a
            if ratio > best_ratio and ratio >= 1.35:
                best_ratio = ratio
                best_cut = math.sqrt(a * b)
        if best_ratio >= 1.35:
            return CutoffResult(
                cutoff=best_cut,
                method="gap",
                median=med,
                mad=mad,
                gap_ratio=best_ratio,
            )
        return CutoffResult(cutoff=robust_floor, method="robust_mad", median=med, mad=mad)

    # Real audiobook distribution: look for a clear multiplicative gap in the upper tail
    # that yields a plausible number of chapter breaks.
    hours = max(total_duration / 3600.0, 0.25)
    min_above = max(2, int(hours * 0.25))
    max_above = max(40, int(hours * 16.0))
    search_floor = max(med * 1.5, 1.5)

    best_score = 0.0
    best_cut = 0.0
    best_ratio = 1.0

    for i in range(len(durs) - 1):
        a, b = durs[i], durs[i + 1]
        if a < search_floor:
            continue
        above = len(durs) - (i + 1)
        if above < min_above or above > max_above:
            continue
        ratio = b / a
        if ratio < 1.18:
            continue
        # Lightly favor reasonable chapter counts (~1-4 breaks/hour) while still
        # letting strong silence gaps dominate.
        expected_breaks = max(3.0, hours * 2.2)
        density_penalty = 1.0 + 0.12 * abs(math.log(max(above, 1) / expected_breaks))
        score = math.log(ratio) / density_penalty
        if score > best_score:
            best_score = score
            best_cut = math.sqrt(a * b)
            best_ratio = ratio

    # Prefer the gap cutoff if it's cleanly separated and above the median floor;
    # otherwise fall back to the robust MAD-based threshold.
    if best_cut > 0.0 and best_cut >= med * 1.8:
        # Also sanity check: ensure robust_floor wouldn't wildly disagree with a weak gap
        if best_ratio >= 1.25 or best_cut >= robust_floor * 0.85:
            return CutoffResult(
                cutoff=best_cut,
                method="gap",
                median=med,
                mad=mad,
                gap_ratio=best_ratio,
            )

    return CutoffResult(cutoff=robust_floor, method="robust_mad", median=med, mad=mad)


def _filter_by_spacing(
    candidates: list[SilenceInterval],
    total_duration: float,
    min_chapter_seconds: float,
    lead_in: float = 0.5,
    max_breaks: int | None = None,
) -> list[SilenceInterval]:
    """Greedy pick longest silences while enforcing spacing between cuts and edges."""
    by_strength = sorted(candidates, key=lambda s: (-s.duration, s.start))
    chosen: list[SilenceInterval] = []
    chosen_cuts: list[float] = []

    for cand in by_strength:
        cut = cand.cut_point(lead_in)
        if cut < min_chapter_seconds or total_duration - cut < min_chapter_seconds:
            continue
        if any(abs(cut - c) < min_chapter_seconds for c in chosen_cuts):
            continue
        chosen.append(cand)
        chosen_cuts.append(cut)
        if max_breaks is not None and len(chosen) >= max_breaks:
            break

    chosen.sort(key=lambda s: s.start)
    return chosen


def select_breaks(
    silences: list[SilenceInterval],
    total_duration: float,
    *,
    min_chapter_seconds: float = 180.0,
    lead_in: float = 0.5,
    expected_parts: int | None = None,
) -> tuple[list[SilenceInterval], CutoffResult, float | None]:
    """Select chapter-break silences.

    Returns (selected_breaks, cutoff_info, next_best_dropped_duration).
    """
    candidates = interior_silences(silences, total_duration)
    cutoff_info = compute_cutoff(silences, total_duration, min_chapter_seconds)

    if expected_parts is not None:
        need = max(0, expected_parts - 1)
        if need == 0:
            return [], cutoff_info, None

        spacing = min_chapter_seconds
        selected = _filter_by_spacing(
            candidates, total_duration, spacing, lead_in=lead_in, max_breaks=need
        )
        while len(selected) < need and spacing > 5.0:
            spacing *= 0.5
            selected = _filter_by_spacing(
                candidates, total_duration, spacing, lead_in=lead_in, max_breaks=need
            )
        if len(selected) < need:
            selected = sorted(
                sorted(candidates, key=lambda s: (-s.duration, s.start))[:need],
                key=lambda s: s.start,
            )

        selected_ids = {(s.start, s.end) for s in selected}
        remaining = [s.duration for s in candidates if (s.start, s.end) not in selected_ids]
        next_best = max(remaining) if remaining else None
        effective_cutoff = selected[-1].duration if selected else cutoff_info.cutoff
        if selected:
            effective_cutoff = min(s.duration for s in selected)
        return (
            selected,
            CutoffResult(
                cutoff=effective_cutoff,
                method="expected",
                median=cutoff_info.median,
                mad=cutoff_info.mad,
                gap_ratio=cutoff_info.gap_ratio,
            ),
            next_best,
        )

    above = [s for s in candidates if s.duration >= cutoff_info.cutoff]
    selected = _filter_by_spacing(
        above, total_duration, min_chapter_seconds, lead_in=lead_in
    )
    below = [s.duration for s in candidates if s.duration < cutoff_info.cutoff]
    next_best = max(below) if below else None
    return selected, cutoff_info, next_best
