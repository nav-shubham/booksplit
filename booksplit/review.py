"""Interactive terminal review for doubtful chapter breaks."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from booksplit.chapters import Chapter, merge_dropped_breaks
from booksplit.media import play_preview
from booksplit.naming import format_short_time


def review_chapters(
    chapters: list[Chapter],
    src: Path,
    *,
    auto_accept: bool = False,
    input_fn: Callable[[str], str] = input,
    play_fn: Callable[[Path, float, float], bool] = play_preview,
) -> list[Chapter] | None:
    """Interactively review doubtful chapters.

    Returns updated chapter list, or None if the user aborts.
    """
    doubtful_indices = [
        i for i, ch in enumerate(chapters) if ch.confidence == "doubtful"
    ]
    if not doubtful_indices or auto_accept:
        return chapters

    print(
        f"\n{len(doubtful_indices)} doubtful break(s) to review "
        "(keys: [k]eep, [d]rop, [p]lay 10s, [e]dit title, [a]ccept all remaining, [q]uit):"
    )
    accept_remaining = False
    for pos, idx in enumerate(doubtful_indices, 1):
        ch = chapters[idx]
        if accept_remaining:
            continue

        print(f"\n[{pos}/{len(doubtful_indices)}] #{ch.number:02d} {ch.title}")
        print(
            f"  Time: {format_short_time(ch.start)} -> {format_short_time(ch.end)} "
            f"({ch.duration / 60:.1f} min)"
        )
        if ch.silence_duration > 0:
            print(f"  Silence before break: {ch.silence_duration:.2f}s")
        if ch.words_heard:
            print(f'  Words heard: "{ch.words_heard}"')
        if ch.reason:
            print(f"  Why doubtful: {ch.reason}")

        can_drop = idx > 0
        prompt_opts = "[k]eep" + (" / [d]rop" if can_drop else "") + " / [p]lay / [e]dit / [a]ccept all / [q]uit > "

        while True:
            try:
                raw = input_fn(prompt_opts).strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\nAborted.")
                return None

            choice = raw[:1] if raw else "k"
            if choice == "k":
                ch.break_action = "keep"
                ch.confidence = "reviewed"
                break
            if choice == "d":
                if not can_drop:
                    print("Cannot drop the very start of the audiobook.")
                    continue
                ch.break_action = "drop"
                print("  Marked to drop (merge with previous chapter).")
                break
            if choice == "p":
                play_fn(src, ch.start, 10.0)
                continue
            if choice == "e":
                new_title = input_fn(f"  New title [{ch.title}]: ").strip()
                if new_title:
                    ch.title = new_title
                    print(f"  Updated title: {ch.title}")
                continue
            if choice == "a":
                accept_remaining = True
                print("  Accepting all remaining suggestions.")
                break
            if choice == "q":
                print("Aborted without splitting.")
                return None
            print("  Unrecognized key. Use k, d, p, e, a, or q.")

    return merge_dropped_breaks(chapters, renumber=True)
