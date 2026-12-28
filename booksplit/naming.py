"""Windows-safe filename cleaning, timestamps, and English number-word parsing."""

from __future__ import annotations

import re

_WINDOWS_RESERVED: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

_UNITS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_ORDINALS: dict[str, int] = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "sixteenth": 16,
    "seventeenth": 17,
    "eighteenth": 18,
    "nineteenth": 19,
    "twentieth": 20,
    "thirtieth": 30,
    "fortieth": 40,
    "fiftieth": 50,
    "sixtieth": 60,
    "seventieth": 70,
    "eightieth": 80,
    "ninetieth": 90,
}

_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_ROMAN_VALUES: dict[str, int] = {
    "I": 1,
    "V": 5,
    "X": 10,
    "L": 50,
    "C": 100,
    "D": 500,
    "M": 1000,
}

_ROMAN_RE = re.compile(r"^[IVXLCDM]+$")


def sanitize_filename(name: str, max_length: int = 160) -> str:
    """Clean a filename stem so it is valid on Windows and Linux."""
    s = name.replace(":", " - ")
    # Replace control chars and Windows forbidden characters <>:"/\|?*
    s = re.sub(r'[\x00-\x1f<>:"/\\|?*]', " ", s)
    # Collapse repeated whitespace and trim edges / trailing dots
    s = re.sub(r"\s+", " ", s).strip()
    s = s.rstrip(". ").lstrip()

    # Collapse ugly repeated dash spacing like " -  - "
    s = re.sub(r"(?:\s*-\s*){2,}", " - ", s).strip(" -.")

    if not s:
        s = "untitled"

    if len(s) > max_length:
        s = s[:max_length].rstrip(". ")
        if not s:
            s = "untitled"

    # Guard Windows reserved device names (with or without dot suffix)
    base_check = s.split(".", 1)[0].strip().upper()
    if base_check in _WINDOWS_RESERVED:
        s = f"_{s}"

    return s


def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm."""
    total_ms = max(0, round(seconds * 1000))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    sec = total_s % 60
    total_m = total_s // 60
    minute = total_m % 60
    hour = total_m // 60
    return f"{hour:02d}:{minute:02d}:{sec:02d}.{ms:03d}"


def format_short_time(seconds: float) -> str:
    """Format seconds as HH:MM:SS (or MM:SS if under an hour)."""
    total_s = max(0, round(seconds))
    sec = total_s % 60
    total_m = total_s // 60
    minute = total_m % 60
    hour = total_m // 60
    if hour > 0:
        return f"{hour:02d}:{minute:02d}:{sec:02d}"
    return f"{minute:02d}:{sec:02d}"


def parse_timestamp(value: str | float | int) -> float:
    """Parse raw seconds or HH:MM:SS[.mmm] / MM:SS[.mmm] into float seconds."""
    if isinstance(value, (int, float)):
        return float(value)
    text = value.strip()
    if not text:
        raise ValueError("Empty timestamp")
    if ":" not in text:
        return float(text)
    parts = text.split(":")
    if len(parts) == 2:
        m, s = parts
        return int(m) * 60 + float(s)
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    raise ValueError(f"Invalid timestamp: {value!r}")


def parse_roman_numeral(token: str) -> int | None:
    """Parse a valid uppercase Roman numeral (1..3999) into an integer."""
    t = token.strip().upper()
    if not t or not _ROMAN_RE.match(t):
        return None
    total = 0
    prev = 0
    for ch in reversed(t):
        val = _ROMAN_VALUES[ch]
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    # Reject malformed numerals like "IIII" or "VV" by round-tripping
    if total <= 0 or total > 3999:
        return None
    if _int_to_roman(total) != t:
        return None
    return total


def _int_to_roman(num: int) -> str:
    pairs = (
        (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
        (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
        (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
    )
    out: list[str] = []
    n = num
    for val, sym in pairs:
        while n >= val:
            out.append(sym)
            n -= val
    return "".join(out)


def words_to_int(text: str, allow_roman: bool = False) -> int | None:
    """Parse English number words, ordinals, digits, or optional Roman numerals.

    Examples:
        "5" -> 5
        "twenty-one" -> 21
        "one hundred and four" -> 104
        "Twenty-First" -> 21
        "IV" (allow_roman=True) -> 4
    """
    cleaned = text.strip()
    if not cleaned:
        return None

    # Plain digits or ordinal digits like "21st", "3rd"
    m_digit = re.fullmatch(r"(\d+)(?:st|nd|rd|th)?", cleaned, flags=re.IGNORECASE)
    if m_digit:
        return int(m_digit.group(1))

    if allow_roman and cleaned.isupper():
        roman = parse_roman_numeral(cleaned)
        if roman is not None:
            return roman

    tokens = [t for t in re.split(r"[\s\-]+", cleaned.lower()) if t and t != "and"]
    if not tokens:
        return None

    total = 0
    current = 0
    saw_number = False

    for tok in tokens:
        if tok in _UNITS:
            current += _UNITS[tok]
            saw_number = True
        elif tok in _ORDINALS:
            current += _ORDINALS[tok]
            saw_number = True
        elif tok in _TENS:
            current += _TENS[tok]
            saw_number = True
        elif tok == "hundred":
            if current == 0:
                current = 1
            current *= 100
            saw_number = True
        elif tok == "thousand":
            if current == 0:
                current = 1
            total += current * 1000
            current = 0
            saw_number = True
        else:
            return None

    if not saw_number:
        return None
    return total + current


def format_chapter_filename(number: int, title: str, ext: str, total_parts: int) -> str:
    """Build a Windows-safe chapter filename like '03 - Chapter 3 - Title.mp3'."""
    width = max(2, len(str(max(total_parts, number))))
    norm_ext = ext if ext.startswith(".") else f".{ext}"
    clean_title = sanitize_filename(title, max_length=140)
    prefix = f"{number:0{width}d} - "
    max_stem = 180
    if len(prefix) + len(clean_title) > max_stem:
        clean_title = sanitize_filename(clean_title[: max_stem - len(prefix)])
    return f"{prefix}{clean_title}{norm_ext.lower()}"


def output_extension_for(input_ext: str) -> str:
    """M4B input outputs M4A; MP3 stays MP3; M4A stays M4A."""
    lower = input_ext.lower()
    if lower == ".m4b":
        return ".m4a"
    return lower
