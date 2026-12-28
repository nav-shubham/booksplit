"""Lightweight JSON caching keyed by file fingerprint and settings."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

_SAMPLE_BYTES = 1024 * 1024  # 1 MiB head + 1 MiB tail


def get_cache_dir() -> Path:
    """Return the per-OS cache directory for booksplit."""
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local) if local else Path.home() / "AppData" / "Local"
        return base / "booksplit" / "cache"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "booksplit"


def file_fingerprint(path: Path) -> dict[str, Any]:
    """Compute a fast content fingerprint without loading the whole file."""
    stat = path.stat()
    size = stat.st_size
    h = hashlib.sha256()
    with path.open("rb") as fh:
        h.update(fh.read(_SAMPLE_BYTES))
        if size > _SAMPLE_BYTES * 2:
            fh.seek(max(0, size - _SAMPLE_BYTES))
            h.update(fh.read(_SAMPLE_BYTES))
    return {
        "name": path.name,
        "size": size,
        "mtime_ns": stat.st_mtime_ns,
        "sample_sha256": h.hexdigest(),
    }


def make_cache_key(
    fingerprint: dict[str, Any],
    namespace: str,
    settings: dict[str, Any],
) -> str:
    payload = json.dumps(
        {"ns": namespace, "file": fingerprint, "settings": settings},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


def cache_path(namespace: str, key: str, base_dir: Path | None = None) -> Path:
    root = base_dir if base_dir is not None else get_cache_dir()
    return root / namespace / f"{key}.json"


def load_json_cache(namespace: str, key: str, base_dir: Path | None = None) -> Any | None:
    path = cache_path(namespace, key, base_dir=base_dir)
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def save_json_cache(
    namespace: str,
    key: str,
    data: Any,
    base_dir: Path | None = None,
) -> Path:
    path = cache_path(namespace, key, base_dir=base_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f"{key}_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path
