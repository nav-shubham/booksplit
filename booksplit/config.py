"""TOML configuration loading with separate Windows/Linux transcriber paths."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
import tomllib

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".mp3", ".m4b", ".m4a"})


@dataclass(frozen=True)
class SilenceConfig:
    noise_db: float = -35.0
    min_silence: float = 0.7
    min_chapter_seconds: float = 180.0
    lead_in_seconds: float = 0.5
    cutoff_margin_ratio: float = 0.20


@dataclass(frozen=True)
class OutputConfig:
    folder_suffix: str = " - chapters"
    csv_name: str = "chapters.csv"


@dataclass(frozen=True)
class TranscriberOSConfig:
    project_dir: str = ""
    python: str = ""


@dataclass(frozen=True)
class TranscriberConfig:
    enabled: bool = True
    model: str = "base.en"
    language: str = "en"
    beam_size: int = 1
    clip_seconds: float = 15.0
    linux: TranscriberOSConfig = field(
        default_factory=lambda: TranscriberOSConfig(
            project_dir="/mnt/d/PythonTools/transcriber",
            python="~/.local/share/pytool/venvs/transcriber/bin/python",
        )
    )
    windows: TranscriberOSConfig = field(
        default_factory=lambda: TranscriberOSConfig(
            project_dir=r"D:\PythonTools\transcriber",
            python=r"D:\PythonTools\transcriber\.venv\Scripts\python.exe",
        )
    )

    def current_os_paths(self, platform: str | None = None) -> tuple[Path | None, Path | None]:
        """Return (project_dir, python_executable) for the target OS."""
        plat = platform or sys.platform
        cfg = self.windows if plat == "win32" else self.linux
        proj = Path(os.path.expandvars(cfg.project_dir)).expanduser() if cfg.project_dir else None
        py = Path(os.path.expandvars(cfg.python)).expanduser() if cfg.python else None
        return proj, py


@dataclass(frozen=True)
class AppConfig:
    silence: SilenceConfig = field(default_factory=SilenceConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    transcriber: TranscriberConfig = field(default_factory=TranscriberConfig)
    source_path: Path | None = None


def user_config_path() -> Path:
    """Return the default per-user TOML config location for the current OS."""
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
        return base / "booksplit" / "config.toml"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "booksplit" / "config.toml"


def _default_config_candidates() -> list[Path]:
    project_root = Path(__file__).resolve().parent.parent
    return [
        Path.cwd() / "booksplit.toml",
        project_root / "booksplit.toml",
        user_config_path(),
    ]


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load TOML config if present, falling back to sensible defaults."""
    chosen: Path | None = None
    if config_path is not None:
        if not config_path.is_file():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        chosen = config_path
    else:
        for candidate in _default_config_candidates():
            if candidate.is_file():
                chosen = candidate
                break

    if chosen is None:
        return AppConfig()

    with chosen.open("rb") as fh:
        raw = tomllib.load(fh)

    s_raw = raw.get("silence", {})
    o_raw = raw.get("output", {})
    t_raw = raw.get("transcriber", {})

    default_t = TranscriberConfig()
    tl_raw = t_raw.get("linux", {})
    tw_raw = t_raw.get("windows", {})

    silence = SilenceConfig(
        noise_db=float(s_raw.get("noise_db", SilenceConfig.noise_db)),
        min_silence=float(s_raw.get("min_silence", SilenceConfig.min_silence)),
        min_chapter_seconds=float(
            s_raw.get("min_chapter_seconds", SilenceConfig.min_chapter_seconds)
        ),
        lead_in_seconds=float(s_raw.get("lead_in_seconds", SilenceConfig.lead_in_seconds)),
        cutoff_margin_ratio=float(
            s_raw.get("cutoff_margin_ratio", SilenceConfig.cutoff_margin_ratio)
        ),
    )
    output = OutputConfig(
        folder_suffix=str(o_raw.get("folder_suffix", OutputConfig.folder_suffix)),
        csv_name=str(o_raw.get("csv_name", OutputConfig.csv_name)),
    )
    transcriber = TranscriberConfig(
        enabled=bool(t_raw.get("enabled", default_t.enabled)),
        model=str(t_raw.get("model", default_t.model)),
        language=str(t_raw.get("language", default_t.language)),
        beam_size=int(t_raw.get("beam_size", default_t.beam_size)),
        clip_seconds=float(t_raw.get("clip_seconds", default_t.clip_seconds)),
        linux=TranscriberOSConfig(
            project_dir=str(tl_raw.get("project_dir", default_t.linux.project_dir)),
            python=str(tl_raw.get("python", default_t.linux.python)),
        ),
        windows=TranscriberOSConfig(
            project_dir=str(tw_raw.get("project_dir", default_t.windows.project_dir)),
            python=str(tw_raw.get("python", default_t.windows.python)),
        ),
    )
    return AppConfig(
        silence=silence,
        output=output,
        transcriber=transcriber,
        source_path=chosen,
    )
