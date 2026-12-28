# booksplit

Split a full audiobook (`.mp3`, `.m4b`, `.m4a`) into one lossless file per chapter.

- Uses **embedded chapters** when available (`ffprobe -show_chapters`).
- Otherwise runs **`ffmpeg` `silencedetect`**, caches results, auto-adjusts the noise level if needed, and checks any matching **sidecar `.vtt` / `.srt` subtitles** for sequential `"Chapter N"` / `"Part N"` / `"Prologue"` / `"Epilogue"` announcements (snapping each break to real audio silence).
- When no usable subtitle sequence exists, derives a silence cutoff from each book's own pause distribution and optionally transcribes ~15 s clips after each candidate break in **one batched run** using the local `transcriber` (`faster-whisper`) project.
- Falls back cleanly to silence-only mode if announcements aren't a believable sequence or if the transcriber is missing/fails.
- Cuts with **stream copy** (no re-encoding), keeps author/album/cover art, clears embedded chapters (`-map_chapters -1`), outputs `.m4a` for `.m4b` input, and writes Windows-safe filenames on both OSes.
- Never loads the whole book into memory.

## Requirements

- Python `>= 3.11` with `uv` (`uvl` on Linux)
- `ffmpeg` and `ffprobe` on `PATH`
- Optional: `ffplay` (for the `[p]` 10-second preview key during review)
- Optional: local `transcriber` project (`faster-whisper`) for announcement detection

### Installing `ffmpeg`

**Linux**
```bash
sudo apt update && sudo apt install ffmpeg   # Debian / Ubuntu
sudo dnf install ffmpeg                      # Fedora
sudo pacman -S ffmpeg                        # Arch
```

**Windows**
```powershell
winget install Gyan.FFmpeg
# or: choco install ffmpeg / scoop install ffmpeg
```
Reopen your terminal after installing so `PATH` refreshes.

## Setup (Dual-Boot Safe)

Shared code lives in `D:\PythonTools\booksplit` (Windows) / `/mnt/d/PythonTools/booksplit` (Linux). Each OS keeps its own virtual environment — never delete or share the other OS's venv.

**Linux**
```bash
cd /mnt/d/PythonTools/booksplit
pytool add booksplit /mnt/d/PythonTools/booksplit --entry "-m booksplit.cli"
pytool env booksplit        # creates ~/.local/share/pytool/venvs/booksplit (uses uv)
# or directly with uvl:
UV_PROJECT_ENVIRONMENT="$HOME/.local/share/pytool/venvs/booksplit" uvl sync
```

**Windows**
```powershell
cd D:\PythonTools\booksplit
pytool env booksplit        # creates .venv inside project dir
pytool install booksplit    # regenerates Windows .cmd shim
```

## Configuration

Copy `config.example.toml` to:
- **Linux:** `~/.config/booksplit/config.toml`
- **Windows:** `%APPDATA%\booksplit\config.toml`

(Or put `booksplit.toml` in the project directory, or pass `--config <path>`.)

Windows and Linux transcriber paths are configured separately under `[transcriber.windows]` and `[transcriber.linux]`.

## Usage

```bash
# Automatic split (prompts only for doubtful breaks)
booksplit "My Book.m4a"

# Dry run: write chapters.csv only
booksplit "My Book.m4a" --dry-run

# Re-split after editing chapters.csv
booksplit "My Book.m4a" --from-csv "My Book - chapters/chapters.csv" --force

# Common options
booksplit "My Book.mp3" --yes                 # accept all suggestions without asking
booksplit "My Book.mp3" --no-transcribe       # silence-only mode
booksplit "My Book.mp3" --no-subtitles        # skip sidecar .vtt/.srt detection
booksplit "My Book.mp3" --ignore-embedded     # ignore embedded chapter markers
booksplit "My Book.mp3" --expected 17         # pick the 16 strongest breaks
booksplit "My Book.mp3" --min-chapter 3m      # minimum chapter length (default: 180s)
booksplit "My Book.mp3" --noise-db -38 --min-silence 0.8
booksplit "My Book.mp3" --force               # overwrite existing chapter files
booksplit "My Book.mp3" --no-cache            # ignore cached silences and transcripts
```

### Output

A folder `<book name> - chapters` is created beside the source file containing:
- Chapter files (`00 - Opening.m4a`, `01 - Chapter 1 - Title.m4a`, ...)
- `chapters.csv` (`number,start,end,title,confidence,reason`)

### Interactive Review Keys

Only doubtful breaks are shown (timestamp, silence length, words heard):
- `k` — keep break
- `d` — drop break (merge with previous chapter)
- `p` — play 10 s preview (`ffplay`)
- `e` — edit chapter title
- `a` — accept all remaining suggestions
- `q` — abort without splitting

## Tests

```bash
# Linux
~/.local/share/pytool/venvs/booksplit/bin/pytest

# Windows
.\.venv\Scripts\pytest
```

Tests generate tone/silence fixtures with `ffmpeg`, verify cover art and metadata survival, duration sums, Windows-safe filenames, number words, cutoff selection, CSV re-splitting, and mocked transcription (including missing-chapter backfill and fallback behavior).
