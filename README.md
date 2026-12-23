# watch-video

Lets **Claude Code** and **Codex** watch a local video through timestamped
frames and an optional transcript, and answer questions about it.

![Nine timestamped frames of an order import with a warning at six seconds](docs/example/contact-sheet.jpg)

**Watch order-import.mp4. Did the import finish without problems?**

> No, not entirely: the import reached "7 batches processed / done" (at 12.0s), but a warning at 6.0s, during batch 4 of 7, said **"12 orders skipped"**. The final screen doesn't mention it, and the video doesn't show why those orders were skipped or which ones they were, so check that before treating the import as complete.

Unedited answer from Claude Code with Claude Sonnet 5.6 on 2026-12-23, asked to
answer in English in two or three sentences.

The video stays on your computer. The agent sends the frames and text it reads
to its model.

The [sample video](docs/example/order-import.mp4) is synthetic and uses
fictional orders. To recreate the contact sheet, run this from the repository root.

```sh
python -I watch-video/watch_video.py prepare docs/example/order-import.mp4
```

Open the `index.md` file printed by the command to find the sheet.

## Limitations

- Frames are sampled every 0.5-5 s plus scene changes. Events shorter than
  that are caught only by chance unless the agent samples the interval densely.
- CPU transcription is slow on long videos, and the default CPU model (`small`)
  is less accurate than `large-v3`. On clips of a few seconds whisper can guess
  the wrong language.
- A transcript is cached with the model that made it; delete the cache folder
  to redo it with another model.
- Opening frames uses the agent's tokens: roughly 3,000 per contact sheet.

## How it behaves

- **Which video is "latest":** the video file (`mp4 mov webm mkv m4v avi`)
  that most recently arrived at the top level of the video folder: creation
  time on Windows and macOS, last status change on Linux (where a rename also
  counts). Files whose names start with a dot, empty files and files with an unfinished-download
  sibling (`.part`, `.crdownload`, `.download`, `.partial`) are skipped. A file
  that is still being written is refused with a message.
- **Transcription:** `auto` tries CUDA only when `nvidia-smi` is present, then
  the CPU. If whisper is missing or every attempt fails or times out, the frames
  are still produced and `index.md` starts with `TRANSCRIPT UNAVAILABLE` and the
  reason; the agent is told to pass that on. A failure is not retried until the
  whisper settings change. `WATCH_VIDEO_DEVICE=cuda` has no CPU fallback, which
  makes CUDA problems visible.
- **Cache:** keyed by the file content, so renaming a video does not redo the
  work. Delete the cache folder at any time; it is rebuilt on demand. It is
  never cleaned automatically (about 16 MB per 12 minutes of video).

## Compatibility

| Platform | Frames and sheets | Transcript (CPU) | Transcript (NVIDIA GPU) |
|---|---|---|---|
| Windows 11 x64 | verified (CI) | verified (CI) | verified on a GTX 1650 |
| Windows 11 ARM64 | verified (CI) | **not supported** (no CTranslate2 build) | not applicable |
| macOS Apple Silicon | verified (CI) | verified (CI) | not applicable |
| macOS Intel | not verified | not verified | not applicable |
| Ubuntu 24.04 x64 | verified (CI) | verified (CI) | expected, not verified |
| Ubuntu 24.04 ARM64 | verified (CI) | verified (CI) | not applicable |

- AMD, Intel and Apple GPUs are not used; transcription runs on the CPU there.
- Not supported: ffmpeg older than 5.1 (Ubuntu 22.04 ships 4.4), Python older
  than 3.10, Linux with musl (Alpine).
- Agents tested: Claude Code 2.1 and Codex CLI 0.167. Agents change where they
  look for skills; if yours does not find it, check its documentation for the
  skills folder.

## Install

### 1. Python 3.10 or newer

- Windows: `winget install -e --id Python.Python.3.12`
- macOS: `brew install python` (the `/usr/bin/python3` that ships with macOS is 3.9, too old)
- Ubuntu/Debian: already installed (`python3 --version`)

### 2. ffmpeg 5.1 or newer

- Windows: `winget install -e --id Gyan.FFmpeg` (or `choco install ffmpeg`), then open a new terminal
- macOS: `brew install ffmpeg`
- Ubuntu 24.04 / Debian 12 or newer: `sudo apt install ffmpeg`

### 3. Whisper (optional, for speech)

Without it the skill still works and the agent says that it answered from the
frames only. Install [uv](https://docs.astral.sh/uv/getting-started/installation/),
then, from the cloned repository:

```sh
uv tool install --python 3.12 -c whisper-constraints.txt whisper-ctranslate2
```

With an NVIDIA GPU on Windows or Linux, add the CUDA libraries:

```sh
uv tool install --python 3.12 -c whisper-constraints.txt whisper-ctranslate2 --with nvidia-cublas-cu12 --with "nvidia-cudnn-cu12==9.*"
```

`whisper-constraints.txt` pins the versions the CI tests together. The first
transcription downloads the model from Hugging Face (`small` about 480 MB,
`large-v3` about 3 GB); after that it works offline.

### 4. Get the skill and check your setup

```sh
git clone https://github.com/Javier-Briceno/watch-video.git
cd watch-video
python3 -I watch-video/watch_video.py doctor
```

On Windows use `python` or `py` instead of `python3`. `doctor`
downloads nothing. It creates the cache folder if needed and checks that it can
write there. Fix every line marked `FAIL`; `WARN`
lines are optional features.

### 5. Install the skill in your agent

Copy the `watch-video` folder into the agent's skills folder. The commands stop
if a skill with that name already exists, so nothing is overwritten.

macOS / Linux:

```sh
for d in ~/.claude/skills ~/.codex/skills; do
  if [ -e "$d/watch-video" ]; then echo "$d/watch-video already exists, not touched"
  else mkdir -p "$d" && cp -R watch-video "$d/" && echo "installed in $d"; fi
done
```

Windows (PowerShell):

```powershell
foreach ($d in "$HOME\.claude\skills", "$HOME\.codex\skills") {
  if (Test-Path "$d\watch-video") { "$d\watch-video already exists, not touched" }
  else { New-Item -ItemType Directory -Force $d | Out-Null; Copy-Item -Recurse watch-video $d; "installed in $d" }
}
```

If you use only one agent, remove the other folder from the first line. Start a new agent
session afterwards.

### 6. Use it

Put a video in your Downloads folder and ask: "watch the latest video", "what
happens at second 40?", "compare the last two videos". Follow-up questions
reuse the cache.

## Configuration

All settings are optional environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `WATCH_VIDEO_DIR` | `~/Downloads` | folder that "latest" and numbers refer to |
| `WATCH_VIDEO_CACHE` | `%LOCALAPPDATA%\watch-video`, `~/Library/Caches/watch-video`, `~/.cache/watch-video` | frames, sheets, transcripts |
| `WATCH_VIDEO_FFMPEG`, `WATCH_VIDEO_FFPROBE` | found on `PATH` | path to the executables |
| `WATCH_VIDEO_WHISPER` | `PATH`, then `~/.local/bin` | path to `whisper-ctranslate2` |
| `WATCH_VIDEO_DEVICE` | `auto` | `auto`, `cuda` or `cpu` |
| `WATCH_VIDEO_MODEL` | `large-v3` on CUDA, `small` on CPU | any faster-whisper model name |

Set them where your agent starts: in your shell profile for terminal agents.
On macOS, an app started from the Dock does not read `~/.zshrc`.

## Development

```sh
uv sync
uv run ruff check .
uv run pytest                                  # needs ffmpeg
WATCH_VIDEO_TEST_WHISPER=1 uv run pytest -m whisper   # real transcription on CPU
```

## Use of AI

Most of the code was written with AI coding assistants.

## License

MIT, see [LICENSE](LICENSE).
