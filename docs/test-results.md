# Test results

What has actually been run, and on what. "CI" means the GitHub Actions workflow
in this repository; "local" means a Windows 11 x64 laptop with a GTX 1650 (4 GB).

## Automated (CI, every pull request)

| Runner | Python | Visual suite | Real whisper (`small`, CPU) | Job time |
|---|---|---|---|---|
| ubuntu-latest (24.04, x64) | 3.10, 3.14 | pass | pass | 1-1.5 min |
| ubuntu-24.04-arm | 3.12 | pass | pass | 1-1.5 min |
| windows-latest (x64) | 3.12 | pass | pass | 1-2 min |
| windows-11-arm | 3.12 | pass | not run (no CTranslate2 build) | 3 min |
| macos-latest (Apple Silicon) | 3.12 | pass | pass | 1-2 min |

The visual suite runs the script as an agent does (`python -I`, from an
unrelated directory) on videos in a folder named with spaces, non-ASCII letters
and an apostrophe. It covers:

- a 24 px square that changes colour at 11.4 s, too small for scene detection:
  the contact sheet brackets it (black at 11.0 s, red at 11.5 s) and
  `frames --at 11.367,11.4` returns the last old and first new frame, checked
  by pixel colour;
- time labels present in the final contact sheets (pixel check);
- a Matroska file without a duration header;
- cache reuse, two concurrent `prepare` runs, recovery after a crash while
  building sheets, and invalidation of an older cache version;
- transcription failures with a stand-in whisper: not installed, CUDA failing
  then CPU working, explicit CUDA without fallback, every attempt failing
  (remembered until the settings change), a hung process killed by the timeout,
  an invalid device setting, an error reported on stdout. In every case the
  frames stay usable and `index.md` says why there is no transcript;
- "latest" selection: unfinished downloads, hidden and empty files, newest
  arrival, a file still being written;
- the stale-lock takeover and the lock heartbeat;
- `doctor` passing, and failing for a missing ffmpeg and a missing video folder.

Two mutations were checked locally to make sure the tests can fail: removing the
20 ms seek slack in `frames --at` and removing the label `overlay` step each make
the corresponding test fail.

## Manual (local, Windows 11 x64, GTX 1650)

| Check | Result |
|---|---|
| `WATCH_VIDEO_DEVICE=cuda`, `large-v3` on a 4 s speech clip | "The balance is $1,200." |
| `auto` with the GPU hidden (`CUDA_VISIBLE_DEVICES=-1`) | CUDA fails ("no CUDA-capable device"), CPU `small` transcribes |
| `cuda` with the GPU hidden | no transcript, frames kept, reason shown |
| 12 min talk recording, first run | frames 47 s, `large-v3` on GPU 4.5 min; second run 1 s |
| Skill installed with the README's PowerShell commands into `~/.claude/skills` and `~/.codex/skills`; running them again leaves both untouched | pass |
| Fresh Claude Code 2.1 session (`claude -p`) in an unrelated folder, "watch the latest video", 24 px square video | found and ran the installed skill; first red frame 11.400 s, last black 11.367 s |
| Fresh Codex CLI 0.167 session (`codex exec`), same prompt and video | same answer; 48k tokens |

The agent tests ran on a machine whose global agent instructions also mention
video handling, so they show that the skill is found and runs, not how an agent
without such instructions phrases its answer.

## Not verified

- macOS Intel: Homebrew builds ffmpeg from source there, which exceeds the CI
  time limit, and no maintained binary distribution was adopted.
- CUDA on Linux.
- Agent discovery on macOS and Linux.
- Videos longer than 30 minutes, and audio with music only.
