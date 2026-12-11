import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "watch-video" / "watch_video.py"
FONT_DIR = ROOT / "watch-video" / "fonts"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
FFMPEG = shutil.which("ffmpeg")

if not FFMPEG:
    pytest.exit("ffmpeg is required for the tests", returncode=2)

AWKWARD = "dir with spaces ü ñ 'q'"


def make_change_video(path, seconds=14, change_at=11.4):
    """White 1280x720 video, no audio; a 16 px amount changes from 1.234,50 to 1.284,50 at change_at."""
    text = ("drawtext=fontfile=DejaVuSansMono-Bold.ttf:text='Saldo {v}':x=100:y=100:fontsize=16:"
            "fontcolor=black:enable='{c}'")
    vf = ",".join([text.format(v="1.234,50", c=f"lt(t,{change_at})"),
                   text.format(v="1.284,50", c=f"gte(t,{change_at})")])
    subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-y", "-f", "lavfi",
                    "-i", f"color=c=white:s=1280x720:d={seconds}:r=30", "-vf", vf,
                    "-pix_fmt", "yuv420p", str(path)], check=True, cwd=FONT_DIR)
    return path


@pytest.fixture(scope="session")
def change_video(tmp_path_factory):
    return make_change_video(tmp_path_factory.mktemp("src") / "change.mp4")


@pytest.fixture
def env(tmp_path):
    """Isolated video folder (awkward name) and cache; whisper disabled unless a test sets it."""
    vids = tmp_path / AWKWARD / "videos"
    vids.mkdir(parents=True)
    e = {k: v for k, v in os.environ.items() if not k.startswith("WATCH_VIDEO_")}
    e.update({"WATCH_VIDEO_DIR": str(vids), "WATCH_VIDEO_CACHE": str(tmp_path / AWKWARD / "cache"),
              "WATCH_VIDEO_WHISPER": str(tmp_path / "no-whisper-here"), "PYTHONIOENCODING": "utf-8"})
    return e


def run_wv(args, env, check=True):
    """Run the skill the way an agent does: python -I, from an unrelated working directory."""
    elsewhere = Path(env["WATCH_VIDEO_CACHE"]).parent.parent
    p = subprocess.run([sys.executable, "-I", str(SCRIPT), *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env, cwd=elsewhere)
    if check and p.returncode != 0:
        raise AssertionError(f"exit {p.returncode}\nstdout:\n{p.stdout}\nstderr:\n{p.stderr}")
    return p


def make_executable(folder, name, python_file):
    """A command named `name` in `folder` that runs python_file with this interpreter."""
    folder.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        exe = folder / f"{name}.cmd"
        exe.write_text(f'@"{sys.executable}" "{python_file}" %*\r\n', encoding="utf-8")
    else:
        exe = folder / name
        exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{python_file}" "$@"\n', encoding="utf-8")
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return exe


def index_text(env):
    hits = list(Path(env["WATCH_VIDEO_CACHE"]).glob("*/index.md"))
    assert len(hits) == 1, hits
    return hits[0].read_text(encoding="utf-8")
