"""Turn a local video into timestamped frames, contact sheets and a transcript
that a coding agent can inspect. Everything runs locally (ffmpeg + whisper).

Usage:
  watch_video.py doctor
  watch_video.py list
  watch_video.py prepare <video|latest|N> [--no-audio]
  watch_video.py frames <video|latest|N> --at 12.5,40
  watch_video.py frames <video|latest|N> --from 30 --to 35 [--fps 4]
  watch_video.py frames <video|latest|N> --at 31.2 --crop 0.5,0,0.5,0.3
"""

import argparse
import functools
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

CONFIG_VERSION = "3"  # bump when sampling, sheets or transcription settings change
VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi"}
PARTIAL_SUFFIXES = (".part", ".crdownload", ".download", ".partial")
SEGMENT_S = 600
FRAMES_PER_SEGMENT = 120
SCENE_THRESHOLD = 0.08
MAX_LONG_SIDE = 1920
MIN_FFMPEG = (5, 1)  # -fps_mode
LOCK_STALE_S = 60
LOCK_HEARTBEAT_S = 10
SETTLE_S = 5


def env_path(name):
    v = os.environ.get(name, "").strip()
    return Path(v).expanduser() if v else None


def video_dir():
    return env_path("WATCH_VIDEO_DIR") or Path.home() / "Downloads"


def cache_root():
    p = env_path("WATCH_VIDEO_CACHE")
    if p:
        return p
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / "watch-video"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "watch-video"
    xdg = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".cache") / "watch-video"


def find_tool(env, name, extra_dirs=()):
    """Env var (path or command name), then PATH, then extra_dirs. None if absent."""
    v = os.environ.get(env, "").strip()
    if v:
        return shutil.which(v) or (v if Path(v).is_file() else None)
    hit = shutil.which(name)
    if hit:
        return hit
    for d in extra_dirs:
        hit = shutil.which(name, path=str(d))
        if hit:
            return hit
    return None


@functools.lru_cache(None)
def ffmpeg():
    exe = find_tool("WATCH_VIDEO_FFMPEG", "ffmpeg")
    if not exe:
        sys.exit("ffmpeg not found: install ffmpeg >= 5.1 or set WATCH_VIDEO_FFMPEG. Run `doctor` for details.")
    v = tool_version(exe)
    if v and v < MIN_FFMPEG:
        sys.exit(f"ffmpeg {v[0]}.{v[1]} is too old ({exe}); need >= {MIN_FFMPEG[0]}.{MIN_FFMPEG[1]}.")
    return exe


@functools.lru_cache(None)
def ffprobe():
    exe = find_tool("WATCH_VIDEO_FFPROBE", "ffprobe")
    if not exe:
        sys.exit("ffprobe not found: it ships with ffmpeg; install it or set WATCH_VIDEO_FFPROBE.")
    return exe


def tool_version(exe):
    """(major, minor) from `-version`, or None for builds named by date/git hash."""
    try:
        out = subprocess.run([exe, "-version"], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"version n?(\d+)\.(\d+)", out)
    if m:
        return int(m.group(1)), int(m.group(2))
    # git builds have no release number; libavfilter 8.44 shipped with ffmpeg 5.1, 9/10/11 with 6/7/8
    m = re.search(r"libavfilter\s+(\d+)\.\s*(\d+)", out)
    if not m:
        return None
    major, minor = int(m.group(1)), int(m.group(2))
    if major >= 9:
        return major - 3, 0
    return (5, 1) if (major, minor) >= (8, 44) else (5, 0)


def run(cmd, check=True, cwd=None, timeout=None):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           cwd=cwd, timeout=timeout, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    except FileNotFoundError:
        sys.exit(f"executable not found: {cmd[0]}")
    if check and p.returncode != 0:
        sys.exit(f"command failed ({p.returncode}): {' '.join(map(str, cmd[:4]))} ...\n{p.stderr[-2000:]}")
    return p


def fmt(t):
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:05.2f}"


def label(t):
    m, s = divmod(t, 60)
    return f"{int(m)}m{s:04.1f}s"


# 5x7 bitmap glyphs for sheet labels. Drawing them here avoids drawtext, which needs an
# ffmpeg built with freetype (Homebrew's default ffmpeg is not) and a font file.
GLYPHS = {
    "0": "01110 10001 10011 10101 11001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11110 00001 00001 01110 00001 00001 11110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00010 01100",
    "m": "00000 00000 11010 10101 10101 10101 10101",
    "s": "00000 00000 01111 10000 01110 00001 11110",
    ".": "00000 00000 00000 00000 00000 01100 01100",
}
LABEL_SCALE = 4
YELLOW, BLACK = b"\xff\xff\x00", b"\x00\x00\x00"


def write_label(text, path, scale=LABEL_SCALE):
    """Yellow-on-black PPM of text (glyphs above only), 7*scale pixels high."""
    rows = [g.split() for g in (GLYPHS[c] for c in text)]
    width = (len(text) * 6 - 1) * scale
    out = bytearray(f"P6 {width} {7 * scale} 255\n".encode())
    for y in range(7):
        line = bytearray()
        for i, glyph in enumerate(rows):
            for bit in glyph[y]:
                line += (YELLOW if bit == "1" else BLACK) * scale
            if i < len(rows) - 1:
                line += BLACK * scale
        out += bytes(line) * scale
    path.write_bytes(bytes(out))
    return path


def arrival(st):
    """When the file arrived: creation time on Windows/macOS; on Linux, where
    creation time is not exposed, the last status change (copy, move, rename)."""
    if sys.platform.startswith("linux"):
        return st.st_ctime
    return getattr(st, "st_birthtime", st.st_ctime)


def dir_videos():
    """Videos at the top level of the video folder, newest arrival first.
    Skips hidden files, empty placeholders and files whose download is unfinished."""
    d = video_dir()
    if not d.is_dir():
        sys.exit(f"video folder not found: {d}. Set WATCH_VIDEO_DIR or pass the full path of a video.")
    entries = list(d.iterdir())
    names = {p.name.lower() for p in entries}
    vids = []
    for p in entries:
        if p.name.startswith(".") or p.suffix.lower() not in VIDEO_EXTS or not p.is_file():
            continue
        if any((p.name + s).lower() in names for s in PARTIAL_SUFFIXES):
            continue
        st = p.stat()
        if st.st_size == 0:
            continue
        vids.append((arrival(st), p))
    return [p for _, p in sorted(vids, key=lambda x: x[0], reverse=True)]


def ensure_settled(p):
    st = p.stat()
    if time.time() - max(st.st_mtime, arrival(st)) > SETTLE_S:
        return
    time.sleep(1.5)
    st2 = p.stat()
    if (st2.st_size, st2.st_mtime) != (st.st_size, st.st_mtime):
        sys.exit(f"{p.name} is still being written; try again in a few seconds.")


def resolve(arg):
    if arg == "latest" or arg.isdigit():
        i = 0 if arg == "latest" else int(arg) - 1
        if i < 0:
            sys.exit("video numbers start at 1")
        vids = dir_videos()
        if i >= len(vids):
            sys.exit(f"no video #{i + 1} in {video_dir()} ({len(vids)} found)")
        p = vids[i]
    else:
        p = Path(arg).expanduser()
        if not p.is_file():
            hits = [v for v in dir_videos() if arg.lower() in v.name.lower()]
            if len(hits) != 1:
                sys.exit(f"not found: {arg}" + (f" (ambiguous: {[h.name for h in hits]})" if hits else ""))
            p = hits[0]
    ensure_settled(p)
    return p.resolve()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_dir(video):
    return cache_root() / f"{sha256(video)[:20]}-v{CONFIG_VERSION}"


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):  # missing or "N/A"
        return None


def decoded_duration(video):
    """Fallback for containers without a duration header (e.g. browser-recorded WebM)."""
    err = run([ffmpeg(), "-hide_banner", "-i", str(video), "-map", "0:v:0", "-f", "null", "-"]).stderr
    times = re.findall(r"time=(\d+):(\d+):([\d.]+)", err)
    if not times:
        sys.exit("could not determine the video duration")
    h, m, s = times[-1]
    return int(h) * 3600 + int(m) * 60 + float(s)


def probe(video):
    out = run([ffprobe(), "-v", "error", "-show_entries",
               "format=duration,start_time:stream=codec_type,width,height,start_time,duration,avg_frame_rate",
               "-of", "json", str(video)]).stdout
    d = json.loads(out)
    fmt_start = num(d.get("format", {}).get("start_time")) or 0.0
    streams = d.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v is None:
        sys.exit("no video stream")
    a_start = num(a.get("start_time")) if a else None
    return {
        "duration": num(d.get("format", {}).get("duration")) or num(v.get("duration")) or decoded_duration(video),
        "start": fmt_start,
        "audio_offset": ((a_start if a_start is not None else fmt_start) - fmt_start) if a else None,
        "has_audio": a is not None,
        "avg_fps": v.get("avg_frame_rate"),
    }


class Lock:
    """Cross-process lock per cache folder. The holder refreshes the file's mtime;
    a lock not refreshed for LOCK_STALE_S belongs to a dead process and is taken over."""

    def __init__(self, d):
        self.path = d / ".lock"
        self._stop = threading.Event()

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        waited = False
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                break
            except FileExistsError:
                try:
                    age = time.time() - self.path.stat().st_mtime
                except FileNotFoundError:
                    continue
                if age > LOCK_STALE_S:
                    self.path.unlink(missing_ok=True)
                    continue
                if not waited:
                    print("another agent is processing this video; waiting...", flush=True)
                    waited = True
                time.sleep(2)
        self._beat = threading.Thread(target=self._heartbeat, daemon=True)
        self._beat.start()
        return self

    def _heartbeat(self):
        while not self._stop.wait(LOCK_HEARTBEAT_S):
            try:
                os.utime(self.path)
            except OSError:
                pass

    def __exit__(self, *a):
        self._stop.set()
        self._beat.join()
        self.path.unlink(missing_ok=True)


SHOWINFO = re.compile(r"pts_time:\s*(-?[\d.]+)")


def extract(video, out_dir, start, vf_select, ss=None, to=None, crop=None, prefix="f", max_frames=None):
    """Run one ffmpeg pass; return [(player_time, path)]. Times come from each
    frame's own pts (correct for variable frame rate), minus the container start."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "_tmp"
    tmp.mkdir(exist_ok=True)
    for f in tmp.iterdir():
        f.unlink()
    scale = f"scale='if(gt(iw,ih),min({MAX_LONG_SIDE},iw),-2)':'if(gt(iw,ih),-2,min({MAX_LONG_SIDE},ih))'"
    chain = [vf_select, "showinfo"]
    if crop:
        x, y, w, h = crop
        chain.append(f"crop=iw*{w}:ih*{h}:iw*{x}:ih*{y},scale=iw*2:ih*2:flags=lanczos")
    else:
        chain.append(scale)
    cmd = [ffmpeg(), "-hide_banner", "-nostats", "-y"]
    if ss is not None:
        cmd += ["-ss", f"{ss:.3f}", "-copyts"]
    if to is not None:
        cmd += ["-t", f"{to + start - (ss or 0) + 1:.3f}"]  # read a bit past the end; select trims exactly
    cmd += ["-i", str(video), "-an", "-vf", ",".join(chain), "-fps_mode", "vfr", "-q:v", "3"]
    if max_frames:
        cmd += ["-frames:v", str(max_frames)]
    cmd.append(str(tmp / "%06d.jpg"))
    err = run(cmd).stderr
    times = [float(m) - start for line in err.splitlines() if "Parsed_showinfo" in line
             for m in SHOWINFO.findall(line)]
    files = sorted(tmp.glob("*.jpg"))
    if len(times) != len(files):
        sys.exit(f"timestamp mismatch: {len(times)} times vs {len(files)} frames")
    result = []
    for t, f in zip(times, files, strict=True):
        dest = out_dir / f"{prefix}_{t:09.3f}s.jpg"
        f.replace(dest)
        result.append((t, dest))
    tmp.rmdir()
    return result


def thin(frames, seg_len, budget):
    if len(frames) <= budget:
        return frames, 0
    spacing = seg_len / budget
    kept, last = [], None
    for t, p in frames:
        if last is None or t - last >= spacing:
            kept.append((t, p))
            last = t
        else:
            p.unlink()
    return kept, len(frames) - len(kept)


def image_size(path):
    out = run([ffprobe(), "-v", "error", "-show_entries", "stream=width,height",
               "-of", "csv=p=0", str(path)]).stdout.strip().split(",")
    return int(out[0]), int(out[1])


def contact_sheets(frames, out_dir, seg_idx):
    out_dir.mkdir(parents=True, exist_ok=True)
    sheets = []
    if not frames:
        return sheets
    w, h = image_size(frames[0][1])
    cw, ih = (640, max(2, round(640 * h / w / 2) * 2)) if w >= h else (max(2, round(640 * w / h / 2) * 2), 640)
    strip = 40  # label strip above each cell so the time never covers content
    ch = ih + strip
    for i in range(0, len(frames), 9):
        group = frames[i:i + 9]
        name = out_dir / f"seg{seg_idx:02d}_sheet{i // 9 + 1:02d}_{group[0][0]:.1f}-{group[-1][0]:.1f}s.jpg"
        with tempfile.TemporaryDirectory(prefix="_labels-", dir=out_dir) as tmp:
            cmd = [ffmpeg(), "-hide_banner", "-v", "error", "-y"]
            for _, p in group:
                cmd += ["-i", str(p)]
            for j, (t, _) in enumerate(group):
                cmd += ["-i", str(write_label(label(t), Path(tmp) / f"{j}.ppm"))]
            parts, cells = [], []
            for j in range(len(group)):
                parts.append(
                    f"[{j}]scale={cw}:{ih}:force_original_aspect_ratio=decrease,"
                    f"pad={cw}:{ch}:(ow-iw)/2:{strip}+({ih}-ih)/2:color=black[p{j}];"
                    f"[p{j}][{len(group) + j}]overlay=8:6[c{j}]")
                cells.append(f"[c{j}]")
            for j in range(len(group), 9):
                parts.append(f"color=black:s={cw}x{ch}:d=1[c{j}]")
                cells.append(f"[c{j}]")
            layout = "|".join(f"{(k % 3) * cw}_{(k // 3) * ch}" for k in range(9))
            parts.append("".join(cells) + f"xstack=inputs=9:layout={layout}[out]")
            cmd += ["-filter_complex", ";".join(parts), "-map", "[out]", "-frames:v", "1", "-q:v", "4", str(name)]
            run(cmd)
        sheets.append(name)
    return sheets


DEFAULT_MODEL = {"cuda": "large-v3", "cpu": "small"}
COMPUTE_TYPE = {"cuda": "int8_float16", "cpu": "int8"}
TIMEOUT_BASE_S = 600
TIMEOUT_PER_S = {"cuda": 3, "cpu": 10}  # runtime allowed per second of video, on top of TIMEOUT_BASE_S


def find_whisper():
    return find_tool("WATCH_VIDEO_WHISPER", "whisper-ctranslate2", [Path.home() / ".local" / "bin"])


def whisper_devices():
    """auto: cuda only when an NVIDIA driver is visible (nvidia-smi), then cpu.
    An explicit cuda has no cpu fallback, so a CUDA problem is not hidden."""
    dev = os.environ.get("WATCH_VIDEO_DEVICE", "").strip().lower() or "auto"
    if dev == "auto":
        return ["cuda", "cpu"] if shutil.which("nvidia-smi") else ["cpu"]
    if dev in ("cuda", "cpu"):
        return [dev]
    sys.exit(f"WATCH_VIDEO_DEVICE must be auto, cuda or cpu (got {dev!r})")


def whisper_model(device):
    return os.environ.get("WATCH_VIDEO_MODEL", "").strip() or DEFAULT_MODEL[device]


def last_line(text):
    lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
    return lines[-1][:300] if lines else "no error output"


def run_killable(cmd, timeout):
    """subprocess.run with a timeout that kills the whole process tree: launchers such as
    uv's whisper-ctranslate2.exe start a child that would otherwise keep running.
    Output goes to temp files so a surviving child cannot block on an open pipe."""
    kw = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32"
          else {"start_new_session": True})
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                             env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **kw)
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            else:
                os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            raise
        out.seek(0)
        err.seek(0)
        return (p.returncode, out.read().decode("utf-8", "replace"), err.read().decode("utf-8", "replace"))


def transcribe(video, d, info):
    """Return (srt_path, note) or (None, reason). Never raises for whisper problems:
    the visual analysis must survive any transcription failure."""
    srt, meta, failed = d / "transcript.srt", d / "transcript.json", d / "transcript_failed.json"
    if srt.exists():
        m = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
        return srt, f"whisper {m.get('model', '?')} on {m.get('device', '?')} (cached)"
    whisper = find_whisper()
    if not whisper:
        return None, ("whisper-ctranslate2 is not installed (see the README); "
                      "the answer can only use the frames")
    devices = whisper_devices()
    signature = [whisper, devices, [whisper_model(x) for x in devices]]
    if failed.exists():
        prev = json.loads(failed.read_text(encoding="utf-8"))
        if prev.get("signature") == signature:
            return None, prev["reason"] + " (from an earlier run; change WATCH_VIDEO_* settings to retry)"
    tmp = d / "_whisper"
    notes = []
    for dev in devices:
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        model = whisper_model(dev)
        cmd = [whisper, str(video), "--model", model, "--vad_filter", "True", "--device", dev,
               "--compute_type", COMPUTE_TYPE[dev], "--output_dir", str(tmp), "--output_format", "srt"]
        timeout = TIMEOUT_BASE_S + TIMEOUT_PER_S[dev] * info["duration"]
        try:
            code, stdout, stderr = run_killable(cmd, timeout)
            produced = list(tmp.glob("*.srt"))
            if code == 0 and produced:
                produced[0].replace(srt)
                shutil.rmtree(tmp, ignore_errors=True)
                meta.write_text(json.dumps({"model": model, "device": dev}), encoding="utf-8")
                failed.unlink(missing_ok=True)
                fallback = f" after {'; '.join(notes)}" if notes else ""
                return srt, f"whisper {model} on {dev}{fallback}"
            notes.append(f"{dev} failed: {last_line(stderr) if stderr.strip() else last_line(stdout)}")
        except subprocess.TimeoutExpired:
            notes.append(f"{dev} timed out after {timeout:.0f}s")
        except OSError as e:
            notes.append(f"{dev} could not start: {e}")
    shutil.rmtree(tmp, ignore_errors=True)
    reason = "transcription failed (" + "; ".join(notes) + "); the answer can only use the frames"
    failed.write_text(json.dumps({"signature": signature, "reason": reason}), encoding="utf-8")
    return None, reason


SRT_TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")


def parse_srt(srt, offset):
    cues = []
    for block in srt.read_text(encoding="utf-8", errors="replace").split("\n\n"):
        lines = [l for l in block.strip().splitlines() if l.strip()]
        for k, l in enumerate(lines):
            m = SRT_TIME.search(l)
            if m:
                g = list(map(int, m.groups()))
                a = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000 + offset
                b = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000 + offset
                cues.append((a, b, " ".join(lines[k + 1:])))
                break
    return cues


def prepare(args):
    video = resolve(args.video)
    d = cache_dir(video)
    index = d / "index.md"
    with Lock(d):
        t0 = time.time()
        info = probe(video)
        dur = info["duration"]
        n_seg = max(1, -(-int(dur) // SEGMENT_S))
        frames_dir, sheets_dir = d / "frames", d / "sheets"
        seg_len = min(dur, SEGMENT_S)
        interval = min(5.0, max(0.5, seg_len / 90))
        manifest = d / "frames.json"
        did = []
        if manifest.exists():
            segments = [(a, b, [(t, frames_dir / n) for t, n in seg], dropped, [sheets_dir / s for s in sheets])
                        for a, b, seg, dropped, sheets in json.loads(manifest.read_text(encoding="utf-8"))]
        else:
            sel = (f"select='isnan(prev_selected_t)+gt(scene\\,{SCENE_THRESHOLD})"
                   f"+gte(t-prev_selected_t\\,{interval})'")
            allf = extract(video, frames_dir, info["start"], sel)
            segments = []
            for s in range(n_seg):
                a, b = s * SEGMENT_S, min(dur, (s + 1) * SEGMENT_S)
                seg = [(t, p) for t, p in allf if a <= t < b or (s == n_seg - 1 and t >= b)]
                seg, dropped = thin(seg, b - a, FRAMES_PER_SEGMENT)
                sheets = contact_sheets(seg, sheets_dir, s + 1)
                segments.append((a, b, seg, dropped, sheets))
            manifest.write_text(json.dumps(
                [(a, b, [(t, p.name) for t, p in seg], dropped, [s.name for s in sheets])
                 for a, b, seg, dropped, sheets in segments]), encoding="utf-8")
            did.append("frames")

        cues, tnote, unavailable = [], "skipped (--no-audio); run prepare again without it to add", None
        if not info["has_audio"]:
            tnote = "no audio stream"
        elif not args.no_audio:
            fresh = not (d / "transcript.srt").exists()
            try:
                srt, tnote = transcribe(video, d, info)
            except (Exception, SystemExit) as e:  # the frames above must stay usable whatever happens here
                srt, tnote = None, f"transcription failed ({e}); the answer can only use the frames"
            if srt:
                cues = parse_srt(srt, info["audio_offset"] or 0.0)
                if fresh:
                    did.append("transcript")
            else:
                unavailable = tnote
        if not did and index.exists() and (cues or args.no_audio or not info["has_audio"]):
            print(f"cached: {index}")
            return

        L = [f"# {video.name}", ""]
        if unavailable:
            L += [f"**TRANSCRIPT UNAVAILABLE:** {unavailable}", ""]
        L += [f"- source: `{video}`",
             f"- duration: {fmt(dur)} ({dur:.1f}s), avg fps {info['avg_fps']}, "
             f"segments of {SEGMENT_S // 60} min: {n_seg}",
             f"- sampling: scene change > {SCENE_THRESHOLD} plus at least every {interval:.1f}s, "
             f"max {FRAMES_PER_SEGMENT} frames per segment",
             f"- transcript: {tnote}" + (f", {len(cues)} cues, `transcript.srt`" if cues else ""),
             f"- frames dir: `{frames_dir}` (full resolution, file name = player time in seconds)",
             ""]
        header_len = len(L)
        for i, (a, b, seg, dropped, sheets) in enumerate(segments, 1):
            L.append(f"## Segment {i}: {fmt(a)} - {fmt(b)} ({len(seg)} frames)")
            if dropped:
                L.append(f"DENSE: {dropped} extra frames dropped to stay within budget; "
                         f"use `frames --from --to` for detail here.")
            L.append("Contact sheets (each cell labelled with its time):")
            L += [f"- `{s}`" for s in sheets]
            L.append("")
            L.append("| time | frame | speech at that moment |")
            L.append("|---|---|---|")
            for t, p in seg:
                speech = " ".join(c[2] for c in cues if c[0] <= t <= c[1])
                L.append(f"| {fmt(t)} | {p.name} | {speech[:120]} |")
            L.append("")
        if cues:
            L.append("## Transcript (player time)")
            L += [f"- [{fmt(a)}-{fmt(b)}] {txt}" for a, b, txt in cues]
        index.write_text("\n".join(L) + "\n", encoding="utf-8")
        (d / "source.txt").write_text(str(video), encoding="utf-8")
        print(f"ready: {index}  (built: {', '.join(did) or 'index only'}; {time.time() - t0:.0f}s)")
        print("\n".join(L[:header_len]))
        for a, b, seg, dropped, sheets in segments:
            print(f"segment {fmt(a)}-{fmt(b)}: {len(seg)} frames, {len(sheets)} sheets, dropped {dropped}")


def frames_cmd(args):
    video = resolve(args.video)
    d = cache_dir(video)
    info = probe(video)
    start = info["start"]
    crop = tuple(map(float, args.crop.split(","))) if args.crop else None
    out = d / ("zoom" if crop else "detail")
    with Lock(d):
        results = []
        if args.at:
            for t in [float(x) for x in args.at.split(",")]:
                # 20 ms slack: frame names are rounded to ms, so 11.367 must still hit the 11.3667 frame
                results += extract(video, out, start, "select='eq(n\\,0)'", ss=max(0.0, t - 0.02) + start, crop=crop,
                                   prefix="z" if crop else "at", max_frames=1)
        else:
            if args.start is None or args.end is None:
                sys.exit("give --at or --from and --to")
            fps = min(args.fps or 4, 30)
            if (args.end - args.start) * fps > 150:
                sys.exit(f"{(args.end - args.start) * fps:.0f} frames requested; keep it under 150 "
                         f"(shorter interval or lower --fps)")
            a, b = args.start + start, args.end + start
            sel = (f"select='between(t\\,{a:.3f}\\,{b:.3f})*"
                   f"(isnan(prev_selected_t)+gte(t-prev_selected_t\\,{0.9 / fps:.4f}))'")
            results = extract(video, out, start, sel, ss=args.start + start, to=args.end, crop=crop,
                              prefix="z" if crop else "d")
    for t, p in results:
        print(f"{fmt(t)}  {p}")


def list_cmd(_):
    for i, v in enumerate(dir_videos(), 1):
        st = v.stat()
        arrived = time.strftime("%Y-%m-%d %H:%M", time.localtime(arrival(st)))
        print(f"{i:2d}. {arrived}  {st.st_size / 1e6:7.1f} MB  {v.name}")


CORE_FILTERS = ["select", "showinfo", "scale", "crop", "pad", "overlay", "xstack", "color"]
MODEL_SIZES = {"tiny": "75 MB", "base": "145 MB", "small": "480 MB", "medium": "1.5 GB", "large-v3": "3 GB"}


def hf_hub_dir():
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    xdg = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".cache") / "huggingface" / "hub"


def doctor_cmd(_):
    """Read-only check of everything the skill needs. Downloads nothing, changes no settings."""
    fails = 0

    def row(status, what, detail=""):
        nonlocal fails
        fails += status == "FAIL"
        print(f"[{status:4}] {what}" + (f": {detail}" if detail else ""))

    ok_py = sys.version_info >= (3, 10)
    row("OK" if ok_py else "FAIL", "python", f"{platform.python_version()} on {sys.platform} {platform.machine()}"
        + ("" if ok_py else " (need 3.10+)"))

    ff = find_tool("WATCH_VIDEO_FFMPEG", "ffmpeg")
    if not ff:
        row("FAIL", "ffmpeg", "not found; install ffmpeg >= 5.1 (see README) or set WATCH_VIDEO_FFMPEG")
    else:
        v = tool_version(ff)
        if v is None:
            row("WARN", "ffmpeg", f"{ff}: version not readable (date/git build); needs >= 5.1")
        elif v < MIN_FFMPEG:
            row("FAIL", "ffmpeg", f"{ff}: {v[0]}.{v[1]} is too old; needs >= 5.1")
        else:
            row("OK", "ffmpeg", f"{ff} ({v[0]}.{v[1]})")
        out = run([ff, "-hide_banner", "-filters"], check=False).stdout
        have = set(re.findall(r"^\s*\S+\s+(\w+)\s", out, re.MULTILINE))
        missing = [f for f in CORE_FILTERS if f not in have]
        row("FAIL" if missing else "OK", "ffmpeg filters",
            f"missing {', '.join(missing)}" if missing else ", ".join(CORE_FILTERS))
        with tempfile.TemporaryDirectory(prefix="watch-video-doctor-") as tmp:
            ppm, jpg = write_label("0m11.4s", Path(tmp) / "label.ppm"), Path(tmp) / "sheet.jpg"
            p = run([ff, "-hide_banner", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=240x40:d=0.1",
                     "-i", str(ppm), "-filter_complex", "[0][1]overlay=8:6", "-frames:v", "1", str(jpg)],
                    check=False)
            ok = p.returncode == 0 and jpg.is_file() and jpg.stat().st_size > 0
            row("OK" if ok else "FAIL", "sheet labels (PPM + overlay)",
                "test image rendered" if ok else last_line(p.stderr))
    fp = find_tool("WATCH_VIDEO_FFPROBE", "ffprobe")
    row("OK" if fp else "FAIL", "ffprobe", fp or "not found; it ships with ffmpeg, or set WATCH_VIDEO_FFPROBE")

    vd = video_dir()
    if not vd.is_dir():
        row("FAIL", "video folder", f"{vd} does not exist; set WATCH_VIDEO_DIR")
    else:
        try:
            vids = dir_videos()
            row("OK", "video folder", f"{vd} ({len(vids)} videos" + (f", latest: {vids[0].name})" if vids else ")"))
        except OSError as e:
            row("FAIL", "video folder", f"{vd} not readable: {e}")

    cr = cache_root()
    try:
        cr.mkdir(parents=True, exist_ok=True)
        probe_file = cr / f".doctor-{os.getpid()}"
        probe_file.write_text("ok", encoding="utf-8")
        probe_file.unlink()
        free = shutil.disk_usage(cr).free / 1e9
        row("OK" if free > 1 else "WARN", "cache", f"{cr} (writable, {free:.1f} GB free)")
    except OSError as e:
        row("FAIL", "cache", f"{cr} not writable: {e}; set WATCH_VIDEO_CACHE")

    wh = find_whisper()
    if not wh:
        row("WARN", "whisper", "whisper-ctranslate2 not installed: videos work without speech (visual only)")
    else:
        p = run([wh, "--version"], check=False, timeout=120)
        row("OK" if p.returncode == 0 else "WARN", "whisper", f"{wh} ({last_line(p.stdout or p.stderr)})")
        try:
            devices = whisper_devices()
        except SystemExit as e:
            row("FAIL", "WATCH_VIDEO_DEVICE", str(e))
            devices = []
        nv = shutil.which("nvidia-smi")
        row("OK", "nvidia-smi", nv if nv else "not found (CUDA not tried in auto mode; CPU is used)")
        for dev in devices:
            model = whisper_model(dev)
            cached = any(hf_hub_dir().glob(f"models--*--faster-whisper-{model}"))
            row("OK" if cached else "WARN", f"transcription on {dev}",
                f"model {model} " + ("already downloaded" if cached else
                                     f"downloads on first use (~{MODEL_SIZES.get(model, '?')}), needs internet once"))
        if devices and devices[0] == "cuda":
            print("       CUDA is only proven by a real run; if it fails, prepare falls back to CPU and says so.")
    print("\nresult:", "FAIL - fix the lines marked FAIL" if fails else "ready")
    sys.exit(1 if fails else 0)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor").set_defaults(fn=doctor_cmd)
    sub.add_parser("list").set_defaults(fn=list_cmd)
    p = sub.add_parser("prepare")
    p.add_argument("video")
    p.add_argument("--no-audio", action="store_true")
    p.set_defaults(fn=prepare)
    f = sub.add_parser("frames")
    f.add_argument("video")
    f.add_argument("--at")
    f.add_argument("--from", dest="start", type=float)
    f.add_argument("--to", dest="end", type=float)
    f.add_argument("--fps", type=float)
    f.add_argument("--crop", help="x,y,w,h as fractions of the frame, e.g. 0.5,0,0.5,0.3")
    f.set_defaults(fn=frames_cmd)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
