import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import watch_video as wv
from conftest import (
    BOX,
    FFMPEG,
    FIXTURES,
    ROOT,
    index_text,
    is_dark,
    is_red,
    is_yellow,
    make_executable,
    region_pixels,
    run_wv,
)

FAKE_WHISPER = Path(__file__).resolve().parent / "fake_whisper.py"


# --- visual pipeline (real ffmpeg) -------------------------------------------------------------

CELL_W, CELL_H, STRIP = 640, 400, 40  # sheet cell for a 1280x720 video: 640x360 image under a 40 px label strip


def cell_origin(k):
    return (k % 3) * CELL_W, (k // 3) * CELL_H


def box_in_cell(sheet, k):
    """Pixels of the changing square inside sheet cell k (scaled by 0.5, inset to avoid edges)."""
    x0, y0 = cell_origin(k)
    x, y, _, _ = BOX
    return region_pixels(sheet, x0 + x // 2 + 2, y0 + STRIP + y // 2 + 2, 8, 8)


def test_prepare_and_pin_a_silent_change(env, change_video):
    shutil.copy(change_video, Path(env["WATCH_VIDEO_DIR"]) / "mi vídeo d'x.mp4")
    out = run_wv(["prepare", "latest"], env).stdout
    assert "ready:" in out and "no audio stream" in out
    assert "TRANSCRIPT UNAVAILABLE" not in index_text(env)
    cache = next(Path(env["WATCH_VIDEO_CACHE"]).iterdir())
    # the sheet brackets the change: cell 4 is 11.0 s (still black), cell 5 is 11.5 s (red)
    sheet = cache / "sheets" / "seg01_sheet03_9.0-13.0s.jpg"
    assert all(is_dark(p) for p in box_in_cell(sheet, 4))
    assert all(is_red(p) for p in box_in_cell(sheet, 5))
    # drilling down pins it to the frame: 11.367 old, 11.400 new
    at = run_wv(["frames", "latest", "--at", "11.367,11.4"], env).stdout
    assert "00:11.37" in at and "00:11.40" in at
    x, y, w, h = BOX
    before = region_pixels(cache / "detail" / "at_00011.367s.jpg", x + 4, y + 4, w - 8, h - 8)
    after = region_pixels(cache / "detail" / "at_00011.400s.jpg", x + 4, y + 4, w - 8, h - 8)
    assert all(is_dark(p) for p in before) and all(is_red(p) for p in after)
    dense = run_wv(["frames", "latest", "--from", "11", "--to", "12", "--fps", "10"], env).stdout
    assert len(dense.strip().splitlines()) >= 9


def test_sheet_cells_carry_their_time_label(env, change_video):
    shutil.copy(change_video, Path(env["WATCH_VIDEO_DIR"]) / "v.mp4")
    run_wv(["prepare", "latest"], env)
    cache = next(Path(env["WATCH_VIDEO_CACHE"]).iterdir())
    sheet = cache / "sheets" / "seg01_sheet01_0.0-4.0s.jpg"
    for k in (0, 4, 8):
        x0, y0 = cell_origin(k)
        label = region_pixels(sheet, x0 + 8, y0 + 6, 164, 28)  # "0m0X.Xs" is 7 glyphs * 24 px - 4
        assert sum(map(is_yellow, label)) / len(label) > 0.15, f"no label in cell {k}"
        assert all(is_dark(p) for p in region_pixels(sheet, x0 + 400, y0 + 4, 200, 32))
    assert not list((cache / "sheets").glob("_labels-*"))


def test_label_image_has_expected_size(tmp_path):
    data = wv.write_label("10m05.3s", tmp_path / "l.ppm").read_bytes()
    header = f"P6 {(8 * 6 - 1) * wv.LABEL_SCALE} {7 * wv.LABEL_SCALE} 255\n".encode()
    assert data.startswith(header)
    assert len(data) == len(header) + (8 * 6 - 1) * wv.LABEL_SCALE * 7 * wv.LABEL_SCALE * 3
    assert wv.YELLOW in data


def test_second_prepare_uses_the_cache(env, change_video):
    shutil.copy(change_video, Path(env["WATCH_VIDEO_DIR"]) / "v.mp4")
    run_wv(["prepare", "latest"], env)
    assert run_wv(["prepare", "latest"], env).stdout.startswith("cached:")


def test_container_without_duration_header(env, change_video):
    # matroska written to a pipe cannot seek back to store the duration, like browser recordings
    target = Path(env["WATCH_VIDEO_DIR"]) / "recording.mkv"
    with open(target, "wb") as f:
        subprocess.run([FFMPEG, "-hide_banner", "-v", "error", "-i", str(change_video), "-t", "4",
                        "-c:v", "mpeg4", "-f", "matroska", "pipe:1"], stdout=f, check=True)
    info = wv.probe(target)
    assert 3.5 < info["duration"] < 4.5
    run_wv(["prepare", "latest"], env)


def test_concurrent_prepare_builds_one_cache(env, change_video):
    shutil.copy(change_video, Path(env["WATCH_VIDEO_DIR"]) / "v.mp4")
    cmd = [sys.executable, "-I", str(ROOT / "watch-video" / "watch_video.py"), "prepare", "latest"]
    procs = [subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              encoding="utf-8", errors="replace") for _ in range(2)]
    outs = [p.communicate(timeout=300) for p in procs]
    assert [p.returncode for p in procs] == [0, 0], outs
    assert sum("ready:" in o for o, _ in outs) == 1 and sum("cached:" in o for o, _ in outs) == 1
    assert len(list(Path(env["WATCH_VIDEO_CACHE"]).iterdir())) == 1
    assert not list(Path(env["WATCH_VIDEO_CACHE"]).glob("*/.lock"))


def test_failure_while_building_sheets_leaves_no_debris(env, change_video, monkeypatch):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    shutil.copy(change_video, Path(env["WATCH_VIDEO_DIR"]) / "v.mp4")
    real_run, calls = wv.run, []

    def failing_run(cmd, *a, **kw):
        if "-filter_complex" in cmd:
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("simulated crash on the second sheet")
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(wv, "run", failing_run)
    with pytest.raises(RuntimeError):
        wv.prepare(type("A", (), {"video": "latest", "no_audio": False})())
    cache = next(Path(env["WATCH_VIDEO_CACHE"]).iterdir())
    assert not list(cache.glob("sheets/_labels-*")) and not (cache / "frames.json").exists()
    assert not (cache / ".lock").exists()
    monkeypatch.setattr(wv, "run", real_run)
    run_wv(["prepare", "latest"], env)
    assert (cache / "frames.json").exists() and len(list(cache.glob("sheets/*.jpg"))) == 4


def test_cache_of_an_older_config_version_is_not_reused(env, change_video):
    video = Path(env["WATCH_VIDEO_DIR"]) / "v.mp4"
    shutil.copy(change_video, video)
    old = Path(env["WATCH_VIDEO_CACHE"]) / f"{wv.sha256(video)[:20]}-v2"
    old.mkdir(parents=True)
    (old / "index.md").write_text("OLD", encoding="utf-8")
    run_wv(["prepare", "latest"], env)
    new = Path(env["WATCH_VIDEO_CACHE"]) / f"{wv.sha256(video)[:20]}-v{wv.CONFIG_VERSION}"
    assert new != old and "OLD" not in (new / "index.md").read_text(encoding="utf-8")


# --- transcription ladder (fake whisper) ------------------------------------------------------

def test_missing_whisper_keeps_the_visual_analysis(env):
    shutil.copy(FIXTURES / "speech.mp4", Path(env["WATCH_VIDEO_DIR"]) / "speech.mp4")
    out = run_wv(["prepare", "latest"], env).stdout
    assert "TRANSCRIPT UNAVAILABLE" in out
    idx = index_text(env)
    assert "whisper-ctranslate2 is not installed" in idx
    assert list(Path(env["WATCH_VIDEO_CACHE"]).glob("*/sheets/*.jpg"))


@pytest.fixture
def fake_whisper(env, tmp_path):
    bin_dir = tmp_path / "bin"
    env["WATCH_VIDEO_WHISPER"] = str(make_executable(bin_dir, "whisper-ctranslate2", FAKE_WHISPER))
    make_executable(bin_dir, "nvidia-smi", FAKE_WHISPER)  # only its presence matters
    env["PATH"] = str(bin_dir) + os.pathsep + env["PATH"]
    env["FAKE_WHISPER_LOG"] = str(tmp_path / "calls.log")
    shutil.copy(FIXTURES / "speech.mp4", Path(env["WATCH_VIDEO_DIR"]) / "speech.mp4")
    return Path(env["FAKE_WHISPER_LOG"])


def test_cuda_failure_falls_back_to_cpu(env, fake_whisper):
    env["FAKE_WHISPER_MODE"] = "cuda_fail"
    run_wv(["prepare", "latest"], env)
    idx = index_text(env)
    assert "whisper small on cpu after cuda failed: RuntimeError: simulated cuda failure" in idx
    assert "hello from the fake" in idx
    assert fake_whisper.read_text().split() == ["cuda", "cpu"]


def test_failure_reason_printed_on_stdout_is_reported(env, fake_whisper):
    # whisper-ctranslate2 prints "CUDA failed with error ..." on stdout, not stderr
    env.update(FAKE_WHISPER_MODE="cuda_fail", FAKE_WHISPER_ERROR_ON_STDOUT="1")
    run_wv(["prepare", "latest"], env)
    assert "cuda failed: RuntimeError: simulated cuda failure" in index_text(env)


def test_explicit_cuda_has_no_cpu_fallback(env, fake_whisper):
    env.update(FAKE_WHISPER_MODE="cuda_fail", WATCH_VIDEO_DEVICE="cuda")
    run_wv(["prepare", "latest"], env)
    assert "TRANSCRIPT UNAVAILABLE" in index_text(env)
    assert fake_whisper.read_text().split() == ["cuda"]


def test_total_failure_is_remembered_not_retried(env, fake_whisper):
    env["FAKE_WHISPER_MODE"] = "all_fail"
    run_wv(["prepare", "latest"], env)
    run_wv(["prepare", "latest"], env)
    idx = index_text(env)
    assert "TRANSCRIPT UNAVAILABLE" in idx and "from an earlier run" in idx
    assert fake_whisper.read_text().split() == ["cuda", "cpu"]
    env["WATCH_VIDEO_MODEL"] = "base"  # changed settings retry
    run_wv(["prepare", "latest"], env)
    assert fake_whisper.read_text().split() == ["cuda", "cpu", "cuda", "cpu"]


def test_hung_whisper_times_out(env, fake_whisper, tmp_path, monkeypatch):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("FAKE_WHISPER_MODE", "hang")
    monkeypatch.setenv("WATCH_VIDEO_DEVICE", "cpu")
    monkeypatch.setattr(wv, "TIMEOUT_BASE_S", 2)
    monkeypatch.setitem(wv.TIMEOUT_PER_S, "cpu", 0)
    d = tmp_path / "cache-dir"
    d.mkdir()
    t0 = time.time()
    srt, reason = wv.transcribe(FIXTURES / "speech.mp4", d, {"duration": 4})
    assert srt is None and "timed out" in reason
    assert time.time() - t0 < 30


def test_invalid_device_setting_keeps_the_frames(env):
    shutil.copy(FIXTURES / "speech.mp4", Path(env["WATCH_VIDEO_DIR"]) / "speech.mp4")
    env["WATCH_VIDEO_WHISPER"] = sys.executable  # any existing program: device check comes first
    env["WATCH_VIDEO_DEVICE"] = "gpu"
    run_wv(["prepare", "latest"], env)
    assert "WATCH_VIDEO_DEVICE must be auto, cuda or cpu" in index_text(env)


@pytest.mark.whisper
@pytest.mark.skipif(os.environ.get("WATCH_VIDEO_TEST_WHISPER") != "1", reason="real whisper not requested")
def test_real_whisper_on_cpu(env):
    del env["WATCH_VIDEO_WHISPER"]
    env.update(WATCH_VIDEO_DEVICE="cpu", WATCH_VIDEO_MODEL=os.environ.get("WATCH_VIDEO_TEST_MODEL", "small"))
    shutil.copy(FIXTURES / "speech.mp4", Path(env["WATCH_VIDEO_DIR"]) / "speech.mp4")
    run_wv(["prepare", "latest"], env)
    idx = index_text(env)
    assert "on cpu" in idx and "TRANSCRIPT UNAVAILABLE" not in idx
    # small models may guess the wrong language on a 4 s clip; the spoken number survives that
    assert re.search(r"1[,.]?200", idx.split("## Transcript")[1])


# --- video selection ---------------------------------------------------------------------------

def test_latest_skips_unfinished_hidden_and_empty_files(env, change_video, monkeypatch):
    monkeypatch.setenv("WATCH_VIDEO_DIR", env["WATCH_VIDEO_DIR"])
    d = Path(env["WATCH_VIDEO_DIR"])
    for name in ["old.mp4", "downloading.mp4", ".hidden.mp4", "notes.txt"]:
        shutil.copy(change_video, d / name)
        time.sleep(0.05)
    (d / "downloading.mp4.part").write_bytes(b"x")
    (d / "placeholder.mkv").write_bytes(b"")
    assert [p.name for p in wv.dir_videos()] == ["old.mp4"]


def test_latest_is_the_newest_arrival(env, change_video, monkeypatch):
    monkeypatch.setenv("WATCH_VIDEO_DIR", env["WATCH_VIDEO_DIR"])
    d = Path(env["WATCH_VIDEO_DIR"])
    shutil.copy(change_video, d / "first.mp4")
    time.sleep(1.1)
    shutil.copy(change_video, d / "second.mp4")
    assert [p.name for p in wv.dir_videos()] == ["second.mp4", "first.mp4"]


def test_file_still_being_written_is_refused(env, monkeypatch):
    monkeypatch.setenv("WATCH_VIDEO_DIR", env["WATCH_VIDEO_DIR"])
    target = Path(env["WATCH_VIDEO_DIR"]) / "growing.mp4"
    target.write_bytes(b"x" * 1000)
    stop = threading.Event()

    def grow():
        while not stop.is_set():
            with open(target, "ab") as f:
                f.write(b"x" * 1000)
            time.sleep(0.2)

    t = threading.Thread(target=grow)
    t.start()
    try:
        with pytest.raises(SystemExit, match="still being written"):
            wv.resolve("latest")
    finally:
        stop.set()
        t.join()


def test_number_zero_and_missing_folder(env, monkeypatch):
    monkeypatch.setenv("WATCH_VIDEO_DIR", env["WATCH_VIDEO_DIR"])
    with pytest.raises(SystemExit, match="start at 1"):
        wv.resolve("0")
    monkeypatch.setenv("WATCH_VIDEO_DIR", str(Path(env["WATCH_VIDEO_DIR"]) / "missing"))
    with pytest.raises(SystemExit, match="video folder not found"):
        wv.resolve("latest")


# --- lock -----------------------------------------------------------------------------------------

def test_lock_left_by_a_dead_process_is_taken_over(tmp_path):
    lock = tmp_path / ".lock"
    lock.write_text("12345")
    old = time.time() - wv.LOCK_STALE_S - 5
    os.utime(lock, (old, old))
    t0 = time.time()
    with wv.Lock(tmp_path):
        assert lock.read_text() == str(os.getpid())
    assert time.time() - t0 < 5 and not lock.exists()


def test_lock_waits_for_a_live_holder_and_heartbeat_keeps_it_fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(wv, "LOCK_HEARTBEAT_S", 0.2)
    holding, release = threading.Event(), threading.Event()

    def holder():
        with wv.Lock(tmp_path):
            holding.set()
            release.wait()

    t = threading.Thread(target=holder)
    t.start()
    holding.wait()
    first = (tmp_path / ".lock").stat().st_mtime
    time.sleep(1)
    assert (tmp_path / ".lock").stat().st_mtime > first
    threading.Timer(1, release.set).start()
    t0 = time.time()
    with wv.Lock(tmp_path):
        waited = time.time() - t0
    t.join()
    assert waited >= 0.5


# --- doctor and pure helpers ------------------------------------------------------------------

def test_doctor_ready_without_whisper(env):
    p = run_wv(["doctor"], env, check=False)
    assert p.returncode == 0, p.stdout
    assert "[WARN] whisper" in p.stdout and "[OK  ] sheet labels (PPM + overlay)" in p.stdout


def test_doctor_fails_when_the_video_folder_is_missing(env):
    env["WATCH_VIDEO_DIR"] = str(Path(env["WATCH_VIDEO_DIR"]) / "does-not-exist")
    p = run_wv(["doctor"], env, check=False)
    assert p.returncode == 1 and "[FAIL] video folder" in p.stdout


def test_doctor_fails_when_ffmpeg_is_missing(env):
    env["WATCH_VIDEO_FFMPEG"] = str(ROOT / "no-ffmpeg")
    p = run_wv(["doctor"], env, check=False)
    assert p.returncode == 1 and "[FAIL] ffmpeg" in p.stdout


def test_parse_srt_applies_audio_offset(tmp_path):
    srt = tmp_path / "t.srt"
    srt.write_text("1\n00:00:01,500 --> 00:00:02,000\nhola\nmundo\n\n2\n00:01:00.000 --> 00:01:01.000\nx\n",
                   encoding="utf-8")
    assert wv.parse_srt(srt, 0.5) == [(2.0, 2.5, "hola mundo"), (60.5, 61.5, "x")]


def test_thin_keeps_spacing(tmp_path):
    frames = []
    for i in range(20):
        p = tmp_path / f"{i}.jpg"
        p.write_bytes(b"")
        frames.append((i * 0.5, p))
    kept, dropped = wv.thin(frames, 10, 5)
    assert dropped == 15 and [t for t, _ in kept] == [0, 2, 4, 6, 8]


def test_manifest_round_trip_is_plain_json(env, change_video):
    shutil.copy(change_video, Path(env["WATCH_VIDEO_DIR"]) / "v.mp4")
    run_wv(["prepare", "latest"], env)
    manifest = next(Path(env["WATCH_VIDEO_CACHE"]).glob("*/frames.json"))
    assert json.loads(manifest.read_text(encoding="utf-8"))[0][2]
