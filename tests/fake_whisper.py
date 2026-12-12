"""Stand-in for whisper-ctranslate2. FAKE_WHISPER_MODE selects the behaviour:
cuda_fail (CUDA errors, CPU works), all_fail, hang. Every call is appended to FAKE_WHISPER_LOG."""

import os
import sys
import time
from pathlib import Path

args = sys.argv[1:]
device = args[args.index("--device") + 1]
out_dir = Path(args[args.index("--output_dir") + 1])
mode = os.environ.get("FAKE_WHISPER_MODE", "cuda_fail")
log = os.environ.get("FAKE_WHISPER_LOG")
if log:
    with open(log, "a", encoding="utf-8") as f:
        f.write(device + "\n")

if mode == "hang":
    time.sleep(60)
if mode == "all_fail" or (mode == "cuda_fail" and device == "cuda"):
    stream = sys.stdout if os.environ.get("FAKE_WHISPER_ERROR_ON_STDOUT") else sys.stderr
    print(f"RuntimeError: simulated {device} failure (cudnn missing)", file=stream)
    sys.exit(1)
(out_dir / (Path(args[0]).stem + ".srt")).write_text(
    "1\n00:00:00,000 --> 00:00:02,000\nhello from the fake\n", encoding="utf-8")
