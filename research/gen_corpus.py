"""Generate a large training corpus: each master encoded with many random
realistic encoder settings, decoded straight into features (no PNGs).

Writes cache/<master>__r<k>.npz (true order) and corpus.txt with configs.
"""
from __future__ import annotations

import os
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from frame_order.features import features_from_bgr  # noqa: E402

HERE = Path(os.environ.get("FRAME_WORK", Path(__file__).resolve().parent / "work"))
CACHE = HERE / "cache"
MASTERS = sorted(p for p in (HERE / "masters").glob("*.mp4") if p.stat().st_size > 10000)
SOURCES = MASTERS + [HERE / "videos" / "sintel.mp4", HERE / "videos" / "tos_a.mp4", HERE / "videos" / "tos_b.mp4"]


def random_config(rng: random.Random) -> list[str]:
    codec = rng.choices(["x264", "x265", "vp9", "mpeg4", "mpeg2", "vp8"], [10, 3, 3, 1.5, 1, 1])[0]
    width = rng.choice([320, 426, 480, 640, 854])
    vf = ["-vf", f"scale={width}:-2"]
    if codec == "x264":
        a = ["-c:v", "libx264", "-crf", str(rng.randint(16, 32)),
             "-preset", rng.choice(["ultrafast", "veryfast", "fast", "medium", "slow"]),
             "-g", str(rng.choice([12, 24, 30, 48, 60, 120, 250])),
             "-bf", str(rng.choice([0, 1, 2, 3, 3, 3, 4]))]
        if rng.random() < 0.3:
            a += ["-tune", rng.choice(["film", "grain", "animation", "fastdecode"])]
        if rng.random() < 0.3:
            a += ["-sc_threshold", "0"]
        ext = "mp4"
    elif codec == "x265":
        a = ["-c:v", "libx265", "-crf", str(rng.randint(20, 32)), "-preset", rng.choice(["ultrafast", "fast", "medium"]),
             "-x265-params", f"log-level=error:keyint={rng.choice([30, 60, 120, 250])}:bframes={rng.choice([0, 2, 4])}"]
        ext = "mp4"
    elif codec == "vp9":
        a = ["-c:v", "libvpx-vp9", "-b:v", f"{rng.choice([300, 600, 1000, 2000])}k", "-deadline", "realtime",
             "-cpu-used", str(rng.choice([5, 8])), "-g", str(rng.choice([30, 60, 120, 240]))]
        ext = "webm"
    elif codec == "vp8":
        a = ["-c:v", "libvpx", "-b:v", f"{rng.choice([400, 800, 1500])}k", "-g", str(rng.choice([30, 120]))]
        ext = "webm"
    elif codec == "mpeg4":
        a = ["-c:v", "mpeg4", "-q:v", str(rng.randint(2, 8)), "-g", str(rng.choice([12, 30, 120])), "-bf", str(rng.choice([0, 2]))]
        ext = "avi"
    else:
        a = ["-c:v", "mpeg2video", "-q:v", str(rng.randint(2, 8)), "-g", str(rng.choice([12, 15, 30])), "-bf", "2"]
        ext = "mpg"
    return vf + a + ["-an"], ext


def job(args):
    src, k, seed = args
    name = f"{src.stem}__r{k}"
    out = CACHE / f"{name}.npz"
    if out.exists():
        return name, "cached"
    rng = random.Random(seed)
    cfg, ext = random_config(rng)
    with tempfile.TemporaryDirectory() as tmp:
        enc = os.path.join(tmp, f"v.{ext}")
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), *cfg, enc], capture_output=True, text=True)
        if r.returncode:
            return name, "ENCODE FAIL " + r.stderr[-200:]
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height",
                                "-of", "csv=p=0", enc], capture_output=True, text=True).stdout.split(",")
        w, h = int(probe[0]), int(probe[1])
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", enc, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                             capture_output=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    res = [features_from_bgr(f) for f in frames]
    np.savez(out, thumbs=np.stack([x[0] for x in res]).astype(np.float16), crops=np.stack([x[1] for x in res]),
             stats=np.stack([x[2] for x in res]))
    return name, " ".join(cfg)


if __name__ == "__main__":
    per = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    jobs = [(s, k, hash((s.stem, k)) % 2**31) for s in SOURCES for k in range(per)]
    with ProcessPoolExecutor(12) as ex, open(HERE / "corpus.txt", "a") as log:
        for name, msg in ex.map(job, jobs):
            log.write(f"{name}\t{msg}\n")
            log.flush()
            if "FAIL" in msg:
                print(name, msg, flush=True)
    print("done")
