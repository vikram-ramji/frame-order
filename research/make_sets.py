"""Extract test videos into shuffled frame directories with a ground-truth file.

Sets:
  - every file in videos/            -> set named after the file
  - every master in masters/ x codec -> set "<master>__<codec>" (training data)
  - a few synthetic ffmpeg sources
"""
from __future__ import annotations

import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(os.environ.get("FRAME_WORK", Path(__file__).resolve().parent / "work"))
VID = ROOT / "videos"
MASTERS = ROOT / "masters"
OUT = ROOT / "sets"

SYNTH = {
    "mandel": ["-f", "lavfi", "-i", "mandelbrot=size=320x240:rate=25", "-t", "8"],
    "testsrc": ["-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25", "-t", "6"],
    "life": ["-f", "lavfi", "-i", "life=size=160x120:rate=25:mold=10:ratio=0.2", "-t", "8"],
}

# codec configurations applied to masters (output args, extension)
CODECS = {
    "x264": (["-c:v", "libx264", "-crf", "23"], "mp4"),
    "x264g30": (["-c:v", "libx264", "-crf", "27", "-g", "30", "-preset", "veryfast"], "mp4"),
    "x264nob": (["-c:v", "libx264", "-crf", "22", "-bf", "0", "-g", "60"], "mp4"),
    "x265": (["-c:v", "libx265", "-crf", "26", "-x265-params", "log-level=error"], "mp4"),
    "vp9": (["-c:v", "libvpx-vp9", "-b:v", "700k", "-deadline", "realtime", "-cpu-used", "8"], "webm"),
    "mpeg4": (["-c:v", "mpeg4", "-q:v", "4"], "avi"),
    "mpeg2": (["-c:v", "mpeg2video", "-q:v", "5", "-g", "15"], "mpg"),
    "lossless": ([], None),  # frames straight from the master
}


def extract(name: str, in_args: list[str]) -> None:
    dest = OUT / name
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["ffmpeg", "-v", "error", *in_args, "-vsync", "0", f"{tmp}/%06d.png"], check=True)
        frames = sorted(os.listdir(tmp))
        rng = random.Random(name)
        names: set[str] = set()
        truth = []
        for f in frames:
            while True:
                n = f"{rng.getrandbits(32):08x}.png"
                if n not in names:
                    break
            names.add(n)
            shutil.move(os.path.join(tmp, f), dest / n)
            truth.append(n)
    (OUT / f"{name}.truth").write_text("\n".join(truth) + "\n")
    print(name, len(truth), flush=True)


def all_sets() -> dict[str, callable]:
    jobs: dict[str, callable] = {}
    for f in sorted(VID.iterdir()):
        jobs[f.stem] = lambda f=f: extract(f.stem, ["-i", str(f)])
    for name, args in SYNTH.items():
        jobs[name] = lambda name=name, args=args: extract(name, args)
    for m in sorted(MASTERS.glob("*.mp4")):
        if m.stat().st_size < 10000:
            continue
        for c, (args, ext) in CODECS.items():
            def job(m=m, c=c, args=args, ext=ext):
                if ext is None:
                    extract(f"{m.stem}__{c}", ["-i", str(m)])
                    return
                with tempfile.TemporaryDirectory() as tmp:
                    enc = f"{tmp}/v.{ext}"
                    subprocess.run(["ffmpeg", "-v", "error", "-i", str(m), "-an", *args, enc], check=True)
                    extract(f"{m.stem}__{c}", ["-i", enc])
            jobs[f"{m.stem}__{c}"] = job
    return jobs


if __name__ == "__main__":
    jobs = all_sets()
    wanted = sys.argv[1:] or list(jobs)
    for n in wanted:
        if n == "--missing":
            continue
        if "--missing" in sys.argv and (OUT / f"{n}.truth").exists():
            continue
        jobs[n]()
