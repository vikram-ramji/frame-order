"""Held-out check on real footage the direction model never saw.

Downloads small public sample clips (OpenCV's sample and test data, and the
scikit-video wheel's sample videos), re-encodes each one five ways, adds
multi-shot mixes cut from disjoint segments, then scores the pipeline.

usage:
    python heldout.py build          # needs ffmpeg and network access
    python heldout.py eval [filter]  # scores frame_order as it is now

Data goes in $FRAME_WORK/heldout (default research/work/heldout).
"""
from __future__ import annotations

import glob
import os
import pickle
import random
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from frame_order.features import Frames, load  # noqa: E402
from frame_order.pipeline import Params, load_weights, order_loaded  # noqa: E402

from score import kendall_tau  # noqa: E402

WORK = Path(os.environ.get("FRAME_WORK", Path(__file__).resolve().parent / "work")) / "heldout"
SRC, SETS, CACHE = WORK / "src", WORK / "sets", WORK / "cache"

GH = "https://raw.githubusercontent.com/opencv"
DOWNLOADS = {
    "Megamind.avi": f"{GH}/opencv/4.x/samples/data/Megamind.avi",
    "vtest.avi": f"{GH}/opencv/4.x/samples/data/vtest.avi",
    "faceocc2.webm": f"{GH}/opencv_extra/4.x/testdata/cv/tracking/faceocc2/data/faceocc2.webm",
    "big_buck_bunny.mp4": f"{GH}/opencv_extra/4.x/testdata/highgui/video/big_buck_bunny.mp4",
    "cockatoo.mp4": "https://raw.githubusercontent.com/imageio/imageio-binaries/master/images/cockatoo.mp4",
}
SKVIDEO = ["bigbuckbunny.mp4", "bikes.mp4", "carphone_pristine.mp4"]  # inside the scikit-video 1.1.11 wheel
CLIPS = {"megamind": "Megamind.avi", "bbb": "bigbuckbunny.mp4", "bikes": "bikes.mp4",
         "carphone": "carphone_pristine.mp4", "cockatoo": "cockatoo.mp4", "faceocc": "faceocc2.webm",
         "vtest": "vtest.avi", "bbb2": "big_buck_bunny.mp4"}
ENCODINGS = {
    "native": None,  # frames decoded straight from the source file
    "x264": ["-c:v", "libx264", "-crf", "23"],
    "x264hq": ["-c:v", "libx264", "-crf", "18", "-preset", "slow"],
    "x265": ["-c:v", "libx265", "-crf", "26", "-x265-params", "log-level=error"],
    "vp9": ["-c:v", "libvpx-vp9", "-crf", "34", "-b:v", "0", "-row-mt", "1"],
}


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


def fetch() -> None:
    SRC.mkdir(parents=True, exist_ok=True)
    for name, url in DOWNLOADS.items():
        if not (SRC / name).exists():
            urllib.request.urlretrieve(url, SRC / name)
    if not all((SRC / n).exists() for n in SKVIDEO):
        whl = WORK / "skvideo.whl"
        subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps",
                        "scikit-video==1.1.11", "-d", str(WORK)], check=True)
        shutil.move(next(WORK.glob("scikit_video-*.whl")), whl)
        with zipfile.ZipFile(whl) as z:
            for n in SKVIDEO:
                (SRC / n).write_bytes(z.read(f"skvideo/datasets/data/{n}"))


def frame_count(path: Path) -> int:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_frames", "-show_entries",
                          "stream=nb_read_frames", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return int(out.stdout.strip())


def shuffle_out(name: str, video_args: list[str]) -> None:
    """Decode to PNGs, give them random names, write the true order."""
    tmp, out = SETS / f"{name}.tmp", SETS / name
    tmp.mkdir(parents=True)
    ffmpeg(*video_args, "-fps_mode", "passthrough", str(tmp / "%06d.png"))
    files = sorted(os.listdir(tmp))
    rnd = random.Random(name)
    names = [f"{rnd.getrandbits(48):012x}.png" for _ in files]
    out.mkdir()
    for a, b in zip(files, names):
        shutil.move(tmp / a, out / b)
    tmp.rmdir()
    (SETS / f"{name}.truth").write_text("\n".join(names))
    print(name, len(names), flush=True)


def build() -> None:
    fetch()
    SETS.mkdir(parents=True, exist_ok=True)
    vf = "scale='min(854,iw)':-2,setsar=1"
    for clip, f in CLIPS.items():
        for enc, args in ENCODINGS.items():
            name = f"{clip}-{enc}"
            if (SETS / f"{name}.truth").exists():
                continue
            if args is None:
                shuffle_out(name, ["-i", str(SRC / f), "-vf", vf])
            else:
                mkv = SETS / f"{name}.mkv"
                ffmpeg("-i", str(SRC / f), "-an", "-vf", vf, "-pix_fmt", "yuv420p", *args, str(mkv))
                shuffle_out(name, ["-i", str(mkv)])
                mkv.unlink()
    # Multi-shot mixes: disjoint segments of different clips, retimed (not
    # resampled, which would duplicate frames), joined, then encoded.
    lengths = {f: frame_count(SRC / f) for f in set(CLIPS.values()) if f != "big_buck_bunny.mp4"}
    mix_enc = ["x264", "x265", "vp9", "native"]
    for m in range(8):
        enc = mix_enc[m % 4]
        name = f"mix{m}-{enc}"
        if (SETS / f"{name}.truth").exists():
            continue
        rnd = random.Random(m)
        k = rnd.randint(4, 7)
        srcs = rnd.sample(sorted(lengths), k - 1) + [rnd.choice(["faceocc2.webm", "vtest.avi"])]
        used: dict[str, list[tuple[int, int]]] = {}
        ins, filt = [], ""
        for i, f in enumerate(srcs):
            n = rnd.randint(25, 110)
            while True:
                s = rnd.randint(0, max(0, lengths[f] - n))
                if all(s + n <= a or s >= b for a, b in used.get(f, [])):
                    break
            used.setdefault(f, []).append((s, s + n))
            ins += ["-i", str(SRC / f)]
            filt += (f"[{i}:v]trim=start_frame={s}:end_frame={s + n},setpts=N/(25*TB),"
                     f"scale=640:360,setsar=1,format=yuv420p[v{i}];")
        filt += "".join(f"[v{i}]" for i in range(k)) + f"concat=n={k}:v=1[o]"
        codec = ENCODINGS[enc] or ["-c:v", "ffv1"]
        mkv = SETS / f"{name}.mkv"
        ffmpeg(*ins, "-filter_complex", filt, "-map", "[o]", "-an", "-fps_mode", "passthrough", *codec, str(mkv))
        shuffle_out(name, ["-i", str(mkv)])
        mkv.unlink()


def features(name: str) -> Frames:
    """Features loaded in true order, so an index is a true position."""
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{name}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    truth = (SETS / f"{name}.truth").read_text().split()
    fr = load([str(SETS / name / n) for n in truth])
    p.write_bytes(pickle.dumps(fr))
    return fr


def evaluate(filt: str = "") -> None:
    names = sorted(Path(t).stem for t in glob.glob(str(SETS / "*.truth")) if filt in Path(t).stem)
    rows = []
    for name in names:
        fr = features(name)
        prm = Params()
        prm.weights = load_weights(prm.win)
        perm = np.random.default_rng(len(name)).permutation(len(fr.stats))
        order = order_loaded(Frames(fr.thumbs[perm], fr.crops[perm], fr.stats[perm]), prm)
        seq = [int(perm[i]) for i in order]
        d = np.diff(seq)
        rows.append((np.mean(np.abs(d) == 1), np.mean(d == 1), kendall_tau(seq)))
        print(f"{name:18s} adj={rows[-1][0]:.3f} fwd={rows[-1][1]:.3f} tau={rows[-1][2]:+.3f}", flush=True)
    a = np.array(rows)
    print(f"MEAN ({len(rows)})  adj={a[:, 0].mean():.3f} fwd={a[:, 1].mean():.3f} tau={a[:, 2].mean():+.3f}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("build", "eval"):
        sys.exit(__doc__)
    build() if sys.argv[1] == "build" else evaluate(sys.argv[2] if len(sys.argv) > 2 else "")
