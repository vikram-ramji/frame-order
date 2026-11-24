"""Cache true-order features per set in cache/<set>.npz."""
from __future__ import annotations

import os

import sys
from pathlib import Path

import numpy as np

from feat import ROOT, load_set

CACHE = Path(os.environ.get("FRAME_WORK", Path(__file__).resolve().parent / "work")) / "cache"


def get(name: str):
    CACHE.mkdir(exist_ok=True)
    p = CACHE / f"{name}.npz"
    if not p.exists():
        names, thumbs, crops, stats = load_set(name)
        np.savez(p, thumbs=thumbs.astype(np.float16), crops=crops, stats=stats)
    z = np.load(p)
    return z["thumbs"].astype(np.float32), z["crops"], z["stats"]


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(p.stem for p in ROOT.glob("*.truth"))
    for n in names:
        get(n)
        print(n, flush=True)
