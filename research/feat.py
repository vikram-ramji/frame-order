"""Shared feature loading for experiments (mirrors what the solver computes)."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(os.environ.get("FRAME_WORK", Path(__file__).resolve().parent / "work")) / "sets"
CROP = 96  # full-resolution crop size
GRID = 3  # GRID x GRID crops per frame


def frame_feats(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    tw = min(64, w)
    th = max(4, round(h * tw / w))
    thumb = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    c = min(CROP, h // GRID, w // GRID)
    crops = []
    for gy in range(GRID):
        for gx in range(GRID):
            y = int((gy + 0.5) * h / GRID - c / 2)
            x = int((gx + 0.5) * w / GRID - c / 2)
            crops.append(g[y : y + c, x : x + c])
    gf = g.astype(np.float32)
    hp = gf - cv2.GaussianBlur(gf, (0, 0), 1.0)
    # 8x8 blockiness: column/row discontinuities at block borders vs elsewhere
    dx = np.abs(np.diff(gf, axis=1)).mean(0)
    dy = np.abs(np.diff(gf, axis=0)).mean(1)
    bx = dx[7::8].mean() / (dx.mean() + 1e-6) if len(dx) > 16 else 1.0
    by = dy[7::8].mean() / (dy.mean() + 1e-6) if len(dy) > 16 else 1.0
    stats = np.array(
        [np.log(np.abs(hp).mean() + 1e-3), np.log(bx * by + 1e-6), gf.mean() / 255, gf.std() / 255],
        dtype=np.float32,
    )
    return thumb, np.stack(crops), stats


def load_set(name: str, ordered: bool = True):
    truth = (ROOT / f"{name}.truth").read_text().split()
    names = truth if ordered else sorted(truth)
    paths = [str(ROOT / name / n) for n in names]
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
        res = list(ex.map(frame_feats, paths, chunksize=8))
    thumbs = np.stack([r[0] for r in res])
    crops = np.stack([r[1] for r in res])
    stats = np.stack([r[2] for r in res])
    return names, thumbs, crops, stats
