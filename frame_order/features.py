"""Per-frame features, computed once per frame in worker processes."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

THUMB_W = 64  # colour thumbnail width, for comparing content
CROP = 96  # side of each full-resolution crop, for codec texture and noise
GRID = 3  # GRID x GRID crops per frame

cv2.setNumThreads(1)


@dataclass
class Frames:
    thumbs: np.ndarray  # (N, h, w, 3) float32 in [0, 1]
    crops: np.ndarray  # (N, GRID*GRID, c, c) uint8 grey, full resolution
    stats: np.ndarray  # (N, 4): log HF energy, log blockiness, mean, std


def frame_features(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:  # unusual PNG flavours: fall back to Pillow
        from PIL import Image

        with Image.open(path) as pim:
            im = cv2.cvtColor(np.asarray(pim.convert("RGB")), cv2.COLOR_RGB2BGR)
    return features_from_bgr(im)


def features_from_bgr(im: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = im.shape[:2]
    tw = min(THUMB_W, w)
    th = max(2, round(h * tw / w))
    thumb = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    c = max(4, min(CROP, h // GRID, w // GRID))
    crops = np.zeros((GRID * GRID, c, c), np.uint8)
    for gy in range(GRID):
        for gx in range(GRID):
            y = max(0, min(h - c, int((gy + 0.5) * h / GRID - c / 2)))
            x = max(0, min(w - c, int((gx + 0.5) * w / GRID - c / 2)))
            crop = g[y : y + c, x : x + c]
            crops[gy * GRID + gx, : crop.shape[0], : crop.shape[1]] = crop
    gf = g.astype(np.float32)
    hp = gf - cv2.GaussianBlur(gf, (0, 0), 1.0)
    dx = np.abs(np.diff(gf, axis=1)).mean(0)
    dy = np.abs(np.diff(gf, axis=0)).mean(1)
    bx = dx[7::8].mean() / (dx.mean() + 1e-6) if len(dx) > 16 else 1.0
    by = dy[7::8].mean() / (dy.mean() + 1e-6) if len(dy) > 16 else 1.0
    stats = np.array(
        [np.log(np.abs(hp).mean() + 1e-3), np.log(bx * by + 1e-6), gf.mean() / 255, gf.std() / 255],
        dtype=np.float32,
    )
    return thumb, crops, stats


def load(paths: list[str]) -> Frames:
    workers = max(1, min(os.cpu_count() or 1, 16))
    if len(paths) < 32 or workers == 1:
        res = [frame_features(p) for p in paths]
    else:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(frame_features, paths, chunksize=8))
    return Frames(
        thumbs=np.stack([r[0] for r in res]),
        crops=np.stack([r[1] for r in res]),
        stats=np.stack([r[2] for r in res]),
    )


def _rms(x: np.ndarray) -> np.ndarray:
    x = x.reshape(len(x), -1).astype(np.float32)
    sq = (x * x).sum(1, dtype=np.float64).astype(np.float32)
    d = sq[:, None] + sq[None, :] - 2 * (x @ x.T)
    np.maximum(d, 0, out=d)
    d /= x.shape[1]
    np.sqrt(d, out=d)
    np.fill_diagonal(d, 0)
    return d


def _cells(thumbs: np.ndarray, g: int) -> list[np.ndarray]:
    n, h, w, _ = thumbs.shape
    ys = np.linspace(0, h, g + 1).round().astype(int)
    xs = np.linspace(0, w, g + 1).round().astype(int)
    return [thumbs[:, ys[i] : ys[i + 1], xs[j] : xs[j + 1]] for i in range(g) for j in range(g)]


def _trimmed_cell_rms(thumbs: np.ndarray, grid: int, keep: int) -> np.ndarray:
    """RMS distance per grid cell, averaged over the `keep` most similar
    cells, so a region that flickers or moves on its own does not dominate."""
    n = len(thumbs)
    cells = [c.reshape(n, -1).astype(np.float32) for c in _cells(thumbs, grid)]
    sq = [(c * c).sum(1) for c in cells]
    out = np.empty((n, n), np.float32)
    step = max(1, int(2e7 // (n * len(cells))))
    for s in range(0, n, step):
        e = min(n, s + step)
        block = np.empty((len(cells), e - s, n), np.float32)
        for k, c in enumerate(cells):
            d = sq[k][s:e, None] + sq[k][None, :] - 2 * (c[s:e] @ c.T)
            np.maximum(d, 0, out=d)
            block[k] = np.sqrt(d / c.shape[1])
        block.partition(keep - 1, axis=0)
        out[s:e] = block[:keep].mean(0)
    np.fill_diagonal(out, 0)
    return out


def distances(
    fr: Frames, crop_weight: float = 1.0, crop_blur: float = 0.0, grid: int = 1, keep: int = 1
) -> np.ndarray:
    """Frame distance: content (thumbnail) plus full-resolution texture and
    noise (crops), each scaled by its median, so frames from a near-static
    scene are still told apart by how their noise and texture evolve."""
    a = _rms(fr.thumbs) if grid <= 1 else _trimmed_cell_rms(fr.thumbs, grid, keep)
    if crop_weight <= 0:
        b = np.zeros_like(a)
    else:
        c = fr.crops.astype(np.float32) / 255
        if crop_blur > 0:
            n, g, h, w = c.shape
            c = c.reshape(n * g, h, w)
            c = np.stack([cv2.GaussianBlur(x, (0, 0), crop_blur) for x in c]).reshape(n, g, h, w)
        b = _rms(c)
    n = len(a)
    if n > 1:
        rng = np.random.default_rng(0)
        i = rng.integers(0, n, 200_000)
        j = rng.integers(0, n, 200_000)
        k = i != j
        i, j = i[k], j[k]
        a /= max(float(np.median(a[i, j])), 1e-6)
        b /= max(float(np.median(b[i, j])), 1e-6)
    a += crop_weight * b
    a /= 1 + crop_weight
    return a
