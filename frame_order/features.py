"""Per-frame features, computed once per frame in worker processes."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from numba import njit, prange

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


def _rms(x: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Pairwise RMS difference of rows of x (times `scale`). Works through
    the columns in chunks, so a uint8 input is never held as float32 whole.

    |a - b|^2 = |a|^2 + |b|^2 - 2 a.b subtracts large, nearly equal numbers.
    Each column is centred on its mean first, so what is left is mostly the
    part that varies between frames, and the sums are kept in float64: frames
    that differ in a single pixel by one grey level stay apart."""
    n = len(x)
    x = x.reshape(n, -1)
    m = x.shape[1]
    sq = np.zeros(n, np.float64)
    gram = np.zeros((n, n), np.float64)
    step = max(1, int(3e7 // max(n, 1)))
    for s in range(0, m, step):
        xc = x[:, s : s + step].astype(np.float32)
        xc -= xc.mean(0, dtype=np.float64).astype(np.float32)
        if scale != 1.0:
            xc *= np.float32(scale)
        sq += (xc * xc).sum(1, dtype=np.float64)
        gram += xc @ xc.T
    gram *= -2
    gram += sq[:, None]
    gram += sq[None, :]
    d = gram.astype(np.float32)
    del gram
    np.maximum(d, 0, out=d)
    d /= m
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
    cells = [c - c.mean(0) for c in cells]  # centred, for precision (see _rms)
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


@njit(parallel=True, cache=True)
def _changed(c: np.ndarray, ii: np.ndarray, jj: np.ndarray, thr: int) -> np.ndarray:
    out = np.empty(len(ii), np.float32)
    m = c.shape[1]
    for k in prange(len(ii)):
        a, b = c[ii[k]], c[jj[k]]
        cnt = 0
        for p in range(m):
            x = np.int16(a[p]) - np.int16(b[p])
            if x > thr or x < -thr:
                cnt += 1
        out[k] = cnt / m
    return out


def changed_fraction(crops: np.ndarray, d: np.ndarray, k: int = 24, thr: int = 2) -> np.ndarray:
    """Fraction of crop pixels that differ by more than `thr` grey levels.

    Consecutive frames share their static background almost exactly (skip
    blocks, same noise), while distant frames that merely look alike do not,
    and a moving object only changes the pixels it covers.

    Scaled by its median over random pairs, so it is ~1 for unrelated frames
    and adds nothing when every pixel changes anyway (noise-like content).
    Computed for each frame's k nearest neighbours under `d`; every other
    pair is set to 1, the random-pair level.
    """
    n = len(crops)
    c = np.ascontiguousarray(crops[:, :, ::2, ::2].reshape(n, -1))
    rng = np.random.default_rng(0)
    ri, rj = rng.integers(0, n, 3000), rng.integers(0, n, 3000)
    keep = ri != rj
    scale = max(float(np.median(_changed(c, ri[keep], rj[keep], thr))), 0.02)
    k = min(k, n - 1)
    nb = np.argpartition(d + np.eye(n, dtype=d.dtype) * np.float32(1e9), k - 1, axis=1)[:, :k]
    ii = np.repeat(np.arange(n), k)
    jj = nb.ravel()
    key = np.unique(np.minimum(ii, jj).astype(np.int64) * n + np.maximum(ii, jj))
    ii, jj = key // n, key % n
    v = _changed(c, ii, jj, thr) / scale
    out = np.ones((n, n), np.float32)
    out[ii, jj] = v
    out[jj, ii] = v
    np.fill_diagonal(out, 0)
    return out


def distances(
    fr: Frames,
    crop_weight: float = 1.0,
    crop_blur: float = 0.0,
    grid: int = 1,
    keep: int = 1,
    change_weight: float = 0.0,
    change_thr: int = 2,
) -> np.ndarray:
    """Frame distance: content (thumbnail) plus full-resolution texture and
    noise (crops), each scaled by its median, so frames from a near-static
    scene are still told apart by how their noise and texture evolve."""
    grid = min(grid, *fr.thumbs.shape[1:3])  # tiny frames: no empty cells
    keep = min(keep, grid * grid)
    a = _rms(fr.thumbs) if grid <= 1 else _trimmed_cell_rms(fr.thumbs, grid, keep)
    if crop_weight <= 0:
        b = np.zeros_like(a)
    elif crop_blur > 0:
        c = fr.crops.astype(np.float32) / 255
        n, g, h, w = c.shape
        c = c.reshape(n * g, h, w)
        c = np.stack([cv2.GaussianBlur(x, (0, 0), crop_blur) for x in c]).reshape(n, g, h, w)
        b = _rms(c)
    else:
        b = _rms(fr.crops, 1 / 255)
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
    if change_weight > 0 and n > 3:
        ch = changed_fraction(fr.crops, a, thr=change_thr)
        w = change_weight * float(np.clip((0.2 - skip_rate(a, ch)) / 0.08, 0, 1))
        if w > 0:
            a += w * ch
            a /= 1 + w
    return a


def skip_rate(d: np.ndarray, ch: np.ndarray) -> float:
    """How often `ch` calls a frame's second neighbour closer than its first.

    For each frame i, j1 is its nearest frame under `d` and j2 is j1's nearest
    frame other than i, usually one step further along. In real footage more
    pixels change over two steps than over one. When `ch` says otherwise, it is
    following the encoder's B-frame pattern rather than time (seen on slowly
    changing synthetic content), so the caller turns it down.
    """
    n = len(d)
    dd = d + np.eye(n, dtype=d.dtype) * np.float32(1e9)
    j1 = np.argmin(dd, 1)
    d2 = dd[j1]
    d2[np.arange(n), np.arange(n)] = np.inf
    j2 = np.argmin(d2, 1)
    i = np.arange(n)
    return float(np.mean(ch[i, j2] < ch[i, j1]))
