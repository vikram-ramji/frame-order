"""Order shuffled frames: path, shots, direction, shot order."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from . import arrow, tsp
from .features import Frames, distances, load

HERE = os.path.dirname(os.path.abspath(__file__))


@dataclass
class Params:
    cut_ratio: float = 4.0  # cut if an edge is this many times its local median
    cut_floor: float = 3.0  # ... and this many times the median path edge
    crop_weight: float = 1.0  # weight of full-resolution texture in distances
    crop_blur: float = 0.0
    grid: int = 3  # thumbnail grid for trimmed cell distance (1 = whole frame)
    keep: int = 6  # cells kept (most similar) out of grid*grid
    change_weight: float = 1.0  # weight of the changed-pixel fraction in distances
    change_thr: int = 2  # grey levels a pixel must move to count as changed
    arrow_weight: float = 3.0  # join-cost units per unit of arrow score
    win: int = 48
    min_arrow_len: int = 12
    w_window: float = 0.175  # combiner weights, fitted with grouped CV
    w_start: float = 0.20
    weights: np.ndarray | None = field(default=None, repr=False)


def load_weights(win: int) -> np.ndarray | None:
    p = os.path.join(HERE, f"arrow_w{win}.npy")
    return np.load(p) if os.path.exists(p) else None


def split_shots(d: np.ndarray, path: np.ndarray, prm: Params) -> list[np.ndarray]:
    n = len(path)
    if n < 3:
        return [path]
    c = d[path[:-1], path[1:]]
    floor = prm.cut_floor * float(np.median(c))
    cuts = []
    for t in range(len(c)):
        lo, hi = max(0, t - 7), min(len(c), t + 8)
        nb = np.r_[c[lo:t], c[t + 1 : hi]]
        med = float(np.median(nb)) if len(nb) else 0.0
        if c[t] > floor and c[t] > prm.cut_ratio * med:
            cuts.append(t + 1)
    bounds = [0, *cuts, n]
    return [path[s:e] for s, e in zip(bounds, bounds[1:])]


def shot_arrow(fr: Frames, shot: np.ndarray, prm: Params) -> float:
    """Log-odds that the shot plays forwards in the given order."""
    if prm.weights is None or len(shot) < prm.min_arrow_len:
        return 0.0
    ser = arrow.series(fr.crops, fr.stats, shot)
    window = arrow.run_score(ser, prm.weights, prm.win)
    # Encoders start every shot with a keyframe: the first frame is sharper
    # than the frames after it, while the last frame is not.
    h = ser[0]
    start = (h[0] - np.median(h[1:5])) - (h[-1] - np.median(h[-5:-1]))
    start /= float(np.median(np.abs(np.diff(h)))) + 1e-3
    return prm.w_window * window + prm.w_start * float(np.clip(start, -5, 5))


def order_shots(d: np.ndarray, shots: list[np.ndarray], scores: list[float], prm: Params) -> list[np.ndarray]:
    """Choose an order and orientation for each shot, minimising join costs
    minus the weighted arrow-of-time evidence."""
    k = len(shots)
    if k == 1:
        return [shots[0] if scores[0] >= 0 else shots[0][::-1]]
    first = np.array([s[0] for s in shots])
    last = np.array([s[-1] for s in shots])
    # entry[i, o] / exit_[i, o]: first / last frame of shot i in orientation o
    entry = np.stack([first, last], 1)
    exit_ = np.stack([last, first], 1)
    bonus = np.array([[-prm.arrow_weight * s, prm.arrow_weight * s] for s in scores])  # cost

    seq = np.arange(k)
    ori = np.array([0 if s >= 0 else 1 for s in scores])

    def total(seq: np.ndarray) -> float:
        return float(bonus[seq, ori[seq]].sum() + d[exit_[seq[:-1], ori[seq[:-1]]], entry[seq[1:], ori[seq[1:]]]].sum())

    # Local search: take each shot out and put it back at the best position
    # and orientation. The cost of every reinsertion is computed at once from
    # the joins it adds and removes, so a pass is O(k^2), not O(k^3).
    best = total(seq)
    improved = True
    it = 0
    while improved and it < 50:
        improved = False
        it += 1
        for s in range(k):
            rest = seq[seq != s]
            ex = exit_[rest, ori[rest]]
            en = entry[rest, ori[rest]]
            inner = d[ex[:-1], en[1:]]
            base = float(bonus[rest, ori[rest]].sum() + inner.sum())
            m = len(rest)
            cost = np.empty((2, m + 1))
            for o in (0, 1):
                c = np.full(m + 1, base + bonus[s, o])
                c[1:] += d[ex, entry[s, o]]  # join from the shot before
                c[:-1] += d[exit_[s, o], en]  # join into the shot after
                c[1:-1] -= inner  # the join that the insertion breaks
                cost[o] = c
            o, pos = np.unravel_index(int(np.argmin(cost)), cost.shape)
            if cost[o, pos] < best - 1e-9:
                best = float(cost[o, pos])
                seq = np.concatenate([rest[:pos], [s], rest[pos:]])
                ori[s] = o
                improved = True
    return [shots[s] if ori[s] == 0 else shots[s][::-1] for s in seq]


def order_frames(paths: list[str], prm: Params | None = None) -> list[int]:
    prm = prm or Params()
    if prm.weights is None:
        prm.weights = load_weights(prm.win)
    n = len(paths)
    if n <= 1:
        return list(range(n))
    return order_loaded(load(paths), prm)


def order_loaded(fr: Frames, prm: Params) -> list[int]:
    if len(fr.stats) <= 1:
        return list(range(len(fr.stats)))
    d = distances(fr, prm.crop_weight, prm.crop_blur, prm.grid, prm.keep, prm.change_weight, prm.change_thr)
    path = tsp.solve(d)
    shots = split_shots(d, path, prm)
    scores = [shot_arrow(fr, s, prm) for s in shots]
    shots = order_shots(d, shots, scores, prm)
    return [int(i) for s in shots for i in s]
