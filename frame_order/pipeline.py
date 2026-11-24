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
    if k == 1 or k > 150:
        if k > 1:  # too many shots to search: keep path order, orient by arrow
            return [s if sc >= 0 else s[::-1] for s, sc in zip(shots, scores)]
        return [shots[0] if scores[0] >= 0 else shots[0][::-1]]
    first = np.array([s[0] for s in shots])
    last = np.array([s[-1] for s in shots])
    # ends[i, o] = (entry frame, exit frame) of shot i in orientation o
    entry = np.stack([first, last], 1)
    exit_ = np.stack([last, first], 1)
    bonus = np.array([[-prm.arrow_weight * s, prm.arrow_weight * s] for s in scores])  # cost

    def join(i: int, oi: int, j: int, oj: int) -> float:
        return float(d[exit_[i, oi], entry[j, oj]])

    seq = list(range(k))
    ori = [0 if s >= 0 else 1 for s in scores]

    def total(seq: list[int], ori: list[int]) -> float:
        t = sum(bonus[s, ori[s]] for s in seq)
        for a, b in zip(seq, seq[1:]):
            t += join(a, ori[a], b, ori[b])
        return t

    # greedy start: repeatedly glue the cheapest pair of chain ends
    best = total(seq, ori)
    improved = True
    it = 0
    while improved and it < 50:
        improved = False
        it += 1
        for s in range(k):
            rest = [x for x in seq if x != s]
            for o in (0, 1):
                cand_ori = list(ori)
                cand_ori[s] = o
                for pos in range(len(rest) + 1):
                    cand = rest[:pos] + [s] + rest[pos:]
                    c = total(cand, cand_ori)
                    if c < best - 1e-9:
                        best, seq, ori = c, cand, cand_ori
                        improved = True
                        rest = [x for x in seq if x != s]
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
    d = distances(fr, prm.crop_weight, prm.crop_blur, prm.grid, prm.keep)
    path = tsp.solve(d)
    shots = split_shots(d, path, prm)
    scores = [shot_arrow(fr, s, prm) for s in shots]
    shots = order_shots(d, shots, scores, prm)
    return [int(i) for s in shots for i in s]
