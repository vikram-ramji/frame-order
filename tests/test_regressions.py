"""Regression tests. Run: python -m pytest tests"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from frame_order import arrow  # noqa: E402
from frame_order.features import distances, load  # noqa: E402
from frame_order.pipeline import Params, load_weights, order_frames, shot_arrow  # noqa: E402


def write_frames(folder: Path, frames: list[np.ndarray], seed: int) -> list[str]:
    """Save frames under random names; return the names in true order."""
    rnd = random.Random(seed)
    names = [f"{rnd.getrandbits(40):010x}.png" for _ in frames]
    for name, im in zip(names, frames):
        cv2.imwrite(str(folder / name), im)
    return names


def run(folder: Path) -> list[str]:
    names = sorted(p.name for p in folder.glob("*.png"))
    return [names[i] for i in order_frames([str(folder / n) for n in names])]


@pytest.mark.parametrize("length", range(8, 200))
def test_reversed_run_scores_exact_negation(length: int) -> None:
    rng = np.random.default_rng(length)
    ser = [rng.normal(size=length - (0 if i < 3 else arrow.LAGS[(i - 3) // 3])).astype(np.float32) for i in range(15)]
    w = load_weights(48)
    fwd = arrow.run_score(ser, w, 48)
    rev = arrow.run_score([x[::-1].copy() for x in ser], w, 48)
    assert fwd == pytest.approx(-rev, rel=1e-4, abs=1e-4)


def pan(n: int = 73) -> list[np.ndarray]:
    """A pan over a noisy texture."""
    rng = np.random.default_rng(0)
    world = cv2.GaussianBlur((rng.random((200, 600)) * 255).astype(np.uint8), (0, 0), 2)
    return [cv2.cvtColor(world[:, 3 * t : 3 * t + 240], cv2.COLOR_GRAY2BGR) for t in range(n)]


@pytest.mark.parametrize("length", [49, 60, 73, 100])
def test_shot_direction_is_exactly_antisymmetric(tmp_path: Path, length: int) -> None:
    # Which way the path happens to run depends on the filenames. The final
    # direction must not: reversing a shot has to negate its score exactly.
    truth = write_frames(tmp_path, pan(length), 0)
    fr = load([str(tmp_path / n) for n in truth])
    prm = Params()
    prm.weights = load_weights(prm.win)
    shot = np.arange(length)
    assert shot_arrow(fr, shot, prm) == pytest.approx(-shot_arrow(fr, shot[::-1], prm), rel=1e-4, abs=1e-6)


def test_output_does_not_depend_on_filenames(tmp_path: Path) -> None:
    frames = pan()
    orders = []
    for seed in (1, 2):
        folder = tmp_path / str(seed)
        folder.mkdir()
        truth = write_frames(folder, frames, seed)
        orders.append([truth.index(n) for n in run(folder)])
    assert orders[0] == orders[1]


def test_one_grey_level_change_is_not_lost(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    base = (rng.random((288, 288)) * 200 + 20).astype(np.uint8)
    frames = []
    for t in range(8):
        im = base.copy()
        im[100, 100] += t
        frames.append(im)
    truth = write_frames(tmp_path, frames, 0)
    seq = [truth.index(n) for n in run(tmp_path)]
    assert seq in (list(range(8)), list(range(7, -1, -1)))


def test_tiny_frames(tmp_path: Path) -> None:
    for t in range(5):
        cv2.imwrite(str(tmp_path / f"{t}.png"), np.full((2, 2, 3), 40 * t, np.uint8))
    fr = load(sorted(str(p) for p in tmp_path.glob("*.png")))
    assert not np.isnan(distances(fr, 1.0, 0.0, 3, 6, 1.0, 2)).any()
    assert run(tmp_path) in ([f"{t}.png" for t in range(5)], [f"{t}.png" for t in range(4, -1, -1)])
