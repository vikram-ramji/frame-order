"""Score a predicted order against ground truth.

usage: score.py <set-name> <predicted-order-file>
"""
from __future__ import annotations

import os

import sys
from pathlib import Path

ROOT = Path(os.environ.get("FRAME_WORK", Path(__file__).resolve().parent / "work")) / "sets"


def kendall_tau(seq: list[int]) -> float:
    # O(n log n) via merge sort inversion count
    def sort(a: list[int]) -> tuple[list[int], int]:
        if len(a) <= 1:
            return a, 0
        m = len(a) // 2
        left, x = sort(a[:m])
        right, y = sort(a[m:])
        out, inv, i, j = [], x + y, 0, 0
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                out.append(left[i]); i += 1
            else:
                out.append(right[j]); j += 1; inv += len(left) - i
        out += left[i:] + right[j:]
        return out, inv

    n = len(seq)
    _, inv = sort(seq)
    pairs = n * (n - 1) // 2
    return 1 - 2 * inv / pairs if pairs else 1.0


def score(name: str, pred: list[str]) -> dict[str, float]:
    truth = (ROOT / f"{name}.truth").read_text().split()
    idx = {n: i for i, n in enumerate(truth)}
    assert sorted(pred) == sorted(truth), "prediction is not a permutation"
    seq = [idx[n] for n in pred]
    adj = sum(abs(a - b) == 1 for a, b in zip(seq, seq[1:])) / max(1, len(seq) - 1)
    fwd = sum(b - a == 1 for a, b in zip(seq, seq[1:])) / max(1, len(seq) - 1)
    return {"n": len(seq), "adj": adj, "fwd": fwd, "tau": kendall_tau(seq), "exact": float(seq == sorted(seq))}


if __name__ == "__main__":
    name, path = sys.argv[1], sys.argv[2]
    s = score(name, Path(path).read_text().split())
    print(f"{name:10s} n={s['n']:5d} adj={s['adj']:.3f} fwd={s['fwd']:.3f} tau={s['tau']:+.3f} exact={int(s['exact'])}")
    if len(sys.argv) > 3:
        truth = (ROOT / f"{name}.truth").read_text().split()
        idx = {n: i for i, n in enumerate(truth)}
        seq = [idx[n] for n in Path(path).read_text().split()]
        runs, start = [], 0
        for k in range(1, len(seq) + 1):
            if k == len(seq) or abs(seq[k] - seq[k - 1]) != 1 or (k - start > 1 and (seq[k] - seq[k - 1]) != (seq[start + 1] - seq[start])):
                runs.append((seq[start], seq[k - 1]))
                start = k
        print("runs:", " ".join(f"{a}->{b}" for a, b in runs))
