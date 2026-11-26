"""Direction model on the full corpus, grouped CV by source clip.

usage: train2.py [win]  -> prints CV for linear and boosted models, saves
arrow_w<win>.npy (final linear weights) and arrow_cv<win>/<group>.npy
"""
from __future__ import annotations

import os

import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from frame_order import arrow  # noqa: E402

HERE = Path(os.environ.get("FRAME_WORK", Path(__file__).resolve().parent / "work"))
WIN = int(sys.argv[1]) if __name__ == "__main__" and len(sys.argv) > 1 else 48  # window length
SYNTH = {"gifdemo", "mandel", "testsrc", "life"}


def group(name: str) -> str:
    import re

    base = name.split("__")[0]
    m = re.match(r"(tos_a|tos_b|sintel)", base)
    return m.group(1) if m else base


def true_shots(thumbs, stats):
    x = thumbs.reshape(len(thumbs), -1)
    d = np.sqrt(((x[1:] - x[:-1]) ** 2).mean(1))
    med = np.median(d) + 1e-4
    cuts = [i + 1 for i, v in enumerate(d) if v > max(5 * med, 0.06)]
    b = [0, *cuts, len(thumbs)]
    return [(s, e) for s, e in zip(b, b[1:]) if e - s >= 24 and stats[s:e, 3].mean() > 0.03]


def one(name: str):
    z = np.load(HERE / "cache" / f"{name}.npz")
    th, cr, st = z["thumbs"].astype(np.float32), z["crops"], z["stats"]
    rows = []
    for k, (s, e) in enumerate(true_shots(th, st)):
        ser = arrow.series(cr, st, np.arange(s, e))
        for x in arrow.windows(ser, WIN):
            rows.append((group(name), name, k, arrow.features(x)))
    return rows


def build():
    p = HERE / f"rows2_{WIN}.pkl"
    if p.exists():
        return pickle.load(open(p, "rb"))
    names = sorted(q.stem for q in (HERE / "cache").glob("*.npz") if q.stem not in SYNTH)
    rows = []
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(one, names):
            rows += r
    pickle.dump(rows, open(p, "wb"))
    return rows


def fit_lin(X, C):
    from sklearn.linear_model import LogisticRegression

    Xa = np.concatenate([X, -X])
    ya = np.r_[np.ones(len(X)), np.zeros(len(X))]
    sd = Xa.std(0) + 1e-6
    lr = LogisticRegression(C=C, fit_intercept=False, max_iter=5000).fit(Xa / sd, ya)
    w = lr.coef_[0] / sd
    return lambda Z: Z @ w, w


def fit_gbm(X):
    from sklearn.ensemble import HistGradientBoostingClassifier

    Xa = np.concatenate([X, -X])
    ya = np.r_[np.ones(len(X)), np.zeros(len(X))]
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0).fit(Xa, ya)
    f = lambda Z: m.decision_function(Z) - m.decision_function(-Z)  # noqa: E731
    return f, m


if __name__ == "__main__":
    rows = build()
    X = np.stack([r[3] for r in rows]).astype(np.float64)
    G = np.array([r[0] for r in rows])
    SH = np.array([f"{r[1]}#{r[2]}" for r in rows])
    SET = np.array([r[1] for r in rows])
    groups = sorted(set(G))
    print(f"windows={len(rows)} shots={len(set(SH))} groups={len(groups)} feats={X.shape[1]}", flush=True)
    models = {"lin0.01": lambda X: fit_lin(X, 0.01)[0], "lin0.1": lambda X: fit_lin(X, 0.1)[0], "gbm": lambda X: fit_gbm(X)[0]}
    for mname, fitter in models.items():
        accw, accs = [], []
        bycodec: dict[str, list] = {}
        for g in groups:
            f = fitter(X[G != g])
            sc = f(X[G == g])
            accw += list(sc > 0)
            sh = SH[G == g]
            for s in set(sh):
                ok = sc[sh == s].sum() > 0
                accs.append(ok)
                codec = s.split("#")[0].split("__")[1] if "__" in s else "orig"
                codec = "rand" if codec.startswith("r") and codec[1:].isdigit() else codec
                bycodec.setdefault(codec, []).append(ok)
        print(f"{mname:8s} window={np.mean(accw):.3f} shot={np.mean(accs):.3f}  " +
              " ".join(f"{k}={np.mean(v):.2f}" for k, v in sorted(bycodec.items())), flush=True)
    _, w = fit_lin(X, 0.1)
    np.save(HERE / f"arrow_w{WIN}.npy", w)
    out = HERE / f"arrow_cv{WIN}"
    out.mkdir(exist_ok=True)
    for g in groups:
        np.save(out / f"{g}.npy", fit_lin(X[G != g], 0.1)[1])
