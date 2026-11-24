from __future__ import annotations

import os
import pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from frame_order import arrow
from train2 import true_shots, SYNTH, group
from sklearn.linear_model import LogisticRegression
HERE = Path(os.environ.get("FRAME_WORK", Path(__file__).resolve().parent / "work"))
rows = []
for p in sorted((HERE / "cache").glob("*.npz")):
    if p.stem in SYNTH: continue
    g = group(p.stem); w = np.load(HERE / f"arrow_cv48/{g}.npy")
    z = np.load(p); th, cr, st = z["thumbs"].astype(np.float32), z["crops"], z["stats"]
    for s, e in true_shots(th, st):
        ser = arrow.series(cr, st, np.arange(s, e))
        h = ser[0]
        ch = (h[0] - np.median(h[1:5])) - (h[-1] - np.median(h[-5:-1]))
        rows.append((g, arrow.run_score(ser, w, 48), ch / (np.median(np.abs(np.diff(h))) + 1e-3), e - s))
pickle.dump(rows, open(HERE / "combo_rows.pkl", "wb"))
G = np.array([r[0] for r in rows]); X = np.array([[r[1], r[2]] for r in rows])
print("window only", np.mean(X[:, 0] > 0), " start only", np.mean(X[:, 1] > 0))
for clip in (3, 5, 10):
    Xc = np.c_[X[:, 0], np.clip(X[:, 1], -clip, clip)]
    acc = []
    for g in sorted(set(G)):
        tr = G != g
        Xa = np.r_[Xc[tr], -Xc[tr]]; ya = np.r_[np.ones(tr.sum()), np.zeros(tr.sum())]
        lr = LogisticRegression(fit_intercept=False).fit(Xa, ya)
        acc += list(Xc[~tr] @ lr.coef_[0] > 0)
    lr = LogisticRegression(fit_intercept=False).fit(np.r_[Xc, -Xc], np.r_[np.ones(len(Xc)), np.zeros(len(Xc))])
    print(f"clip={clip} combined CV={np.mean(acc):.3f} coef={lr.coef_[0]}")
