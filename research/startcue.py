from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from frame_order import arrow
from train2 import true_shots, SYNTH
HERE = Path(os.environ.get("FRAME_WORK", Path(__file__).resolve().parent / "work"))
res = {k: [] for k in ("h", "same", "e", "combo")}
for p in sorted((HERE / "cache").glob("*.npz")):
    if p.stem in SYNTH: continue
    z = np.load(p); th, cr, st = z["thumbs"].astype(np.float32), z["crops"], z["stats"]
    for s, e in true_shots(th, st):
        ser = arrow.series(cr, st, np.arange(s, e))
        h, e1, same = ser[0], ser[3], ser[5]
        # start: first frame sharper than the next few; end: last frame not
        ch = (h[0] - np.median(h[1:5])) - (h[-1] - np.median(h[-5:-1]))
        # start: frame 1 copies frame 0 (high same); end: no special copy
        cs = (same[0] - np.median(same[1:5])) - (same[-1] - np.median(same[-5:-1]))
        ce = -((e1[0] - np.median(e1[1:5])) - (e1[-1] - np.median(e1[-5:-1])))
        res["h"].append(ch > 0); res["same"].append(cs > 0); res["e"].append(ce > 0)
        res["combo"].append(np.sign(ch) + np.sign(cs) + np.sign(ce) > 0)
print({k: f"{np.mean(v):.3f} n={len(v)}" for k, v in res.items()})
