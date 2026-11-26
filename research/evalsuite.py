"""End-to-end evaluation on cached features with leave-one-group-out arrow
weights.  usage: evalsuite.py [suite] [key=value param overrides...]"""
from __future__ import annotations

import os

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from frame_order import pipeline as P  # noqa: E402
from frame_order.features import Frames  # noqa: E402

from cache import get  # noqa: E402
from feat import ROOT  # noqa: E402
from score import kendall_tau  # noqa: E402
from train2 import group  # noqa: E402

HERE = Path(os.environ.get("FRAME_WORK", Path(__file__).resolve().parent / "work"))
SUITES = {
    "quick": ["sintel", "tos_a", "tos_b", "tos_a_hevc", "tos_b_g30", "life",
              "tos_70__x264", "tos_230__vp9", "tos_450__mpeg4", "ed_60__x264", "ed_340__x265", "ed_480__lossless",
              "tos_520__x264g30", "tos_160__mpeg2", "ed_200__x264nob", "tos_380__lossless"],
}
SUITES["all"] = sorted(p.stem for p in ROOT.glob("*.truth"))
SUITES["corpus"] = sorted(p.stem for p in (HERE / "cache").glob("*__r[012].npz"))


def run(args):
    name, overrides = args
    th, cr, st = get(name)
    n = len(st)
    perm = np.random.default_rng(abs(hash(name)) % 2**32).permutation(n)  # perm[i] = true index of loaded i
    fr = Frames(th[perm], cr[perm], st[perm])
    prm = P.Params(**overrides)
    w = HERE / f"arrow_cv{prm.win}" / f"{group(name)}.npy"
    prm.weights = np.load(w) if w.exists() else None
    from frame_order import arrow as _A
    if prm.weights is not None and len(prm.weights) != len(_A.features(_A.series(cr[:20], st[:20], np.arange(20)))):
        prm.weights = None
    t0 = time.time()
    order = P.order_loaded(fr, prm)
    dt = time.time() - t0
    from frame_order import tsp
    from frame_order.features import distances
    pth = tsp.solve(distances(fr, prm.crop_weight, prm.crop_blur, prm.grid, prm.keep, prm.change_weight, prm.change_thr))
    tadj = float(np.mean(np.abs(np.diff(perm[pth])) == 1))
    seq = perm[np.asarray(order)]
    dif = np.diff(seq)
    return name, n, float(np.mean(np.abs(dif) == 1)), float(np.mean(dif == 1)), kendall_tau(seq.tolist()), dt, tadj


if __name__ == "__main__":
    suite = "quick"
    overrides = {}
    for a in sys.argv[1:]:
        if "=" in a:
            k, v = a.split("=", 1)
            overrides[k] = type(getattr(P.Params(), k))(v)
        else:
            suite = a
    names = SUITES.get(suite, [suite])
    with ProcessPoolExecutor(5) as ex:
        res = list(ex.map(run, [(n, overrides) for n in names]))
    for name, n, adj, fwd, tau, dt, tadj in res:
        if len(res) <= 20:
            print(f"{name:20s} n={n:5d} tsp={tadj:.3f} adj={adj:.3f} fwd={fwd:.3f} tau={tau:+.3f} {dt:5.1f}s")
    a = np.array([r[2:5] for r in res]); ta = np.mean([r[6] for r in res])
    print(f"MEAN over {len(res)}: tsp={ta:.3f} adj={a[:,0].mean():.3f} fwd={a[:,1].mean():.3f} tau={a[:,2].mean():+.3f} |tau|={np.abs(a[:,2]).mean():.3f}  {overrides}")
