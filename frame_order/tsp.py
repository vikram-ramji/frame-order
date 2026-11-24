"""Shortest Hamiltonian path through the frames (open-path TSP).

Greedy edge matching for the start, then 2-opt and Or-opt local search with
k-nearest-neighbour candidate lists, compiled with numba.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _find(parent: np.ndarray, a: int) -> int:
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


@njit(cache=True)
def _greedy(d: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Greedy matching over candidate edges (already sorted by cost); then
    repeatedly join the cheapest pair of fragment endpoints."""
    n = d.shape[0]
    parent = np.arange(n)
    deg = np.zeros(n, np.int64)
    adj = -np.ones((n, 2), np.int64)
    edges = 0
    for e in range(len(rows)):
        a, b = rows[e], cols[e]
        if deg[a] >= 2 or deg[b] >= 2:
            continue
        ra, rb = _find(parent, a), _find(parent, b)
        if ra == rb:
            continue
        parent[ra] = rb
        adj[a, deg[a]] = b
        adj[b, deg[b]] = a
        deg[a] += 1
        deg[b] += 1
        edges += 1
        if edges == n - 1:
            break
    while edges < n - 1:
        ends = np.where(deg < 2)[0]
        best = np.inf
        ba = bb = -1
        for x in range(len(ends)):
            a = ends[x]
            ra = _find(parent, a)
            for y in range(x + 1, len(ends)):
                b = ends[y]
                if _find(parent, b) == ra:
                    continue
                if d[a, b] < best:
                    best = d[a, b]
                    ba, bb = a, b
        parent[_find(parent, ba)] = _find(parent, bb)
        adj[ba, deg[ba]] = bb
        adj[bb, deg[bb]] = ba
        deg[ba] += 1
        deg[bb] += 1
        edges += 1
    start = 0
    for i in range(n):
        if deg[i] <= 1:
            start = i
            break
    path = np.empty(n, np.int64)
    path[0] = start
    prev = -1
    cur = start
    for t in range(1, n):
        nxt = adj[cur, 0] if adj[cur, 0] != prev else adj[cur, 1]
        path[t] = nxt
        prev = cur
        cur = nxt
    return path


@njit(cache=True)
def _dd(d: np.ndarray, a: int, b: int) -> float:
    if a < 0 or b < 0:
        return 0.0
    return d[a, b]


@njit(cache=True)
def _reverse(p: np.ndarray, pos: np.ndarray, i: int, j: int) -> None:
    while i < j:
        a, b = p[i], p[j]
        p[i], p[j] = b, a
        pos[b] = i
        pos[a] = j
        i += 1
        j -= 1


@njit(cache=True)
def _two_opt(d: np.ndarray, p: np.ndarray, pos: np.ndarray, nbr: np.ndarray) -> bool:
    n = len(p)
    eps = 1e-9
    any_imp = False
    for a in range(n):
        for k in range(nbr.shape[1]):
            c = nbr[a, k]
            i = pos[a]
            j = pos[c]
            dac = d[a, c]
            if j > i + 1:
                # reverse p[i+1..j]: (a,a+)(c,c+) -> (a,c)(a+,c+)
                a1 = p[i + 1]
                c1 = p[j + 1] if j + 1 < n else -1
                gain = d[a, a1] + _dd(d, c, c1) - dac - _dd(d, a1, c1)
                if gain > eps:
                    _reverse(p, pos, i + 1, j)
                    any_imp = True
                    continue
            elif j < i - 1:
                # reverse p[j..i-1]: (c-,c)(a-,a) -> (c-,a-)(c,a)
                a0 = p[i - 1]
                c0 = p[j - 1] if j > 0 else -1
                gain = d[a0, a] + _dd(d, c0, c) - dac - _dd(d, c0, a0)
                if gain > eps:
                    _reverse(p, pos, j, i - 1)
                    any_imp = True
                    continue
    # free ends: reverse a prefix or a suffix
    for i in range(1, n - 1):
        if d[p[0], p[i + 1]] < d[p[i], p[i + 1]] - eps:
            _reverse(p, pos, 0, i)
            any_imp = True
        if d[p[i - 1], p[n - 1]] < d[p[i - 1], p[i]] - eps:
            _reverse(p, pos, i, n - 1)
            any_imp = True
    return any_imp


@njit(cache=True)
def _or_opt(d: np.ndarray, p: np.ndarray, pos: np.ndarray, nbr: np.ndarray, maxseg: int) -> bool:
    """Move a run of 1..maxseg frames (possibly reversed) next to one of its
    nearest neighbours."""
    n = len(p)
    eps = 1e-9
    any_imp = False
    buf = np.empty(maxseg, np.int64)
    for L in range(1, maxseg + 1):
        i = 0
        while i + L <= n:
            s0 = p[i]
            s1 = p[i + L - 1]
            prv = p[i - 1] if i > 0 else -1
            nxt = p[i + L] if i + L < n else -1
            rem = _dd(d, prv, s0) + _dd(d, s1, nxt) - _dd(d, prv, nxt)
            if rem <= eps:
                i += 1
                continue
            best = rem - eps
            bc = -1
            be = -1
            bend = -1
            for side in range(2):
                end = s0 if side == 0 else s1
                other = s1 if side == 0 else s0
                for k in range(nbr.shape[1]):
                    c = nbr[end, k]
                    j = pos[c]
                    if i <= j < i + L:
                        continue
                    for dj in (-1, 1):
                        cj = j + dj
                        if i <= cj < i + L:
                            continue
                        e = p[cj] if 0 <= cj < n else -1
                        # gap after removal: (c, e) might be (prv, nxt)
                        add = d[c, end] + _dd(d, other, e) - _dd(d, c, e)
                        if (c == prv and e == nxt) or (c == nxt and e == prv):
                            continue
                        if add < best:
                            best = add
                            bc, be, bend = c, e, end
            if bc < 0:
                i += 1
                continue
            # apply: take segment out, oriented so that bend is first
            for t in range(L):
                buf[t] = p[i + t]
            if buf[0] != bend:
                buf[:L] = buf[:L][::-1].copy()
            # compact p without the segment
            q = np.empty(n - L, np.int64)
            q[:i] = p[:i]
            q[i:] = p[i + L :]
            jc = -1
            for t in range(n - L):
                if q[t] == bc:
                    jc = t
                    break
            if be >= 0 and jc + 1 < n - L and q[jc + 1] == be:
                # insert after c: c, seg(bend..), e
                ins = jc + 1
                p[:ins] = q[:ins]
                p[ins : ins + L] = buf[:L]
                p[ins + L :] = q[ins:]
            elif be >= 0:
                # e is before c: e, seg reversed (..bend), c
                ins = jc
                p[:ins] = q[:ins]
                p[ins : ins + L] = buf[:L][::-1]
                p[ins + L :] = q[ins:]
            elif jc == 0:
                # c is the first frame and seg goes before it
                p[:L] = buf[:L][::-1]
                p[L:] = q
            else:
                # c is the last frame and seg goes after it
                p[: n - L] = q
                p[n - L :] = buf[:L]
            for t in range(n):
                pos[p[t]] = t
            any_imp = True
            i += 1
    return any_imp


def _path_cost(d: np.ndarray, p: np.ndarray) -> float:
    return float(d[p[:-1], p[1:]].sum())


def solve(d: np.ndarray, k: int = 12, rounds: int = 100) -> np.ndarray:
    """Return a short open path visiting every node once."""
    n = len(d)
    if n <= 2:
        return np.arange(n)
    k = min(k, n - 1)
    dd = d.copy()
    np.fill_diagonal(dd, np.inf)
    nbr = np.argpartition(dd, k - 1, axis=1)[:, :k]
    # sort each neighbour list by distance
    nbr = np.take_along_axis(nbr, np.argsort(np.take_along_axis(dd, nbr, 1), axis=1), 1).astype(np.int64)
    r = np.repeat(np.arange(n), k)
    c = nbr.ravel()
    pairs = np.unique(np.minimum(r, c) * n + np.maximum(r, c))
    rows, cols = pairs // n, pairs % n
    o = np.argsort(d[rows, cols], kind="stable")
    d64 = np.ascontiguousarray(d, dtype=np.float64)
    p = _greedy(d64, rows[o].astype(np.int64), cols[o].astype(np.int64))
    pos = np.empty(n, np.int64)
    pos[p] = np.arange(n)
    for _ in range(rounds):
        a = _two_opt(d64, p, pos, nbr)
        b = _or_opt(d64, p, pos, nbr, 3)
        if not (a or b):
            break
    return p
