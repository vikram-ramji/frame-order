"""Arrow of time: which way does an ordered run of frames play forwards?

The cues are forensic. Lossy codecs are not time-symmetric:

* a keyframe (I-frame) is coded fresh, so its sharpness and noise jump, then
  the predicted frames that follow copy its detail and decay slowly towards
  the next keyframe (a sawtooth that only reads one way);
* predicted frames copy pixels exactly from earlier frames (skip blocks), so
  a keyframe shares no exact pixels with the frames before it but many with
  the frames after it;
* the frame after a keyframe changes little from it, while the frame before
  it changes a lot (a new keyframe replaces the old noise).

We measure per-frame and per-transition series at full resolution, build
features that flip sign exactly when the sequence is reversed, and score
them with a linear model without intercept, so that
score(reversed run) == -score(run) by construction.
"""
from __future__ import annotations

import numpy as np

LAGS = (1, 2, 3, 4)


def _hp(c: np.ndarray) -> np.ndarray:
    """High-pass (Laplacian) of crops, shape (..., h, w)."""
    c = c.astype(np.float32)
    return 4 * c[..., 1:-1, 1:-1] - c[..., :-2, 1:-1] - c[..., 2:, 1:-1] - c[..., 1:-1, :-2] - c[..., 1:-1, 2:]


def series(crops: np.ndarray, stats: np.ndarray, order: np.ndarray) -> list[np.ndarray]:
    """Time series measured along `order`.

    crops: (N, G, c, c) uint8 full-resolution crops
    stats: (N, S) per-frame stats; column 0 = log HF energy, 1 = log blockiness
    Returns a list of 1-D series; series i has length len(order) - lag_i.
    """
    order = np.asarray(order)
    s = stats[order]
    L = len(order)
    lag_max = max(LAGS)
    hf = np.empty(L, np.float32)
    lag = {k: np.empty((3, max(0, L - k)), np.float32) for k in LAGS}
    # Work through the run in chunks so a long shot never holds all its
    # crops in int16/float32 at once (memory stays flat in the shot length).
    chunk = 256
    for t0 in range(0, L, chunk):
        t1 = min(L, t0 + chunk)
        c = crops[order[t0 : min(L, t1 + lag_max)]]
        hp = _hp(c)
        hf[t0:t1] = np.abs(hp[: t1 - t0]).mean(axis=(1, 2, 3))
        ci = c.astype(np.int16)
        for k in LAGS:
            m = min(t1, L - k) - t0  # pairs (t, t+k) starting in this chunk
            if m <= 0:
                continue
            a, b = ci[:m], ci[k : k + m]
            lag[k][0, t0 : t0 + m] = np.abs(a - b).mean(axis=(1, 2, 3))
            lag[k][1, t0 : t0 + m] = np.abs(hp[:m] - hp[k : k + m]).mean(axis=(1, 2, 3))
            lag[k][2, t0 : t0 + m] = (a == b).mean(axis=(1, 2, 3))
    out = [
        s[:, 0].astype(np.float32),
        s[:, 1].astype(np.float32),
        np.log(hf + 1e-3).astype(np.float32),
    ]
    for k in LAGS:
        out.append(np.log(lag[k][0] + 0.5).astype(np.float32))
        out.append(np.log(lag[k][1] + 0.5).astype(np.float32))
        out.append(np.log(lag[k][2] + 0.01).astype(np.float32))
    return out


def _detrend(x: np.ndarray, w: int = 9) -> np.ndarray:
    """Remove slow content changes, keep the frame-to-frame codec texture."""
    n = len(x)
    if n < 3:
        return np.zeros_like(x)
    if n < w:
        w = n if n % 2 else n - 1
    pad = w // 2
    xp = np.pad(x, pad, mode="reflect")
    win = np.lib.stride_tricks.sliding_window_view(xp, w)
    y = x - np.median(win, axis=-1)
    mad = np.median(np.abs(y)) * 1.4826 + 1e-3
    return np.clip(y / mad, -8, 8)


def _feats(S: np.ndarray) -> np.ndarray:
    """S: (k, m) aligned, detrended series."""
    m = S.shape[1]
    out = []
    for x in S:
        dx = np.diff(x)
        sd = dx.std() + 1e-6
        out.append(float((dx**3).mean() / sd**3))
        out.append(float((dx[:-1] ** 2 * dx[1:]).mean() / sd**3) if len(dx) > 1 else 0.0)
        # jump-and-decay around spikes of this series
        acc = wsum = 0.0
        for t in range(3, m - 3):
            wt = x[t] - 2.0
            if wt > 0:
                acc += wt * (x[t + 1 : t + 4].mean() - x[t - 3 : t].mean())
                wsum += wt
        out.append(acc / (wsum + 1e-6))
    for k in (1, 2, 3):
        if m <= k:
            out.extend([0.0] * len(S) * len(S))
            continue
        cc = S[:, :-k] @ S[:, k:].T / (m - k)  # cc[i, j] = mean(S_i[t] * S_j[t+k])
        out.extend(cc.ravel().tolist())
    return np.asarray(out, dtype=np.float32)


BASE = (0, 1, 2, 3, 4, 5)  # h, blockiness, crop HF, then lag-1 diff, HF diff, same


def _stack(ser: list[np.ndarray]) -> np.ndarray:
    ser = [ser[i] for i in BASE]
    m = min(len(x) for x in ser)
    return np.stack([_detrend(x[:m]) for x in ser]) if m > 0 else np.zeros((len(ser), 0), np.float32)


def _robust_z(x: np.ndarray, w: int = 15) -> np.ndarray:
    n = len(x)
    if n < 5:
        return np.zeros_like(x)
    w = min(w, n if n % 2 else n - 1)
    xp = np.pad(x, w // 2, mode="reflect")
    win = np.lib.stride_tricks.sliding_window_view(xp, w)
    med = np.median(win, axis=-1)
    mad = np.median(np.abs(win - med[:, None]), axis=-1) * 1.4826 + 1e-3
    return (x - med) / mad


def _gop(ser: list[np.ndarray]) -> np.ndarray:
    """Explicit codec-structure features (not antisymmetrised yet)."""
    h, same = ser[0], ser[5]
    e = ser[3]
    n = len(h)
    out = []
    if n < 12:
        return np.zeros(12, np.float32)
    # fresh edges: transitions sharing unusually few exact pixels / big change
    fz = np.maximum(-_robust_z(same), 0) + np.maximum(_robust_z(e), 0)  # edge t: frames t, t+1
    step = copy = wsum = 0.0
    step_far = 0.0
    for t in range(3, len(fz) - 3):
        w = fz[t] - 3.0
        if w <= 0:
            continue
        w = min(w, 10.0)
        step += w * (h[t + 1 : t + 4].mean() - h[t - 2 : t + 1].mean())
        step_far += w * (h[t + 1 : t + 9].mean() - h[max(0, t - 7) : t + 1].mean())
        copy += w * (same[t + 1] - same[t - 1])
        wsum += w
    out += [step / (wsum + 1e-6), step_far / (wsum + 1e-6), copy / (wsum + 1e-6), np.log1p(wsum)]
    # slow drift between fresh edges: forwards, sharpness decays through a GOP
    hz = h - np.convolve(h, np.ones(31) / 31, mode="same") if n > 40 else h - h.mean()
    dh = np.diff(hz)
    out.append(float(np.mean(np.sign(dh))))  # many small decays, few big rises
    sd = dh.std() + 1e-6
    out.append(float(np.mean(np.clip(dh / sd, -4, 4) ** 3)))
    # mini-GOP phase profile: fold the detrended series on the P-frame period
    hd = _detrend(h, 9)
    best_p, best_r = 0, 0.0
    for p in range(2, 9):
        if n < 3 * p:
            break
        a_, b_ = hd[:-p], hd[p:]
        if a_.std() < 1e-6 or b_.std() < 1e-6:
            continue
        r = float(np.corrcoef(a_, b_)[0, 1])
        if r > best_r:
            best_p, best_r = p, r
    prof = np.zeros(6, np.float32)
    if best_p >= 3 and best_r > 0.15:
        p = best_p
        m = (n // p) * p
        fold = hd[:m].reshape(-1, p).mean(0)
        ph = int(np.argmax(fold))  # phase of the reference (P) frames
        fold = np.roll(fold, -ph)  # fold[0] = P frame
        sd_ = _detrend(same, 9)
        mm = (len(sd_) // p) * p
        fs = np.roll(sd_[:mm].reshape(-1, p).mean(0), -ph)
        prof[0] = fold[1] - fold[p - 1]  # first B after P vs last B before P
        prof[1] = (fold[1:].argmin() + 1) / p - 0.5 if p > 2 else 0  # where the dip sits
        prof[2] = fs[0] - fs[p - 1]  # same(P, next) vs same(prev, P)
        prof[3] = fs[1] - fs[p - 2] if p > 3 else 0
        prof[4] = best_r
        prof[5] = 1.0
    out += prof.tolist()
    return np.asarray(out, dtype=np.float32)


def features(ser: list[np.ndarray]) -> np.ndarray:
    """Antisymmetric features of an ordered run: f(reversed) == -f(run)."""
    rser = [x[::-1].copy() for x in ser]
    fwd = np.concatenate([_feats(_stack(ser)), _gop(ser)])
    rev = np.concatenate([_feats(_stack(rser)), _gop(rser)])
    return fwd - rev


def windows(ser: list[np.ndarray], win: int) -> list[list[np.ndarray]]:
    L = len(ser[0])
    if L <= win:
        return [ser]
    out = []
    step = win // 2
    fwd = range(0, L - win + 1, step)
    # Mirror every start, so a reversed run is cut into exactly the same
    # windows (reversed) and its total score is exactly the negation.
    starts = sorted(set(fwd) | {L - win - s for s in fwd})
    for s in starts:
        out.append([x[s : s + win - (L - len(x))] for x in ser])
    return out


def run_score(ser: list[np.ndarray], w: np.ndarray, win: int = 48) -> float:
    """Sum of model scores over overlapping windows of a run (positive =
    the run plays forwards as given)."""
    if len(ser[0]) < 8:
        return 0.0
    return float(sum(features(x) @ w for x in windows(ser, win)))
