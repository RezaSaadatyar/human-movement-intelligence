"""Trial-local filters, planar angles and measurement summaries."""

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, butter, sosfiltfilt
from scipy.ndimage import median_filter, uniform_filter1d
from movi_source import NAMES, OUT

FILTERS = ("raw", "moving", "median", "butter", "savgol", "kalman")
TRIPLES = {"elbow": (0, 2, 4), "hip": (0, 6, 8), "knee": (6, 8, 10)}


def kalman(z, fps):
    dt = 1 / fps
    F = np.array([[1, dt], [0, 1]])
    g = np.array([dt * dt / 2, dt])
    Q = 1200**2 * np.outer(g, g)
    state = np.vstack([z[0], np.zeros(2)])
    P = np.diag([25.0, 1e5])
    values = []
    for point in z:
        state = F @ state
        P = F @ P @ F.T + Q
        K = P[:, 0] / (P[0, 0] + 25)
        state += K[:, None] * (point - state[0])
        P -= np.outer(K, P[0])
        values.append(state[0].copy())
    return np.array(values)


def filtered(x, method, fps, moving_window=5):
    if moving_window < 3 or moving_window % 2 == 0:
        raise ValueError("Use an odd window of at least three frames")
    if method not in FILTERS:
        raise ValueError(method)
    y = x[:, :, :2].copy()
    if method == "raw":
        return y
    for j in range(y.shape[1]):
        good = np.isfinite(y[:, j]).all(-1)
        edges = np.flatnonzero(np.diff(np.r_[False, good, False].astype(int)))
        for a, b in edges.reshape(-1, 2):
            z = y[a:b, j]
            if len(z) < (moving_window if method == "moving" else 5):
                continue
            if method == "moving":
                v = uniform_filter1d(z, moving_window, axis=0, mode="nearest")
            if method == "median":
                v = median_filter(z, (5, 1), mode="nearest")
            if method == "savgol":
                v = savgol_filter(z, 5, 2, axis=0)
            if method == "kalman":
                v = kalman(z, fps)
            if method == "butter":
                if len(z) <= 15:
                    continue
                v = sosfiltfilt(butter(4, 6, fs=fps, output="sos"), z, axis=0)
            y[a:b, j] = v
    return y


def angles(x):
    out = {}
    for name, (a, b, c) in TRIPLES.items():
        for side, label in enumerate(["left", "right"]):
            u = x[:, a + side] - x[:, b + side]
            v = x[:, c + side] - x[:, b + side]
            den = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
            out[label + "_" + name] = np.degrees(
                np.arccos(
                    np.clip((u * v).sum(-1) / np.where(den > 1e-6, den, np.nan), -1, 1)
                )
            )
    return out


def mean(x):
    return np.nanmean(x) if np.isfinite(x).any() else np.nan


def norms(x):
    return np.linalg.norm(x, axis=-1)


def globalscore(r, p, y):
    d = norms(p - y)
    valid = np.isfinite(d)
    q = d[valid]
    n = np.isfinite(y).all(-1).sum()
    diff = p - y
    diag = np.hypot(r.h, r.w)
    a, b = angles(p), angles(y)
    e = np.stack([a[k] - b[k] for k in a], axis=1)
    return dict(
        key=r.key,
        actor=r.actor,
        task=r.task,
        view=r.view,
        role=r.role,
        n_ref=n,
        n_pair=len(q),
        coverage=len(q) / n if n else np.nan,
        median_px=np.median(q) if len(q) else np.nan,
        median_pct_diagonal=100 * np.median(q) / diag if len(q) else np.nan,
        mpjpe_px=mean(q),
        nme=mean(q) / diag,
        rmse_px=np.sqrt(mean(q**2)),
        pck_005=(q <= 0.05 * diag).sum() / n if n else np.nan,
        p90_px=np.percentile(q, 90) if len(q) else np.nan,
        p95_px=np.percentile(q, 95) if len(q) else np.nan,
        angle_mae=mean(abs(e)),
        angle_rmse=np.sqrt(mean(e**2)),
        velocity_error_px_s=mean(norms(np.diff(diff, axis=0))) * r.fps,
        acceleration_error_px_s2=mean(norms(np.diff(diff, 2, axis=0))) * r.fps**2,
        jitter_px=mean(norms(np.diff(p, 2, axis=0))),
    )


def details(r, x, p, y):
    f = np.arange(r.start, r.stop)
    joints = pd.DataFrame(
        dict(
            frame=np.repeat(f, 12),
            joint=np.tile(NAMES, len(p)),
            u=p[:, :, 0].ravel(),
            v=p[:, :, 1].ravel(),
            score=x[:, :, 2].ravel(),
            u_ref=y[:, :, 0].ravel(),
            v_ref=y[:, :, 1].ravel(),
            error_px=norms(p - y).ravel(),
        )
    )
    a, b = angles(p), angles(y)
    angle = pd.concat(
        [
            pd.DataFrame(dict(frame=f, angle=k, estimate=a[k], reference=b[k]))
            for k in a
        ],
        ignore_index=True,
    )
    return joints, angle


def export(data, engine, method, pred, folder):
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    for (r, x, y), p in zip(data, pred, strict=True):
        j, a = details(r, x, p, y)
        j.to_parquet(folder / (r.key + "_joints.parquet"), index=False)
        a.to_parquet(folder / (r.key + "_angles.parquet"), index=False)
        results.append(dict(**globalscore(r, p, y), engine=engine, method=method))
    return pd.DataFrame(results)


def baseline(data, engine, method):
    return export(
        data,
        engine,
        method,
        [filtered(x, method, r.fps) for r, x, _ in data],
        OUT / ("02_raw" if method == "raw" else "03_filters") / engine / method,
    )
