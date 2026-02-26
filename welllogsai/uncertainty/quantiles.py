from __future__ import annotations

import numpy as np


def quantiles(x: np.ndarray, qs: tuple[float, ...] = (0.1, 0.5, 0.9), axis: int = 0) -> dict[float, np.ndarray]:
    x = np.asarray(x, dtype=np.float32)
    out: dict[float, np.ndarray] = {}
    for q in qs:
        out[float(q)] = np.quantile(x, q, axis=axis).astype(np.float32)
    return out


def interval_coverage(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float32)
    lo = np.asarray(lo, dtype=np.float32)
    hi = np.asarray(hi, dtype=np.float32)
    m = np.isfinite(y_true) & np.isfinite(lo) & np.isfinite(hi)
    if m.sum() == 0:
        return float("nan")
    inside = (y_true[m] >= lo[m]) & (y_true[m] <= hi[m])
    return float(np.mean(inside))
