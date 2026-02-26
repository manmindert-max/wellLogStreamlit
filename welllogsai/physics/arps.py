from __future__ import annotations

import numpy as np


def arps_rate_np(
    t: np.ndarray,
    qi: np.ndarray,
    di: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """
    Vectorized Arps decline rate q(t).

    Parameters
    - t: shape (T,) time in months (or any consistent units)
    - qi, di, b: broadcastable arrays (e.g., (N,S) each)

    Returns
    - q: broadcast(qi, di, b) + time -> (..., T)
    """
    t = np.asarray(t, dtype=np.float32)
    qi = np.asarray(qi, dtype=np.float32)
    di = np.asarray(di, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    t_b = t.reshape((1,) * qi.ndim + (t.size,))
    qi_b = qi[..., None]
    di_b = di[..., None]
    b_b = b[..., None]

    exp_mask = np.isclose(b_b, 0.0)
    q_exp = qi_b * np.exp(-di_b * t_b)

    denom = (1.0 + b_b * di_b * t_b).clip(min=1e-6)
    q_hyp = qi_b / np.power(denom, 1.0 / b_b.clip(min=1e-6))

    return np.where(exp_mask, q_exp, q_hyp).astype(np.float32)


def eur_discrete_np(q: np.ndarray, dt: float = 1.0) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    return (q.sum(axis=-1) * np.float32(dt)).astype(np.float32)

