from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from welllogsai.metrics import mae, rmse
from welllogsai.physics.arps import arps_rate_np


@dataclass(frozen=True)
class ArpsParams:
    qi: float
    di: float
    b: float


def _initial_guess(t: np.ndarray, q: np.ndarray) -> tuple[float, float, float]:
    q0 = float(max(q[0], 1e-3))
    q_end = float(max(q[-1], 1e-3))
    dt = float(max(t[-1] - t[0], 1.0))

    di0 = float(np.clip(np.log(q0 / q_end) / dt, 0.005, 0.25))
    b0 = 0.7
    return q0, di0, b0


def fit_arps_params_ls(
    t: np.ndarray,
    q_obs: np.ndarray,
    *,
    b_bounds: tuple[float, float] = (0.0, 1.5),
    di_bounds: tuple[float, float] = (1e-4, 2.0),
    qi_bounds: tuple[float, float] = (1e-6, 1e9),
) -> ArpsParams:
    t = np.asarray(t, dtype=np.float32)
    q_obs = np.asarray(q_obs, dtype=np.float32)
    if t.ndim != 1 or q_obs.ndim != 1:
        raise ValueError("t and q_obs must be 1D")
    if t.size != q_obs.size:
        raise ValueError("t and q_obs must have same length")

    m = np.isfinite(t) & np.isfinite(q_obs)
    t = t[m]
    q_obs = q_obs[m]
    if t.size < 6:
        qi0 = float(np.nanmax(q_obs)) if q_obs.size else 1.0
        return ArpsParams(qi=max(qi0, 1e-3), di=0.05, b=0.7)

    q_floor = np.float32(1e-3)
    q_obs_c = np.clip(q_obs, q_floor, None)

    x0 = np.array(_initial_guess(t, q_obs_c), dtype=np.float32)
    lb = np.array([qi_bounds[0], di_bounds[0], b_bounds[0]], dtype=np.float32)
    ub = np.array([qi_bounds[1], di_bounds[1], b_bounds[1]], dtype=np.float32)

    def residuals(x: np.ndarray) -> np.ndarray:
        qi, di, b = x.astype(np.float32)
        q_pred = arps_rate_np(t, qi=np.array(qi), di=np.array(di), b=np.array(b)).reshape(-1)
        q_pred_c = np.clip(q_pred, q_floor, None)
        return (np.log(q_pred_c) - np.log(q_obs_c)).astype(np.float32)

    res = least_squares(
        residuals,
        x0=x0,
        bounds=(lb, ub),
        method="trf",
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
        max_nfev=2_000,
    )
    qi_hat, di_hat, b_hat = res.x.tolist()
    return ArpsParams(qi=float(qi_hat), di=float(di_hat), b=float(b_hat))


def fit_arps_params_regularized_ls(
    t: np.ndarray,
    q_obs: np.ndarray,
    prior: ArpsParams,
    *,
    lambda_reg: float = 1.0,
    b_bounds: tuple[float, float] = (0.0, 1.5),
    di_bounds: tuple[float, float] = (1e-4, 2.0),
    qi_bounds: tuple[float, float] = (1e-6, 1e9),
) -> ArpsParams:
    """
    Fit Arps params to observed rates with an L2 penalty toward a prior (in log-space for qi/di).
    Useful when history is short/noisy: logs -> prior; history -> calibrated fit.
    """
    t = np.asarray(t, dtype=np.float32)
    q_obs = np.asarray(q_obs, dtype=np.float32)
    if t.ndim != 1 or q_obs.ndim != 1:
        raise ValueError("t and q_obs must be 1D")
    if t.size != q_obs.size:
        raise ValueError("t and q_obs must have same length")

    m = np.isfinite(t) & np.isfinite(q_obs)
    t = t[m]
    q_obs = q_obs[m]
    if t.size < 6:
        return prior

    q_floor = np.float32(1e-3)
    q_obs_c = np.clip(q_obs, q_floor, None)

    x0 = np.array([prior.qi, prior.di, prior.b], dtype=np.float32)
    lb = np.array([qi_bounds[0], di_bounds[0], b_bounds[0]], dtype=np.float32)
    ub = np.array([qi_bounds[1], di_bounds[1], b_bounds[1]], dtype=np.float32)

    prior_log = np.array(
        [
            np.log(np.clip(prior.qi, 1e-6, None)),
            np.log(np.clip(prior.di, 1e-6, None)),
            np.clip(prior.b, b_bounds[0], b_bounds[1]),
        ],
        dtype=np.float32,
    )
    w = float(np.sqrt(max(lambda_reg, 0.0)))

    def residuals(x: np.ndarray) -> np.ndarray:
        qi, di, b = x.astype(np.float32)
        q_pred = arps_rate_np(t, qi=np.array(qi), di=np.array(di), b=np.array(b)).reshape(-1)
        q_pred_c = np.clip(q_pred, q_floor, None)
        r_data = (np.log(q_pred_c) - np.log(q_obs_c)).astype(np.float32)

        x_log = np.array([np.log(np.clip(qi, 1e-6, None)), np.log(np.clip(di, 1e-6, None)), b], dtype=np.float32)
        r_prior = (w * (x_log - prior_log)).astype(np.float32)
        return np.concatenate([r_data, r_prior], axis=0)

    res = least_squares(
        residuals,
        x0=x0,
        bounds=(lb, ub),
        method="trf",
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
        max_nfev=2_000,
    )
    qi_hat, di_hat, b_hat = res.x.tolist()
    return ArpsParams(qi=float(qi_hat), di=float(di_hat), b=float(b_hat))


def forecast_arps(t: np.ndarray, params: ArpsParams) -> np.ndarray:
    t = np.asarray(t, dtype=np.float32)
    q = arps_rate_np(t, qi=np.array(params.qi), di=np.array(params.di), b=np.array(params.b)).reshape(-1)
    return q.astype(np.float32)


__all__ = [
    "ArpsParams",
    "fit_arps_params_ls",
    "fit_arps_params_regularized_ls",
    "forecast_arps",
    "rmse",
    "mae",
]
