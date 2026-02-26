from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from welllogsai.benchmarks.arps_fit import ArpsParams, fit_arps_params_ls, fit_arps_params_regularized_ls, forecast_arps
from welllogsai.data.synthetic import SyntheticDataset
from welllogsai.metrics import mae, rmse
from welllogsai.physics.arps import arps_rate_np


@dataclass(frozen=True)
class ForecastResult:
    eval_idx: np.ndarray  # (E,)
    q_pred: np.ndarray  # (E,S,T)
    metrics: pd.DataFrame  # per well/stream


def _per_well_stream_metrics(
    ds: SyntheticDataset, eval_idx: np.ndarray, q_pred: np.ndarray, history_months: int
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    h = int(history_months)
    for j, i in enumerate(eval_idx.tolist()):
        for s, stream in enumerate(ds.stream_names):
            y = ds.q[i, s, h:]
            yhat = q_pred[j, s, h:]
            rows.append(
                {
                    "well_id": ds.well_id[i],
                    "stream": stream,
                    "rmse": rmse(y, yhat),
                    "mae": mae(y, yhat),
                }
            )
    return pd.DataFrame(rows)


def forecast_arps_fit(
    ds: SyntheticDataset,
    eval_idx: np.ndarray,
    *,
    history_months: int,
) -> ForecastResult:
    t = ds.t
    h = int(history_months)
    q_pred = np.zeros((eval_idx.size, len(ds.stream_names), t.size), dtype=np.float32)
    for j, i in enumerate(eval_idx.tolist()):
        for s in range(len(ds.stream_names)):
            q_obs = ds.q[i, s, :]
            params = fit_arps_params_ls(t[:h], q_obs[:h])
            q_pred[j, s, :] = forecast_arps(t, params)
    metrics = _per_well_stream_metrics(ds, eval_idx, q_pred, history_months=h)
    return ForecastResult(eval_idx=eval_idx, q_pred=q_pred, metrics=metrics)


def forecast_ai_prior(
    ds: SyntheticDataset,
    eval_idx: np.ndarray,
    *,
    prior_params: np.ndarray,
) -> ForecastResult:
    t = ds.t
    q_pred = arps_rate_np(t, prior_params[:, :, 0], prior_params[:, :, 1], prior_params[:, :, 2])
    metrics = _per_well_stream_metrics(ds, eval_idx, q_pred, history_months=0)
    return ForecastResult(eval_idx=eval_idx, q_pred=q_pred, metrics=metrics)


def forecast_hybrid_regularized_fit(
    ds: SyntheticDataset,
    eval_idx: np.ndarray,
    *,
    history_months: int,
    prior_params: np.ndarray,
    lambda_reg: float,
) -> ForecastResult:
    t = ds.t
    h = int(history_months)
    q_pred = np.zeros((eval_idx.size, len(ds.stream_names), t.size), dtype=np.float32)
    for j, i in enumerate(eval_idx.tolist()):
        for s in range(len(ds.stream_names)):
            q_obs = ds.q[i, s, :]
            prior = ArpsParams(
                qi=float(prior_params[j, s, 0]),
                di=float(prior_params[j, s, 1]),
                b=float(prior_params[j, s, 2]),
            )
            ph = fit_arps_params_regularized_ls(t[:h], q_obs[:h], prior=prior, lambda_reg=float(lambda_reg))
            q_pred[j, s, :] = forecast_arps(t, ph)
    metrics = _per_well_stream_metrics(ds, eval_idx, q_pred, history_months=h)
    return ForecastResult(eval_idx=eval_idx, q_pred=q_pred, metrics=metrics)

