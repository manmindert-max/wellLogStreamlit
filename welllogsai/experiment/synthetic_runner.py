from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from welllogsai.data.synthetic import SyntheticDataset
from welllogsai.economics.npv import EconomicsConfig, compute_npv_per_well
from welllogsai.experiment.eval import (
    ForecastResult,
    forecast_ai_prior,
    forecast_arps_fit,
    forecast_hybrid_regularized_fit,
)
from welllogsai.experiment.splits import make_train_val_split
from welllogsai.experiment.tabular_baseline import (
    TabularBaselineConfig,
    TabularBaselineModel,
    fit_tabular_baseline,
    predict_tabular_params,
)
from welllogsai.train.trainer import TrainConfig, train_cnn_param_model
from welllogsai.train.torch_data import Normalizer


@dataclass(frozen=True)
class SyntheticBenchmarkConfig:
    split_seed: int = 7
    train_seed: int = 7
    train_frac: float = 0.8
    history_months: int = 24
    forecast_months: int | None = None

    epochs: int = 25
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    width: int = 64
    dropout_p: float = 0.1
    lambda_reg: float = 1.0
    device: str = "cpu"

    tabular_enabled: bool = True
    tabular: TabularBaselineConfig = field(default_factory=TabularBaselineConfig)


@dataclass(frozen=True)
class SyntheticBenchmarkResult:
    train_idx: np.ndarray
    val_idx: np.ndarray
    eval_idx: np.ndarray

    model: torch.nn.Module
    normalizer: Normalizer
    prior_params: np.ndarray  # (E,S,3)

    arps: ForecastResult
    prior: ForecastResult
    hybrid: ForecastResult

    tabular_model: TabularBaselineModel | None
    tabular_prior_params: np.ndarray | None
    tabular_prior: ForecastResult | None
    tabular_hybrid: ForecastResult | None

    economics: pd.DataFrame  # per well (eval set)


def _eur_total(q_streams: np.ndarray, dt_months: float) -> np.ndarray:
    q = np.asarray(q_streams, dtype=np.float32)
    # q: (E,S,T) -> total EUR per well
    return (q.sum(axis=-1) * np.float32(dt_months)).sum(axis=-1).astype(np.float32)


def run_synthetic_benchmark(
    ds: SyntheticDataset,
    *,
    config: SyntheticBenchmarkConfig = SyntheticBenchmarkConfig(),
    max_eval_wells: int | None = 50,
    train_idx: np.ndarray | None = None,
    val_idx: np.ndarray | None = None,
) -> SyntheticBenchmarkResult:
    """
    End-to-end synthetic benchmark:
    - Holdout split
    - Train CNN (logs->(qi,Di,b)) supervised on true synthetic parameters
    - Evaluate: Arps-fit, AI prior, AI hybrid (regularized fit)
    - Compute EUR/NPV for each method on eval wells
    """
    n = int(ds.well_id.size)
    if train_idx is None or val_idx is None:
        train_idx, val_idx = make_train_val_split(n=n, train_frac=float(config.train_frac), seed=int(config.split_seed))
    else:
        train_idx = np.asarray(train_idx, dtype=np.int64)
        val_idx = np.asarray(val_idx, dtype=np.int64)

    if max_eval_wells is None:
        eval_idx = val_idx
    else:
        eval_idx = val_idx[: int(max_eval_wells)]

    # Train model
    train_out = train_cnn_param_model(
        ds,
        train_idx=train_idx,
        val_idx=val_idx,
        config=TrainConfig(
            seed=int(config.train_seed),
            epochs=int(config.epochs),
            batch_size=int(config.batch_size),
            lr=float(config.lr),
            weight_decay=float(config.weight_decay),
            width=int(config.width),
            dropout_p=float(config.dropout_p),
            device=str(config.device),
        ),
    )
    model = train_out["model"]
    normalizer = train_out["normalizer"]

    # Predict prior params for eval wells
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(normalizer.transform(ds.curves[eval_idx])).to(dtype=torch.float32, device=str(config.device))
        prior_params = model(x).detach().cpu().numpy().astype(np.float32)

    # Forecast methods
    arps = forecast_arps_fit(
        ds,
        eval_idx,
        history_months=int(config.history_months),
        forecast_months=config.forecast_months,
    )
    prior = forecast_ai_prior(
        ds,
        eval_idx,
        prior_params=prior_params,
        history_months=int(config.history_months),
        forecast_months=config.forecast_months,
    )
    hybrid = forecast_hybrid_regularized_fit(
        ds,
        eval_idx,
        history_months=int(config.history_months),
        prior_params=prior_params,
        lambda_reg=float(config.lambda_reg),
        forecast_months=config.forecast_months,
    )

    tab_model: TabularBaselineModel | None = None
    tab_prior_params: np.ndarray | None = None
    tab_prior: ForecastResult | None = None
    tab_hybrid: ForecastResult | None = None
    if bool(config.tabular_enabled):
        tab_model = fit_tabular_baseline(
            curves=ds.curves,
            curve_names=ds.curve_names,
            y_params=ds.decline_params,
            train_idx=train_idx,
            config=config.tabular,
        )
        tab_prior_params = predict_tabular_params(tab_model, ds.curves[eval_idx])
        tab_prior = forecast_ai_prior(
            ds,
            eval_idx,
            prior_params=tab_prior_params,
            history_months=int(config.history_months),
            forecast_months=config.forecast_months,
        )
        tab_hybrid = forecast_hybrid_regularized_fit(
            ds,
            eval_idx,
            history_months=int(config.history_months),
            prior_params=tab_prior_params,
            lambda_reg=float(config.lambda_reg),
            forecast_months=config.forecast_months,
        )

    # Economics + EUR (eval wells only)
    econ_cfg = EconomicsConfig()
    q_true = ds.q[eval_idx]
    npv_true = compute_npv_per_well(q_true, econ_cfg)
    npv_arps = compute_npv_per_well(arps.q_pred, econ_cfg)
    npv_prior = compute_npv_per_well(prior.q_pred, econ_cfg)
    npv_hybrid = compute_npv_per_well(hybrid.q_pred, econ_cfg)
    npv_tab_prior = compute_npv_per_well(tab_prior.q_pred, econ_cfg) if tab_prior is not None else None
    npv_tab_hybrid = compute_npv_per_well(tab_hybrid.q_pred, econ_cfg) if tab_hybrid is not None else None

    eur_true = _eur_total(q_true, econ_cfg.dt_months)
    eur_arps = _eur_total(arps.q_pred, econ_cfg.dt_months)
    eur_prior = _eur_total(prior.q_pred, econ_cfg.dt_months)
    eur_hybrid = _eur_total(hybrid.q_pred, econ_cfg.dt_months)
    eur_tab_prior = _eur_total(tab_prior.q_pred, econ_cfg.dt_months) if tab_prior is not None else None
    eur_tab_hybrid = _eur_total(tab_hybrid.q_pred, econ_cfg.dt_months) if tab_hybrid is not None else None

    econ_rows: dict[str, object] = {
        "well_id": ds.well_id[eval_idx],
        "npv_true": npv_true,
        "npv_arps": npv_arps,
        "npv_cnn_prior": npv_prior,
        "npv_cnn_hybrid": npv_hybrid,
        "eur_true_total": eur_true,
        "eur_arps_total": eur_arps,
        "eur_cnn_prior_total": eur_prior,
        "eur_cnn_hybrid_total": eur_hybrid,
    }
    if npv_tab_prior is not None and npv_tab_hybrid is not None:
        econ_rows["npv_tabular_prior"] = npv_tab_prior
        econ_rows["npv_tabular_hybrid"] = npv_tab_hybrid
    if eur_tab_prior is not None and eur_tab_hybrid is not None:
        econ_rows["eur_tabular_prior_total"] = eur_tab_prior
        econ_rows["eur_tabular_hybrid_total"] = eur_tab_hybrid
    econ_df = pd.DataFrame(econ_rows)

    return SyntheticBenchmarkResult(
        train_idx=np.asarray(train_out["train_idx"], dtype=np.int64),
        val_idx=np.asarray(train_out["val_idx"], dtype=np.int64),
        eval_idx=np.asarray(eval_idx, dtype=np.int64),
        model=model,
        normalizer=normalizer,
        prior_params=prior_params,
        arps=arps,
        prior=prior,
        hybrid=hybrid,
        tabular_model=tab_model,
        tabular_prior_params=tab_prior_params,
        tabular_prior=tab_prior,
        tabular_hybrid=tab_hybrid,
        economics=econ_df,
    )
