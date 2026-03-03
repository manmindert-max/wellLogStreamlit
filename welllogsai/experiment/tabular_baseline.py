from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import HistGradientBoostingRegressor


@dataclass(frozen=True)
class TabularBaselineConfig:
    """
    Tabular baseline: engineered log statistics -> (qi,Di,b) per stream.
    """

    max_depth: int = 6
    learning_rate: float = 0.08
    max_iter: int = 250
    l2_regularization: float = 0.0
    random_state: int = 7


@dataclass(frozen=True)
class TabularBaselineModel:
    curve_names: tuple[str, ...]
    estimator: MultiOutputRegressor


def _nan_quantile(x: np.ndarray, q: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    # np.nanquantile supports axis in newer numpy; use it directly.
    return np.nanquantile(x, q=q, axis=-1).astype(np.float32)


def extract_log_features(curves: np.ndarray, curve_names: tuple[str, ...]) -> tuple[np.ndarray, list[str]]:
    """
    curves: (N,C,D) float32 (NaNs allowed)
    Returns:
      X: (N,F)
      feature_names: length F
    """
    x = np.asarray(curves, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError("curves must have shape (N,C,D)")
    if x.shape[1] != len(curve_names):
        raise ValueError("curve_names length must match curves.shape[1]")

    stats = []
    names: list[str] = []

    mean = np.nanmean(x, axis=-1)
    std = np.nanstd(x, axis=-1)
    vmin = np.nanmin(x, axis=-1)
    vmax = np.nanmax(x, axis=-1)
    q10 = _nan_quantile(x, 0.10)
    q50 = _nan_quantile(x, 0.50)
    q90 = _nan_quantile(x, 0.90)

    # Simple texture: average absolute first difference (depth derivative magnitude)
    dx = np.diff(x, axis=-1)
    grad_abs_mean = np.nanmean(np.abs(dx), axis=-1)

    blocks = [
        ("mean", mean),
        ("std", std),
        ("min", vmin),
        ("max", vmax),
        ("q10", q10),
        ("q50", q50),
        ("q90", q90),
        ("grad_abs_mean", grad_abs_mean),
    ]

    for suffix, arr in blocks:
        stats.append(arr)
        for cn in curve_names:
            names.append(f"{cn}_{suffix}")

    X = np.concatenate(stats, axis=1)  # (N, C * n_stats)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return X, names


def fit_tabular_baseline(
    *,
    curves: np.ndarray,
    curve_names: tuple[str, ...],
    y_params: np.ndarray,
    train_idx: np.ndarray,
    config: TabularBaselineConfig = TabularBaselineConfig(),
) -> TabularBaselineModel:
    """
    y_params: (N,S,3) float32
    """
    y = np.asarray(y_params, dtype=np.float32)
    if y.ndim != 3 or y.shape[-1] != 3:
        raise ValueError("y_params must have shape (N,S,3)")

    X, _ = extract_log_features(curves, curve_names)
    train_idx = np.asarray(train_idx, dtype=np.int64)
    Xtr = X[train_idx]
    Ytr = y[train_idx].reshape(train_idx.size, -1)  # (N, S*3)

    base = HistGradientBoostingRegressor(
        max_depth=int(config.max_depth),
        learning_rate=float(config.learning_rate),
        max_iter=int(config.max_iter),
        l2_regularization=float(config.l2_regularization),
        random_state=int(config.random_state),
    )
    est = MultiOutputRegressor(base)
    est.fit(Xtr, Ytr)
    return TabularBaselineModel(curve_names=tuple(curve_names), estimator=est)


def predict_tabular_params(model: TabularBaselineModel, curves: np.ndarray) -> np.ndarray:
    """
    Returns params: (N,S,3)
    """
    X, _ = extract_log_features(curves, model.curve_names)
    pred = model.estimator.predict(X).astype(np.float32)
    if pred.ndim != 2 or pred.shape[1] % 3 != 0:
        raise ValueError("tabular estimator output must be (N, S*3)")
    S = pred.shape[1] // 3
    out = pred.reshape(pred.shape[0], S, 3).astype(np.float32)

    # Light constraints for stability
    out[..., 0] = np.clip(out[..., 0], 1e-3, None)  # qi
    out[..., 1] = np.clip(out[..., 1], 1e-6, None)  # Di
    out[..., 2] = np.clip(out[..., 2], 0.0, 1.5)  # b
    return out


__all__ = [
    "TabularBaselineConfig",
    "TabularBaselineModel",
    "extract_log_features",
    "fit_tabular_baseline",
    "predict_tabular_params",
]

