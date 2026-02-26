from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from welllogsai.train.torch_data import Normalizer


def save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def save_normalizer(path: Path, normalizer: Normalizer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        curve_names=np.array(normalizer.curve_names, dtype=object),
        mean=normalizer.mean,
        std=normalizer.std,
    )


def save_metrics_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def save_model_state(path: Path, model: torch.nn.Module) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def save_predictions_npz(
    path: Path,
    *,
    eval_idx: np.ndarray,
    q_true: np.ndarray,
    q_arps: np.ndarray | None = None,
    q_prior: np.ndarray | None = None,
    q_hybrid: np.ndarray | None = None,
    prior_params: np.ndarray | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "eval_idx": eval_idx,
        "q_true": q_true,
    }
    if q_arps is not None:
        payload["q_arps"] = q_arps
    if q_prior is not None:
        payload["q_prior"] = q_prior
    if q_hybrid is not None:
        payload["q_hybrid"] = q_hybrid
    if prior_params is not None:
        payload["prior_params"] = prior_params
    np.savez_compressed(path, **payload)

