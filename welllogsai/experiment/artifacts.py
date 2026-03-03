from __future__ import annotations

import io
import json
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import torch

from welllogsai.train.torch_data import Normalizer


def save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def save_normalizer(path: Path, normalizer: Normalizer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        curve_names=np.array(normalizer.curve_names, dtype=object),
        mean=normalizer.mean,
        std=normalizer.std,
    )


def load_normalizer(path: Path) -> Normalizer:
    data = np.load(path, allow_pickle=True)
    curve_names = tuple(str(x) for x in data["curve_names"].tolist())
    mean = np.asarray(data["mean"], dtype=np.float32)
    std = np.asarray(data["std"], dtype=np.float32)
    return Normalizer(curve_names=curve_names, mean=mean, std=std)


def save_metrics_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def save_model_state(path: Path, model: torch.nn.Module) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_model_state(
    path: Path, model: torch.nn.Module, *, map_location: str | torch.device = "cpu"
) -> torch.nn.Module:
    state = torch.load(path, map_location=map_location)
    model.load_state_dict(state)
    return model


def zip_bytes_from_files(files: Mapping[str, bytes]) -> bytes:
    """
    Create a ZIP archive in-memory from a dict-like mapping of filename -> bytes.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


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
