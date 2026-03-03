from __future__ import annotations

import io
import json
from dataclasses import asdict
from typing import Mapping

import numpy as np
import pandas as pd
import torch

from welllogsai.data.synthetic import SyntheticDataset
from welllogsai.economics.npv import EconomicsConfig, compute_npv_per_well
from welllogsai.experiment.artifacts import zip_bytes_from_files
from welllogsai.train.torch_data import Normalizer


def _json_bytes(obj: object) -> bytes:
    return json.dumps(obj, indent=2, sort_keys=True).encode("utf-8")


def synthetic_dataset_npz_bytes(ds: SyntheticDataset) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        well_id=ds.well_id,
        depth_md=ds.depth_md,
        curve_names=np.array(ds.curve_names, dtype=object),
        curves=ds.curves,
        xy=ds.xy,
        t=ds.t,
        stream_names=np.array(ds.stream_names, dtype=object),
        q=ds.q,
        decline_params=ds.decline_params,
    )
    return buf.getvalue()


def normalizer_npz_bytes(normalizer: Normalizer) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        curve_names=np.array(normalizer.curve_names, dtype=object),
        mean=normalizer.mean,
        std=normalizer.std,
    )
    return buf.getvalue()


def model_state_bytes(model: torch.nn.Module) -> bytes:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getvalue()


def predictions_npz_bytes(
    *,
    eval_idx: np.ndarray,
    q_true: np.ndarray,
    q_arps: np.ndarray | None,
    q_prior: np.ndarray,
    q_hybrid: np.ndarray,
    prior_params: np.ndarray,
    q_tabular_prior: np.ndarray | None = None,
    q_tabular_hybrid: np.ndarray | None = None,
    tabular_prior_params: np.ndarray | None = None,
) -> bytes:
    buf = io.BytesIO()
    payload: dict[str, object] = {
        "eval_idx": np.asarray(eval_idx, dtype=np.int64),
        "q_true": np.asarray(q_true, dtype=np.float32),
        "q_prior": np.asarray(q_prior, dtype=np.float32),
        "q_hybrid": np.asarray(q_hybrid, dtype=np.float32),
        "prior_params": np.asarray(prior_params, dtype=np.float32),
    }
    if q_arps is not None:
        payload["q_arps"] = np.asarray(q_arps, dtype=np.float32)
    if q_tabular_prior is not None:
        payload["q_tabular_prior"] = np.asarray(q_tabular_prior, dtype=np.float32)
    if q_tabular_hybrid is not None:
        payload["q_tabular_hybrid"] = np.asarray(q_tabular_hybrid, dtype=np.float32)
    if tabular_prior_params is not None:
        payload["tabular_prior_params"] = np.asarray(tabular_prior_params, dtype=np.float32)
    np.savez_compressed(buf, **payload)
    return buf.getvalue()


def economics_bytes(
    *,
    ds: SyntheticDataset,
    eval_idx: np.ndarray,
    q_arps: np.ndarray | None,
    q_prior: np.ndarray,
    q_hybrid: np.ndarray,
    q_tabular_prior: np.ndarray | None = None,
    q_tabular_hybrid: np.ndarray | None = None,
    cfg: EconomicsConfig,
) -> tuple[bytes, bytes]:
    eval_idx_arr = np.asarray(eval_idx, dtype=np.int64)
    q_true_eval = ds.q[eval_idx_arr]
    econ_rows: dict[str, object] = {
        "well_id": ds.well_id[eval_idx_arr],
        "npv_true": compute_npv_per_well(q_true_eval, cfg),
        "npv_prior": compute_npv_per_well(q_prior, cfg),
        "npv_hybrid": compute_npv_per_well(q_hybrid, cfg),
    }
    if q_arps is not None:
        econ_rows["npv_arps"] = compute_npv_per_well(q_arps, cfg)
    if q_tabular_prior is not None:
        econ_rows["npv_tabular_prior"] = compute_npv_per_well(q_tabular_prior, cfg)
    if q_tabular_hybrid is not None:
        econ_rows["npv_tabular_hybrid"] = compute_npv_per_well(q_tabular_hybrid, cfg)
    econ_df = pd.DataFrame(econ_rows)
    return econ_df.to_csv(index=False).encode("utf-8"), _json_bytes(asdict(cfg))


def build_synthetic_run_bundle_files(
    *,
    ds: SyntheticDataset,
    config: Mapping[str, object],
    split: Mapping[str, object],
    eval_idx: np.ndarray,
    q_arps: np.ndarray | None,
    q_prior: np.ndarray,
    q_hybrid: np.ndarray,
    prior_params: np.ndarray,
    q_tabular_prior: np.ndarray | None = None,
    q_tabular_hybrid: np.ndarray | None = None,
    tabular_prior_params: np.ndarray | None = None,
    normalizer: Normalizer,
    model: torch.nn.Module | None,
    include_weights: bool,
    economics_cfg: EconomicsConfig | None = None,
) -> dict[str, bytes]:
    econ_cfg = EconomicsConfig() if economics_cfg is None else economics_cfg
    q_true = ds.q[np.asarray(eval_idx, dtype=np.int64)]

    econ_csv, econ_cfg_json = economics_bytes(
        ds=ds,
        eval_idx=eval_idx,
        q_arps=q_arps,
        q_prior=q_prior,
        q_hybrid=q_hybrid,
        q_tabular_prior=q_tabular_prior,
        q_tabular_hybrid=q_tabular_hybrid,
        cfg=econ_cfg,
    )

    out: dict[str, bytes] = {
        "config.json": _json_bytes(dict(config)),
        "split.json": _json_bytes(dict(split)),
        "synthetic_dataset.npz": synthetic_dataset_npz_bytes(ds),
        "predictions.npz": predictions_npz_bytes(
            eval_idx=eval_idx,
            q_true=q_true,
            q_arps=q_arps,
            q_prior=q_prior,
            q_hybrid=q_hybrid,
            prior_params=prior_params,
            q_tabular_prior=q_tabular_prior,
            q_tabular_hybrid=q_tabular_hybrid,
            tabular_prior_params=tabular_prior_params,
        ),
        "normalizer.npz": normalizer_npz_bytes(normalizer),
        "economics_default.csv": econ_csv,
        "economics_config.json": econ_cfg_json,
    }
    if include_weights and model is not None:
        out["model_state.pt"] = model_state_bytes(model)
    return out


def build_synthetic_run_bundle_zip(**kwargs: object) -> bytes:
    """
    Convenience wrapper that returns ZIP bytes for the result of build_synthetic_run_bundle_files.
    """
    files = build_synthetic_run_bundle_files(**kwargs)  # type: ignore[arg-type]
    return zip_bytes_from_files(files)
