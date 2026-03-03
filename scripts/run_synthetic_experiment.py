from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from welllogsai.data.synthetic import generate_synthetic_dataset  # noqa: E402
from welllogsai.experiment.artifacts import (  # noqa: E402
    save_json,
    save_metrics_csv,
    save_model_state,
    save_normalizer,
    save_predictions_npz,
    zip_bytes_from_files,
)
from welllogsai.experiment.bundles import build_synthetic_run_bundle_files  # noqa: E402
from welllogsai.experiment.synthetic_runner import (  # noqa: E402
    SyntheticBenchmarkConfig,
    run_synthetic_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic end-to-end experiment (Arps vs AI prior vs AI hybrid).")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--n-wells", type=int, default=200)
    parser.add_argument("--months", type=int, default=120)
    parser.add_argument("--depth-samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--split-seed", type=int, default=7)
    parser.add_argument("--train-seed", type=int, default=7)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--history-months", type=int, default=24)
    parser.add_argument("--forecast-months", type=int, default=0, help="0 means use all remaining months")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--dropout-p", type=float, default=0.1)
    parser.add_argument("--lambda-reg", type=float, default=1.0)
    parser.add_argument("--max-eval-wells", type=int, default=50)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    ds = generate_synthetic_dataset(
        n_wells=int(args.n_wells),
        n_months=int(args.months),
        depth_samples=int(args.depth_samples),
        seed=int(args.seed),
    )

    forecast_months = None if int(args.forecast_months) <= 0 else int(args.forecast_months)
    cfg = SyntheticBenchmarkConfig(
        split_seed=int(args.split_seed),
        train_seed=int(args.train_seed),
        train_frac=float(args.train_frac),
        history_months=int(args.history_months),
        forecast_months=forecast_months,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        width=int(args.width),
        dropout_p=float(args.dropout_p),
        lambda_reg=float(args.lambda_reg),
        device=str(args.device),
    )

    started = datetime.now(timezone.utc)
    run_id = started.strftime("%Y%m%dT%H%M%SZ")
    out_root = Path(args.out_dir) / f"synthetic_{run_id}"
    out_root.mkdir(parents=True, exist_ok=True)

    res = run_synthetic_benchmark(ds, config=cfg, max_eval_wells=int(args.max_eval_wells))

    config_json = {
        "generated_at_utc": started.isoformat(timespec="seconds"),
        "n_wells": int(args.n_wells),
        "months": int(args.months),
        "depth_samples": int(args.depth_samples),
        "seed": int(args.seed),
        "split_seed": int(cfg.split_seed),
        "train_seed": int(cfg.train_seed),
        "train_frac": float(cfg.train_frac),
        "history_months": int(cfg.history_months),
        "forecast_months": (None if cfg.forecast_months is None else int(cfg.forecast_months)),
        "epochs": int(cfg.epochs),
        "batch_size": int(cfg.batch_size),
        "lr": float(cfg.lr),
        "weight_decay": float(cfg.weight_decay),
        "width": int(cfg.width),
        "dropout_p": float(cfg.dropout_p),
        "lambda_reg": float(cfg.lambda_reg),
        "max_eval_wells": int(args.max_eval_wells),
        "device": str(cfg.device),
    }
    split_json = {
        "train_idx": res.train_idx.astype(int).tolist(),
        "val_idx": res.val_idx.astype(int).tolist(),
        "eval_idx": res.eval_idx.astype(int).tolist(),
    }

    save_json(out_root / "config.json", config_json)
    save_json(out_root / "split.json", split_json)
    save_normalizer(out_root / "normalizer.npz", res.normalizer)
    save_model_state(out_root / "model_state.pt", res.model)

    # Per-well/stream metrics (already windowed inside ForecastResult)
    metrics_arps = res.arps.metrics.rename(columns={"rmse": "rmse_arps", "mae": "mae_arps"})
    metrics_prior = res.prior.metrics.rename(columns={"rmse": "rmse_cnn_prior", "mae": "mae_cnn_prior"})
    metrics_hybrid = res.hybrid.metrics.rename(columns={"rmse": "rmse_cnn_hybrid", "mae": "mae_cnn_hybrid"})
    metrics_all = (
        metrics_arps.merge(metrics_prior, on=["well_id", "stream"]).merge(metrics_hybrid, on=["well_id", "stream"])
    )

    if res.tabular_prior is not None and res.tabular_hybrid is not None:
        metrics_tab_prior = res.tabular_prior.metrics.rename(columns={"rmse": "rmse_tabular_prior", "mae": "mae_tabular_prior"})
        metrics_tab_hybrid = res.tabular_hybrid.metrics.rename(
            columns={"rmse": "rmse_tabular_hybrid", "mae": "mae_tabular_hybrid"}
        )
        metrics_all = metrics_all.merge(metrics_tab_prior, on=["well_id", "stream"]).merge(
            metrics_tab_hybrid, on=["well_id", "stream"]
        )
    save_metrics_csv(out_root / "metrics_per_well_stream.csv", metrics_all)

    # Simple summary table
    summary = (
        metrics_all.groupby("stream")[
            [c for c in metrics_all.columns if c.startswith(("rmse_", "mae_"))]
        ]
        .agg(["mean", "median"])
        .reset_index()
    )
    save_metrics_csv(out_root / "metrics_summary.csv", summary)

    # Economics per eval well
    save_metrics_csv(out_root / "economics_per_well.csv", res.economics)

    # Predictions bundle
    q_true = ds.q[res.eval_idx]
    save_predictions_npz(
        out_root / "predictions.npz",
        eval_idx=np.asarray(res.eval_idx, dtype=np.int64),
        q_true=q_true,
        q_arps=res.arps.q_pred,
        q_prior=res.prior.q_pred,
        q_hybrid=res.hybrid.q_pred,
        prior_params=res.prior_params,
    )

    # Save dataset snapshot (compact)
    np.savez_compressed(
        out_root / "synthetic_dataset.npz",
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

    # Also emit a Streamlit-compatible run bundle ZIP for easy sharing/replay.
    bundle_core = build_synthetic_run_bundle_files(
        ds=ds,
        config=config_json,
        split=split_json,
        eval_idx=np.asarray(res.eval_idx, dtype=np.int64),
        q_arps=res.arps.q_pred,
        q_prior=res.prior.q_pred,
        q_hybrid=res.hybrid.q_pred,
        prior_params=res.prior_params,
        q_tabular_prior=(res.tabular_prior.q_pred if res.tabular_prior is not None else None),
        q_tabular_hybrid=(res.tabular_hybrid.q_pred if res.tabular_hybrid is not None else None),
        tabular_prior_params=res.tabular_prior_params,
        normalizer=res.normalizer,
        model=res.model,
        include_weights=True,
        economics_cfg=None,
    )
    bundle_files = {
        **bundle_core,
        "metrics_per_well_stream.csv": metrics_all.to_csv(index=False).encode("utf-8"),
        "metrics_summary.csv": summary.to_csv(index=False).encode("utf-8"),
        "economics_per_well.csv": res.economics.to_csv(index=False).encode("utf-8"),
    }
    (out_root / "run_bundle.zip").write_bytes(zip_bytes_from_files(bundle_files))

    print(f"Wrote run artifacts to: {out_root}")


if __name__ == "__main__":
    main()
