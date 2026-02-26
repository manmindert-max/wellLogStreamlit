from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from welllogsai.data.synthetic import generate_synthetic_dataset  # noqa: E402
from welllogsai.experiment.artifacts import (  # noqa: E402
    save_json,
    save_metrics_csv,
    save_model_state,
    save_normalizer,
    save_predictions_npz,
)
from welllogsai.experiment.eval import forecast_arps_fit, forecast_hybrid_regularized_fit  # noqa: E402
from welllogsai.experiment.splits import make_train_val_split  # noqa: E402
from welllogsai.metrics import mae, rmse  # noqa: E402
from welllogsai.physics.arps import arps_rate_np  # noqa: E402
from welllogsai.train.trainer import TrainConfig, train_cnn_param_model  # noqa: E402


def _aggregate_metrics(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    out = df.groupby("stream")[["rmse", "mae"]].agg(["mean", "median"])
    out.columns = [f"{prefix}_{a}_{b}" for (a, b) in out.columns]
    return out.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 5 experiment: train AI prior + compare vs Arps on holdout wells.")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--n-wells", type=int, default=200)
    parser.add_argument("--months", type=int, default=120)
    parser.add_argument("--depth-samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--split-seed", type=int, default=7)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--history-months", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lambda-reg", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    ds = generate_synthetic_dataset(
        n_wells=int(args.n_wells),
        n_months=int(args.months),
        depth_samples=int(args.depth_samples),
        seed=int(args.seed),
    )
    train_idx, val_idx = make_train_val_split(n=int(ds.well_id.size), train_frac=float(args.train_frac), seed=int(args.split_seed))

    config = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_wells": int(args.n_wells),
        "months": int(args.months),
        "depth_samples": int(args.depth_samples),
        "seed": int(args.seed),
        "split_seed": int(args.split_seed),
        "train_frac": float(args.train_frac),
        "history_months": int(args.history_months),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lambda_reg": float(args.lambda_reg),
        "device": str(args.device),
    }

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = Path(args.out_dir) / f"step5_{run_id}"
    out_root.mkdir(parents=True, exist_ok=True)

    # Train AI (supervised on true params for synthetic)
    train_out = train_cnn_param_model(
        ds,
        train_idx=train_idx,
        val_idx=val_idx,
        config=TrainConfig(
            seed=int(args.seed),
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            device=str(args.device),
        ),
    )
    model = train_out["model"]
    normalizer = train_out["normalizer"]

    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(normalizer.transform(ds.curves[val_idx])).to(dtype=torch.float32, device=str(args.device))
        prior_params = model(x).detach().cpu().numpy().astype(np.float32)

    q_true = ds.q[val_idx]
    q_prior = arps_rate_np(ds.t, prior_params[:, :, 0], prior_params[:, :, 1], prior_params[:, :, 2])

    # Evaluate Arps-fit baseline and hybrid calibrated baseline on holdout wells
    arps_res = forecast_arps_fit(ds, val_idx, history_months=int(args.history_months))
    hybrid_res = forecast_hybrid_regularized_fit(
        ds,
        val_idx,
        history_months=int(args.history_months),
        prior_params=prior_params,
        lambda_reg=float(args.lambda_reg),
    )

    # Prior metrics (forecast window only)
    h = int(args.history_months)
    rows = []
    for j, i in enumerate(val_idx.tolist()):
        for s, stream in enumerate(ds.stream_names):
            y = ds.q[i, s, h:]
            rows.append(
                {
                    "well_id": ds.well_id[i],
                    "stream": stream,
                    "rmse": rmse(y, q_prior[j, s, h:]),
                    "mae": mae(y, q_prior[j, s, h:]),
                }
            )
    prior_df = pd.DataFrame(rows)

    # Save artifacts
    save_json(out_root / "config.json", config)
    save_json(out_root / "split.json", {"train_idx": train_idx.tolist(), "val_idx": val_idx.tolist()})
    save_normalizer(out_root / "normalizer.npz", normalizer)
    save_model_state(out_root / "model_state.pt", model)

    metrics_arps = arps_res.metrics.rename(columns={"rmse": "rmse_arps", "mae": "mae_arps"})
    metrics_prior = prior_df.rename(columns={"rmse": "rmse_prior", "mae": "mae_prior"})
    metrics_hybrid = hybrid_res.metrics.rename(columns={"rmse": "rmse_hybrid", "mae": "mae_hybrid"})
    metrics_all = metrics_arps.merge(metrics_prior, on=["well_id", "stream"]).merge(metrics_hybrid, on=["well_id", "stream"])
    save_metrics_csv(out_root / "metrics_per_well_stream.csv", metrics_all)

    summary = (
        _aggregate_metrics(arps_res.metrics, "arps")
        .merge(_aggregate_metrics(prior_df, "prior"), on="stream")
        .merge(_aggregate_metrics(hybrid_res.metrics, "hybrid"), on="stream")
    )
    save_metrics_csv(out_root / "metrics_summary.csv", summary)

    save_predictions_npz(
        out_root / "predictions.npz",
        eval_idx=val_idx,
        q_true=q_true,
        q_arps=arps_res.q_pred,
        q_prior=q_prior,
        q_hybrid=hybrid_res.q_pred,
        prior_params=prior_params,
    )

    # Plot distributions
    fig, axes = plt.subplots(1, len(ds.stream_names), figsize=(5 * len(ds.stream_names), 4), sharey=True)
    if len(ds.stream_names) == 1:
        axes = [axes]
    for ax, stream in zip(axes, ds.stream_names, strict=False):
        sub = metrics_all[metrics_all["stream"] == stream]
        data = [sub["rmse_arps"].values, sub["rmse_prior"].values, sub["rmse_hybrid"].values]
        ax.boxplot(data, tick_labels=["Arps", "AI prior", "AI hybrid"], showfliers=False)
        ax.set_title(f"{stream} RMSE")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("RMSE (forecast window)")
    fig.tight_layout()
    fig.savefig(out_root / "rmse_boxplot.png", dpi=160)
    plt.close(fig)

    print(f"Wrote run artifacts to: {out_root}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
