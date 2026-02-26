from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from welllogsai.benchmarks.arps_fit import fit_arps_params_ls, forecast_arps  # noqa: E402
from welllogsai.data.synthetic import SyntheticDataset, generate_synthetic_dataset  # noqa: E402
from welllogsai.metrics import mae, rmse  # noqa: E402
from welllogsai.physics.arps import arps_rate_np  # noqa: E402
from welllogsai.train.trainer import TrainConfig, train_cnn_param_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CNN (logs->params) and compare to Arps-fit baseline.")
    parser.add_argument("--n-wells", type=int, default=200)
    parser.add_argument("--months", type=int, default=120)
    parser.add_argument("--depth-samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--history-months", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    ds = generate_synthetic_dataset(
        n_wells=args.n_wells,
        n_months=args.months,
        depth_samples=args.depth_samples,
        seed=args.seed,
    )

    h = int(args.history_months)
    if h < 6 or h >= ds.t.size:
        raise SystemExit("history-months must be >=6 and < total months")

    # Train CNN on train wells (supervised on true params for now)
    train_out = train_cnn_param_model(
        ds,
        config=TrainConfig(
            seed=int(args.seed),
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            device=str(args.device),
        ),
    )
    model = train_out["model"]
    normalizer = train_out["normalizer"]
    val_idx = train_out["val_idx"]
    if val_idx.size == 0:
        raise SystemExit("No validation wells from split; increase n-wells or lower train fraction in code.")

    # Predict params for holdout wells only
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(normalizer.transform(ds.curves[val_idx])).to(dtype=torch.float32, device=args.device)
        pred_params = model(x).cpu().numpy().astype(np.float32)  # (N,S,3)

    # Convert params -> rates via Arps (same physics as generator)
    q_ai = arps_rate_np(ds.t, pred_params[:, :, 0], pred_params[:, :, 1], pred_params[:, :, 2])

    # Baseline: fit Arps on history for each well/stream
    q_arps = np.zeros((val_idx.size, len(ds.stream_names), ds.t.size), dtype=np.float32)
    for j, i in enumerate(val_idx.tolist()):
        for s in range(len(ds.stream_names)):
            params = fit_arps_params_ls(ds.t[:h], ds.q[i, s, :h])
            q_arps[j, s, :] = forecast_arps(ds.t, params)

    # Metrics (forecast window only)
    rmses_ai = []
    rmses_arps = []
    maes_ai = []
    maes_arps = []
    for j, i in enumerate(val_idx.tolist()):
        for s in range(len(ds.stream_names)):
            y = ds.q[i, s, h:]
            rmses_ai.append(rmse(y, q_ai[j, s, h:]))
            rmses_arps.append(rmse(y, q_arps[j, s, h:]))
            maes_ai.append(mae(y, q_ai[j, s, h:]))
            maes_arps.append(mae(y, q_arps[j, s, h:]))

    print("Forecast metrics (all wells x streams, forecast window only)")
    print(f"- evaluated wells: {int(val_idx.size)} (holdout split)")
    print(f"- AI   RMSE mean: {float(np.mean(rmses_ai)):.3f} | median: {float(np.median(rmses_ai)):.3f}")
    print(f"- Arps RMSE mean: {float(np.mean(rmses_arps)):.3f} | median: {float(np.median(rmses_arps)):.3f}")
    print(f"- AI   MAE  mean: {float(np.mean(maes_ai)):.3f} | median: {float(np.median(maes_ai)):.3f}")
    print(f"- Arps MAE  mean: {float(np.mean(maes_arps)):.3f} | median: {float(np.median(maes_arps)):.3f}")


if __name__ == "__main__":
    main()
