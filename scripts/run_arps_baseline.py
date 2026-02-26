from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from welllogsai.benchmarks.arps_fit import fit_arps_params_ls, forecast_arps, mae, rmse  # noqa: E402
from welllogsai.data.synthetic import SyntheticDataset, generate_synthetic_dataset  # noqa: E402


def _load_npz(path: Path) -> SyntheticDataset:
    z = np.load(path, allow_pickle=True)
    return SyntheticDataset(
        well_id=z["well_id"],
        depth_md=z["depth_md"],
        curve_names=tuple(z["curve_names"].tolist()),
        curves=z["curves"],
        xy=z["xy"],
        t=z["t"],
        q=z["q"],
        stream_names=tuple(z["stream_names"].tolist()),
        decline_params=z["decline_params"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit Arps baseline on synthetic data and evaluate forecasts.")
    parser.add_argument("--npz", type=str, default="")
    parser.add_argument("--n-wells", type=int, default=200)
    parser.add_argument("--months", type=int, default=120)
    parser.add_argument("--depth-samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--history-months", type=int, default=24)
    args = parser.parse_args()

    if args.npz:
        ds = _load_npz(Path(args.npz))
    else:
        ds = generate_synthetic_dataset(
            n_wells=args.n_wells,
            n_months=args.months,
            depth_samples=args.depth_samples,
            seed=args.seed,
        )

    t = ds.t
    h = int(args.history_months)
    if h < 6 or h >= t.size:
        raise SystemExit("history-months must be >=6 and < total months")

    rmses: list[float] = []
    maes: list[float] = []

    for i in range(ds.well_id.size):
        for s in range(len(ds.stream_names)):
            q = ds.q[i, s, :]
            params = fit_arps_params_ls(t[:h], q[:h])
            q_hat = forecast_arps(t, params)
            rmses.append(rmse(q[h:], q_hat[h:]))
            maes.append(mae(q[h:], q_hat[h:]))

    print("Arps baseline forecast metrics (per well x stream, forecast window only)")
    print(f"- RMSE mean: {float(np.mean(rmses)):.3f}, median: {float(np.median(rmses)):.3f}")
    print(f"- MAE  mean: {float(np.mean(maes)):.3f}, median: {float(np.median(maes)):.3f}")


if __name__ == "__main__":
    main()

