from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from welllogsai.data.synthetic import generate_synthetic_dataset  # noqa: E402
from welllogsai.experiment.synthetic_runner import SyntheticBenchmarkConfig, run_synthetic_benchmark  # noqa: E402


def _summary_metrics(res) -> pd.DataFrame:
    """
    Aggregate per-stream mean/median for available methods from SyntheticBenchmarkResult.
    Returns tidy rows:
      method, stream, rmse_mean, rmse_median, mae_mean, mae_median
    """
    rows = []

    def add(method: str, df: pd.DataFrame) -> None:
        g = df.groupby("stream")[["rmse", "mae"]].agg(["mean", "median"])
        for stream in g.index.tolist():
            rows.append(
                {
                    "method": method,
                    "stream": stream,
                    "rmse_mean": float(g.loc[stream, ("rmse", "mean")]),
                    "rmse_median": float(g.loc[stream, ("rmse", "median")]),
                    "mae_mean": float(g.loc[stream, ("mae", "mean")]),
                    "mae_median": float(g.loc[stream, ("mae", "median")]),
                }
            )

    add("arps", res.arps.metrics)
    add("cnn_prior", res.prior.metrics)
    add("cnn_hybrid", res.hybrid.metrics)
    if res.tabular_prior is not None and res.tabular_hybrid is not None:
        add("tabular_prior", res.tabular_prior.metrics)
        add("tabular_hybrid", res.tabular_hybrid.metrics)

    return pd.DataFrame(rows)


def _summary_economics(res) -> dict[str, float]:
    """
    One-row summary economics deltas on eval wells.
    """
    df = res.economics.copy()
    out: dict[str, float] = {}

    def mean(name: str) -> float:
        return float(np.nanmean(df[name].to_numpy(dtype=np.float32)))

    # CNN deltas
    out["npv_cnn_prior_minus_arps_mean"] = mean("npv_cnn_prior") - mean("npv_arps")
    out["npv_cnn_hybrid_minus_arps_mean"] = mean("npv_cnn_hybrid") - mean("npv_arps")
    out["eur_cnn_prior_minus_arps_mean"] = mean("eur_cnn_prior_total") - mean("eur_arps_total")
    out["eur_cnn_hybrid_minus_arps_mean"] = mean("eur_cnn_hybrid_total") - mean("eur_arps_total")

    # Tabular deltas (if present)
    if "npv_tabular_prior" in df.columns and "npv_tabular_hybrid" in df.columns:
        out["npv_tabular_prior_minus_arps_mean"] = mean("npv_tabular_prior") - mean("npv_arps")
        out["npv_tabular_hybrid_minus_arps_mean"] = mean("npv_tabular_hybrid") - mean("npv_arps")
    if "eur_tabular_prior_total" in df.columns and "eur_tabular_hybrid_total" in df.columns:
        out["eur_tabular_prior_minus_arps_mean"] = mean("eur_tabular_prior_total") - mean("eur_arps_total")
        out["eur_tabular_hybrid_minus_arps_mean"] = mean("eur_tabular_hybrid_total") - mean("eur_arps_total")

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic sweep runner (seeds x history x lambda).")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--n-wells", type=int, default=200)
    parser.add_argument("--months", type=int, default=120)
    parser.add_argument("--depth-samples", type=int, default=512)
    parser.add_argument("--max-eval-wells", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=10)

    parser.add_argument("--seeds", type=str, default="7,13,21", help="Comma-separated dataset seeds")
    parser.add_argument("--history-months", type=str, default="12,24,36", help="Comma-separated history months")
    parser.add_argument("--lambda-reg", type=str, default="0.5,1.0,2.0", help="Comma-separated lambda values")

    parser.add_argument("--tabular", action="store_true", help="Enable tabular baseline (default: off)")
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    history_list = [int(x.strip()) for x in args.history_months.split(",") if x.strip()]
    lambdas = [float(x.strip()) for x in args.lambda_reg.split(",") if x.strip()]

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = Path(args.out_dir) / f"sweep_{run_id}"
    out_root.mkdir(parents=True, exist_ok=True)

    rows = []
    metric_rows = []

    for seed in seeds:
        ds = generate_synthetic_dataset(
            n_wells=int(args.n_wells),
            n_months=int(args.months),
            depth_samples=int(args.depth_samples),
            seed=int(seed),
        )
        for h in history_list:
            for lam in lambdas:
                cfg = SyntheticBenchmarkConfig(
                    split_seed=7,
                    train_seed=7,
                    train_frac=0.8,
                    history_months=int(h),
                    forecast_months=None,
                    epochs=int(args.epochs),
                    batch_size=32,
                    lr=1e-3,
                    lambda_reg=float(lam),
                    device="cpu",
                    tabular_enabled=bool(args.tabular),
                )
                res = run_synthetic_benchmark(ds, config=cfg, max_eval_wells=int(args.max_eval_wells))

                econ = _summary_economics(res)
                rows.append(
                    {
                        "seed": int(seed),
                        "history_months": int(h),
                        "lambda_reg": float(lam),
                        "n_eval": int(res.eval_idx.size),
                        "tabular_enabled": bool(args.tabular),
                        **econ,
                    }
                )

                msum = _summary_metrics(res)
                msum["seed"] = int(seed)
                msum["history_months"] = int(h)
                msum["lambda_reg"] = float(lam)
                metric_rows.append(msum)

    df = pd.DataFrame(rows)
    df.to_csv(out_root / "sweep_summary.csv", index=False)

    mdf = pd.concat(metric_rows, ignore_index=True) if metric_rows else pd.DataFrame()
    mdf.to_csv(out_root / "sweep_metrics.csv", index=False)

    print(f"Wrote: {out_root / 'sweep_summary.csv'}")
    print(f"Wrote: {out_root / 'sweep_metrics.csv'}")


if __name__ == "__main__":
    main()

