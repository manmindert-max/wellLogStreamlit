from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from welllogsai.data.synthetic import generate_synthetic_dataset


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and sanity-check synthetic well log dataset.")
    parser.add_argument("--n-wells", type=int, default=200)
    parser.add_argument("--months", type=int, default=120)
    parser.add_argument("--depth-samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)

    ds = generate_synthetic_dataset(
        n_wells=args.n_wells,
        n_months=args.months,
        depth_samples=args.depth_samples,
        seed=args.seed,
    )

    print("SyntheticDataset")
    print(f"- wells: {ds.well_id.size}")
    print(f"- depth samples: {ds.depth_md.size}")
    print(f"- curves: {ds.curve_names} => {ds.curves.shape}")
    print(f"- streams: {ds.stream_names} => rates {ds.q.shape}, params {ds.decline_params.shape}")

    # Save compact artifacts
    npz_path = out_dir / "synthetic_dataset.npz"
    np.savez_compressed(
        npz_path,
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
    print(f"- wrote: {npz_path}")

    # Params table
    cols = []
    data = {"well_id": ds.well_id, "x": ds.xy[:, 0], "y": ds.xy[:, 1]}
    for s, name in enumerate(ds.stream_names):
        for j, p in enumerate(("qi", "Di", "b")):
            col = f"{name}_{p}"
            cols.append(col)
            data[col] = ds.decline_params[:, s, j]
    df = pd.DataFrame(data)
    csv_path = out_dir / "synthetic_params.csv"
    df.to_csv(csv_path, index=False)
    print(f"- wrote: {csv_path}")

    # Plot an example well
    i = 0
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 1, height_ratios=[2, 1])

    ax0 = fig.add_subplot(gs[0, 0])
    for c, name in enumerate(ds.curve_names):
        ax0.plot(ds.curves[i, c, :], ds.depth_md, label=name, linewidth=1.2)
    ax0.invert_yaxis()
    ax0.set_xlabel("Curve value (synthetic)")
    ax0.set_ylabel("Depth MD")
    ax0.set_title(f"Example well logs: {ds.well_id[i]}")
    ax0.legend(ncol=min(5, len(ds.curve_names)))

    ax1 = fig.add_subplot(gs[1, 0])
    for s, name in enumerate(ds.stream_names):
        ax1.plot(ds.t, ds.q[i, s, :], label=name, linewidth=2.0)
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Rate (synthetic)")
    ax1.set_title("Example production rates")
    ax1.legend(ncol=min(3, len(ds.stream_names)))
    ax1.grid(True, alpha=0.3)

    fig.tight_layout()
    png_path = out_dir / "synthetic_example.png"
    fig.savefig(png_path, dpi=160)
    plt.close(fig)
    print(f"- wrote: {png_path}")


if __name__ == "__main__":
    main()
