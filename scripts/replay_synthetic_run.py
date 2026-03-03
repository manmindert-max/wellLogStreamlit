from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from welllogsai.experiment.artifacts import load_json, load_model_state, load_normalizer  # noqa: E402
from welllogsai.models.cnn_param import CnnParamModel  # noqa: E402
from welllogsai.physics.arps import arps_rate_np  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay inference from a synthetic run directory.")
    parser.add_argument("run_dir", type=str, help="Path to results/synthetic_<run_id>/")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise SystemExit(f"Run dir not found: {run_dir}")

    cfg = load_json(run_dir / "config.json")
    if not isinstance(cfg, dict):
        raise SystemExit("config.json must be a JSON object")

    ds = np.load(run_dir / "synthetic_dataset.npz", allow_pickle=True)
    curves = np.asarray(ds["curves"], dtype=np.float32)
    t = np.asarray(ds["t"], dtype=np.float32)
    stream_names = tuple(str(x) for x in ds["stream_names"].tolist())

    split = load_json(run_dir / "split.json")
    if not isinstance(split, dict) or "eval_idx" not in split:
        raise SystemExit("split.json missing eval_idx")
    eval_idx = np.asarray(split["eval_idx"], dtype=np.int64)

    normalizer = load_normalizer(run_dir / "normalizer.npz")

    width = int(cfg.get("width", 64))
    dropout_p = float(cfg.get("dropout_p", 0.1))
    model = CnnParamModel(n_curves=int(curves.shape[1]), n_streams=len(stream_names), width=width, dropout_p=dropout_p)
    model = load_model_state(run_dir / "model_state.pt", model, map_location=str(args.device))
    model.to(torch.device(str(args.device)))
    model.eval()

    with torch.no_grad():
        x = torch.from_numpy(normalizer.transform(curves[eval_idx])).to(dtype=torch.float32, device=str(args.device))
        params = model(x).detach().cpu().numpy().astype(np.float32)  # (E,S,3)

    q_prior = arps_rate_np(t, params[:, :, 0], params[:, :, 1], params[:, :, 2])
    out_path = run_dir / "replay_outputs.npz"
    np.savez_compressed(out_path, eval_idx=eval_idx, prior_params=params, q_prior=q_prior)
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()

