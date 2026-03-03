from __future__ import annotations

import argparse
import tempfile
import zipfile
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from welllogsai.economics.npv import EconomicsConfig, compute_npv_per_well  # noqa: E402
from welllogsai.experiment.artifacts import load_json, load_model_state, load_normalizer  # noqa: E402
from welllogsai.models.cnn_param import CnnParamModel  # noqa: E402
from welllogsai.physics.arps import arps_rate_np  # noqa: E402


def _extract_zip(zip_path: Path, out_dir: Path) -> None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)


def _load_economics_config(path: Path) -> EconomicsConfig:
    if not path.exists():
        return EconomicsConfig()
    obj = load_json(path)
    if not isinstance(obj, dict):
        return EconomicsConfig()
    keys = set(EconomicsConfig.__dataclass_fields__.keys())  # type: ignore[attr-defined]
    kwargs = {k: obj[k] for k in obj.keys() if k in keys}
    return EconomicsConfig(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a Streamlit run bundle ZIP (synthetic-only).")
    parser.add_argument("zip_path", type=str, help="Path to the downloaded run_bundle.zip")
    parser.add_argument("--out-dir", type=str, default="", help="Where to extract and write outputs (default: temp)")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--compare", action="store_true", help="Compare regenerated q_prior vs predictions.npz if present")
    args = parser.parse_args()

    zip_path = Path(args.zip_path)
    if not zip_path.exists():
        raise SystemExit(f"ZIP not found: {zip_path}")

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        _extract_zip(zip_path, out_dir)
    else:
        td = tempfile.TemporaryDirectory()
        out_dir = Path(td.name)
        _extract_zip(zip_path, out_dir)

    required = ["config.json", "split.json", "synthetic_dataset.npz", "normalizer.npz"]
    missing = [name for name in required if not (out_dir / name).exists()]
    if missing:
        raise SystemExit(f"Missing required files in ZIP: {missing}")

    cfg = load_json(out_dir / "config.json")
    if not isinstance(cfg, dict):
        raise SystemExit("config.json must be a JSON object")

    split = load_json(out_dir / "split.json")
    if not isinstance(split, dict) or "eval_idx" not in split:
        raise SystemExit("split.json missing eval_idx")
    eval_idx = np.asarray(split["eval_idx"], dtype=np.int64)

    ds = np.load(out_dir / "synthetic_dataset.npz", allow_pickle=True)
    curves = np.asarray(ds["curves"], dtype=np.float32)
    t = np.asarray(ds["t"], dtype=np.float32)
    stream_names = tuple(str(x) for x in ds["stream_names"].tolist())

    normalizer = load_normalizer(out_dir / "normalizer.npz")

    # If model weights aren't present, we can’t regenerate AI prior.
    model_state_path = out_dir / "model_state.pt"
    if not model_state_path.exists():
        print("model_state.pt not found in ZIP; cannot replay AI prior/hybrid. Re-download bundle with weights included.")
        return

    width = int(cfg.get("width", 64))
    dropout_p = float(cfg.get("dropout_p", 0.1))
    model = CnnParamModel(n_curves=int(curves.shape[1]), n_streams=len(stream_names), width=width, dropout_p=dropout_p)
    load_model_state(model_state_path, model, map_location=str(args.device))
    model.to(torch.device(str(args.device)))
    model.eval()

    with torch.no_grad():
        x = torch.from_numpy(normalizer.transform(curves[eval_idx])).to(dtype=torch.float32, device=str(args.device))
        prior_params = model(x).detach().cpu().numpy().astype(np.float32)

    q_prior = arps_rate_np(t, prior_params[:, :, 0], prior_params[:, :, 1], prior_params[:, :, 2])
    np.savez_compressed(out_dir / "replay_outputs.npz", eval_idx=eval_idx, prior_params=prior_params, q_prior=q_prior)
    print(f"Wrote: {out_dir / 'replay_outputs.npz'}")

    # Recompute default economics if possible
    econ_cfg = _load_economics_config(out_dir / "economics_config.json")
    if "q" in ds:
        q_true = np.asarray(ds["q"], dtype=np.float32)[eval_idx]
        econ_rows = {
            "npv_true": compute_npv_per_well(q_true, econ_cfg),
            "npv_prior": compute_npv_per_well(q_prior, econ_cfg),
        }
        np.savez_compressed(out_dir / "economics_replay.npz", **econ_rows)
        print(f"Wrote: {out_dir / 'economics_replay.npz'}")

    if args.compare and (out_dir / "predictions.npz").exists():
        pred = np.load(out_dir / "predictions.npz", allow_pickle=True)
        if "q_prior" in pred:
            dq = float(np.mean(np.abs(np.asarray(pred["q_prior"], dtype=np.float32) - q_prior)))
            print(f"Compare: mean_abs_diff(q_prior)={dq:.6g}")
        if "prior_params" in pred:
            dp = float(np.mean(np.abs(np.asarray(pred["prior_params"], dtype=np.float32) - prior_params)))
            print(f"Compare: mean_abs_diff(prior_params)={dp:.6g}")


if __name__ == "__main__":
    main()
