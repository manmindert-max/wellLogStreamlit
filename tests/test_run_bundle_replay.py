from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import torch

from welllogsai.data.synthetic import generate_synthetic_dataset
from welllogsai.experiment.artifacts import load_model_state, load_normalizer
from welllogsai.experiment.bundles import build_synthetic_run_bundle_files
from welllogsai.experiment.synthetic_runner import SyntheticBenchmarkConfig, run_synthetic_benchmark
from welllogsai.models.cnn_param import CnnParamModel
from welllogsai.physics.arps import arps_rate_np


class TestRunBundleReplay(unittest.TestCase):
    def test_bundle_replay_regenerates_prior_exactly(self) -> None:
        ds = generate_synthetic_dataset(n_wells=40, n_months=36, depth_samples=64, seed=7)
        cfg = SyntheticBenchmarkConfig(epochs=2, batch_size=16, history_months=12, forecast_months=12)
        res = run_synthetic_benchmark(ds, config=cfg, max_eval_wells=10)

        config_json = {
            "width": 64,
            "dropout_p": 0.1,
            "history_months": int(cfg.history_months),
            "forecast_months": int(cfg.forecast_months) if cfg.forecast_months is not None else None,
        }
        split_json = {
            "train_idx": res.train_idx.astype(int).tolist(),
            "val_idx": res.val_idx.astype(int).tolist(),
            "eval_idx": res.eval_idx.astype(int).tolist(),
        }

        files = build_synthetic_run_bundle_files(
            ds=ds,
            config=config_json,
            split=split_json,
            eval_idx=res.eval_idx,
            q_arps=res.arps.q_pred,
            q_prior=res.prior.q_pred,
            q_hybrid=res.hybrid.q_pred,
            prior_params=res.prior_params,
            normalizer=res.normalizer,
            model=res.model,
            include_weights=True,
        )

        # Extract bundle to disk to exercise load_* and torch.load path.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Write files to disk (direct write; filenames contain no subdirectories)
            for name, data in files.items():
                (root / name).write_bytes(data)

            normalizer2 = load_normalizer(root / "normalizer.npz")
            with np.load(root / "synthetic_dataset.npz", allow_pickle=True) as ds_npz:
                curves = np.asarray(ds_npz["curves"], dtype=np.float32)
                t = np.asarray(ds_npz["t"], dtype=np.float32)
                stream_names = tuple(str(x) for x in ds_npz["stream_names"].tolist())
            eval_idx = np.asarray(split_json["eval_idx"], dtype=np.int64)

            model2 = CnnParamModel(
                n_curves=int(curves.shape[1]),
                n_streams=len(stream_names),
                width=int(config_json["width"]),
                dropout_p=float(config_json["dropout_p"]),
            )
            load_model_state(root / "model_state.pt", model2, map_location="cpu")
            model2.eval()

            with torch.no_grad():
                x = torch.from_numpy(normalizer2.transform(curves[eval_idx])).to(dtype=torch.float32)
                params = model2(x).detach().numpy()

            q_prior = arps_rate_np(t, params[:, :, 0], params[:, :, 1], params[:, :, 2])

            with np.load(root / "predictions.npz", allow_pickle=True) as pred:
                self.assertTrue(np.allclose(pred["prior_params"], params, rtol=0.0, atol=0.0))
                self.assertTrue(np.allclose(pred["q_prior"], q_prior, rtol=0.0, atol=0.0))


if __name__ == "__main__":
    unittest.main()
