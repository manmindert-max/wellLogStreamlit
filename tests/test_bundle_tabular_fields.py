from __future__ import annotations

import io
import unittest
import zipfile

import numpy as np

from welllogsai.data.synthetic import generate_synthetic_dataset
from welllogsai.experiment.artifacts import zip_bytes_from_files
from welllogsai.experiment.bundles import build_synthetic_run_bundle_files
from welllogsai.experiment.synthetic_runner import SyntheticBenchmarkConfig, run_synthetic_benchmark


class TestBundleTabularFields(unittest.TestCase):
    def test_bundle_includes_tabular_arrays_when_enabled(self) -> None:
        ds = generate_synthetic_dataset(n_wells=60, n_months=36, depth_samples=64, seed=7)
        cfg = SyntheticBenchmarkConfig(epochs=2, batch_size=16, history_months=12, tabular_enabled=True)
        res = run_synthetic_benchmark(ds, config=cfg, max_eval_wells=10)

        files = build_synthetic_run_bundle_files(
            ds=ds,
            config={"width": 64, "dropout_p": 0.1},
            split={"eval_idx": res.eval_idx.astype(int).tolist()},
            eval_idx=res.eval_idx,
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
        )

        z = zip_bytes_from_files(files)
        with zipfile.ZipFile(io.BytesIO(z), "r") as zf:
            with zf.open("predictions.npz") as f:
                raw = f.read()
        pred = np.load(io.BytesIO(raw), allow_pickle=True)
        self.assertIn("q_tabular_prior", pred.files)
        self.assertIn("q_tabular_hybrid", pred.files)
        self.assertIn("tabular_prior_params", pred.files)


if __name__ == "__main__":
    unittest.main()

