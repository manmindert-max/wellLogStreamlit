from __future__ import annotations

import unittest

import numpy as np

from welllogsai.data.synthetic import generate_synthetic_dataset
from welllogsai.experiment.tabular_baseline import extract_log_features, fit_tabular_baseline, predict_tabular_params


class TestTabularBaseline(unittest.TestCase):
    def test_extract_log_features_shape(self) -> None:
        ds = generate_synthetic_dataset(n_wells=10, n_months=12, depth_samples=32, seed=7)
        X, names = extract_log_features(ds.curves, ds.curve_names)
        self.assertEqual(X.shape[0], 10)
        self.assertEqual(X.shape[1], len(names))
        # 8 stats per curve
        self.assertEqual(X.shape[1], len(ds.curve_names) * 8)
        self.assertTrue(np.isfinite(X).all())

    def test_fit_and_predict_params_shape(self) -> None:
        ds = generate_synthetic_dataset(n_wells=40, n_months=24, depth_samples=64, seed=7)
        train_idx = np.arange(0, 30, dtype=np.int64)
        model = fit_tabular_baseline(
            curves=ds.curves,
            curve_names=ds.curve_names,
            y_params=ds.decline_params,
            train_idx=train_idx,
        )
        pred = predict_tabular_params(model, ds.curves[:5])
        self.assertEqual(pred.shape, (5, len(ds.stream_names), 3))
        self.assertTrue(np.isfinite(pred).all())


if __name__ == "__main__":
    unittest.main()

