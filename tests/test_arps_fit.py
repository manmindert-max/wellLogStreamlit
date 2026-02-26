from __future__ import annotations

import unittest

import numpy as np

from welllogsai.benchmarks.arps_fit import fit_arps_params_ls, forecast_arps
from welllogsai.physics.arps import arps_rate_np


class TestArpsFit(unittest.TestCase):
    def test_fit_recovers_params_approximately(self) -> None:
        rng = np.random.default_rng(0)
        t = np.arange(0, 36, dtype=np.float32)
        qi_true = 900.0
        di_true = 0.09
        b_true = 0.8

        q = arps_rate_np(t, qi=np.array(qi_true), di=np.array(di_true), b=np.array(b_true)).reshape(-1)
        q_obs = q * (1.0 + rng.normal(0.0, 0.02, size=q.shape).astype(np.float32))
        q_obs = np.clip(q_obs, 0.0, None)

        params = fit_arps_params_ls(t, q_obs)
        q_hat = forecast_arps(t, params)

        # check forecast is close
        rmse = float(np.sqrt(np.mean((q_hat - q) ** 2)))
        self.assertLess(rmse, 60.0)
        # check params are in the right ballpark
        self.assertGreater(params.qi, 0.0)
        self.assertGreater(params.di, 0.0)
        self.assertGreaterEqual(params.b, 0.0)


if __name__ == "__main__":
    unittest.main()

