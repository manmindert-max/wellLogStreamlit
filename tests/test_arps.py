from __future__ import annotations

import math
import unittest

import numpy as np

from welllogsai.physics.arps import arps_rate_np


class TestArps(unittest.TestCase):
    def test_exponential_b0(self) -> None:
        t = np.arange(0, 10, dtype=np.float32)
        qi = np.array(1000.0, dtype=np.float32)
        di = np.array(0.1, dtype=np.float32)
        b = np.array(0.0, dtype=np.float32)

        q = arps_rate_np(t, qi=qi, di=di, b=b).reshape(-1)
        expected = qi * np.exp(-di * t)
        self.assertTrue(np.allclose(q, expected, rtol=1e-5, atol=1e-5))

    def test_decline_monotonic_typical(self) -> None:
        t = np.arange(0, 60, dtype=np.float32)
        q = arps_rate_np(t, qi=np.array(1200.0), di=np.array(0.08), b=np.array(0.7)).reshape(-1)
        # allow very small numerical noise
        diffs = np.diff(q)
        self.assertLessEqual(float(diffs.max()), 1e-4)
        self.assertTrue(math.isfinite(float(q[-1])))


if __name__ == "__main__":
    unittest.main()

