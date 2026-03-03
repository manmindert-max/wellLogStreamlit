from __future__ import annotations

import unittest

import numpy as np

from welllogsai.data.las_ingest import auto_map_curves, resample_to_grid


class TestLasIngest(unittest.TestCase):
    def test_auto_map_curves_prefers_known_synonyms(self) -> None:
        available = ["CGR", "LLD", "DEN", "TNPH", "DTC", "SOMETHINGELSE"]
        mapped = auto_map_curves(available)
        self.assertEqual(mapped["GR"], "CGR")
        self.assertEqual(mapped["RT"], "LLD")
        self.assertEqual(mapped["RHOB"], "DEN")
        self.assertEqual(mapped["NPHI"], "TNPH")
        self.assertEqual(mapped["DT"], "DTC")

    def test_resample_to_grid_sorts_and_clamps_range(self) -> None:
        depth = np.array([200.0, 100.0, 150.0], dtype=np.float32)
        values = np.array([2.0, 1.0, 1.5], dtype=np.float32)
        target = np.array([50.0, 100.0, 125.0, 175.0, 250.0], dtype=np.float32)

        out = resample_to_grid(depth, values, target)
        self.assertTrue(np.isnan(out[0]))  # below min depth
        self.assertTrue(np.isnan(out[-1]))  # above max depth
        self.assertTrue(np.isfinite(out[1:-1]).all())
        self.assertAlmostEqual(float(out[1]), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()

