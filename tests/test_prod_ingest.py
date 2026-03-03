from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from welllogsai.data.prod_ingest import align_prod_to_wells, guess_prod_columns, to_monthly_grid


class TestProdIngest(unittest.TestCase):
    def test_guess_prod_columns_common_names(self) -> None:
        df = pd.DataFrame(
            {
                "well_id": ["A", "A", "B"],
                "date": ["2024-01-01", "2024-02-01", "2024-01-15"],
                "oil_rate": [100.0, 90.0, 50.0],
                "gas_rate": [300.0, 270.0, 120.0],
                "water_rate": [10.0, 12.0, 5.0],
            }
        )
        cols = guess_prod_columns(df)
        self.assertEqual(cols.well_id, "well_id")
        self.assertEqual(cols.date, "date")
        self.assertEqual(cols.oil, "oil_rate")
        self.assertEqual(cols.gas, "gas_rate")
        self.assertEqual(cols.water, "water_rate")

    def test_monthly_grid_and_alignment(self) -> None:
        df = pd.DataFrame(
            {
                "well_id": ["A", "A", "B"],
                "date": ["2024-01-05", "2024-02-10", "2024-01-20"],
                "oil": [100.0, 80.0, 60.0],
                "gas": [200.0, 150.0, 120.0],
                "water": [10.0, 12.0, 5.0],
            }
        )
        cols = guess_prod_columns(df)
        t, per_well = to_monthly_grid(df, cols, interpret_as_volumes=False)
        self.assertEqual(int(t.size), 2)  # Jan, Feb
        self.assertIn("A", per_well)
        self.assertIn("B", per_well)

        well_ids = np.array(["A", "B", "C"], dtype=object)
        q = align_prod_to_wells(well_ids, t, per_well)
        self.assertEqual(q.shape, (3, 3, 2))
        # C is missing -> all NaN
        self.assertTrue(np.isnan(q[2]).all())
        # A has both months
        self.assertTrue(np.isfinite(q[0, :, 0]).all())
        self.assertTrue(np.isfinite(q[0, :, 1]).all())


if __name__ == "__main__":
    unittest.main()

