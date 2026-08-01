"""
tests/test_data_conditioning.py
Unit tests for Phase 1 Data Conditioning
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import importlib
dc_mod = importlib.import_module("0001_data_conditioning.data_cleaner")
rm_mod = importlib.import_module("0001_data_conditioning.resource_monitor")
DataCleaner = dc_mod.DataCleaner
PhaseMonitor = rm_mod.PhaseMonitor


class TestDataConditioning(unittest.TestCase):

    def test_data_cleaner_nulls_and_duplicates(self):
        df = pd.DataFrame({
            "f1": [1.0, 2.0, np.nan, 2.0, 5.0],
            "f2": [10.0, 20.0, 30.0, 20.0, 50.0],
            "device_category": ["A", "B", "C", "B", "E"],
        })
        cleaner = DataCleaner(label_col="device_category")
        cleaned = cleaner.fit_transform(df)

        self.assertEqual(len(cleaned), 3)
        self.assertEqual(cleaner.stats["nulls_dropped"], 1)
        self.assertEqual(cleaner.stats["duplicates_dropped"], 1)

    def test_data_cleaner_outliers(self):
        np.random.seed(42)
        normal = np.random.normal(loc=100, scale=5, size=50)
        outlier = 1000.0
        data = np.append(normal, outlier)

        df = pd.DataFrame({
            "f1": data,
            "device_category": ["A"] * len(data),
        })

        cleaner = DataCleaner(iqr_multiplier=1.5, label_col="device_category")
        cleaned = cleaner.fit_transform(df)

        self.assertLess(len(cleaned), len(df))
        self.assertGreater(cleaner.stats["outliers_dropped"], 0)

    def test_resource_monitor(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            with PhaseMonitor("test_mon", output_dir=tmp_path, verbose=False) as mon:
                mon.add_note("unit_test", True)
                _ = sum(range(10000))

            self.assertGreaterEqual(mon.stats.elapsed_seconds, 0.0)
            json_files = list(tmp_path.glob("*.json"))
            self.assertEqual(len(json_files), 1)


if __name__ == "__main__":
    unittest.main()
