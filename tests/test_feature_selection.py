"""
tests/test_feature_selection.py
Unit tests for Phase 3 Feature Selection
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import importlib
fs_mod = importlib.import_module("0003_feature_selection.feature_selector")
FeatureSelector, select_features = fs_mod.FeatureSelector, fs_mod.select_features


class TestFeatureSelection(unittest.TestCase):

    def test_feature_selector_voting(self):
        np.random.seed(42)
        n_samples = 100

        y = np.random.choice(["DeviceA", "DeviceB"], size=n_samples)
        f1 = np.where(y == "DeviceA", 10.0, 1.0) + np.random.normal(0, 0.1, n_samples)
        f2 = np.where(y == "DeviceA", 50.0, 5.0) + np.random.normal(0, 0.1, n_samples)
        f3 = np.random.normal(0, 1, n_samples)
        f4 = np.random.normal(0, 1, n_samples)
        f5 = np.random.normal(0, 1, n_samples)

        X = pd.DataFrame({"f1": f1, "f2": f2, "f3": f3, "f4": f4, "f5": f5})
        y_ser = pd.Series(y)

        selector = FeatureSelector(top_n=2, random_state=42)
        X_sel = selector.fit_transform(X, y_ser)

        self.assertEqual(X_sel.shape[1], 2)
        self.assertTrue("f1" in selector.selected_features or "f2" in selector.selected_features)

    def test_select_features_convenience_function(self):
        X = pd.DataFrame({
            "f1": [1, 2, 3, 4, 5, 6],
            "f2": [10, 20, 30, 40, 50, 60],
            "f3": [0.1, 0.2, 0.1, 0.2, 0.1, 0.2],
        })
        y = pd.Series(["A", "A", "A", "B", "B", "B"])

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            X_sel, selected = select_features(X, y, top_n=2, output_dir=tmp_path)
            self.assertEqual(len(selected), 2)
            self.assertTrue((tmp_path / "feature_votes.csv").exists())


if __name__ == "__main__":
    unittest.main()
