"""
tests/test_classification.py
Unit tests for Phase 4 Classification & Two-Stage Pipeline
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import importlib
s1_mod = importlib.import_module("0004_classification.stage1_binary")
s2_mod = importlib.import_module("0004_classification.stage2_multiclass")
pipe_mod = importlib.import_module("0004_classification.two_stage_pipeline")

BinaryIoTClassifier = s1_mod.BinaryIoTClassifier
DeviceTypeClassifier = s2_mod.DeviceTypeClassifier
TwoStagePipeline = pipe_mod.TwoStagePipeline


class TestClassification(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        n = 60
        self.X = pd.DataFrame({
            "f1": np.random.rand(n),
            "f2": np.random.rand(n),
            "f3": np.random.rand(n),
        })
        self.y_binary = pd.Series([1] * 40 + [0] * 20)
        self.y_multi = pd.Series(["Amazon Echo"] * 20 + ["Smart Plug"] * 20 + ["non-IoT"] * 20)

    def test_stage1_binary_classifier(self):
        clf = BinaryIoTClassifier(classifier="dt")
        clf.fit(self.X, self.y_binary)

        preds = clf.predict(self.X)
        self.assertEqual(len(preds), len(self.X))

        metrics = clf.evaluate(self.X, self.y_binary, verbose=False)
        self.assertIn("accuracy", metrics)
        self.assertGreaterEqual(metrics["accuracy"], 0.0)

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / "stage1.pkl"
            clf.save(model_path)
            loaded_clf = BinaryIoTClassifier.load(model_path)
            self.assertEqual(loaded_clf.predict(self.X).shape, preds.shape)

    def test_stage2_multiclass_classifier(self):
        clf = DeviceTypeClassifier(classifier="dt")
        clf.fit(self.X, self.y_multi)

        preds = clf.predict(self.X)
        self.assertEqual(len(preds), len(self.X))

        labels, conf = clf.predict_with_confidence(self.X)
        self.assertEqual(len(labels), len(self.X))
        self.assertEqual(len(conf), len(self.X))

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / "stage2.pkl"
            clf.save(model_path)
            loaded_clf = DeviceTypeClassifier.load(model_path)
            self.assertEqual(loaded_clf.predict(self.X).shape, preds.shape)

    def test_two_stage_pipeline(self):
        s1 = BinaryIoTClassifier(classifier="dt").fit(self.X, self.y_binary)
        s2 = DeviceTypeClassifier(classifier="dt").fit(self.X, self.y_multi)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            s1_path = tmp_path / "s1.pkl"
            s2_path = tmp_path / "s2.pkl"
            s1.save(s1_path)
            s2.save(s2_path)

            pipeline = TwoStagePipeline.load(s1_path, s2_path)

            batch_res = pipeline.predict_batch(self.X)
            self.assertIn("is_iot", batch_res.columns)
            self.assertIn("device_type", batch_res.columns)
            self.assertIn("total_latency_ms", batch_res.columns)
            self.assertEqual(len(batch_res), len(self.X))

            single_res = pipeline.predict_single(self.X.iloc[0].to_dict())
            self.assertIsInstance(single_res.is_iot, bool)
            self.assertGreaterEqual(single_res.total_latency_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
