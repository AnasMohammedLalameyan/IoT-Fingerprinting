"""
tests/test_alert_engine.py
Unit tests for Phase 5 Alert Engine
"""

import tempfile
import unittest
from pathlib import Path

import importlib
ae_mod = importlib.import_module("0005_device_profiling.alert_engine")
reg_mod = importlib.import_module("0005_device_profiling.fingerprint_registry")

AlertEngine, AlertType = ae_mod.AlertEngine, ae_mod.AlertType
FingerprintRegistry = reg_mod.FingerprintRegistry


class TestAlertEngine(unittest.TestCase):

    def test_alert_engine_rules(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_file = Path(tmp_dir) / "test_alert_engine.db"
            registry = FingerprintRegistry(db_path=db_file)
            engine = AlertEngine(registry=registry, confidence_threshold=0.7)

            mac = "00:11:22:33:44:55"
            ip = "192.168.1.50"

            # Rule 1: New device alert
            alerts1 = engine.evaluate(
                mac=mac,
                ip=ip,
                is_iot=True,
                predicted_type="Smart Plug",
                confidence=0.9,
            )
            self.assertEqual(len(alerts1), 1)
            self.assertEqual(alerts1[0].alert_type, AlertType.NEW_DEVICE)

            # Rule 2: Type mismatch alert
            alerts2 = engine.evaluate(
                mac=mac,
                ip=ip,
                is_iot=True,
                predicted_type="Amazon Echo",  # Changed from Smart Plug
                confidence=0.85,
            )
            self.assertTrue(any(a.alert_type == AlertType.TYPE_MISMATCH for a in alerts2))

            # Rule 3: Low confidence alert
            alerts3 = engine.evaluate(
                mac="aa:aa:aa:aa:aa:aa",
                ip="192.168.1.99",
                is_iot=True,
                predicted_type="Camera",
                confidence=0.5,  # Below 0.7 threshold
            )
            self.assertTrue(any(a.alert_type == AlertType.LOW_CONFIDENCE for a in alerts3))


if __name__ == "__main__":
    unittest.main()
