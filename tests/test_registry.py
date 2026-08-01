"""
tests/test_registry.py
Unit tests for Phase 5 Persistent Fingerprint Registry
"""

import tempfile
import unittest
from pathlib import Path

import importlib
reg_mod = importlib.import_module("0005_device_profiling.fingerprint_registry")
FingerprintRegistry = reg_mod.FingerprintRegistry


class TestFingerprintRegistry(unittest.TestCase):

    def test_fingerprint_registry_crud(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_file = Path(tmp_dir) / "test_fingerprints.db"
            registry = FingerprintRegistry(db_path=db_file)

            mac = "aa:bb:cc:dd:ee:ff"
            ip = "192.168.1.10"
            dev_type = "Amazon Echo"
            fv = {"f1": 12.5, "f2": 100.0}

            # Register new device
            dev_id = registry.register_or_update(
                mac=mac, ip=ip, device_type=dev_type, confidence=0.95, feature_vector=fv
            )
            self.assertGreater(dev_id, 0)

            device = registry.get_device(mac)
            self.assertIsNotNone(device)
            self.assertEqual(device["mac_address"], mac)
            self.assertEqual(device["device_type"], dev_type)
            self.assertEqual(device["observation_count"], 1)

            # Update device
            registry.register_or_update(
                mac=mac, ip="192.168.1.11", device_type=dev_type, confidence=0.98, feature_vector=fv
            )
            updated = registry.get_device(mac)
            self.assertEqual(updated["observation_count"], 2)
            self.assertEqual(updated["ip_address"], "192.168.1.11")

            history = registry.get_behavioral_history(mac)
            self.assertEqual(len(history), 2)

            stats = registry.get_feature_statistics(mac)
            self.assertIn("f1", stats)
            self.assertEqual(stats["f1"]["mean"], 12.5)

    def test_registry_alerts(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_file = Path(tmp_dir) / "test_alerts.db"
            registry = FingerprintRegistry(db_path=db_file)

            alert_id = registry.log_alert(
                alert_type="NEW_DEVICE",
                description="Test alert",
                severity="HIGH",
                mac="11:22:33:44:55:66",
            )
            self.assertGreater(alert_id, 0)

            open_alerts = registry.get_open_alerts()
            self.assertEqual(len(open_alerts), 1)
            self.assertEqual(open_alerts[0]["id"], alert_id)

            registry.resolve_alert(alert_id)
            self.assertEqual(len(registry.get_open_alerts()), 0)


if __name__ == "__main__":
    unittest.main()
