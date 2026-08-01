"""
0005_device_profiling/fingerprint_registry.py
───────────────────────────────────────────────
Phase 5 — Persistent Fingerprint Registry

A SQLite-backed store that records every confirmed IoT device on the
monitored network.  Addresses Research Gap G5:

  "Systems maintaining an updateable device registry for longitudinal
   behavioural comparison are largely absent."

Per-device record:
  - Network identity: MAC address, latest IP
  - Device type:      Stage 2 classification result
  - Confidence:       latest Stage 2 probability
  - First / last seen timestamps
  - Observation count
  - Behavioural statistics: rolling history of feature vectors for
    drift detection by the Alert Engine

Design choices:
  - SQLite (stdlib): zero external dependency, works on Raspberry Pi
  - Thread-safe via threading.Lock + connection-per-operation pattern
  - JSON feature snapshot per inference, kept to last N observations to
    cap storage growth on edge hardware

Usage:
    registry = FingerprintRegistry(db_path="fingerprints.db")
    registry.register_or_update(
        mac="aa:bb:cc:dd:ee:ff",
        ip="192.168.1.42",
        device_type="Amazon Echo",
        confidence=0.95,
        is_iot=True,
        feature_vector={"pkt_len_mean": 312.5, "iat_mean": 0.012, ...},
    )
    device = registry.get_device("aa:bb:cc:dd:ee:ff")
    history = registry.get_behavioral_history("aa:bb:cc:dd:ee:ff", n=50)
"""

import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Path to the SQL schema file (relative to this module)
_SCHEMA_PATH = Path(__file__).parent / "profiling_schemas.sql"

# Maximum stored behavioral snapshots per device (to limit disk usage on edge)
MAX_BEHAVIORAL_HISTORY = 200


class FingerprintRegistry:
    """
    Thread-safe SQLite-backed IoT device fingerprint registry.

    Parameters
    ----------
    db_path : str | Path
        Path to the SQLite database file.  Created if it does not exist.
    max_history : int
        Maximum number of behavioral stat rows kept per device.
    """

    def __init__(
        self,
        db_path: str | Path = "fingerprints.db",
        max_history: int = MAX_BEHAVIORAL_HISTORY,
    ):
        self.db_path = Path(db_path)
        self.max_history = max_history
        self._lock = threading.Lock()
        self._init_db()

    # ── Database initialisation ───────────────────────────────────────────────

    def _init_db(self) -> None:
        """Create tables from schema SQL if they don't already exist."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            if _SCHEMA_PATH.exists():
                conn.executescript(_SCHEMA_PATH.read_text())
            else:
                # Inline schema fallback (in case SQL file is not present)
                conn.executescript(
                    """
                    PRAGMA journal_mode = WAL;
                    PRAGMA foreign_keys = ON;
                    CREATE TABLE IF NOT EXISTS devices (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        mac_address TEXT NOT NULL UNIQUE,
                        ip_address TEXT DEFAULT '',
                        device_type TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        first_seen TEXT NOT NULL,
                        last_seen TEXT NOT NULL,
                        observation_count INTEGER NOT NULL DEFAULT 1,
                        is_iot INTEGER NOT NULL DEFAULT 1,
                        notes TEXT DEFAULT ''
                    );
                    CREATE TABLE IF NOT EXISTS behavioral_stats (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        device_id INTEGER NOT NULL REFERENCES devices(id) ON DELETE CASCADE,
                        timestamp TEXT NOT NULL,
                        device_type TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        feature_vector TEXT NOT NULL,
                        src_ip TEXT DEFAULT '',
                        dst_ip TEXT DEFAULT ''
                    );
                    CREATE INDEX IF NOT EXISTS idx_behavioral_device_id
                        ON behavioral_stats(device_id);
                    CREATE TABLE IF NOT EXISTS alerts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        device_id INTEGER REFERENCES devices(id),
                        mac_address TEXT DEFAULT '',
                        ip_address TEXT DEFAULT '',
                        alert_type TEXT NOT NULL,
                        severity TEXT NOT NULL DEFAULT 'MEDIUM',
                        description TEXT NOT NULL,
                        predicted_type TEXT DEFAULT '',
                        registered_type TEXT DEFAULT '',
                        confidence REAL DEFAULT NULL,
                        resolved INTEGER NOT NULL DEFAULT 0,
                        resolved_at TEXT DEFAULT NULL
                    );
                    """
                )
        logger.debug(f"Registry database initialised: {self.db_path}")

    @contextmanager
    def _connect(self):
        """Return a SQLite connection context manager that closes the connection on exit."""
        conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            detect_types=sqlite3.PARSE_DECLTYPES,
        )
        try:
            yield conn
        finally:
            conn.close()

    # ── Core CRUD operations ──────────────────────────────────────────────────

    def register_or_update(
        self,
        mac: str,
        ip: str,
        device_type: str,
        confidence: float,
        is_iot: bool = True,
        feature_vector: Optional[Dict[str, Any]] = None,
        src_ip: str = "",
        dst_ip: str = "",
    ) -> int:
        """
        Insert a new device record or update an existing one.

        Parameters
        ----------
        mac : str
            MAC address (primary key, used as unique device identifier).
        ip : str
            Current IP address.
        device_type : str
            Stage 2 classifier output ("Amazon Echo", "non-IoT", …).
        confidence : float
            Classifier confidence in [0, 1].
        is_iot : bool
            True if Stage 1 classified this as IoT.
        feature_vector : dict | None
            Feature values for behavioral drift tracking.
        src_ip, dst_ip : str
            Flow endpoints (optional metadata).

        Returns
        -------
        int : device_id
        """
        now = datetime.now().isoformat()
        feature_json = json.dumps(feature_vector or {})

        with self._lock, self._connect() as conn:
            cursor = conn.cursor()
            # Check if device exists
            cursor.execute("SELECT id FROM devices WHERE mac_address = ?", (mac,))
            row = cursor.fetchone()

            if row is None:
                # New device
                cursor.execute(
                    """
                    INSERT INTO devices
                        (mac_address, ip_address, device_type, confidence,
                         first_seen, last_seen, observation_count, is_iot)
                    VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (mac, ip, device_type, confidence, now, now, int(is_iot)),
                )
                device_id = cursor.lastrowid
                logger.info(f"New device registered: {mac} → {device_type}")
            else:
                device_id = row[0]
                # Update existing record
                cursor.execute(
                    """
                    UPDATE devices SET
                        ip_address       = ?,
                        device_type      = ?,
                        confidence       = ?,
                        last_seen        = ?,
                        observation_count = observation_count + 1
                    WHERE id = ?
                    """,
                    (ip, device_type, confidence, now, device_id),
                )
                logger.debug(f"Device updated: {mac} → {device_type} (conf={confidence:.3f})")

            # Always record behavioral snapshot
            cursor.execute(
                """
                INSERT INTO behavioral_stats
                    (device_id, timestamp, device_type, confidence, feature_vector, src_ip, dst_ip)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (device_id, now, device_type, confidence, feature_json, src_ip, dst_ip),
            )

            # Prune old snapshots beyond max_history
            cursor.execute(
                """
                DELETE FROM behavioral_stats
                WHERE device_id = ?
                  AND id NOT IN (
                      SELECT id FROM behavioral_stats
                      WHERE device_id = ?
                      ORDER BY id DESC
                      LIMIT ?
                  )
                """,
                (device_id, device_id, self.max_history),
            )
            conn.commit()

        return device_id

    def get_device(self, mac: str) -> Optional[Dict]:
        """Return the device record for a given MAC, or None if not found."""
        with self._lock, self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM devices WHERE mac_address = ?", (mac,)
            )
            row = cursor.fetchone()
            if row is None:
                return None
            cols = [desc[0] for desc in cursor.description]
            return dict(zip(cols, row))

    def get_all_devices(self) -> List[Dict]:
        """Return all registered device records."""
        with self._lock, self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM devices ORDER BY last_seen DESC")
            rows = cursor.fetchall()
            cols = [desc[0] for desc in cursor.description]
            return [dict(zip(cols, row)) for row in rows]

    def get_behavioral_history(
        self, mac: str, n: int = 50
    ) -> List[Dict]:
        """
        Return the last N behavioral stat records for a device.

        Parameters
        ----------
        mac : str
            MAC address of the device.
        n : int
            Maximum number of records to return.

        Returns
        -------
        List of dicts with keys: timestamp, device_type, confidence, feature_vector.
        """
        with self._lock, self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT b.timestamp, b.device_type, b.confidence, b.feature_vector, b.src_ip, b.dst_ip
                FROM behavioral_stats b
                JOIN devices d ON b.device_id = d.id
                WHERE d.mac_address = ?
                ORDER BY b.id DESC
                LIMIT ?
                """,
                (mac, n),
            )
            rows = cursor.fetchall()
            result = []
            for row in rows:
                rec = {
                    "timestamp": row[0],
                    "device_type": row[1],
                    "confidence": row[2],
                    "feature_vector": json.loads(row[3]) if row[3] else {},
                    "src_ip": row[4],
                    "dst_ip": row[5],
                }
                result.append(rec)
            return result

    def get_feature_statistics(self, mac: str, n: int = 100) -> Dict:
        """
        Compute mean and std of each feature from the last N observations.
        Used by the Alert Engine for behavioral drift detection.

        Returns
        -------
        dict: {feature_name: {"mean": float, "std": float}, ...}
        """
        history = self.get_behavioral_history(mac, n=n)
        if not history:
            return {}

        import numpy as np
        # Collect all feature vectors
        all_features: Dict[str, List[float]] = {}
        for rec in history:
            fv = rec.get("feature_vector", {})
            for k, v in fv.items():
                try:
                    fval = float(v)
                    if not (fval != fval):  # skip NaN
                        all_features.setdefault(k, []).append(fval)
                except (TypeError, ValueError):
                    pass

        stats = {}
        for feat, vals in all_features.items():
            arr = np.array(vals)
            stats[feat] = {
                "mean": float(np.mean(arr)),
                "std":  float(np.std(arr)),
                "n":    len(arr),
            }
        return stats

    # ── Alert management ──────────────────────────────────────────────────────

    def log_alert(
        self,
        alert_type: str,
        description: str,
        severity: str = "MEDIUM",
        mac: str = "",
        ip: str = "",
        device_id: Optional[int] = None,
        predicted_type: str = "",
        registered_type: str = "",
        confidence: Optional[float] = None,
    ) -> int:
        """Insert an alert record and return its ID."""
        now = datetime.now().isoformat()
        with self._lock, self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO alerts
                    (timestamp, device_id, mac_address, ip_address,
                     alert_type, severity, description,
                     predicted_type, registered_type, confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (now, device_id, mac, ip, alert_type, severity, description,
                 predicted_type, registered_type, confidence),
            )
            conn.commit()
            return cursor.lastrowid

    def get_open_alerts(self, limit: int = 100) -> List[Dict]:
        """Return unresolved alerts, most recent first."""
        with self._lock, self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM alerts WHERE resolved = 0 ORDER BY id DESC LIMIT ?",
                (limit,),
            )
            rows = cursor.fetchall()
            cols = [desc[0] for desc in cursor.description]
            return [dict(zip(cols, row)) for row in rows]

    def resolve_alert(self, alert_id: int) -> None:
        """Mark an alert as resolved."""
        now = datetime.now().isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE alerts SET resolved = 1, resolved_at = ? WHERE id = ?",
                (now, alert_id),
            )
            conn.commit()

    # ── Reporting ─────────────────────────────────────────────────────────────

    def summary(self) -> Dict:
        """Return high-level registry statistics."""
        with self._lock, self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM devices")
            total_devices = cursor.fetchone()[0]
            cursor.execute("SELECT COUNT(*) FROM devices WHERE is_iot = 1")
            iot_devices = cursor.fetchone()[0]
            cursor.execute("SELECT COUNT(*) FROM alerts WHERE resolved = 0")
            open_alerts = cursor.fetchone()[0]
            cursor.execute("SELECT COUNT(*) FROM behavioral_stats")
            total_snapshots = cursor.fetchone()[0]
        return {
            "total_devices":    total_devices,
            "iot_devices":      iot_devices,
            "non_iot_devices":  total_devices - iot_devices,
            "open_alerts":      open_alerts,
            "total_snapshots":  total_snapshots,
        }

    def export_to_csv(self, output_dir: Path) -> None:
        """Export all tables to CSV for reporting / offline analysis."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        import pandas as pd
        with self._lock, self._connect() as conn:
            pd.read_sql("SELECT * FROM devices", conn).to_csv(
                output_dir / "devices.csv", index=False
            )
            pd.read_sql("SELECT * FROM alerts", conn).to_csv(
                output_dir / "alerts.csv", index=False
            )
        logger.info(f"Registry exported to {output_dir}")
