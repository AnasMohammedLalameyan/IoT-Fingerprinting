"""
0005_device_profiling/alert_engine.py
───────────────────────────────────────
Phase 5 — Alert Engine

Evaluates each inference result against the Fingerprint Registry and
raises anomaly flags when conditions indicate a security concern.
Addresses Research Gap G4:

  "Fingerprinting is mostly treated as pure classification; few systems
   feed results into an active anomaly-detection/response pipeline."

Alert types:
  ┌─────────────────────┬────────────────────────────────────────────────────┐
  │ Alert Type          │ Condition                                           │
  ├─────────────────────┼────────────────────────────────────────────────────┤
  │ NEW_DEVICE          │ MAC not previously seen in registry                 │
  │ TYPE_MISMATCH       │ Predicted type ≠ registered type (device changed?)  │
  │ LOW_CONFIDENCE      │ Stage 2 confidence below threshold                  │
  │ BEHAVIORAL_DRIFT    │ Feature vector deviates > N std from historical mean│
  │ UNKNOWN_DEVICE      │ IoT device with confidence too low to classify       │
  └─────────────────────┴────────────────────────────────────────────────────┘

Usage:
    registry = FingerprintRegistry("fingerprints.db")
    engine = AlertEngine(registry)
    alerts = engine.evaluate(
        mac="aa:bb:cc:dd:ee:ff",
        ip="192.168.1.42",
        is_iot=True,
        predicted_type="Amazon Echo",
        confidence=0.92,
        feature_vector={"pkt_len_mean": 312.5, ...},
    )
    for alert in alerts:
        print(alert)
"""

import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from .fingerprint_registry import FingerprintRegistry
except ImportError:
    from fingerprint_registry import FingerprintRegistry

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Alert definitions
# ─────────────────────────────────────────────────────────────────────────────

class AlertType(str, Enum):
    NEW_DEVICE        = "NEW_DEVICE"
    TYPE_MISMATCH     = "TYPE_MISMATCH"
    LOW_CONFIDENCE    = "LOW_CONFIDENCE"
    BEHAVIORAL_DRIFT  = "BEHAVIORAL_DRIFT"
    UNKNOWN_DEVICE    = "UNKNOWN_DEVICE"


class Severity(str, Enum):
    LOW    = "LOW"
    MEDIUM = "MEDIUM"
    HIGH   = "HIGH"


@dataclass
class Alert:
    """Represents a single anomaly detection event."""
    alert_type:      AlertType
    severity:        Severity
    description:     str
    mac:             str
    ip:              str
    predicted_type:  str
    registered_type: str
    confidence:      float
    timestamp:       str
    alert_id:        int = -1    # Populated after persisting to DB

    def to_dict(self) -> dict:
        d = asdict(self)
        d["alert_type"] = self.alert_type.value
        d["severity"] = self.severity.value
        return d

    def __str__(self) -> str:
        return (
            f"[{self.severity.value}] {self.alert_type.value} | "
            f"{self.mac} ({self.ip}) | "
            f"predicted={self.predicted_type} registered={self.registered_type} "
            f"conf={self.confidence:.3f} | {self.description}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# AlertEngine
# ─────────────────────────────────────────────────────────────────────────────

class AlertEngine:
    """
    Evaluates inference results against the fingerprint registry and
    generates anomaly alerts.

    Parameters
    ----------
    registry : FingerprintRegistry
        The persistent device store.
    confidence_threshold : float
        Minimum acceptable Stage 2 confidence (default 0.7).
        Results below this trigger LOW_CONFIDENCE or UNKNOWN_DEVICE alerts.
    drift_n_std : float
        Number of standard deviations from historical mean before a
        BEHAVIORAL_DRIFT alert is raised (default 3.0).
    min_history_for_drift : int
        Minimum number of historical observations needed before drift
        detection is activated (default 10).
    """

    def __init__(
        self,
        registry: FingerprintRegistry,
        confidence_threshold: float = 0.7,
        drift_n_std: float = 3.0,
        min_history_for_drift: int = 10,
    ):
        self.registry = registry
        self.confidence_threshold = confidence_threshold
        self.drift_n_std = drift_n_std
        self.min_history_for_drift = min_history_for_drift

    # ── Main evaluation entry point ───────────────────────────────────────────

    def evaluate(
        self,
        mac: str,
        ip: str,
        is_iot: bool,
        predicted_type: str,
        confidence: float,
        feature_vector: Optional[Dict[str, Any]] = None,
        src_ip: str = "",
        dst_ip: str = "",
        auto_register: bool = True,
    ) -> List[Alert]:
        """
        Evaluate one inference result and return any triggered alerts.

        Parameters
        ----------
        mac : str           MAC address of the observed device.
        ip : str            Current IP address.
        is_iot : bool       Stage 1 result.
        predicted_type : str Stage 2 device class prediction.
        confidence : float  Stage 2 max class probability.
        feature_vector : dict | None   Feature values for this flow.
        src_ip, dst_ip : str           Flow endpoints.
        auto_register : bool
            If True, automatically register/update the device in the
            registry after evaluation (default True).

        Returns
        -------
        List[Alert]
        """
        alerts: List[Alert] = []
        now = datetime.now().isoformat()
        fv = feature_vector or {}

        existing = self.registry.get_device(mac)

        # ── Rule 1: New device ─────────────────────────────────────────────────
        if existing is None:
            alert = Alert(
                alert_type=AlertType.NEW_DEVICE,
                severity=Severity.MEDIUM,
                description=(
                    f"Previously unseen device detected on the network. "
                    f"MAC={mac}, IP={ip}, classified as '{predicted_type}'."
                ),
                mac=mac, ip=ip,
                predicted_type=predicted_type,
                registered_type="",
                confidence=confidence,
                timestamp=now,
            )
            alerts.append(alert)
            logger.warning(f"NEW_DEVICE: {mac} ({predicted_type})")

        else:
            registered_type = existing.get("device_type", "")

            # ── Rule 2: Type mismatch ─────────────────────────────────────────
            if (
                predicted_type != registered_type
                and predicted_type != "non-IoT"
                and registered_type != "non-IoT"
            ):
                alert = Alert(
                    alert_type=AlertType.TYPE_MISMATCH,
                    severity=Severity.HIGH,
                    description=(
                        f"Device type changed from '{registered_type}' to '{predicted_type}'. "
                        f"This may indicate device substitution or firmware change."
                    ),
                    mac=mac, ip=ip,
                    predicted_type=predicted_type,
                    registered_type=registered_type,
                    confidence=confidence,
                    timestamp=now,
                )
                alerts.append(alert)
                logger.warning(
                    f"TYPE_MISMATCH: {mac} expected={registered_type} got={predicted_type}"
                )

            # ── Rule 3: Behavioral drift ──────────────────────────────────────
            if fv:
                drift_alert = self._check_drift(
                    mac=mac, ip=ip, fv=fv, predicted_type=predicted_type,
                    confidence=confidence, now=now,
                )
                if drift_alert:
                    alerts.append(drift_alert)

        # ── Rule 4: Low confidence ─────────────────────────────────────────────
        if is_iot and confidence < self.confidence_threshold:
            if confidence < 0.4:
                alert_type = AlertType.UNKNOWN_DEVICE
                severity = Severity.HIGH
                desc = (
                    f"IoT device could not be confidently identified "
                    f"(confidence={confidence:.3f} < 0.4). May be a rogue device."
                )
            else:
                alert_type = AlertType.LOW_CONFIDENCE
                severity = Severity.LOW
                desc = (
                    f"Classifier confidence below threshold "
                    f"({confidence:.3f} < {self.confidence_threshold}). "
                    f"Predicted: '{predicted_type}'."
                )
            alert = Alert(
                alert_type=alert_type,
                severity=severity,
                description=desc,
                mac=mac, ip=ip,
                predicted_type=predicted_type,
                registered_type=existing.get("device_type", "") if existing else "",
                confidence=confidence,
                timestamp=now,
            )
            alerts.append(alert)

        # ── Persist alerts to registry ─────────────────────────────────────────
        device_id = existing.get("id") if existing else None
        for alert in alerts:
            alert.alert_id = self.registry.log_alert(
                alert_type=alert.alert_type.value,
                description=alert.description,
                severity=alert.severity.value,
                mac=mac, ip=ip,
                device_id=device_id,
                predicted_type=alert.predicted_type,
                registered_type=alert.registered_type,
                confidence=alert.confidence,
            )

        # ── Auto-register / update device in registry ─────────────────────────
        if auto_register:
            device_id = self.registry.register_or_update(
                mac=mac, ip=ip,
                device_type=predicted_type,
                confidence=confidence,
                is_iot=is_iot,
                feature_vector=fv,
                src_ip=src_ip, dst_ip=dst_ip,
            )

        return alerts

    # ── Drift detection ───────────────────────────────────────────────────────

    def _check_drift(
        self,
        mac: str,
        ip: str,
        fv: Dict[str, Any],
        predicted_type: str,
        confidence: float,
        now: str,
    ) -> Optional[Alert]:
        """
        Compare the current feature vector to the historical mean/std.
        If any feature deviates by more than drift_n_std standard deviations,
        raise a BEHAVIORAL_DRIFT alert.
        """
        history_stats = self.registry.get_feature_statistics(
            mac, n=self.min_history_for_drift * 2
        )

        if not history_stats:
            return None  # Not enough history

        n_observed = min(
            s["n"] for s in history_stats.values() if s.get("n", 0) > 0
        ) if history_stats else 0

        if n_observed < self.min_history_for_drift:
            return None

        drifted_features = []
        for feat, val in fv.items():
            if feat not in history_stats:
                continue
            try:
                v = float(val)
            except (TypeError, ValueError):
                continue
            stats = history_stats[feat]
            mean, std = stats["mean"], stats["std"]
            if std < 1e-9:
                continue  # Constant feature — no drift possible
            z_score = abs(v - mean) / std
            if z_score > self.drift_n_std:
                drifted_features.append(
                    f"{feat}={v:.3f} (mean={mean:.3f}, z={z_score:.1f})"
                )

        if not drifted_features:
            return None

        return Alert(
            alert_type=AlertType.BEHAVIORAL_DRIFT,
            severity=Severity.MEDIUM,
            description=(
                f"Behavioral drift detected for device '{predicted_type}' "
                f"({mac}). {len(drifted_features)} feature(s) exceed "
                f"{self.drift_n_std}σ from baseline: "
                + "; ".join(drifted_features[:5])
                + ("…" if len(drifted_features) > 5 else "")
            ),
            mac=mac, ip=ip,
            predicted_type=predicted_type,
            registered_type=predicted_type,
            confidence=confidence,
            timestamp=now,
        )

    # ── Utility ───────────────────────────────────────────────────────────────

    def get_recent_alerts(self, limit: int = 20) -> List[Dict]:
        """Return the most recent unresolved alerts from the registry."""
        return self.registry.get_open_alerts(limit=limit)

    def print_alert_summary(self) -> None:
        """Print a human-readable summary of open alerts."""
        open_alerts = self.get_recent_alerts(limit=50)
        if not open_alerts:
            print("No open alerts.")
            return
        print(f"\n{'-'*60}")
        print(f"  OPEN ALERTS ({len(open_alerts)})")
        print(f"{'-'*60}")
        for a in open_alerts:
            print(
                f"  [{a['severity']:6s}] [{a['alert_type']:20s}] "
                f"{a['mac_address']} ({a['ip_address']}) - {a['description'][:60]}"
            )
        print(f"{'-'*60}")
