"""
0006_edge_deployment/edge_runtime.py
───────────────────────────────────
Phase 6 — Edge Deployment Runtime

Executes the full real-time IoT fingerprinting pipeline on edge hardware
(e.g., Raspberry Pi or lightweight SBC).

Pipeline Execution Flow:
  1. Load serialized Stage 1 and Stage 2 models into TwoStagePipeline
  2. Initialize FingerprintRegistry (SQLite) and AlertEngine
  3. Ingest network flows from:
     - Live network interface (via LiveCapture) OR
     - Streaming CSV file / pre-extracted feature vectors
  4. Perform two-stage inference (IoT gate -> Device type)
  5. Evaluate results against AlertEngine (trigger NEW_DEVICE, TYPE_MISMATCH, etc.)
  6. Register/update device profile in FingerprintRegistry
  7. Log resource costs (CPU, memory, per-flow latency)

Usage (API):
    runtime = EdgeRuntime(
        stage1_model="models/stage1_binary.pkl",
        stage2_model="models/stage2_multiclass.pkl",
        db_path="fingerprints.db",
    )
    runtime.process_flow(feature_dict, mac="aa:bb:cc:dd:ee:ff", ip="192.168.1.50")

Usage (CLI):
    python -m 0006_edge_deployment.edge_runtime \
        --interface eth0 \
        --stage1 models/stage1_binary.pkl \
        --stage2 models/stage2_multiclass.pkl
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import importlib
PhaseMonitor = importlib.import_module("0001_data_conditioning.resource_monitor").PhaseMonitor
LiveCapture = importlib.import_module("0002_feature_extraction.live_capture").LiveCapture
two_stage_mod = importlib.import_module("0004_classification.two_stage_pipeline")
FingerprintResult, TwoStagePipeline = two_stage_mod.FingerprintResult, two_stage_mod.TwoStagePipeline
alert_mod = importlib.import_module("0005_device_profiling.alert_engine")
Alert, AlertEngine = alert_mod.Alert, alert_mod.AlertEngine
FingerprintRegistry = importlib.import_module("0005_device_profiling.fingerprint_registry").FingerprintRegistry

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class EdgeRuntime:
    """
    Edge-deployable inference and profiling engine.

    Parameters
    ----------
    stage1_model : str | Path
        Path to serialized Stage 1 model.
    stage2_model : str | Path
        Path to serialized Stage 2 model.
    db_path : str | Path
        Path to SQLite fingerprint database.
    confidence_threshold : float
        Minimum confidence threshold for alert engine (default 0.7).
    """

    def __init__(
        self,
        stage1_model: str | Path = "models/stage1_binary.pkl",
        stage2_model: str | Path = "models/stage2_multiclass.pkl",
        db_path: str | Path = "fingerprints.db",
        confidence_threshold: float = 0.7,
    ):
        self.pipeline = TwoStagePipeline.load(
            stage1_path=stage1_model,
            stage2_path=stage2_model,
            confidence_threshold=confidence_threshold,
        )
        self.registry = FingerprintRegistry(db_path=db_path)
        self.alert_engine = AlertEngine(
            registry=self.registry,
            confidence_threshold=confidence_threshold,
        )
        self.processed_count = 0

    def process_flow(
        self,
        feature_dict: Dict[str, Any],
        mac: str = "00:00:00:00:00:00",
        ip: str = "0.0.0.0",
        src_ip: str = "",
        dst_ip: str = "",
    ) -> Dict[str, Any]:
        """
        Process a single flow feature vector end-to-end.

        Returns
        -------
        dict with classification result, latency, and raised alerts.
        """
        # Run two-stage inference
        result: FingerprintResult = self.pipeline.predict_single(
            features=feature_dict,
            metadata={"src_ip": src_ip or ip, "dst_ip": dst_ip, "capture_time": time.time()},
        )

        # Evaluate through alert engine & update registry
        alerts: List[Alert] = self.alert_engine.evaluate(
            mac=mac,
            ip=ip,
            is_iot=result.is_iot,
            predicted_type=result.device_type,
            confidence=result.confidence,
            feature_vector=feature_dict,
            src_ip=src_ip,
            dst_ip=dst_ip,
            auto_register=True,
        )

        self.processed_count += 1

        return {
            "result": result.to_dict(),
            "alerts": [a.to_dict() for a in alerts],
            "mac": mac,
            "ip": ip,
        }

    def process_dataframe(
        self,
        df: pd.DataFrame,
        mac_col: str = "mac_address",
        ip_col: str = "ip_address",
    ) -> List[Dict[str, Any]]:
        """
        Process a DataFrame of flow features sequentially (batch/stream simulation).
        """
        results = []
        meta_cols = [c for c in df.columns if c.startswith("_")]
        
        for idx, row in df.iterrows():
            mac = str(row.get(mac_col, f"00:00:00:00:00:{idx % 256:02x}"))
            ip = str(row.get(ip_col, f"192.168.1.{(idx % 250) + 1}"))
            feat_dict = row.drop(labels=[mac_col, ip_col] + meta_cols, errors="ignore").to_dict()
            
            res = self.process_flow(
                feature_dict=feat_dict,
                mac=mac,
                ip=ip,
                src_ip=str(row.get("_src_ip", ip)),
                dst_ip=str(row.get("_dst_ip", "")),
            )
            results.append(res)
            
        logger.info(f"Processed batch of {len(results)} flows through EdgeRuntime.")
        return results

    def start_live_capture(
        self,
        interface: str,
        duration: Optional[float] = None,
    ) -> None:
        """
        Run live packet capture on interface and feed completed flows into EdgeRuntime.
        """
        def on_flow(feat: dict):
            src_ip = feat.get("_src_ip", "0.0.0.0")
            dst_ip = feat.get("_dst_ip", "0.0.0.0")
            # Synthesize MAC from IP or placeholder for live demo
            mac = f"02:00:00:{int(src_ip.split('.')[-1]) if '.' in src_ip else 0:02x}:00:01"
            res = self.process_flow(feat, mac=mac, ip=src_ip, src_ip=src_ip, dst_ip=dst_ip)
            if res["alerts"]:
                logger.warning(f"Flow Alert: {res['alerts']}")

        capture = LiveCapture(interface=interface, on_flow_complete=on_flow)
        capture.start()
        
        try:
            logger.info(f"EdgeRuntime listening on interface '{interface}'...")
            if duration:
                time.sleep(duration)
            else:
                while True:
                    time.sleep(1)
        except KeyboardInterrupt:
            logger.info("Stopping EdgeRuntime live capture.")
        finally:
            capture.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Edge Deployment Runtime for IoT Fingerprinting.")
    parser.add_argument("--stage1", type=Path, default=Path("models/stage1_binary.pkl"))
    parser.add_argument("--stage2", type=Path, default=Path("models/stage2_multiclass.pkl"))
    parser.add_argument("--db", type=Path, default=Path("fingerprints.db"))
    parser.add_argument("--interface", "-i", type=str, default=None, help="Live capture interface.")
    parser.add_argument("--csv", type=Path, default=None, help="Process flow CSV offline.")
    args = parser.parse_args()

    runtime = EdgeRuntime(
        stage1_model=args.stage1,
        stage2_model=args.stage2,
        db_path=args.db,
    )

    if args.interface:
        runtime.start_live_capture(args.interface)
    elif args.csv:
        df = pd.read_csv(args.csv)
        results = runtime.process_dataframe(df)
        print(f"Processed {len(results)} flows. Registry summary:")
        print(runtime.registry.summary())
    else:
        logger.info("No input provided. Pass --interface for live capture or --csv for offline testing.")


if __name__ == "__main__":
    main()
