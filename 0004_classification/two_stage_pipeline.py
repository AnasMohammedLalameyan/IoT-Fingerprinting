"""
0004_classification/two_stage_pipeline.py
──────────────────────────────────────────
Two-Stage IoT Fingerprinting Pipeline

Orchestrates Stage 1 (binary IoT/non-IoT) and Stage 2 (device-type)
classifiers into a single unified inference pipeline.

Flow:
  1. Feature vector arrives (from offline CSV or live capture)
  2. Stage 1 predicts: IoT (1) or non-IoT (0)
     → If non-IoT: return immediately with device_type="non-IoT"
     → If IoT: pass to Stage 2
  3. Stage 2 predicts device type (e.g. "Amazon Echo", "TP-Link Smart plug")
  4. Return structured result with confidence score and latency

Usage:
    pipeline = TwoStagePipeline.load(
        stage1_path="models/stage1_binary.pkl",
        stage2_path="models/stage2_multiclass.pkl",
    )
    result = pipeline.predict_single(feature_dict)
    results_df = pipeline.predict_batch(X_df)
"""

import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from .stage1_binary import BinaryIoTClassifier
    from .stage2_multiclass import DeviceTypeClassifier
except ImportError:
    from stage1_binary import BinaryIoTClassifier
    from stage2_multiclass import DeviceTypeClassifier

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FingerprintResult:
    """Single-flow fingerprinting result."""
    is_iot: bool                    # True if Stage 1 classifies as IoT
    device_type: str                # "non-IoT" or specific device class
    confidence: float               # Stage 2 max class probability (or 1.0)
    stage1_latency_ms: float        # Stage 1 inference time
    stage2_latency_ms: float        # Stage 2 inference time (0 if non-IoT)
    total_latency_ms: float         # End-to-end latency
    # Optional metadata (filled by caller)
    src_ip: str = ""
    dst_ip: str = ""
    capture_time: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────────────────
# TwoStagePipeline
# ─────────────────────────────────────────────────────────────────────────────

class TwoStagePipeline:
    """
    Combines Stage 1 (binary) and Stage 2 (multi-class) classifiers
    into a unified inference API.

    Parameters
    ----------
    stage1 : BinaryIoTClassifier
    stage2 : DeviceTypeClassifier
    confidence_threshold : float
        Minimum confidence for Stage 2 result to be "trusted" (default 0.5).
        Results below this threshold are flagged in the alert engine.
    """

    def __init__(
        self,
        stage1: BinaryIoTClassifier,
        stage2: DeviceTypeClassifier,
        confidence_threshold: float = 0.5,
    ):
        self.stage1 = stage1
        self.stage2 = stage2
        self.confidence_threshold = confidence_threshold
        self._inference_count = 0
        self._total_latency_ms = 0.0

    # ── Single-sample inference ───────────────────────────────────────────────

    def predict_single(
        self,
        features: dict | pd.Series,
        metadata: Optional[dict] = None,
    ) -> FingerprintResult:
        """
        Run the two-stage pipeline on a single flow's feature dict.

        Parameters
        ----------
        features : dict | pd.Series
            Feature values (keys = feature names).
        metadata : dict | None
            Optional metadata: 'src_ip', 'dst_ip', 'capture_time'.

        Returns
        -------
        FingerprintResult
        """
        # Convert to single-row DataFrame
        if isinstance(features, dict):
            X = pd.DataFrame([features])
        else:
            X = pd.DataFrame([features.to_dict()])

        # Strip non-feature metadata columns
        meta_cols = [c for c in X.columns if c.startswith("_")]
        X_feat = X.drop(columns=meta_cols, errors="ignore")

        # ── Stage 1: IoT / non-IoT ────────────────────────────────────────────
        t0 = time.perf_counter()
        is_iot_pred = self.stage1.predict(X_feat)[0]
        stage1_ms = (time.perf_counter() - t0) * 1000

        if not bool(is_iot_pred):
            result = FingerprintResult(
                is_iot=False,
                device_type="non-IoT",
                confidence=1.0,
                stage1_latency_ms=round(stage1_ms, 4),
                stage2_latency_ms=0.0,
                total_latency_ms=round(stage1_ms, 4),
            )
        else:
            # ── Stage 2: Device type ──────────────────────────────────────────
            t1 = time.perf_counter()
            labels, confidences = self.stage2.predict_with_confidence(X_feat)
            stage2_ms = (time.perf_counter() - t1) * 1000
            device_type = str(labels[0])
            confidence = float(confidences[0])

            result = FingerprintResult(
                is_iot=True,
                device_type=device_type,
                confidence=round(confidence, 4),
                stage1_latency_ms=round(stage1_ms, 4),
                stage2_latency_ms=round(stage2_ms, 4),
                total_latency_ms=round(stage1_ms + stage2_ms, 4),
            )

        # Attach metadata
        if metadata:
            result.src_ip = metadata.get("src_ip", "")
            result.dst_ip = metadata.get("dst_ip", "")
            result.capture_time = metadata.get("capture_time", 0.0)
        elif meta_cols:
            result.src_ip = str(X.get("_src_ip", [""])[0])
            result.dst_ip = str(X.get("_dst_ip", [""])[0])
            result.capture_time = float(X.get("_capture_time", [0.0])[0])

        self._inference_count += 1
        self._total_latency_ms += result.total_latency_ms
        return result

    # ── Batch inference ───────────────────────────────────────────────────────

    def predict_batch(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Run the pipeline on a batch of flows.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix with one row per flow.

        Returns
        -------
        pd.DataFrame with columns:
            is_iot, device_type, confidence, stage1_latency_ms,
            stage2_latency_ms, total_latency_ms, [src_ip, dst_ip, capture_time]
        """
        meta_cols = [c for c in X.columns if c.startswith("_")]
        X_meta = X[meta_cols].copy() if meta_cols else pd.DataFrame()
        X_feat = X.drop(columns=meta_cols, errors="ignore")

        # ── Stage 1 batch ─────────────────────────────────────────────────────
        t0 = time.perf_counter()
        is_iot_preds = self.stage1.predict(X_feat)
        stage1_ms_total = (time.perf_counter() - t0) * 1000
        stage1_ms_per = stage1_ms_total / max(len(X), 1)

        results = []
        iot_mask = is_iot_preds.astype(bool)
        iot_indices = np.where(iot_mask)[0]

        # Default all to non-IoT
        is_iot_col = iot_mask.tolist()
        device_type_col = ["non-IoT"] * len(X)
        confidence_col = [1.0] * len(X)
        stage2_ms_col = [0.0] * len(X)

        # ── Stage 2 batch (IoT flows only) ────────────────────────────────────
        if len(iot_indices) > 0:
            X_iot = X_feat.iloc[iot_indices]
            t1 = time.perf_counter()
            labels, confidences = self.stage2.predict_with_confidence(X_iot)
            stage2_ms_total = (time.perf_counter() - t1) * 1000
            stage2_ms_per = stage2_ms_total / max(len(iot_indices), 1)

            for j, idx in enumerate(iot_indices):
                device_type_col[idx] = str(labels[j])
                confidence_col[idx] = round(float(confidences[j]), 4)
                stage2_ms_col[idx] = round(stage2_ms_per, 4)

        out = pd.DataFrame({
            "is_iot":            is_iot_col,
            "device_type":       device_type_col,
            "confidence":        confidence_col,
            "stage1_latency_ms": [round(stage1_ms_per, 4)] * len(X),
            "stage2_latency_ms": stage2_ms_col,
            "total_latency_ms":  [
                round(stage1_ms_per + s2, 4)
                for s2 in stage2_ms_col
            ],
        })

        if not X_meta.empty:
            out = pd.concat([X_meta.reset_index(drop=True), out], axis=1)

        self._inference_count += len(X)
        self._total_latency_ms += sum(out["total_latency_ms"])
        return out

    # ── Statistics ────────────────────────────────────────────────────────────

    @property
    def mean_latency_ms(self) -> float:
        """Mean end-to-end inference latency across all calls."""
        if self._inference_count == 0:
            return 0.0
        return self._total_latency_ms / self._inference_count

    def reset_stats(self) -> None:
        self._inference_count = 0
        self._total_latency_ms = 0.0

    # ── Serialisation ─────────────────────────────────────────────────────────

    @classmethod
    def load(
        cls,
        stage1_path: str | Path = "models/stage1_binary.pkl",
        stage2_path: str | Path = "models/stage2_multiclass.pkl",
        confidence_threshold: float = 0.5,
    ) -> "TwoStagePipeline":
        """Load both stages from disk."""
        s1 = BinaryIoTClassifier.load(stage1_path)
        s2 = DeviceTypeClassifier.load(stage2_path)
        pipeline = cls(s1, s2, confidence_threshold=confidence_threshold)
        logger.info("TwoStagePipeline loaded successfully.")
        return pipeline
