"""
0006_edge_deployment/resource_benchmarker.py
─────────────────────────────────────────────
Phase 6 — Resource Benchmarker

Instruments every phase of the pipeline to measure:
  - CPU utilisation (%)
  - Peak memory footprint (MB)
  - Execution time / per-flow inference latency (ms)
  - Model artifact size on disk (KB/MB)

Addresses Research Gaps:
  - G1 (Resource cost reporting): Most prior work omits CPU/RAM/latency
  - G2 (Edge validation): Enables benchmarking on SBC hardware (e.g. Raspberry Pi)

Outputs:
  - Detailed JSON log in outputs/benchmarks/edge_benchmark_<timestamp>.json
  - Formatted benchmark summary markdown report

Usage (CLI):
    python -m 0006_edge_deployment.resource_benchmarker \
        [--data data/aalto_clean/combined.csv] \
        [--n-samples 1000]
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import importlib
PhaseMonitor = importlib.import_module("0001_data_conditioning.resource_monitor").PhaseMonitor
TwoStagePipeline = importlib.import_module("0004_classification.two_stage_pipeline").TwoStagePipeline

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

OUTPUT_DIR = Path("outputs") / "benchmarks"


class ResourceBenchmarker:
    """
    Resource benchmarking harness for SBC edge hardware.
    """

    def __init__(
        self,
        stage1_path: Path | str = "models/stage1_binary.pkl",
        stage2_path: Path | str = "models/stage2_multiclass.pkl",
        output_dir: Path = OUTPUT_DIR,
    ):
        self.stage1_path = Path(stage1_path)
        self.stage2_path = Path(stage2_path)
        self.output_dir = Path(output_dir)
        self.metrics: Dict[str, Any] = {}

    def measure_model_sizes(self) -> Dict[str, float]:
        """Measure size of trained model files on disk (in KB)."""
        sizes = {}
        if self.stage1_path.exists():
            sizes["stage1_size_kb"] = round(self.stage1_path.stat().st_size / 1024, 2)
        else:
            sizes["stage1_size_kb"] = 0.0

        if self.stage2_path.exists():
            sizes["stage2_size_kb"] = round(self.stage2_path.stat().st_size / 1024, 2)
        else:
            sizes["stage2_size_kb"] = 0.0

        sizes["total_model_size_kb"] = round(
            sizes["stage1_size_kb"] + sizes["stage2_size_kb"], 2
        )
        return sizes

    def benchmark_inference(
        self,
        df: pd.DataFrame,
        n_warmup: int = 10,
    ) -> Dict[str, float]:
        """
        Benchmark inference latency and resource usage over sample DataFrame.
        """
        if not self.stage1_path.exists() or not self.stage2_path.exists():
            logger.warning("Model files not found. Inference benchmarking skipped.")
            return {}

        pipeline = TwoStagePipeline.load(self.stage1_path, self.stage2_path)

        # Warmup runs
        warmup_df = df.head(min(n_warmup, len(df)))
        pipeline.predict_batch(warmup_df)
        pipeline.reset_stats()

        # Benchmark run under PhaseMonitor
        with PhaseMonitor("edge_inference_benchmark", verbose=False) as mon:
            start_wall = time.perf_counter()
            results = pipeline.predict_batch(df)
            total_wall_sec = time.perf_counter() - start_wall

        per_flow_ms = (total_wall_sec * 1000) / max(len(df), 1)

        bench_results = {
            "num_flows": len(df),
            "total_inference_sec": round(total_wall_sec, 4),
            "per_flow_latency_ms": round(per_flow_ms, 4),
            "stage1_avg_latency_ms": round(float(results["stage1_latency_ms"].mean()), 4),
            "stage2_avg_latency_ms": round(float(results["stage2_latency_ms"].mean()), 4),
            "peak_cpu_percent": mon.stats.peak_cpu_percent,
            "peak_memory_mb": mon.stats.peak_memory_mb,
            "throughput_flows_per_sec": round(len(df) / max(total_wall_sec, 1e-6), 2),
        }
        return bench_results

    def run_full_benchmark(
        self,
        sample_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Run complete benchmarking suite and save report.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        logger.info("Running edge hardware resource benchmark...")

        model_sizes = self.measure_model_sizes()
        inference_metrics = self.benchmark_inference(sample_df)

        # Hardware metadata
        try:
            import psutil
            hw_info = {
                "cpu_count": psutil.cpu_count(logical=True),
                "cpu_freq_mhz": getattr(psutil.cpu_freq(), "current", 0.0) if psutil.cpu_freq() else 0.0,
                "total_memory_mb": round(psutil.virtual_memory().total / (1024 ** 2), 2),
                "platform": sys.platform,
            }
        except Exception:
            hw_info = {"platform": sys.platform}

        self.metrics = {
            "timestamp": timestamp,
            "hardware": hw_info,
            "model_storage": model_sizes,
            "inference_performance": inference_metrics,
        }

        # Save JSON
        json_path = self.output_dir / f"edge_benchmark_{timestamp}.json"
        with open(json_path, "w") as f:
            json.dump(self.metrics, f, indent=2)

        logger.info(f"Benchmark results written to {json_path}")
        return self.metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Edge Resource Benchmarker.")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--n-samples", type=int, default=1000)
    args = parser.parse_args()

    if args.data and args.data.exists():
        df = pd.read_csv(args.data).head(args.n_samples)
    else:
        # Create synthetic test dataset matching feature definitions if no CSV provided
        feat_mod = importlib.import_module("0002_feature_extraction.feature_definitions")
        FEATURE_NAMES = feat_mod.FEATURE_NAMES
        synthetic_data = {feat: np.random.rand(args.n_samples) * 100 for feat in FEATURE_NAMES}
        df = pd.DataFrame(synthetic_data)
        logger.info(f"Using synthetic benchmark dataset ({args.n_samples} rows).")

    benchmarker = ResourceBenchmarker()
    benchmarker.run_full_benchmark(df)


if __name__ == "__main__":
    main()
