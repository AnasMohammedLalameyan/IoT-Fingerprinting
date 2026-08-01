"""
0006_edge_deployment/benchmark_report.py
──────────────────────────────────────────
Phase 6 — Benchmark Report Generator

Reads JSON resource metrics emitted by PhaseMonitor and ResourceBenchmarker,
producing formatted Markdown reports and LaTeX snippet tables for project reports.

Addresses Research Gap G1:
  "Most prior work does not report CPU, memory, or latency figures for
   'lightweight' claims."

Usage (CLI):
    python -m 0006_edge_deployment.benchmark_report \
        --input-dir outputs/benchmarks/ \
        --output outputs/benchmarks/benchmark_report.md
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Any

import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

DEFAULT_BENCHMARK_DIR = Path("outputs") / "benchmarks"


class BenchmarkReportGenerator:
    """
    Generates structured Markdown and LaTeX reports from benchmark JSON logs.
    """

    def __init__(self, benchmark_dir: Path = DEFAULT_BENCHMARK_DIR):
        self.benchmark_dir = Path(benchmark_dir)

    def load_all_json(self) -> List[Dict[str, Any]]:
        """Load all phase monitor and benchmark JSON files."""
        json_files = sorted(self.benchmark_dir.glob("*.json"))
        records = []
        for jf in json_files:
            try:
                with open(jf, "r") as f:
                    data = json.load(f)
                    data["_source_file"] = jf.name
                    records.append(data)
            except Exception as e:
                logger.warning(f"Could not load {jf.name}: {e}")
        return records

    def generate_markdown_report(self, output_path: Path) -> str:
        """Generate formatted Markdown benchmark report."""
        records = self.load_all_json()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        lines = [
            "# Empirical Resource Benchmarking Report",
            "",
            "**Project:** Resource-Efficient IoT Fingerprinting System  ",
            "**Focus:** Addressing Research Gap G1 (Resource Cost Reporting) & G2 (Edge Validation)  ",
            "",
            "---",
            "",
            "## 1. Pipeline Phase Cost Instrumentation",
            "",
            "| Phase / Task | Duration (s) | Peak CPU (%) | Peak RAM (MB) | Process RAM (MB) |",
            "|--------------|--------------|--------------|---------------|------------------|",
        ]

        phase_count = 0
        for rec in records:
            if "phase_name" in rec:
                phase_count += 1
                lines.append(
                    f"| {rec.get('phase_name', 'N/A')} | "
                    f"{rec.get('elapsed_seconds', 0.0):.2f} | "
                    f"{rec.get('peak_cpu_percent', 0.0):.1f} | "
                    f"{rec.get('peak_memory_mb', 0.0):.1f} | "
                    f"{rec.get('process_memory_mb', 0.0):.1f} |"
                )

        if phase_count == 0:
            lines.append("| *No per-phase logs recorded yet* | - | - | - | - |")

        lines.extend([
            "",
            "## 2. Edge Inference Performance & Model Footprint",
            "",
        ])

        # Search for edge benchmark record
        edge_rec = next((r for r in records if "inference_performance" in r), None)
        if edge_rec:
            hw = edge_rec.get("hardware", {})
            st = edge_rec.get("model_storage", {})
            perf = edge_rec.get("inference_performance", {})

            lines.extend([
                "### Hardware Platform",
                f"- **CPUs:** {hw.get('cpu_count', 'N/A')} cores ({hw.get('cpu_freq_mhz', 'N/A')} MHz)",
                f"- **System Memory:** {hw.get('total_memory_mb', 'N/A')} MB",
                f"- **Platform:** {hw.get('platform', 'N/A')}",
                "",
                "### Model Storage Footprint",
                f"- **Stage 1 (Binary Discriminator):** {st.get('stage1_size_kb', 0.0)} KB",
                f"- **Stage 2 (Device Identifier):** {st.get('stage2_size_kb', 0.0)} KB",
                f"- **Total Serialized Footprint:** **{st.get('total_model_size_kb', 0.0)} KB**",
                "",
                "### Runtime Latency & Throughput",
                f"- **Evaluated Flows:** {perf.get('num_flows', 0)}",
                f"- **Stage 1 Mean Latency:** {perf.get('stage1_avg_latency_ms', 0.0)} ms/flow",
                f"- **Stage 2 Mean Latency:** {perf.get('stage2_avg_latency_ms', 0.0)} ms/flow",
                f"- **End-to-End Latency:** **{perf.get('per_flow_latency_ms', 0.0)} ms/flow**",
                f"- **Inference Throughput:** **{perf.get('throughput_flows_per_sec', 0.0)} flows/sec**",
                f"- **Peak CPU Utilization:** {perf.get('peak_cpu_percent', 0.0)}%",
                f"- **Peak Memory Usage:** {perf.get('peak_memory_mb', 0.0)} MB",
            ])
        else:
            lines.append("*No edge runtime benchmark runs recorded yet. Run `resource_benchmarker.py` to generate.*")

        lines.extend([
            "",
            "---",
            "Report generated automatically by `0006_edge_deployment.benchmark_report`.",
        ])

        report_str = "\n".join(lines)
        output_path.write_text(report_str)
        logger.info(f"Report saved to {output_path}")
        return report_str


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Markdown benchmark report.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_BENCHMARK_DIR / "benchmark_report.md")
    args = parser.parse_args()

    generator = BenchmarkReportGenerator(args.input_dir)
    generator.generate_markdown_report(args.output)


if __name__ == "__main__":
    main()
