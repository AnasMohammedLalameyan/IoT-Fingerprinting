"""
0002_feature_extraction/pcap_to_csv_unsw.py
────────────────────────────────────────────
Phase 2 — Feature Extraction for the UNSW-NB15 / UNSW IoT Dataset

Extracts features from the UNSW dataset, which contains 30 devices:
  • 22 IoT devices
  • 8 non-IoT devices (laptops, phones, tablets)

Key differences from Aalto extraction:
  - Adds a binary `is_iot` label (1=IoT, 0=non-IoT) using the UNSW device
    list — this label trains Stage 1 of the two-stage classifier.
  - Handles UNSW's different directory/naming conventions.
  - Both benign and attack-traffic PCAPs can be processed.

Adapted from:
  IoTDevIDv2 / 0001 Feature Extraction - PCAP2CSV /
  01.3 UNSW feature extraction IoTDevID.ipynb

Usage (CLI):
    python -m 0002_feature_extraction.pcap_to_csv_unsw \
        --pcap-dir data/unsw/pcaps/ \
        --output   data/unsw/features.csv

Usage (API):
    from 0002_feature_extraction.pcap_to_csv_unsw import UNSWExtractor
    ext = UNSWExtractor()
    df = ext.extract_directory("data/unsw/pcaps/")
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from .pcap_to_csv_aalto import AaltoExtractor, _run_tshark, _parse_packets, _aggregate_flows
    from .feature_definitions import UNSW_IOT_DEVICES
except ImportError:
    from pcap_to_csv_aalto import AaltoExtractor, _run_tshark, _parse_packets, _aggregate_flows
    from feature_definitions import UNSW_IOT_DEVICES

import importlib
try:
    PhaseMonitor = importlib.import_module("0001_data_conditioning.resource_monitor").PhaseMonitor
except Exception:
    from resource_monitor import PhaseMonitor

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class UNSWExtractor:
    """
    Extracts IoTDevID features from UNSW dataset PCAP files.

    Additionally produces a binary `is_iot` column (1/0) based on
    whether the device name is in the known UNSW IoT device list.

    Parameters
    ----------
    tshark_path : str
        Path to tshark executable.
    label_col : str
        Column name for the device-type label.
    binary_label_col : str
        Column name for the binary IoT/non-IoT label.
    include_attack : bool
        If True, includes attack traffic PCAPs. If False (default),
        processes only benign PCAPs (files not containing 'attack' in name).
    """

    def __init__(
        self,
        tshark_path: str = "tshark",
        label_col: str = "device_category",
        binary_label_col: str = "is_iot",
        include_attack: bool = False,
    ):
        self.tshark_path = tshark_path
        self.label_col = label_col
        self.binary_label_col = binary_label_col
        self.include_attack = include_attack
        self._base_extractor = AaltoExtractor(
            tshark_path=tshark_path,
            label_col=label_col,
        )

    def _is_iot_device(self, device_name: str) -> int:
        """Return 1 if the device name matches a known IoT device, else 0."""
        # Normalize comparison
        norm = device_name.strip().lower()
        for iot_dev in UNSW_IOT_DEVICES:
            if iot_dev.lower() in norm or norm in iot_dev.lower():
                return 1
        return 0

    def extract_file(self, pcap_path: Path, device_label: str) -> pd.DataFrame:
        """Extract features from a single UNSW PCAP file."""
        # Filter attack traffic unless explicitly included
        if not self.include_attack and "attack" in pcap_path.name.lower():
            logger.debug(f"Skipping attack PCAP: {pcap_path.name}")
            return pd.DataFrame()

        logger.info(f"Extracting: {pcap_path.name} (device={device_label})")
        raw = _run_tshark(pcap_path, self.tshark_path)
        if not raw:
            return pd.DataFrame()

        pkt_df = _parse_packets(raw)
        flow_df = _aggregate_flows(pkt_df)

        if not flow_df.empty:
            flow_df[self.label_col] = device_label
            flow_df[self.binary_label_col] = self._is_iot_device(device_label)

        return flow_df

    def extract_directory(self, pcap_dir: Path | str) -> pd.DataFrame:
        """
        Extract features from all PCAPs in the UNSW directory tree.

        Expected structure:
            pcap_dir/
              DeviceName1/
                capture.pcap
              DeviceName2/
                benign.pcap
                attack.pcap   # skipped unless include_attack=True
        """
        pcap_dir = Path(pcap_dir)
        all_frames = []

        for device_dir in sorted(pcap_dir.iterdir()):
            if not device_dir.is_dir():
                continue
            device_label = device_dir.name
            pcap_files = (
                list(device_dir.glob("**/*.pcap")) +
                list(device_dir.glob("**/*.pcapng"))
            )
            if not pcap_files:
                continue

            is_iot = self._is_iot_device(device_label)
            iot_str = "IoT" if is_iot else "non-IoT"
            logger.info(f"Device: {device_label} [{iot_str}] ({len(pcap_files)} PCAPs)")

            for pcap_file in sorted(pcap_files):
                df = self.extract_file(pcap_file, device_label)
                if not df.empty:
                    all_frames.append(df)

        if not all_frames:
            logger.warning("No features extracted — check PCAP directory structure.")
            return pd.DataFrame()

        combined = pd.concat(all_frames, ignore_index=True)
        logger.info(
            f"Total flows extracted: {len(combined)} "
            f"(IoT: {combined[self.binary_label_col].sum()}, "
            f"non-IoT: {(combined[self.binary_label_col] == 0).sum()})"
        )
        return combined

    def extract_from_csvs(self, csv_dir: Path | str) -> pd.DataFrame:
        """
        Alternative: load pre-extracted IoTDevIDv2 CSVs (from CSVs.rar)
        and add the binary is_iot label column.

        Use this when starting from the base repo's pre-extracted CSVs
        rather than raw PCAPs.

        Parameters
        ----------
        csv_dir : Path | str
            Directory containing UNSW CSV files. Each file should be named
            after (or contain the name of) its device class.
        """
        csv_dir = Path(csv_dir)
        csv_files = sorted(csv_dir.glob("*.csv"))
        if not csv_files:
            logger.error(f"No CSV files found in {csv_dir}")
            return pd.DataFrame()

        all_frames = []
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file, low_memory=False)
            except Exception as e:
                logger.error(f"Failed to load {csv_file.name}: {e}")
                continue

            # Infer device label from filename if not already present
            if self.label_col not in df.columns:
                device_label = csv_file.stem
                df[self.label_col] = device_label

            # Add binary IoT label
            df[self.binary_label_col] = df[self.label_col].apply(self._is_iot_device)
            all_frames.append(df)
            logger.info(f"Loaded {len(df)} rows from {csv_file.name}")

        if not all_frames:
            return pd.DataFrame()

        combined = pd.concat(all_frames, ignore_index=True)
        logger.info(
            f"Total rows loaded: {len(combined)} "
            f"(IoT: {combined[self.binary_label_col].sum()}, "
            f"non-IoT: {(combined[self.binary_label_col] == 0).sum()})"
        )
        return combined


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 2 — Feature Extraction: UNSW PCAP/CSV → CSV with IoT label"
    )
    parser.add_argument("--pcap-dir", type=Path, default=None,
                        help="Root directory of UNSW PCAP files.")
    parser.add_argument("--csv-dir", type=Path, default=None,
                        help="Directory of pre-extracted UNSW CSVs (from IoTDevIDv2).")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output CSV path.")
    parser.add_argument("--tshark-path", type=str, default="tshark")
    parser.add_argument("--include-attack", action="store_true",
                        help="Include attack traffic PCAPs.")
    args = parser.parse_args()

    if args.pcap_dir is None and args.csv_dir is None:
        parser.error("Provide either --pcap-dir or --csv-dir")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    extractor = UNSWExtractor(
        tshark_path=args.tshark_path,
        include_attack=args.include_attack,
    )

    with PhaseMonitor("feature_extraction_unsw", verbose=True) as mon:
        if args.csv_dir:
            df = extractor.extract_from_csvs(args.csv_dir)
        else:
            df = extractor.extract_directory(args.pcap_dir)
        mon.add_note("flows_extracted", len(df))

        if not df.empty:
            df.to_csv(args.output, index=False)
            logger.info(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
