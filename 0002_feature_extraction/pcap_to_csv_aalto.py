"""
0002_feature_extraction/pcap_to_csv_aalto.py
─────────────────────────────────────────────
Phase 2 — Feature Extraction for the Aalto Dataset

Converts raw PCAP files (or a directory of PCAPs) from the Aalto IoT
dataset into a structured CSV with one row per network flow and one
column per extracted feature.

Adapted from:
  IoTDevIDv2 / 0001 Feature Extraction - PCAP2CSV /
  01.1 Aalto feature extraction IoTDevID.ipynb
  (Kostas et al., 2022)

Pipeline per PCAP file:
  1. Use tshark to export JSON field dump
  2. Parse JSON into per-packet records
  3. Aggregate packets into flows (5-tuple: src_ip, dst_ip, src_port,
     dst_port, proto)
  4. Compute per-flow statistics (min/max/mean/std of sizes and IATs)
  5. Append device label from directory/file naming convention

Usage (CLI):
    python -m 0002_feature_extraction.pcap_to_csv_aalto \
        --pcap-dir data/aalto/pcaps/ \
        --output   data/aalto/features.csv \
        [--tshark-path "C:/Program Files/Wireshark/tshark.exe"]

Usage (API):
    from 0002_feature_extraction.pcap_to_csv_aalto import AaltoExtractor
    ext = AaltoExtractor(tshark_path="tshark")
    df = ext.extract_directory("data/aalto/pcaps/")
    df.to_csv("data/aalto/features.csv", index=False)
"""

import argparse
import json
import logging
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import importlib
PhaseMonitor = importlib.import_module("0001_data_conditioning.resource_monitor").PhaseMonitor

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# tshark field list — subset of IoTDevID feature set
# ─────────────────────────────────────────────────────────────────────────────

TSHARK_FIELDS = [
    "frame.number", "frame.len", "frame.time_epoch",
    "eth.type",
    "ip.src", "ip.dst", "ip.version", "ip.proto", "ip.len", "ip.ttl",
    "ip.flags", "ip.hdr_len",
    "tcp.srcport", "tcp.dstport", "tcp.flags", "tcp.window_size_value",
    "tcp.hdr_len", "tcp.flags.syn", "tcp.flags.ack", "tcp.flags.fin",
    "tcp.flags.reset", "tcp.flags.push", "tcp.flags.urg",
    "tcp.flags.ece", "tcp.flags.cwr",
    "udp.srcport", "udp.dstport", "udp.length",
    "icmp.type", "icmp.code",
    "dns.qry.type", "dns.flags.response", "dns.count.answers", "dns.resp.ttl",
    "ntp.stratum", "ntp.refid", "ntp.mode",
    "tls.handshake.type", "tls.record.version", "tls.handshake.ciphersuite",
    "_ws.col.Protocol",
]


def _run_tshark(pcap_path: Path, tshark_path: str = "tshark") -> List[dict]:
    """
    Run tshark on a PCAP file and return a list of per-packet field dicts.
    """
    field_args = []
    for f in TSHARK_FIELDS:
        field_args += ["-e", f]

    cmd = [
        tshark_path,
        "-r", str(pcap_path),
        "-T", "json",
        "-n",           # Disable network name resolution
    ] + field_args

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0:
            logger.warning(f"tshark warning for {pcap_path.name}: {result.stderr[:200]}")
        return json.loads(result.stdout) if result.stdout.strip() else []
    except FileNotFoundError:
        logger.error(
            f"tshark not found at '{tshark_path}'. "
            "Install Wireshark/tshark and ensure it's in PATH."
        )
        return []
    except json.JSONDecodeError as e:
        logger.error(f"JSON parse error for {pcap_path.name}: {e}")
        return []
    except subprocess.TimeoutExpired:
        logger.error(f"tshark timed out on {pcap_path.name}")
        return []


def _safe_get(layers: dict, key: str, default=np.nan):
    """Safely extract a field from tshark JSON layers dict."""
    val = layers.get(key)
    if val is None:
        return default
    if isinstance(val, list):
        val = val[0]
    try:
        return float(val)
    except (ValueError, TypeError):
        return val  # Return as string for categorical fields


def _parse_packets(raw_packets: List[dict]) -> pd.DataFrame:
    """Parse tshark JSON output into a flat DataFrame of per-packet fields."""
    records = []
    for pkt in raw_packets:
        layers = pkt.get("_source", {}).get("layers", {})
        rec = {
            "frame_number":    _safe_get(layers, "frame.number"),
            "frame_len":       _safe_get(layers, "frame.len"),
            "timestamp":       _safe_get(layers, "frame.time_epoch"),
            "eth_type":        _safe_get(layers, "eth.type"),
            "src_ip":          layers.get("ip.src", ""),
            "dst_ip":          layers.get("ip.dst", ""),
            "ip_version":      _safe_get(layers, "ip.version"),
            "ip_proto":        _safe_get(layers, "ip.proto"),
            "ip_len":          _safe_get(layers, "ip.len"),
            "ip_ttl":          _safe_get(layers, "ip.ttl"),
            "ip_flags":        _safe_get(layers, "ip.flags"),
            "ip_hdr_len":      _safe_get(layers, "ip.hdr_len"),
            "tcp_srcport":     _safe_get(layers, "tcp.srcport"),
            "tcp_dstport":     _safe_get(layers, "tcp.dstport"),
            "tcp_flags":       _safe_get(layers, "tcp.flags"),
            "tcp_window_size": _safe_get(layers, "tcp.window_size_value"),
            "tcp_hdr_len":     _safe_get(layers, "tcp.hdr_len"),
            "tcp_flag_syn":    _safe_get(layers, "tcp.flags.syn"),
            "tcp_flag_ack":    _safe_get(layers, "tcp.flags.ack"),
            "tcp_flag_fin":    _safe_get(layers, "tcp.flags.fin"),
            "tcp_flag_rst":    _safe_get(layers, "tcp.flags.reset"),
            "tcp_flag_psh":    _safe_get(layers, "tcp.flags.push"),
            "tcp_flag_urg":    _safe_get(layers, "tcp.flags.urg"),
            "tcp_flag_ece":    _safe_get(layers, "tcp.flags.ece"),
            "tcp_flag_cwr":    _safe_get(layers, "tcp.flags.cwr"),
            "udp_srcport":     _safe_get(layers, "udp.srcport"),
            "udp_dstport":     _safe_get(layers, "udp.dstport"),
            "udp_length":      _safe_get(layers, "udp.length"),
            "icmp_type":       _safe_get(layers, "icmp.type"),
            "icmp_code":       _safe_get(layers, "icmp.code"),
            "dns_qtype":       _safe_get(layers, "dns.qry.type"),
            "dns_qr":          _safe_get(layers, "dns.flags.response"),
            "dns_rcount":      _safe_get(layers, "dns.count.answers"),
            "dns_ttl":         _safe_get(layers, "dns.resp.ttl"),
            "ntp_stratum":     _safe_get(layers, "ntp.stratum"),
            "ntp_ref_id":      _safe_get(layers, "ntp.refid"),
            "ntp_mode":        _safe_get(layers, "ntp.mode"),
            "tls_handshake_type": _safe_get(layers, "tls.handshake.type"),
            "tls_version":     _safe_get(layers, "tls.record.version"),
            "tls_cipher_suite":_safe_get(layers, "tls.handshake.ciphersuite"),
            "protocol":        layers.get("_ws.col.Protocol", ""),
        }
        records.append(rec)
    return pd.DataFrame(records)


def _entropy(data: bytes) -> float:
    """Shannon entropy of a byte string."""
    if not data:
        return 0.0
    freq = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    prob = freq / len(data)
    prob = prob[prob > 0]
    return float(-np.sum(prob * np.log2(prob)))


def _aggregate_flows(pkt_df: pd.DataFrame) -> pd.DataFrame:
    """
    Group packets into bi-directional flows (5-tuple) and compute
    per-flow statistics.  Returns one row per flow.
    """
    if pkt_df.empty:
        return pd.DataFrame()

    # Fill missing port values with 0 for grouping
    for col in ["tcp_srcport", "tcp_dstport", "udp_srcport", "udp_dstport"]:
        pkt_df[col] = pkt_df[col].fillna(0)

    # Use (src_ip, dst_ip, proto) as simplified flow key for non-TCP/UDP
    pkt_df["flow_key"] = (
        pkt_df["src_ip"].fillna("") + "_" +
        pkt_df["dst_ip"].fillna("") + "_" +
        pkt_df["ip_proto"].fillna(0).astype(str) + "_" +
        np.where(
            pkt_df["ip_proto"] == 6,
            pkt_df["tcp_srcport"].astype(str) + "_" + pkt_df["tcp_dstport"].astype(str),
            pkt_df["udp_srcport"].astype(str) + "_" + pkt_df["udp_dstport"].astype(str),
        )
    )

    flow_records = []
    for flow_key, grp in pkt_df.groupby("flow_key"):
        grp = grp.sort_values("timestamp")
        sizes = grp["frame_len"].dropna().values.astype(float)
        times = grp["timestamp"].dropna().values.astype(float)
        iats = np.diff(times) if len(times) > 1 else np.array([0.0])
        duration = times[-1] - times[0] if len(times) > 1 else 0.0

        first = grp.iloc[0]
        rec = {
            # Packet size stats
            "frame_len":        first["frame_len"],
            "ip_len":           first["ip_len"],
            "pkt_len_min":      float(np.min(sizes)) if len(sizes) else np.nan,
            "pkt_len_max":      float(np.max(sizes)) if len(sizes) else np.nan,
            "pkt_len_mean":     float(np.mean(sizes)) if len(sizes) else np.nan,
            "pkt_len_std":      float(np.std(sizes)) if len(sizes) else np.nan,
            "pkt_len_variance": float(np.var(sizes)) if len(sizes) else np.nan,
            # IAT stats
            "iat_min":          float(np.min(iats)),
            "iat_max":          float(np.max(iats)),
            "iat_mean":         float(np.mean(iats)),
            "iat_std":          float(np.std(iats)),
            "iat_total":        float(np.sum(iats)),
            # Protocol fields from first packet
            "eth_type":         first["eth_type"],
            "ip_version":       first["ip_version"],
            "ip_proto":         first["ip_proto"],
            "ip_ttl":           first["ip_ttl"],
            "ip_flags":         first["ip_flags"],
            "ip_hdr_len":       first["ip_hdr_len"],
            "tcp_srcport":      first["tcp_srcport"],
            "tcp_dstport":      first["tcp_dstport"],
            "tcp_flags":        first["tcp_flags"],
            "tcp_window_size":  first["tcp_window_size"],
            "tcp_hdr_len":      first["tcp_hdr_len"],
            "tcp_flag_syn":     first["tcp_flag_syn"],
            "tcp_flag_ack":     first["tcp_flag_ack"],
            "tcp_flag_fin":     first["tcp_flag_fin"],
            "tcp_flag_rst":     first["tcp_flag_rst"],
            "tcp_flag_psh":     first["tcp_flag_psh"],
            "tcp_flag_urg":     first["tcp_flag_urg"],
            "tcp_flag_ece":     first["tcp_flag_ece"],
            "tcp_flag_cwr":     first["tcp_flag_cwr"],
            "udp_srcport":      first["udp_srcport"],
            "udp_dstport":      first["udp_dstport"],
            "udp_length":       first["udp_length"],
            "icmp_type":        first["icmp_type"],
            "icmp_code":        first["icmp_code"],
            "dns_qr":           first["dns_qr"],
            "dns_qtype":        first["dns_qtype"],
            "dns_rcount":       first["dns_rcount"],
            "dns_ttl":          first["dns_ttl"],
            "ntp_stratum":      first["ntp_stratum"],
            "ntp_ref_id":       first["ntp_ref_id"],
            "ntp_mode":         first["ntp_mode"],
            "tls_handshake_type": first["tls_handshake_type"],
            "tls_version":      first["tls_version"],
            "tls_cipher_suite": first["tls_cipher_suite"],
            # Flow-level aggregates
            "flow_pkts_per_sec":  len(grp) / duration if duration > 0 else 0.0,
            "flow_bytes_per_sec": float(np.sum(sizes)) / duration if duration > 0 else 0.0,
            "flow_duration":      duration,
            "flow_fwd_pkts":      len(grp),
            "flow_bwd_pkts":      0,   # simplified — full impl needs direction tracking
            "flow_fwd_bytes":     float(np.sum(sizes)),
            "flow_bwd_bytes":     0.0,
            "payload_bytes":      max(0.0, float(np.sum(sizes)) - 54 * len(grp)),  # approx
            "payload_entropy":    0.0,  # Cannot compute without raw payload bytes from JSON
        }
        flow_records.append(rec)

    return pd.DataFrame(flow_records)


class AaltoExtractor:
    """
    Extracts IoTDevID features from Aalto dataset PCAP files.

    The Aalto dataset organises PCAPs per device in named directories.
    The device label is inferred from the parent directory name.

    Parameters
    ----------
    tshark_path : str
        Path to tshark executable.
    label_col : str
        Name of the label column in the output CSV.
    """

    def __init__(self, tshark_path: str = "tshark", label_col: str = "device_category"):
        self.tshark_path = tshark_path
        self.label_col = label_col

    def extract_file(self, pcap_path: Path, device_label: str) -> pd.DataFrame:
        """Extract features from a single PCAP file."""
        logger.info(f"Extracting: {pcap_path.name} (device={device_label})")
        raw = _run_tshark(pcap_path, self.tshark_path)
        if not raw:
            logger.warning(f"  No packets extracted from {pcap_path.name}")
            return pd.DataFrame()

        pkt_df = _parse_packets(raw)
        flow_df = _aggregate_flows(pkt_df)
        if not flow_df.empty:
            flow_df[self.label_col] = device_label
        return flow_df

    def extract_directory(self, pcap_dir: Path | str) -> pd.DataFrame:
        """
        Extract features from all PCAPs in a directory tree.

        Expected directory structure (Aalto convention):
            pcap_dir/
              DeviceName1/
                capture1.pcap
                capture2.pcap
              DeviceName2/
                capture1.pcap
        """
        pcap_dir = Path(pcap_dir)
        all_frames = []

        # Walk device subdirectories
        for device_dir in sorted(pcap_dir.iterdir()):
            if not device_dir.is_dir():
                continue
            device_label = device_dir.name
            pcap_files = list(device_dir.glob("**/*.pcap")) + list(device_dir.glob("**/*.pcapng"))
            if not pcap_files:
                continue
            logger.info(f"Device: {device_label} ({len(pcap_files)} PCAP files)")
            for pcap_file in sorted(pcap_files):
                df = self.extract_file(pcap_file, device_label)
                if not df.empty:
                    all_frames.append(df)

        if not all_frames:
            logger.warning("No features extracted — check PCAP directory structure.")
            return pd.DataFrame()

        combined = pd.concat(all_frames, ignore_index=True)
        logger.info(f"Total flows extracted: {len(combined)}")
        return combined


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 2 — Feature Extraction: Aalto PCAP → CSV"
    )
    parser.add_argument("--pcap-dir", type=Path, required=True,
                        help="Root directory of Aalto PCAP files.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output CSV path.")
    parser.add_argument("--tshark-path", type=str, default="tshark",
                        help="Path to tshark executable.")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with PhaseMonitor("feature_extraction_aalto", verbose=True) as mon:
        extractor = AaltoExtractor(tshark_path=args.tshark_path)
        df = extractor.extract_directory(args.pcap_dir)
        mon.add_note("flows_extracted", len(df))

        if not df.empty:
            df.to_csv(args.output, index=False)
            logger.info(f"Saved to {args.output}")
        else:
            logger.error("No data extracted — check PCAP directory.")


if __name__ == "__main__":
    main()
