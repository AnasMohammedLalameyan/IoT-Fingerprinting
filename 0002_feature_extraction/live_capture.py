"""
0002_feature_extraction/live_capture.py
────────────────────────────────────────
Phase 2 — Live Network Interface Capture

Extends the offline PCAP pipeline to support passive capture from a live
monitored network interface at deployment time.  This is one of the key
differentiators of this project over the base IoTDevIDv2 repo.

Features:
  - Capture packets in real-time using Scapy's `sniff()` API
  - Assemble captured packets into flows using a time-windowed flow table
  - Extract the same 55 features as the offline pipeline
  - Write features to a rolling CSV for downstream inference
  - Thread-safe — can run alongside the alert engine in a separate thread

Design:
  Flows are keyed by (src_ip, dst_ip, proto, src_port, dst_port).
  A flow is "complete" when no new packets arrive within `flow_timeout`
  seconds.  Completed flows are immediately feature-extracted and added
  to the output queue.

Requirements:
  - Scapy: pip install scapy
  - On Windows: Npcap must be installed (https://npcap.com)
  - On Linux: run as root or with CAP_NET_RAW capability

Usage (API):
    from 0002_feature_extraction.live_capture import LiveCapture
    capture = LiveCapture(interface="eth0", output_csv="data/live_flows.csv")
    capture.start()
    # ... (runs in background thread)
    capture.stop()

Usage (CLI):
    python -m 0002_feature_extraction.live_capture \
        --interface eth0 \
        --output data/live_flows.csv \
        [--flow-timeout 5] \
        [--max-flows 1000]
"""

import argparse
import logging
import math
import queue
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Flow data structure
# ─────────────────────────────────────────────────────────────────────────────

FlowKey = Tuple[str, str, int, int, int]  # (src_ip, dst_ip, src_port, dst_port, proto)


@dataclass
class FlowRecord:
    """Accumulates packets belonging to a single network flow."""
    src_ip: str = ""
    dst_ip: str = ""
    src_port: int = 0
    dst_port: int = 0
    proto: int = 0
    first_seen: float = 0.0
    last_seen: float = 0.0
    packet_sizes: List[float] = field(default_factory=list)
    packet_times: List[float] = field(default_factory=list)
    # First-packet protocol fields (for feature extraction)
    eth_type: float = np.nan
    ip_version: float = np.nan
    ip_ttl: float = np.nan
    ip_flags: float = np.nan
    ip_hdr_len: float = np.nan
    ip_len: float = np.nan
    tcp_flags: float = np.nan
    tcp_window_size: float = np.nan
    tcp_hdr_len: float = np.nan
    tcp_flag_syn: float = np.nan
    tcp_flag_ack: float = np.nan
    tcp_flag_fin: float = np.nan
    tcp_flag_rst: float = np.nan
    tcp_flag_psh: float = np.nan
    tcp_flag_urg: float = np.nan
    udp_length: float = np.nan
    icmp_type: float = np.nan
    icmp_code: float = np.nan
    # DNS / NTP / TLS — populated from first DNS/NTP/TLS packet seen in flow
    dns_qr: float = np.nan
    dns_qtype: float = np.nan
    dns_rcount: float = np.nan
    dns_ttl: float = np.nan
    ntp_stratum: float = np.nan
    ntp_ref_id: float = np.nan
    ntp_mode: float = np.nan
    tls_handshake_type: float = np.nan
    tls_version: float = np.nan
    tls_cipher_suite: float = np.nan

    def add_packet(self, size: float, timestamp: float) -> None:
        self.packet_sizes.append(size)
        self.packet_times.append(timestamp)
        self.last_seen = timestamp
        if not self.first_seen:
            self.first_seen = timestamp

    def to_feature_dict(self) -> dict:
        """Compute flow-level features from accumulated packets."""
        sizes = np.array(self.packet_sizes, dtype=float)
        times = np.array(self.packet_times, dtype=float)
        iats = np.diff(times) if len(times) > 1 else np.array([0.0])
        duration = times[-1] - times[0] if len(times) > 1 else 0.0

        return {
            "frame_len":        sizes[0] if len(sizes) else np.nan,
            "ip_len":           self.ip_len,
            "pkt_len_min":      float(np.min(sizes)) if len(sizes) else np.nan,
            "pkt_len_max":      float(np.max(sizes)) if len(sizes) else np.nan,
            "pkt_len_mean":     float(np.mean(sizes)) if len(sizes) else np.nan,
            "pkt_len_std":      float(np.std(sizes)) if len(sizes) else np.nan,
            "pkt_len_variance": float(np.var(sizes)) if len(sizes) else np.nan,
            "iat_min":          float(np.min(iats)),
            "iat_max":          float(np.max(iats)),
            "iat_mean":         float(np.mean(iats)),
            "iat_std":          float(np.std(iats)),
            "iat_total":        float(np.sum(iats)),
            "eth_type":         self.eth_type,
            "ip_version":       self.ip_version,
            "ip_proto":         self.proto,
            "ip_ttl":           self.ip_ttl,
            "ip_flags":         self.ip_flags,
            "ip_hdr_len":       self.ip_hdr_len,
            "tcp_srcport":      self.src_port if self.proto == 6 else np.nan,
            "tcp_dstport":      self.dst_port if self.proto == 6 else np.nan,
            "tcp_flags":        self.tcp_flags,
            "tcp_window_size":  self.tcp_window_size,
            "tcp_hdr_len":      self.tcp_hdr_len,
            "tcp_flag_syn":     self.tcp_flag_syn,
            "tcp_flag_ack":     self.tcp_flag_ack,
            "tcp_flag_fin":     self.tcp_flag_fin,
            "tcp_flag_rst":     self.tcp_flag_rst,
            "tcp_flag_psh":     self.tcp_flag_psh,
            "tcp_flag_urg":     self.tcp_flag_urg,
            "tcp_flag_ece":     np.nan,
            "tcp_flag_cwr":     np.nan,
            "udp_srcport":      self.src_port if self.proto == 17 else np.nan,
            "udp_dstport":      self.dst_port if self.proto == 17 else np.nan,
            "udp_length":       self.udp_length,
            "icmp_type":        self.icmp_type,
            "icmp_code":        self.icmp_code,
            "dns_qr":           self.dns_qr,
            "dns_qtype":        self.dns_qtype,
            "dns_rcount":       self.dns_rcount,
            "dns_ttl":          self.dns_ttl,
            "ntp_stratum":      self.ntp_stratum,
            "ntp_ref_id":       self.ntp_ref_id,
            "ntp_mode":         self.ntp_mode,
            "tls_handshake_type": self.tls_handshake_type,
            "tls_version":      self.tls_version,
            "tls_cipher_suite": self.tls_cipher_suite,
            "flow_pkts_per_sec":  len(sizes) / duration if duration > 0 else 0.0,
            "flow_bytes_per_sec": float(np.sum(sizes)) / duration if duration > 0 else 0.0,
            "flow_duration":      duration,
            "flow_fwd_pkts":      len(sizes),
            "flow_bwd_pkts":      0,
            "flow_fwd_bytes":     float(np.sum(sizes)),
            "flow_bwd_bytes":     0.0,
            "payload_bytes":      max(0.0, float(np.sum(sizes)) - 54 * len(sizes)),
            "payload_entropy":    0.0,
            # Metadata (not used as features — for registry lookup)
            "_src_ip":            self.src_ip,
            "_dst_ip":            self.dst_ip,
            "_capture_time":      self.first_seen,
        }


# ─────────────────────────────────────────────────────────────────────────────
# LiveCapture class
# ─────────────────────────────────────────────────────────────────────────────

class LiveCapture:
    """
    Passive live-capture engine using Scapy.

    Captures packets from a network interface, assembles them into flows,
    and produces feature vectors for real-time inference.

    Parameters
    ----------
    interface : str
        Network interface name (e.g. "eth0", "Wi-Fi", "\\Device\\NPF_{...}").
    output_csv : str | Path | None
        Path to write completed flow feature rows. If None, flows are only
        queued in memory via `get_completed_flows()`.
    flow_timeout : float
        Seconds of inactivity before a flow is marked complete (default 5s).
    max_flows : int | None
        Maximum number of active flows to track simultaneously (default: 10000).
    on_flow_complete : Callable | None
        Optional callback invoked with the feature dict for each completed flow.
    """

    def __init__(
        self,
        interface: str,
        output_csv: Optional[Path] = None,
        flow_timeout: float = 5.0,
        max_flows: int = 10_000,
        on_flow_complete: Optional[Callable[[dict], None]] = None,
    ):
        self.interface = interface
        self.output_csv = Path(output_csv) if output_csv else None
        self.flow_timeout = flow_timeout
        self.max_flows = max_flows
        self.on_flow_complete = on_flow_complete

        self._flow_table: Dict[FlowKey, FlowRecord] = {}
        self._lock = threading.Lock()
        self._completed_queue: queue.Queue = queue.Queue(maxsize=50_000)
        self._running = False
        self._sniff_thread: Optional[threading.Thread] = None
        self._timeout_thread: Optional[threading.Thread] = None

        if self.output_csv:
            self.output_csv.parent.mkdir(parents=True, exist_ok=True)

    # ── Scapy packet callback ─────────────────────────────────────────────────

    def _process_packet(self, pkt) -> None:
        """Scapy callback — called for every captured packet."""
        try:
            from scapy.layers.inet import IP, TCP, UDP, ICMP
            from scapy.layers.dns import DNS
            from scapy.layers.l2 import Ether

            if not pkt.haslayer(IP):
                return  # Skip non-IP packets (ARP, etc.) for now

            ip = pkt[IP]
            ts = float(pkt.time)
            size = len(pkt)

            # Determine transport layer
            proto = ip.proto  # 6=TCP, 17=UDP, 1=ICMP
            src_port, dst_port = 0, 0
            if pkt.haslayer(TCP):
                src_port, dst_port = pkt[TCP].sport, pkt[TCP].dport
            elif pkt.haslayer(UDP):
                src_port, dst_port = pkt[UDP].sport, pkt[UDP].dport

            flow_key: FlowKey = (ip.src, ip.dst, src_port, dst_port, proto)

            with self._lock:
                if flow_key not in self._flow_table:
                    if len(self._flow_table) >= self.max_flows:
                        # Evict oldest flow
                        oldest_key = next(iter(self._flow_table))
                        self._complete_flow(oldest_key)

                    fr = FlowRecord(
                        src_ip=ip.src, dst_ip=ip.dst,
                        src_port=src_port, dst_port=dst_port,
                        proto=proto, first_seen=ts,
                    )
                    # Populate protocol fields from first packet
                    if pkt.haslayer(Ether):
                        fr.eth_type = pkt[Ether].type
                    fr.ip_version = ip.version
                    fr.ip_ttl = ip.ttl
                    fr.ip_flags = int(ip.flags)
                    fr.ip_hdr_len = ip.ihl * 4
                    fr.ip_len = ip.len

                    if pkt.haslayer(TCP):
                        tcp = pkt[TCP]
                        fr.tcp_flags = int(tcp.flags)
                        fr.tcp_window_size = tcp.window
                        fr.tcp_hdr_len = tcp.dataofs * 4
                        fr.tcp_flag_syn = int(bool(tcp.flags & 0x02))
                        fr.tcp_flag_ack = int(bool(tcp.flags & 0x10))
                        fr.tcp_flag_fin = int(bool(tcp.flags & 0x01))
                        fr.tcp_flag_rst = int(bool(tcp.flags & 0x04))
                        fr.tcp_flag_psh = int(bool(tcp.flags & 0x08))
                        fr.tcp_flag_urg = int(bool(tcp.flags & 0x20))
                    elif pkt.haslayer(UDP):
                        fr.udp_length = pkt[UDP].len
                    elif pkt.haslayer(ICMP):
                        fr.icmp_type = pkt[ICMP].type
                        fr.icmp_code = pkt[ICMP].code

                    if pkt.haslayer(DNS):
                        dns = pkt[DNS]
                        fr.dns_qr = int(dns.qr)
                        if dns.qd:
                            fr.dns_qtype = dns.qd.qtype
                        fr.dns_rcount = dns.ancount

                    self._flow_table[flow_key] = fr

                self._flow_table[flow_key].add_packet(size, ts)

        except Exception as e:
            logger.debug(f"Packet processing error: {e}")

    def _complete_flow(self, flow_key: FlowKey) -> None:
        """Mark a flow as complete and enqueue its feature dict."""
        fr = self._flow_table.pop(flow_key, None)
        if fr is None or len(fr.packet_sizes) == 0:
            return
        feat = fr.to_feature_dict()
        try:
            self._completed_queue.put_nowait(feat)
        except queue.Full:
            pass  # Drop if queue is full — prefer freshness over completeness

        if self.on_flow_complete:
            try:
                self.on_flow_complete(feat)
            except Exception as e:
                logger.debug(f"on_flow_complete callback error: {e}")

    # ── Timeout sweep thread ──────────────────────────────────────────────────

    def _timeout_sweep(self) -> None:
        """Periodically expire idle flows."""
        while self._running:
            time.sleep(self.flow_timeout / 2)
            now = time.time()
            with self._lock:
                expired = [
                    k for k, v in self._flow_table.items()
                    if (now - v.last_seen) > self.flow_timeout
                ]
                for k in expired:
                    self._complete_flow(k)

    # ── CSV writer ────────────────────────────────────────────────────────────

    def _csv_writer(self) -> None:
        """Consume completed flows from the queue and append to CSV."""
        header_written = False
        while self._running or not self._completed_queue.empty():
            try:
                feat = self._completed_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if self.output_csv:
                df_row = pd.DataFrame([feat])
                df_row.to_csv(
                    self.output_csv,
                    mode="a",
                    header=not header_written,
                    index=False,
                )
                header_written = True
            self._completed_queue.task_done()

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start capturing on the configured interface (non-blocking)."""
        try:
            import scapy.all as scapy
        except ImportError:
            raise RuntimeError(
                "Scapy is required for live capture. Install with: pip install scapy"
            )

        logger.info(f"Starting live capture on interface: {self.interface}")
        self._running = True

        # Timeout sweep thread
        self._timeout_thread = threading.Thread(
            target=self._timeout_sweep, daemon=True
        )
        self._timeout_thread.start()

        # CSV writer thread
        if self.output_csv:
            self._csv_writer_thread = threading.Thread(
                target=self._csv_writer, daemon=True
            )
            self._csv_writer_thread.start()

        # Sniffer thread
        self._sniff_thread = threading.Thread(
            target=lambda: scapy.sniff(
                iface=self.interface,
                prn=self._process_packet,
                stop_filter=lambda _: not self._running,
                store=False,
            ),
            daemon=True,
        )
        self._sniff_thread.start()
        logger.info("Live capture started.")

    def stop(self) -> None:
        """Stop the capture and flush remaining flows."""
        logger.info("Stopping live capture …")
        self._running = False

        # Flush all remaining flows
        with self._lock:
            remaining = list(self._flow_table.keys())
            for k in remaining:
                self._complete_flow(k)

        if self._sniff_thread:
            self._sniff_thread.join(timeout=5)
        if self._timeout_thread:
            self._timeout_thread.join(timeout=5)
        logger.info("Live capture stopped.")

    def get_completed_flows(self, block: bool = False, timeout: float = 1.0):
        """
        Generator that yields completed flow feature dicts.

        Parameters
        ----------
        block : bool
            If True, block until a flow is available.
        timeout : float
            Timeout in seconds for each get call.
        """
        while True:
            try:
                yield self._completed_queue.get(block=block, timeout=timeout)
            except queue.Empty:
                if not self._running:
                    break


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 2 — Live Capture: Stream packet features to CSV."
    )
    parser.add_argument("--interface", "-i", type=str, required=True,
                        help="Network interface to capture from (e.g. eth0, Wi-Fi).")
    parser.add_argument("--output", "-o", type=Path, default=Path("data/live_flows.csv"),
                        help="Output CSV path for flow features.")
    parser.add_argument("--flow-timeout", type=float, default=5.0,
                        help="Seconds of inactivity to expire a flow (default: 5).")
    parser.add_argument("--max-flows", type=int, default=10_000,
                        help="Maximum simultaneous tracked flows.")
    parser.add_argument("--duration", type=float, default=None,
                        help="Capture duration in seconds (default: unlimited).")
    args = parser.parse_args()

    capture = LiveCapture(
        interface=args.interface,
        output_csv=args.output,
        flow_timeout=args.flow_timeout,
        max_flows=args.max_flows,
    )
    capture.start()

    try:
        if args.duration:
            time.sleep(args.duration)
        else:
            print("Capturing… Press Ctrl+C to stop.")
            while True:
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        capture.stop()
        logger.info(f"Features saved to {args.output}")


if __name__ == "__main__":
    main()
