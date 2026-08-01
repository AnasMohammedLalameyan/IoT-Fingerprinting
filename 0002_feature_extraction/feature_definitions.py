"""
0002_feature_extraction/feature_definitions.py
────────────────────────────────────────────────
Centralised catalogue of all features used in the IoT fingerprinting
pipeline.  Based on the feature sets from:

  • IoTDevID (Kostas et al., 2022) — primary feature set
  • IoTSense / IoT Sentinel — comparison feature sets used in Section 0005

The 55-feature catalogue referenced in Mir et al. (2022) covers:
  - Packet-level: length, inter-arrival time (IAT), direction
  - Protocol: Ethernet type, IP version, transport protocol, ports
  - DNS: query type, response count, TTL
  - NTP: stratum, reference ID
  - TLS: handshake type, version, cipher suite
  - ICMP: type, code
  - TCP flags: SYN, ACK, FIN, RST, PSH, URG, ECE, CWR
  - UDP datagram length
  - Flow-level aggregates: min, max, mean, std of packet sizes and IATs

References:
  Mir et al., "IoT Device Identification Using Network Traffic Features,"
  IEEE Internet of Things Journal, 2022.

UNSW dataset device labels (22 IoT + 8 non-IoT):
  Source: https://iotanalytics.unsw.edu.au/iottraces
"""

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE NAMES
# ─────────────────────────────────────────────────────────────────────────────

# Core 55-feature IoTDevID feature set (network-flow level, one row per flow)
FEATURE_NAMES = [
    # Packet size statistics (per-direction)
    "frame_len",
    "ip_len",
    "pkt_len_min",
    "pkt_len_max",
    "pkt_len_mean",
    "pkt_len_std",
    "pkt_len_variance",
    # Inter-arrival time (IAT) statistics
    "iat_min",
    "iat_max",
    "iat_mean",
    "iat_std",
    "iat_total",
    # Protocol fields
    "eth_type",         # Ethernet type (0x0800=IPv4, 0x0806=ARP, 0x86DD=IPv6, …)
    "ip_version",       # 4 or 6
    "ip_proto",         # Transport protocol number (6=TCP, 17=UDP, 1=ICMP, …)
    "ip_ttl",
    "ip_flags",
    # Transport layer
    "tcp_srcport",
    "tcp_dstport",
    "udp_srcport",
    "udp_dstport",
    "tcp_flags",        # Encoded as integer bitmask
    "tcp_window_size",
    "udp_length",
    # ICMP
    "icmp_type",
    "icmp_code",
    # TCP flag breakdown
    "tcp_flag_syn",
    "tcp_flag_ack",
    "tcp_flag_fin",
    "tcp_flag_rst",
    "tcp_flag_psh",
    "tcp_flag_urg",
    "tcp_flag_ece",
    "tcp_flag_cwr",
    # DNS features
    "dns_qr",           # 0=query, 1=response
    "dns_qtype",        # Query type (A=1, AAAA=28, PTR=12, …)
    "dns_rcount",       # Response record count
    "dns_ttl",
    # NTP features
    "ntp_stratum",
    "ntp_ref_id",
    "ntp_mode",
    # TLS/SSL features
    "tls_handshake_type",
    "tls_version",
    "tls_cipher_suite",
    # Flow-level counts
    "flow_pkts_per_sec",
    "flow_bytes_per_sec",
    "flow_duration",
    "flow_fwd_pkts",
    "flow_bwd_pkts",
    "flow_fwd_bytes",
    "flow_bwd_bytes",
    # Header length
    "ip_hdr_len",
    "tcp_hdr_len",
    # Payload
    "payload_bytes",
    "payload_entropy",  # Shannon entropy of the payload bytes
]

# Alias: full feature set used for Aalto dataset processing
AALTO_FEATURE_NAMES = FEATURE_NAMES.copy()

# UNSW dataset uses the same features
UNSW_FEATURE_NAMES = FEATURE_NAMES.copy()

# ─────────────────────────────────────────────────────────────────────────────
# LABEL COLUMNS
# ─────────────────────────────────────────────────────────────────────────────

# Aalto dataset: column that holds device type label
AALTO_LABEL_COL = "device_category"

# UNSW dataset: column holding the device class label (device name)
UNSW_LABEL_COL = "device_category"

# Binary IoT/non-IoT label column produced during Stage 1 classification
BINARY_LABEL_COL = "is_iot"

# ─────────────────────────────────────────────────────────────────────────────
# UNSW DEVICE LISTS (22 IoT + 8 non-IoT)
# From: https://iotanalytics.unsw.edu.au/iottraces
# ─────────────────────────────────────────────────────────────────────────────

UNSW_IOT_DEVICES = {
    "Amazon Echo",
    "Belkin Wemo switch",
    "Belkin wemo motion sensor",
    "Insteon Camera",
    "Insteon Camera 2",
    "LiFX Smart Bulb",
    "Netatmo Welcome",
    "Netatmo weather station",
    "Nest Dropcam",
    "PIX-STAR Photo-frame",
    "Samsung SmartCam",
    "Smart Things",
    "Triby Speaker",
    "TP-Link Day Night Cloud camera",
    "TP-Link Smart plug",
    "Withings Aura smart sleep sensor",
    "Withings Home",
    "Withings Smart Baby Monitor",
    "Withings Smart scale",
    "Blipcare Blood Pressure meter",
    "HP Printer",
    "iHome",
}

UNSW_NON_IOT_DEVICES = {
    "MacBook",
    "MacBook Air",
    "MacBook Pro",
    "iPhone",
    "iPad",
    "Android Phone",
    "Android Tablet",
    "Non-IoT Laptop",
}

# ─────────────────────────────────────────────────────────────────────────────
# AALTO DEVICE LIST (31 devices, 27 types)
# From: https://research.aalto.fi/en/datasets/iot-devices-captures
# ─────────────────────────────────────────────────────────────────────────────

AALTO_DEVICES = [
    "Amazon Echo",
    "Arlo Camera",
    "August Doorbell Cam",
    "Belkin NetCam",
    "Belkin Wemo Switch",
    "Belkin Wemo Motion",
    "Canary Camera",
    "Chromecast",
    "D-Link Home Hub",
    "D-Link Office Hub",
    "D-Link Sensor",
    "Dropcam",
    "Ednet Gateway",
    "Ednet Cube",
    "Hello Barbie",
    "HP Printer",
    "Insteon Camera",
    "iKettle",
    "Logi Circle",
    "NEST Smoke Sensor",
    "Netatmo Welcome",
    "Netgear Arlo",
    "Philips HUE Bridge",
    "Pixstar Photo Frame",
    "Ring Doorbell",
    "Samsung SmartTV",
    "Smartthings",
    "Triby",
    "Withings Scale",
    "TP-Link Day Night",
    "Withings Sleep Sensor",
]
