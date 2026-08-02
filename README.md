# Resource-Efficient IoT Fingerprinting System

**VTU Major Project – BIC685 | Bangalore Institute of Technology**  
**CSE (IoT & Cyber Security including Blockchain Technology) | 2025–2026**

---

## Overview

A lightweight, edge-deployable IoT device fingerprinting pipeline that:

- Identifies IoT vs. non-IoT traffic (**Stage 1 — binary classifier**)
- Classifies IoT flows to specific device types (**Stage 2 — multi-class classifier**)
- Persists device profiles in a local registry (**Fingerprint Registry**)
- Raises anomaly alerts for unknown/drifting devices (**Alert Engine**)
- Supports live packet capture from a monitored network interface
- Instruments **resource costs (CPU, memory, latency)** at every pipeline phase — the project's core novelty addressing Gap G1/G2

Built on top of [IoTDevIDv2](https://github.com/kahramankostas/IoTDevIDv2) (Kostas et al., 2022).

---

## Five-Phase Pipeline

```
Public Datasets / Live Capture
        │
        ▼
Phase 1 — Data Conditioning
  (clean nulls, duplicates, outliers)
        │
        ▼
Phase 2 — Feature Extraction
  (PCAP → 55-feature CSV per flow)
        │
        ▼
Phase 3 — Feature Selection
  (6-algorithm voting: IV/WoE, RF, RFE, ET, Chi-Square, L1)
        │
        ▼
Phase 4 — Two-Stage Classification
  Stage 1: IoT vs. non-IoT (UNSW dataset)
  Stage 2: Device-type identifier (Aalto + UNSW IoT flows)
        │
        ▼
Phase 5 — Device Profiling & Anomaly Handling
  Fingerprint Registry + Alert Engine
```

---

## Project Structure

```
IoT Fingerprinting/
├── 0001_data_conditioning/      # Phase 1: Data cleaning & monitoring
├── 0002_feature_extraction/     # Phase 2: PCAP→CSV + live capture
├── 0003_feature_selection/      # Phase 3: 6-algorithm feature voting
├── 0004_classification/         # Phase 4: Two-stage classifier
├── 0005_device_profiling/       # Phase 5: Registry & alert engine
├── 0006_edge_deployment/        # Phase 6: Edge runtime & benchmarking
├── data/
│   ├── aalto/                   # Place Aalto dataset CSVs here
│   └── unsw/                    # Place UNSW dataset CSVs here
├── models/                      # Serialized trained models (auto-created)
├── outputs/                     # Evaluation results, plots, benchmarks
└── tests/                       # Unit tests
```

---

## Datasets

| Dataset | Devices | Description |
|---------|---------|-------------|
| [Aalto](https://research.aalto.fi/en/datasets/iot-devices-captures) | 31 IoT (27 types) | Benign traffic, multi-protocol |
| [UNSW](https://iotanalytics.unsw.edu.au/iottraces) | 22 IoT + 8 non-IoT | Benign + attack traffic |

Download the datasets and place the pre-extracted CSVs (from IoTDevIDv2's `CSVs.rar`) into `data/aalto/` and `data/unsw/`.

---

## Requirements

### Software
- Python 3.8+
- Wireshark / tshark (for PCAP extraction)
- See `requirements.txt` for Python packages

### Hardware
- **Development**: Standard laptop/workstation (Intel i7+, 8 GB RAM)
- **Target edge**: Raspberry Pi (or equivalent SBC) for resource-cost validation

---

## Installation

```bash
git clone https://github.com/AnasMohammedLalameyan/IoT-Fingerprinting.git
cd "IoT Fingerprinting"
pip install -r requirements.txt
```

---

## Usage

### 1. Data Conditioning
```bash
python -m 0001_data_conditioning.data_cleaner --input data/aalto/ --output data/aalto_clean/
```

### 2. Feature Selection
```bash
python -m 0003_feature_selection.feature_selector --input data/aalto_clean/ --top-n 20
```

### 3. Train the Two-Stage Classifier
```bash
python -m 0004_classification.model_trainer
```

### 4. Live Capture & Inference (Edge)
```bash
python -m 0006_edge_deployment.edge_runtime --interface eth0
```

### 5. Edge Benchmarking
```bash
python -m 0006_edge_deployment.resource_benchmarker
```

---

## Research Gaps Addressed

| Gap | Description | Solution |
|-----|-------------|----------|
| G1 | Resource cost under-reported | `PhaseMonitor` instruments every phase |
| G2 | No edge validation | Benchmarking harness for Raspberry Pi |
| G4 | No integrated anomaly response | Alert Engine feeds on classifier output |
| G5 | No persistent device profiling | Fingerprint Registry (SQLite) |

---

## Citation

```
Kahraman Kostas, Mike Just, Michael A. Lones.
"IoTDevID: A Behavior-Based Device Identification Method for the IoT."
IEEE Internet of Things Journal, 2022.
```
