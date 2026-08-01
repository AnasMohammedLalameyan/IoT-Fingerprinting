# Resource-Efficient IoT Fingerprinting System — Project Specification

**Source:** VTU Major Project – Phase 1 (BIC685) Report, Bangalore Institute of Technology, CSE (IoT & Cyber Security including Blockchain Technology), Academic Year 2025–2026


---

## 1. Reference Implementation to Build From

Use the following GitHub repository **as the base codebase**. Clone/fork it and adapt, extend, and restructure it to match the project scope described below — do not start from a blank slate.

**Repository:** https://github.com/kahramankostas/IoTDevIDv2
**Paper:** Kahraman Kostas, Mike Just, Michael A. Lones, *"IoTDevID: A Behavior-Based Device Identification Method for the IoT,"* IEEE Internet of Things Journal, 2022.

### Why this repo is the right base
- It already implements the full pipeline this project needs: PCAP → feature extraction → feature selection (multi-algorithm voting) → algorithm selection → performance evaluation → comparison with prior work.
- It uses the **same benchmark datasets** required by this project (Aalto and UNSW), plus optional extensions (CIC-IoT-22, LSIF).
- Its feature-selection methodology (six-algorithm voting: Information Value/WoE, Random Forest importance, Recursive Feature Elimination, Extra Trees importance, Chi-Square, L1-based selection) is exactly the approach cited in this project's literature survey (Section 2.4) and is the intended basis for **Phase 3 — Feature Selection**.
- Its Decision Tree-based final classifier (chosen for the best accuracy/inference-time tradeoff) aligns with this project's emphasis on lightweight, edge-deployable models.
- Its repo structure (`0001 Feature Extraction - PCAP2CSV`, `0002 Feature Selection`, `0003 Algorithm Selection`, `0004 Performance Evaluation`, `0005 compare with others`) maps closely onto this project's five-phase pipeline and can be reused/renamed directly.

### What must be added on top of the base repo (this project's differentiators)
The base repo does **not** provide these — they are the actual deliverables of this project and are the reason a fork/extension is needed rather than using the repo as-is:

1. **Edge deployment & resource-cost validation** — Deploy the trained classifier on a Raspberry Pi (or equivalent SBC) and empirically measure CPU utilisation, memory footprint, model size, and per-flow inference latency. (Base repo only reports results on a desktop/laptop — Intel i7-7500U, 8 GB RAM.)
2. **Two-stage classification architecture**:
   - **Stage 1:** Binary IoT vs. non-IoT discriminator (use UNSW dataset, which has 22 IoT + 8 non-IoT devices, for this).
   - **Stage 2:** Multi-class device-type identifier, invoked only on flows Stage 1 confirms as IoT.
   - The base repo trains a single multi-class model directly; this needs to be restructured into the two-stage pipeline.
3. **Persistent fingerprint registry** — A storage layer (e.g. lightweight local DB / JSON store) that records, per confirmed device: observed network identity, assigned device type, classification confidence, and historical behavioural statistics, enabling longitudinal tracking.
4. **Alert engine** — A module that evaluates each new inference result against the fingerprint registry and raises anomaly flags for unmatched or behaviourally deviant devices (new/unknown device, drift from established baseline, etc.).
5. **Live/real-time capture support** — Extend the offline PCAP→CSV pipeline to also support passive capture from a live monitored network interface at deployment time (not just static benchmark files).
6. **Resource-cost logging/reporting harness** — Since the literature explicitly under-reports resource costs (identified gap G1 below), instrument every pipeline phase to log its own CPU/memory/time cost, not just the final classifier.

### Suggested integration approach
- Fork the repo structure; keep phases `0001`–`0003` largely as the base for Phases 1–4 (data conditioning, feature extraction, feature selection, and the multi-class stage of classification), adapting the multi-class model into "Stage 2" of the new two-stage classifier.
- Add a new binary IoT/non-IoT classifier as "Stage 1", trained on the UNSW dataset's IoT/non-IoT labels.
- Add new modules (not present in the base repo) for: fingerprint registry, alert engine, edge-deployment runtime, and live-capture ingestion.
- Add a benchmarking module that runs the full pipeline on the target SBC and logs resource metrics per phase — this is the empirical contribution the base repo lacks.

---

## 2. Project Overview

### Title
**Resource-Efficient IoT Fingerprinting System**

### Abstract
The proliferation of IoT devices in homes and small businesses has created significant security vulnerabilities, as unauthorized or compromised devices on a network often go undetected. Existing device fingerprinting methods address this through deep learning, achieving high accuracy but demanding powerful server infrastructure — making them inaccessible to resource-constrained environments. This project proposes a lightweight IoT fingerprinting system that identifies devices from network traffic patterns using statistical features, designed for edge deployment on affordable hardware such as the Raspberry Pi. The approach targets the critical gap between fingerprinting accuracy and resource efficiency, enabling practical, low-cost IoT security for homes and small businesses rather than enterprise environments alone.

**Keywords:** IoT Security, Device Fingerprinting, Edge Computing, Resource Efficiency

### Problem Statement
Despite significant research investment in IoT device fingerprinting (2017–2025), a critical and persistent gap exists between the accuracy achievable by state-of-the-art methods and their practical deployability in resource-constrained environments. Contemporary high-accuracy approaches (CNNs, LSTMs, Transformers, GANs) deliver >99% accuracy on benchmarks but require server-grade hardware for training and inference.

### Identified Research Gaps (from literature survey of 21+ works)
- **G1 — Resource cost reporting:** Most prior work does not report CPU, memory, or latency figures for "lightweight" claims.
- **G2 — Edge validation:** No surveyed work validates deployment on a Raspberry Pi or equivalent SBC under realistic traffic.
- **G3 — Same-manufacturer differentiation:** Accuracy consistently drops (often <85%) when distinguishing devices from the same manufacturer sharing firmware/protocol stacks.
- **G4 — Integrated anomaly response:** Fingerprinting is mostly treated as pure classification; few systems feed results into an active anomaly-detection/response pipeline.
- **G5 — Persistent device profiling:** Systems maintaining an updateable device registry for longitudinal behavioural comparison are largely absent.

This project directly addresses **G1, G2, G4, G5**, and partially addresses **G3** via the two-stage classifier.

---

## 3. System Architecture — Five-Phase Pipeline

```
Public datasets → Data preprocessing → Feature extraction → Feature selection → Classifier → Device profiling
```

The trained classifier artefact from Phases 1–4 is serialised and loaded by an edge-deployment runtime that executes Phases 2–5 on live traffic without re-invoking the training pipeline. Confirmed device identities are written to a persistent fingerprint registry; the alert engine monitors each inference outcome against registry entries.

### Phase 1 — Data Conditioning
- **Data cleaning:** remove null-valued entries and duplicate records.
- **Data filtering:** suppress outliers/noise-contaminated observations via threshold-based criteria.
- Input: raw PCAP/traffic from public datasets (training) or live capture (deployment).

### Phase 2 — Feature Extraction
- Transforms conditioned packet records into a structured tabular representation: one row per network flow, one column per scalar feature.
- Uses a protocol-level field parser and network-level attribute extraction (packet sizes, inter-arrival times, protocol/port usage, DNS/NTP/TLS attributes, etc. — see literature survey for the full 55-feature catalogue reference in Mir et al. [1]).

### Phase 3 — Feature Selection
- Dimensionality reduction to identify a compact, high-signal feature subset suited to resource-constrained deployment.
- **Base this on the IoTDevIDv2 repo's multi-algorithm voting approach**: Information Value (Weight of Evidence), Random Forest importance, Recursive Feature Elimination, Extra Trees importance, Chi-Square, and L1-based selection — features are ranked by votes across all six methods.

### Phase 4 — Classification (Two-Stage)
- **Stage 1 — Binary Discriminator:** distinguishes IoT vs. non-IoT traffic, filtering out non-IoT flows before detailed classification (train/evaluate on UNSW dataset, which has 22 IoT + 8 non-IoT devices).
- **Stage 2 — Device-Type Identifier:** multi-class classifier resolving each IoT flow to a specific device class. Classifier choice should balance accuracy, inference cost on edge hardware, and interpretability (Decision Tree is the base repo's chosen model and a reasonable default; also evaluate Random Forest, Naive Bayes, Gradient Boosting, kNN, SVM as the base repo does in its hyperparameter-optimization step).
- **Training/evaluation protocol:** stratified cross-validation on combined benchmark datasets; report accuracy, F1-score, precision, recall; measure inference latency, CPU utilisation, and memory usage on the target edge hardware.

### Phase 5 — Device Profiling and Anomaly Handling
- **Fingerprint Registry:** persists confirmed device identities — network identity, assigned device type, classification confidence, historical behavioural statistics — enabling longitudinal tracking.
- **Alert Engine:** evaluates each new inference outcome against the registry and flags anomalous conditions (unknown/unmatched device, behavioural drift, etc.).

---

## 4. Datasets

1. **Aalto Dataset** — 31 IoT devices across 27 device types, passively captured benign traffic spanning multiple protocols. Canonical network-layer benchmark. (https://research.aalto.fi/en/datasets/iot-devices-captures)
2. **UNSW Dataset** — 30 devices (22 IoT, 8 non-IoT), passively captured, mixed benign and attack traffic. Used to train/evaluate the binary IoT/non-IoT discriminator. (https://iotanalytics.unsw.edu.au/iottraces / https://iotanalytics.unsw.edu.au/attack-data)

Both datasets are already processed into feature-extracted CSVs in the base repository (`CSVs.rar`), which can be used as a starting point, though this project should also validate against raw PCAP re-extraction for the two-stage architecture.

---

## 5. Hardware and Software Requirements

### Hardware
- **Training/development:** standard workstation/laptop (as used in the base repo: Intel i7-class CPU, 8 GB+ RAM).
- **Target edge deployment platform:** a resource-constrained single-board computer (e.g. Raspberry Pi) representative of commercially available edge devices — deployment and resource-cost measurement **must** happen on this target, not just the dev machine.

### Software
- **Language:** Python.
- **Core libraries (from base repo + project needs):** Scapy, tshark/Wireshark, scikit-learn, xverse (feature importance/voting), NumPy, Pandas, Matplotlib, Seaborn, graphviz.
- **Additional libraries needed beyond the base repo:** a lightweight persistence layer for the fingerprint registry (e.g. SQLite/TinyDB), a resource-monitoring library (e.g. `psutil`) for CPU/memory/latency logging on the SBC, and live packet-capture tooling for the deployment runtime (e.g. Scapy sniff / pyshark on a live interface).

### Evaluation Metrics
- **Classification performance:** accuracy, F1-score, precision, recall.
- **Resource efficiency:** inference latency, memory usage, model size, CPU utilisation — measured per pipeline phase and on the target edge hardware.

---

## 6. Expected Contributions / Deliverables

1. An open-source, end-to-end IoT fingerprinting pipeline explicitly validated on edge hardware.
2. Empirical evidence quantifying the resource cost of lightweight fingerprinting at each pipeline phase.
3. A persistent device profiling and anomaly-alerting module suitable for integration into open-source home router firmware.

---

## 7. Instructions for the Build Agent

- **Use https://github.com/kahramankostas/IoTDevIDv2 as the base repository.** Fork/clone it, understand its existing phase structure and feature-selection methodology, and build the rest of this system on top of it rather than reimplementing feature extraction/selection from scratch.
- Keep the base repo's five-step numbering convention (`0001`–`0005`) but extend it to cover the new two-stage classifier, fingerprint registry, alert engine, live-capture ingestion, and edge-deployment/resource-benchmarking modules described in Section 1 and Section 3 above.
- Stay faithful to the five-phase architecture (data conditioning → feature extraction → feature selection → two-stage classification → device profiling/anomaly handling) as specified in this document — this is the structure the project report commits to, and the final system should be organized and presented this way even though the underlying code is derived from the IoTDevIDv2 base.
- Prioritize measuring and reporting resource cost (CPU, memory, latency, model size) at every phase, since this is the project's core novelty relative to prior work (gap G1/G2).
- All benchmark evaluation should use the Aalto and UNSW datasets as specified; do not substitute other datasets unless extending scope explicitly.