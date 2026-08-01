# Empirical Resource Benchmarking Report

**Project:** Resource-Efficient IoT Fingerprinting System  
**Focus:** Addressing Research Gap G1 (Resource Cost Reporting) & G2 (Edge Validation)  

---

## 1. Pipeline Phase Cost Instrumentation

| Phase / Task | Duration (s) | Peak CPU (%) | Peak RAM (MB) | Process RAM (MB) |
|--------------|--------------|--------------|---------------|------------------|
| edge_inference_benchmark | 0.00 | 0.0 | 169.5 | 169.5 |
| feature_selection | 4.70 | 50.0 | 203.3 | 222.1 |
| feature_selection | 2.04 | 50.9 | 219.8 | 223.6 |
| feature_selection | 2.59 | 41.8 | 219.9 | 202.6 |
| feature_selection | 2.42 | 35.0 | 195.3 | 223.0 |

## 2. Edge Inference Performance & Model Footprint

### Hardware Platform
- **CPUs:** 12 cores (1300.0 MHz)
- **System Memory:** 15902.06 MB
- **Platform:** win32

### Model Storage Footprint
- **Stage 1 (Binary Discriminator):** 4.67 KB
- **Stage 2 (Device Identifier):** 6.24 KB
- **Total Serialized Footprint:** **10.91 KB**

### Runtime Latency & Throughput
- **Evaluated Flows:** 20
- **Stage 1 Mean Latency:** 0.0287 ms/flow
- **Stage 2 Mean Latency:** 0.0499 ms/flow
- **End-to-End Latency:** **0.1191 ms/flow**
- **Inference Throughput:** **8396.66 flows/sec**
- **Peak CPU Utilization:** 0.0%
- **Peak Memory Usage:** 169.46 MB

---
Report generated automatically by `0006_edge_deployment.benchmark_report`.