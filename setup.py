"""
setup.py — Resource-Efficient IoT Fingerprinting System
VTU Major Project BIC685 | Bangalore Institute of Technology 2025-26
"""

from setuptools import setup, find_packages

setup(
    name="iot-fingerprinting",
    version="1.0.0",
    description="Resource-Efficient IoT Device Fingerprinting System for Edge Deployment",
    author="BIT CSE-IoT&CS",
    python_requires=">=3.8",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.23.0",
        "pandas>=1.5.0",
        "scikit-learn>=1.1.0",
        "xverse>=0.1.8",
        "scapy>=2.5.0",
        "matplotlib>=3.6.0",
        "seaborn>=0.12.0",
        "psutil>=5.9.0",
        "joblib>=1.2.0",
        "tqdm>=4.64.0",
    ],
    entry_points={
        "console_scripts": [
            "iot-train=0004_classification.model_trainer:main",
            "iot-edge=0006_edge_deployment.edge_runtime:main",
            "iot-benchmark=0006_edge_deployment.resource_benchmarker:main",
        ]
    },
)
