"""
0001_data_conditioning/data_cleaner.py
──────────────────────────────────────
Phase 1 — Data Conditioning

Implements the data conditioning pipeline:
  1. Load CSV datasets
  2. Remove null-valued entries
  3. Remove duplicate records
  4. Suppress outlier/noise-contaminated observations (IQR-based)
  5. Basic type normalisation

All operations are wrapped with PhaseMonitor for resource logging.

CLI usage:
    python -m 0001_data_conditioning.data_cleaner \
        --input data/aalto/ \
        --output data/aalto_clean/ \
        [--iqr-multiplier 1.5] \
        [--verbose]
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

# Add project root to path so sibling packages resolve correctly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from .resource_monitor import PhaseMonitor
except ImportError:
    from resource_monitor import PhaseMonitor

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# ─────────────────────────────────────────────────────────────────────────────
# DataCleaner class
# ─────────────────────────────────────────────────────────────────────────────

class DataCleaner:
    """
    Applies a reproducible data conditioning pipeline to a DataFrame.

    Parameters
    ----------
    iqr_multiplier : float
        Tuning factor for IQR-based outlier filtering. Rows with any
        numeric feature outside [Q1 - k*IQR, Q3 + k*IQR] are dropped.
        Default is 1.5 (standard Tukey fence).
    label_col : str | None
        Name of the class/label column — excluded from outlier filtering.
    """

    def __init__(self, iqr_multiplier: float = 1.5, label_col: Optional[str] = None):
        self.iqr_multiplier = iqr_multiplier
        self.label_col = label_col
        self._stats: dict = {}

    # ── individual steps ──────────────────────────────────────────────────────

    def clean_nulls(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop rows that contain any null / NaN / Inf values."""
        initial = len(df)
        # Replace infinite values with NaN first
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna()
        dropped = initial - len(df)
        self._stats["nulls_dropped"] = dropped
        logger.info(f"clean_nulls: dropped {dropped} rows ({initial} → {len(df)})")
        return df.reset_index(drop=True)

    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop exact duplicate rows."""
        initial = len(df)
        df = df.drop_duplicates()
        dropped = initial - len(df)
        self._stats["duplicates_dropped"] = dropped
        logger.info(f"remove_duplicates: dropped {dropped} rows ({initial} → {len(df)})")
        return df.reset_index(drop=True)

    def filter_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        IQR-based outlier filtering on numeric columns (excl. label column).
        Rows where any feature is outside [Q1 - k*IQR, Q3 + k*IQR] are removed.
        """
        initial = len(df)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if self.label_col and self.label_col in numeric_cols:
            numeric_cols.remove(self.label_col)

        if not numeric_cols:
            logger.warning("No numeric columns found — outlier filtering skipped.")
            return df

        Q1 = df[numeric_cols].quantile(0.25)
        Q3 = df[numeric_cols].quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - self.iqr_multiplier * IQR
        upper = Q3 + self.iqr_multiplier * IQR

        mask = ~((df[numeric_cols] < lower) | (df[numeric_cols] > upper)).any(axis=1)
        df = df[mask]
        dropped = initial - len(df)
        self._stats["outliers_dropped"] = dropped
        logger.info(f"filter_outliers: dropped {dropped} rows ({initial} → {len(df)})")
        return df.reset_index(drop=True)

    def normalise_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Coerce object columns that look numeric to float64.
        Leaves string / categorical columns untouched.
        """
        for col in df.select_dtypes(include=["object"]).columns:
            if col == self.label_col:
                continue
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().sum() > 0.9 * len(df):
                df[col] = converted
        return df

    # ── full pipeline ─────────────────────────────────────────────────────────

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run the complete conditioning pipeline on a DataFrame.
        Returns the cleaned DataFrame.
        """
        df = self.normalise_dtypes(df)
        df = self.clean_nulls(df)
        df = self.remove_duplicates(df)
        df = self.filter_outliers(df)
        return df

    @property
    def stats(self) -> dict:
        """Return conditioning statistics (rows dropped per step)."""
        return self._stats


# ─────────────────────────────────────────────────────────────────────────────
# run_phase() — high-level helper used by other pipeline stages
# ─────────────────────────────────────────────────────────────────────────────

def run_phase(
    dataset_path: str | Path,
    output_path: Optional[str | Path] = None,
    label_col: Optional[str] = "device_category",
    iqr_multiplier: float = 1.5,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Full Phase 1 pipeline for a single CSV file:
      load → condition → (optionally save) → return

    Parameters
    ----------
    dataset_path : str | Path
        Path to the raw CSV.
    output_path : str | Path | None
        If provided, save the cleaned DataFrame here.
    label_col : str | None
        Name of label column (excluded from outlier filtering).
    iqr_multiplier : float
        IQR fence multiplier for outlier filtering.
    verbose : bool
        Print summary when done.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame.
    """
    dataset_path = Path(dataset_path)

    with PhaseMonitor(f"data_conditioning:{dataset_path.name}", verbose=verbose) as mon:
        logger.info(f"Loading: {dataset_path}")
        df = pd.read_csv(dataset_path, low_memory=False)
        mon.add_note("initial_rows", len(df))
        mon.add_note("initial_cols", len(df.columns))

        cleaner = DataCleaner(iqr_multiplier=iqr_multiplier, label_col=label_col)
        df_clean = cleaner.fit_transform(df)

        mon.add_note("final_rows", len(df_clean))
        mon.add_note("cleaning_stats", cleaner.stats)

        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df_clean.to_csv(output_path, index=False)
            logger.info(f"Saved cleaned data to: {output_path}")

    return df_clean


def process_directory(
    input_dir: Path,
    output_dir: Path,
    label_col: Optional[str] = "device_category",
    iqr_multiplier: float = 1.5,
    verbose: bool = True,
) -> None:
    """
    Run Phase 1 on all CSV files in input_dir and save results to output_dir.
    """
    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        logger.warning(f"No CSV files found in {input_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Processing {len(csv_files)} CSV file(s) from {input_dir} …")

    for csv_file in csv_files:
        out_file = output_dir / csv_file.name
        run_phase(
            dataset_path=csv_file,
            output_path=out_file,
            label_col=label_col,
            iqr_multiplier=iqr_multiplier,
            verbose=verbose,
        )

    logger.info("Phase 1 complete.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase 1 — Data Conditioning: clean IoT fingerprinting datasets."
    )
    p.add_argument(
        "--input", "-i",
        type=Path,
        required=True,
        help="Path to raw CSV file or directory of CSV files.",
    )
    p.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="Output CSV file (if --input is file) or directory (if --input is dir).",
    )
    p.add_argument(
        "--label-col", "-l",
        type=str,
        default="device_category",
        help="Name of the label/class column (default: device_category).",
    )
    p.add_argument(
        "--iqr-multiplier", "-k",
        type=float,
        default=1.5,
        help="IQR fence multiplier for outlier filtering (default: 1.5).",
    )
    p.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print resource usage summary.",
    )
    return p


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    if args.input.is_dir():
        out_dir = args.output or args.input.parent / (args.input.name + "_clean")
        process_directory(
            input_dir=args.input,
            output_dir=out_dir,
            label_col=args.label_col,
            iqr_multiplier=args.iqr_multiplier,
            verbose=args.verbose,
        )
    elif args.input.is_file():
        out_file = args.output or args.input.parent / (args.input.stem + "_clean.csv")
        run_phase(
            dataset_path=args.input,
            output_path=out_file,
            label_col=args.label_col,
            iqr_multiplier=args.iqr_multiplier,
            verbose=args.verbose,
        )
    else:
        logger.error(f"Input path does not exist: {args.input}")
        sys.exit(1)


if __name__ == "__main__":
    main()
