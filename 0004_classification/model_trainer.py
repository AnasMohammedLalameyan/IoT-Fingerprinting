"""
0004_classification/model_trainer.py
──────────────────────────────────────
End-to-End Model Training Orchestrator

Runs the complete training pipeline:
  1. Load Aalto and/or UNSW cleaned CSVs
  2. Run feature selection (Phase 3)
  3. Train Stage 1 binary classifier (on UNSW with is_iot label)
  4. Train Stage 2 multi-class classifier (on Aalto + UNSW IoT flows)
  5. Save both models to models/
  6. Save evaluation results to outputs/evaluation/

Usage:
    python -m 0004_classification.model_trainer \
        [--aalto-data data/aalto_clean/combined.csv] \
        [--unsw-data  data/unsw_clean/combined.csv] \
        [--classifier dt] \
        [--top-n-features 20] \
        [--cv-folds 5]
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import importlib
PhaseMonitor = importlib.import_module("0001_data_conditioning.resource_monitor").PhaseMonitor
feature_selector_mod = importlib.import_module("0003_feature_selection.feature_selector")
FeatureSelector, select_features = feature_selector_mod.FeatureSelector, feature_selector_mod.select_features
BinaryIoTClassifier = importlib.import_module("0004_classification.stage1_binary").BinaryIoTClassifier
DeviceTypeClassifier = importlib.import_module("0004_classification.stage2_multiclass").DeviceTypeClassifier

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

MODELS_DIR = Path("models")
OUTPUTS_DIR = Path("outputs") / "evaluation"
FEATURE_SEL_DIR = Path("outputs") / "feature_selection"


# ─────────────────────────────────────────────────────────────────────────────
# Data loading helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_csv_or_dir(path: Path, label_col: str) -> Optional[pd.DataFrame]:
    """Load a single CSV or concatenate all CSVs in a directory."""
    if not path.exists():
        logger.warning(f"Path not found: {path}")
        return None

    if path.is_file():
        df = pd.read_csv(path, low_memory=False)
        logger.info(f"Loaded {len(df)} rows from {path}")
        return df

    if path.is_dir():
        frames = []
        for csv_file in sorted(path.glob("*.csv")):
            try:
                frame = pd.read_csv(csv_file, low_memory=False)
                if label_col not in frame.columns:
                    frame[label_col] = csv_file.stem
                frames.append(frame)
            except Exception as e:
                logger.warning(f"Failed to load {csv_file}: {e}")
        if frames:
            df = pd.concat(frames, ignore_index=True)
            logger.info(f"Loaded {len(df)} rows from {len(frames)} files in {path}")
            return df

    return None


def _drop_meta_cols(df: pd.DataFrame) -> pd.DataFrame:
    meta_cols = [c for c in df.columns if c.startswith("_")]
    return df.drop(columns=meta_cols, errors="ignore")


# ─────────────────────────────────────────────────────────────────────────────
# ModelTrainer
# ─────────────────────────────────────────────────────────────────────────────

class ModelTrainer:
    """
    Orchestrates the full two-stage model training pipeline.

    Parameters
    ----------
    classifier : str
        Classifier type ('dt', 'rf', 'gb', 'knn', 'svm', 'nb').
    top_n_features : int
        Number of features to select in Phase 3.
    cv_folds : int
        Stratified CV folds.
    test_size : float
        Fraction of data held out for final evaluation.
    random_state : int
        Reproducibility seed.
    """

    def __init__(
        self,
        classifier: str = "dt",
        top_n_features: int = 20,
        cv_folds: int = 5,
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        self.classifier = classifier
        self.top_n_features = top_n_features
        self.cv_folds = cv_folds
        self.test_size = test_size
        self.random_state = random_state
        self.results: dict = {}

    def train(
        self,
        aalto_data_path: Optional[Path] = None,
        unsw_data_path:  Optional[Path] = None,
        stage1_model_path: Path = MODELS_DIR / "stage1_binary.pkl",
        stage2_model_path: Path = MODELS_DIR / "stage2_multiclass.pkl",
    ) -> dict:
        """
        Full training run.  At least one of aalto_data_path or
        unsw_data_path must be provided.

        Returns
        -------
        dict with evaluation results for both stages.
        """
        # ── Load datasets ─────────────────────────────────────────────────────
        logger.info("=" * 60)
        logger.info("LOADING DATASETS")
        logger.info("=" * 60)

        unsw_df = None
        aalto_df = None

        if unsw_data_path:
            unsw_df = _load_csv_or_dir(unsw_data_path, "device_category")
        if aalto_data_path:
            aalto_df = _load_csv_or_dir(aalto_data_path, "device_category")

        if unsw_df is None and aalto_df is None:
            raise ValueError("No data found. Provide --aalto-data and/or --unsw-data.")

        # ── Stage 1 training (UNSW, binary label) ────────────────────────────
        logger.info("\n" + "=" * 60)
        logger.info("STAGE 1: BINARY IoT/non-IoT CLASSIFIER (UNSW dataset)")
        logger.info("=" * 60)

        if unsw_df is not None and "is_iot" in unsw_df.columns:
            s1_df = _drop_meta_cols(unsw_df).copy()
            X_s1 = s1_df.drop(columns=["device_category", "is_iot"], errors="ignore")
            y_s1 = s1_df["is_iot"]

            # Feature selection for Stage 1
            logger.info("Running feature selection for Stage 1 …")
            with PhaseMonitor("feature_selection_stage1"):
                selector_s1 = FeatureSelector(
                    top_n=self.top_n_features,
                    random_state=self.random_state,
                )
                X_s1_sel = selector_s1.fit_transform(X_s1, y_s1)
                selector_s1.save_results(FEATURE_SEL_DIR / "stage1")

            self.results["stage1_selected_features"] = selector_s1.selected_features

            # Train/test split
            X_train_s1, X_test_s1, y_train_s1, y_test_s1 = train_test_split(
                X_s1_sel, y_s1,
                test_size=self.test_size,
                stratify=y_s1,
                random_state=self.random_state,
            )

            s1_clf = BinaryIoTClassifier(
                classifier=self.classifier, n_cv_folds=self.cv_folds
            )
            with PhaseMonitor("stage1_training"):
                cv_s1 = s1_clf.cross_validate(X_train_s1, y_train_s1)
                s1_clf.fit(X_train_s1, y_train_s1)

            eval_s1 = s1_clf.evaluate(X_test_s1, y_test_s1, verbose=True)
            eval_s1["cv_scores"] = cv_s1
            self.results["stage1"] = eval_s1
            s1_clf.save(stage1_model_path)
        else:
            logger.warning(
                "UNSW data with 'is_iot' column not found — Stage 1 training skipped.\n"
                "Run pcap_to_csv_unsw.py first to generate the binary label."
            )

        # ── Stage 2 training (Aalto + UNSW IoT flows) ────────────────────────
        logger.info("\n" + "=" * 60)
        logger.info("STAGE 2: DEVICE-TYPE CLASSIFIER (Aalto + UNSW IoT)")
        logger.info("=" * 60)

        frames_s2 = []
        if aalto_df is not None:
            aalto_clean = _drop_meta_cols(aalto_df)
            frames_s2.append(aalto_clean)

        if unsw_df is not None:
            unsw_iot = _drop_meta_cols(unsw_df)
            if "is_iot" in unsw_iot.columns:
                unsw_iot = unsw_iot[unsw_iot["is_iot"] == 1].drop(columns=["is_iot"], errors="ignore")
            frames_s2.append(unsw_iot)

        if not frames_s2:
            logger.error("No data available for Stage 2 training.")
        else:
            s2_df = pd.concat(frames_s2, ignore_index=True)
            X_s2 = s2_df.drop(columns=["device_category"], errors="ignore")
            y_s2 = s2_df["device_category"]

            # Feature selection for Stage 2
            logger.info("Running feature selection for Stage 2 …")
            with PhaseMonitor("feature_selection_stage2"):
                selector_s2 = FeatureSelector(
                    top_n=self.top_n_features,
                    random_state=self.random_state,
                )
                X_s2_sel = selector_s2.fit_transform(X_s2, y_s2)
                selector_s2.save_results(FEATURE_SEL_DIR / "stage2")

            self.results["stage2_selected_features"] = selector_s2.selected_features

            # Train/test split
            X_train_s2, X_test_s2, y_train_s2, y_test_s2 = train_test_split(
                X_s2_sel, y_s2,
                test_size=self.test_size,
                stratify=y_s2,
                random_state=self.random_state,
            )

            s2_clf = DeviceTypeClassifier(
                classifier=self.classifier, n_cv_folds=self.cv_folds
            )
            with PhaseMonitor("stage2_training"):
                cv_s2 = s2_clf.cross_validate(X_train_s2, y_train_s2)
                s2_clf.fit(X_train_s2, y_train_s2)

            eval_s2 = s2_clf.evaluate(X_test_s2, y_test_s2, verbose=True)
            eval_s2["cv_scores"] = cv_s2
            self.results["stage2"] = eval_s2
            s2_clf.save(stage2_model_path)

        # ── Save results ──────────────────────────────────────────────────────
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        results_path = OUTPUTS_DIR / "training_results.json"
        with open(results_path, "w") as f:
            json.dump(self.results, f, indent=2, default=str)
        logger.info(f"\nTraining complete. Results saved to {results_path}")

        return self.results


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end model training: feature selection + two-stage classifier."
    )
    parser.add_argument("--aalto-data", type=Path, default=Path("data/aalto_clean"),
                        help="Aalto cleaned CSV or directory.")
    parser.add_argument("--unsw-data",  type=Path, default=Path("data/unsw_clean"),
                        help="UNSW cleaned CSV or directory (must have 'is_iot' column).")
    parser.add_argument("--classifier", type=str, default="dt",
                        choices=["dt", "rf", "gb", "knn", "svm", "nb"])
    parser.add_argument("--top-n-features", type=int, default=20)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    trainer = ModelTrainer(
        classifier=args.classifier,
        top_n_features=args.top_n_features,
        cv_folds=args.cv_folds,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    trainer.train(
        aalto_data_path=args.aalto_data,
        unsw_data_path=args.unsw_data,
    )


if __name__ == "__main__":
    main()
