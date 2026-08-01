"""
0004_classification/stage1_binary.py
──────────────────────────────────────
Phase 4 — Stage 1: Binary IoT vs. non-IoT Classifier

Trains a binary classifier on the UNSW dataset (22 IoT + 8 non-IoT
devices) to distinguish IoT traffic from general network traffic.

This is the gating stage of the two-stage pipeline:
  - Flows labelled as NON-IoT are filtered out immediately
  - Only flows labelled as IoT proceed to Stage 2 (device-type classifier)

Design:
  - Default classifier: Decision Tree (best accuracy/latency tradeoff
    on edge hardware, matches IoTDevIDv2 baseline)
  - Evaluated alternatives: Random Forest, Gradient Boosting, kNN, SVM,
    Naive Bayes (same set as IoTDevIDv2 algorithm-selection phase)
  - Evaluation: stratified 5-fold cross-validation
  - Serialisation: joblib pickle to models/stage1_binary.pkl

Usage (API):
    clf = BinaryIoTClassifier(classifier='dt')
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    metrics = clf.evaluate(X_test, y_test)
    clf.save("models/stage1_binary.pkl")

Usage (CLI):
    python -m 0004_classification.stage1_binary \
        --data data/unsw_clean/features.csv \
        --label is_iot \
        --classifier dt \
        --output models/stage1_binary.pkl
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_graphviz

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import importlib
PhaseMonitor = importlib.import_module("0001_data_conditioning.resource_monitor").PhaseMonitor

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

MODELS_DIR = Path("models")
OUTPUTS_DIR = Path("outputs") / "evaluation"

# Classifier registry
CLASSIFIERS = {
    "dt":  lambda: DecisionTreeClassifier(max_depth=None, random_state=42),
    "rf":  lambda: RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "gb":  lambda: GradientBoostingClassifier(n_estimators=100, random_state=42),
    "knn": lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    "svm": lambda: SVC(kernel="rbf", probability=True, random_state=42),
    "nb":  lambda: GaussianNB(),
}


class BinaryIoTClassifier:
    """
    Stage 1 binary classifier: IoT (1) vs. non-IoT (0).

    Parameters
    ----------
    classifier : str
        Classifier key: 'dt', 'rf', 'gb', 'knn', 'svm', 'nb'.
    n_cv_folds : int
        Number of stratified cross-validation folds.
    random_state : int
        Seed for reproducibility.
    """

    def __init__(
        self,
        classifier: str = "dt",
        n_cv_folds: int = 5,
        random_state: int = 42,
    ):
        if classifier not in CLASSIFIERS:
            raise ValueError(f"Unknown classifier '{classifier}'. Choose from: {list(CLASSIFIERS)}")
        self.classifier_key = classifier
        self.n_cv_folds = n_cv_folds
        self.random_state = random_state
        self.model = CLASSIFIERS[classifier]()
        self._feature_names: List[str] = []
        self._fitted = False

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BinaryIoTClassifier":
        """Train on the full dataset."""
        self._feature_names = X.columns.tolist()
        X_arr = self._prepare_X(X)
        y_arr = y.values.astype(int)
        self.model.fit(X_arr, y_arr)
        self._fitted = True
        logger.info(f"Stage 1 ({self.classifier_key}) trained on {len(X)} samples.")
        return self

    def cross_validate(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Dict[str, float]:
        """
        Stratified k-fold cross-validation.
        Returns mean ± std of accuracy, F1, precision, recall.
        """
        X_arr = self._prepare_X(X)
        y_arr = y.values.astype(int)
        cv = StratifiedKFold(n_splits=self.n_cv_folds, shuffle=True, random_state=self.random_state)
        scores = cross_validate(
            self.model, X_arr, y_arr,
            cv=cv,
            scoring=["accuracy", "f1_weighted", "precision_weighted", "recall_weighted"],
            n_jobs=-1,
        )
        result = {
            "accuracy_mean":   float(np.mean(scores["test_accuracy"])),
            "accuracy_std":    float(np.std(scores["test_accuracy"])),
            "f1_mean":         float(np.mean(scores["test_f1_weighted"])),
            "f1_std":          float(np.std(scores["test_f1_weighted"])),
            "precision_mean":  float(np.mean(scores["test_precision_weighted"])),
            "recall_mean":     float(np.mean(scores["test_recall_weighted"])),
        }
        return result

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict binary IoT label for each flow."""
        self._check_fitted()
        return self.model.predict(self._prepare_X(X))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities (IoT probability at index 1)."""
        self._check_fitted()
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(self._prepare_X(X))
        # SVC with probability=True supports this, but fall back gracefully
        raise AttributeError(f"Classifier '{self.classifier_key}' does not support predict_proba.")

    def predict_with_latency(self, X: pd.DataFrame) -> Tuple[np.ndarray, float]:
        """
        Predict and measure per-flow inference latency.

        Returns
        -------
        (predictions, mean_latency_ms)
        """
        self._check_fitted()
        X_arr = self._prepare_X(X)
        start = time.perf_counter()
        preds = self.model.predict(X_arr)
        elapsed_ms = (time.perf_counter() - start) * 1000
        mean_latency_ms = elapsed_ms / max(len(X), 1)
        return preds, mean_latency_ms

    # ── Evaluation ────────────────────────────────────────────────────────────

    def evaluate(
        self, X_test: pd.DataFrame, y_test: pd.Series, verbose: bool = True
    ) -> Dict:
        """Compute accuracy, F1, precision, recall on a held-out test set."""
        self._check_fitted()
        preds, latency_ms = self.predict_with_latency(X_test)
        y_arr = y_test.values.astype(int)
        metrics = {
            "classifier":       self.classifier_key,
            "n_test_samples":   len(y_arr),
            "accuracy":         float(accuracy_score(y_arr, preds)),
            "f1_weighted":      float(f1_score(y_arr, preds, average="weighted", zero_division=0)),
            "precision_weighted": float(precision_score(y_arr, preds, average="weighted", zero_division=0)),
            "recall_weighted":  float(recall_score(y_arr, preds, average="weighted", zero_division=0)),
            "mean_latency_ms":  round(latency_ms, 4),
            "confusion_matrix": confusion_matrix(y_arr, preds).tolist(),
        }
        if verbose:
            print(f"\n{'-'*50}")
            print(f"Stage 1 Evaluation ({self.classifier_key.upper()})")
            print(f"  Accuracy  : {metrics['accuracy']:.4f}")
            print(f"  F1 Score  : {metrics['f1_weighted']:.4f}")
            print(f"  Precision : {metrics['precision_weighted']:.4f}")
            print(f"  Recall    : {metrics['recall_weighted']:.4f}")
            print(f"  Latency   : {metrics['mean_latency_ms']:.4f} ms/flow")
            print(f"{'-'*50}")
            print(classification_report(y_arr, preds, target_names=["non-IoT", "IoT"], zero_division=0))
        return metrics

    # ── Serialisation ─────────────────────────────────────────────────────────

    def save(self, path: Path | str = "models/stage1_binary.pkl") -> None:
        """Serialize model and metadata to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "classifier_key": self.classifier_key,
            "feature_names": self._feature_names,
        }
        joblib.dump(payload, path)
        size_kb = path.stat().st_size / 1024
        logger.info(f"Stage 1 model saved to {path} ({size_kb:.1f} KB)")

    @classmethod
    def load(cls, path: Path | str = "models/stage1_binary.pkl") -> "BinaryIoTClassifier":
        """Load a previously saved model."""
        payload = joblib.load(path)
        obj = cls(classifier=payload["classifier_key"])
        obj.model = payload["model"]
        obj._feature_names = payload["feature_names"]
        obj._fitted = True
        logger.info(f"Stage 1 model loaded from {path}")
        return obj

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _prepare_X(self, X: pd.DataFrame) -> np.ndarray:
        """Align columns to training features and fill missing with 0."""
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
        if self._feature_names:
            # Add missing cols as zeros, drop extra cols
            for col in self._feature_names:
                if col not in X.columns:
                    X[col] = 0.0
            X = X[self._feature_names]
        return X.select_dtypes(include=[np.number]).values.astype(float)

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() or load() first.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 1: Train binary IoT/non-IoT classifier on UNSW data."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--label", type=str, default="is_iot")
    parser.add_argument("--classifier", type=str, default="dt",
                        choices=list(CLASSIFIERS))
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--output", type=Path, default=MODELS_DIR / "stage1_binary.pkl")
    args = parser.parse_args()

    df = pd.read_csv(args.data, low_memory=False)
    if args.label not in df.columns:
        logger.error(f"Label column '{args.label}' not in data.")
        sys.exit(1)

    # Drop metadata columns
    meta_cols = [c for c in df.columns if c.startswith("_")]
    X = df.drop(columns=[args.label] + meta_cols)
    y = df[args.label]

    clf = BinaryIoTClassifier(classifier=args.classifier, n_cv_folds=args.cv_folds)

    with PhaseMonitor("stage1_training", verbose=True) as mon:
        cv_scores = clf.cross_validate(X, y)
        mon.add_note("cv_scores", cv_scores)
        clf.fit(X, y)

    logger.info(f"CV Results: {cv_scores}")
    clf.save(args.output)


if __name__ == "__main__":
    main()
