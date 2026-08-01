"""
0004_classification/stage2_multiclass.py
─────────────────────────────────────────
Phase 4 — Stage 2: Multi-Class Device-Type Classifier

Resolves IoT flows (passed through Stage 1) to a specific device class.
This is the fine-grained identification stage.

Trained on:
  - Aalto dataset (31 devices, 27 types) — main benchmark
  - UNSW dataset's IoT flows (22 IoT devices) — transferred from Stage 1 filter

Classifier choices (same 6 as IoTDevIDv2 algorithm selection phase):
  - Decision Tree (default — best accuracy/latency tradeoff for edge hardware)
  - Random Forest
  - Gradient Boosting
  - k-Nearest Neighbours
  - Support Vector Machine
  - Naive Bayes

Usage (API):
    clf = DeviceTypeClassifier(classifier='dt')
    clf.fit(X_train, y_train)
    device_types = clf.predict(X_test)
    metrics = clf.evaluate(X_test, y_test)
    clf.save("models/stage2_multiclass.pkl")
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
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import importlib
PhaseMonitor = importlib.import_module("0001_data_conditioning.resource_monitor").PhaseMonitor

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

MODELS_DIR = Path("models")
OUTPUTS_DIR = Path("outputs") / "evaluation"

CLASSIFIERS = {
    "dt":  lambda: DecisionTreeClassifier(max_depth=None, random_state=42),
    "rf":  lambda: RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "gb":  lambda: GradientBoostingClassifier(n_estimators=100, random_state=42),
    "knn": lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    "svm": lambda: SVC(kernel="rbf", probability=True, random_state=42),
    "nb":  lambda: GaussianNB(),
}


class DeviceTypeClassifier:
    """
    Stage 2 multi-class device-type classifier.

    Parameters
    ----------
    classifier : str
        Classifier key: 'dt', 'rf', 'gb', 'knn', 'svm', 'nb'.
    n_cv_folds : int
        Stratified CV folds.
    random_state : int
        Reproducibility seed.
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
        self._label_encoder = LabelEncoder()
        self._feature_names: List[str] = []
        self._classes: List[str] = []
        self._fitted = False

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "DeviceTypeClassifier":
        """Train on the full labeled dataset."""
        self._feature_names = X.columns.tolist()
        X_arr = self._prepare_X(X)
        y_enc = self._label_encoder.fit_transform(y.astype(str))
        self._classes = list(self._label_encoder.classes_)
        self.model.fit(X_arr, y_enc)
        self._fitted = True
        logger.info(
            f"Stage 2 ({self.classifier_key}) trained on {len(X)} samples, "
            f"{len(self._classes)} device classes."
        )
        return self

    def cross_validate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Stratified k-fold cross-validation."""
        X_arr = self._prepare_X(X)
        y_enc = LabelEncoder().fit_transform(y.astype(str))
        cv = StratifiedKFold(n_splits=self.n_cv_folds, shuffle=True, random_state=self.random_state)
        scores = cross_validate(
            self.model, X_arr, y_enc,
            cv=cv,
            scoring=["accuracy", "f1_weighted", "precision_weighted", "recall_weighted"],
            n_jobs=-1,
        )
        return {
            "accuracy_mean":    float(np.mean(scores["test_accuracy"])),
            "accuracy_std":     float(np.std(scores["test_accuracy"])),
            "f1_mean":          float(np.mean(scores["test_f1_weighted"])),
            "f1_std":           float(np.std(scores["test_f1_weighted"])),
            "precision_mean":   float(np.mean(scores["test_precision_weighted"])),
            "recall_mean":      float(np.mean(scores["test_recall_weighted"])),
        }

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict device class labels (as strings)."""
        self._check_fitted()
        y_enc = self.model.predict(self._prepare_X(X))
        return self._label_encoder.inverse_transform(y_enc)

    def predict_proba(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict class probabilities.
        Returns (class_labels, probabilities array of shape [n_samples, n_classes]).
        """
        self._check_fitted()
        if not hasattr(self.model, "predict_proba"):
            raise AttributeError("This classifier does not support predict_proba.")
        proba = self.model.predict_proba(self._prepare_X(X))
        return np.array(self._classes), proba

    def predict_with_confidence(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (predicted_classes, confidence_scores).
        Confidence = max class probability (or 1.0 if proba unavailable).
        """
        self._check_fitted()
        labels = self.predict(X)
        try:
            _, proba = self.predict_proba(X)
            confidence = np.max(proba, axis=1)
        except AttributeError:
            confidence = np.ones(len(X))
        return labels, confidence

    def predict_with_latency(self, X: pd.DataFrame) -> Tuple[np.ndarray, float]:
        """Predict and measure mean per-flow latency (ms)."""
        self._check_fitted()
        start = time.perf_counter()
        preds = self.predict(X)
        elapsed_ms = (time.perf_counter() - start) * 1000
        return preds, elapsed_ms / max(len(X), 1)

    # ── Evaluation ────────────────────────────────────────────────────────────

    def evaluate(
        self, X_test: pd.DataFrame, y_test: pd.Series, verbose: bool = True
    ) -> Dict:
        """Compute metrics on a held-out test set."""
        self._check_fitted()
        preds, latency_ms = self.predict_with_latency(X_test)
        y_arr = y_test.astype(str).values

        metrics = {
            "classifier":       self.classifier_key,
            "n_test_samples":   len(y_arr),
            "n_classes":        len(self._classes),
            "accuracy":         float(accuracy_score(y_arr, preds)),
            "f1_weighted":      float(f1_score(y_arr, preds, average="weighted", zero_division=0)),
            "precision_weighted": float(precision_score(y_arr, preds, average="weighted", zero_division=0)),
            "recall_weighted":  float(recall_score(y_arr, preds, average="weighted", zero_division=0)),
            "mean_latency_ms":  round(latency_ms, 4),
        }

        if verbose:
            print(f"\n{'-'*55}")
            print(f"Stage 2 Evaluation ({self.classifier_key.upper()})")
            print(f"  Accuracy  : {metrics['accuracy']:.4f}")
            print(f"  F1 Score  : {metrics['f1_weighted']:.4f}")
            print(f"  Precision : {metrics['precision_weighted']:.4f}")
            print(f"  Recall    : {metrics['recall_weighted']:.4f}")
            print(f"  Latency   : {metrics['mean_latency_ms']:.4f} ms/flow")
            print(f"  Classes   : {metrics['n_classes']}")
            print(f"{'-'*55}")
            print(classification_report(y_arr, preds, zero_division=0))

        return metrics

    # ── Serialisation ─────────────────────────────────────────────────────────

    def save(self, path: Path | str = "models/stage2_multiclass.pkl") -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "classifier_key": self.classifier_key,
            "feature_names": self._feature_names,
            "label_encoder": self._label_encoder,
            "classes": self._classes,
        }
        joblib.dump(payload, path)
        size_kb = path.stat().st_size / 1024
        logger.info(f"Stage 2 model saved to {path} ({size_kb:.1f} KB)")

    @classmethod
    def load(cls, path: Path | str = "models/stage2_multiclass.pkl") -> "DeviceTypeClassifier":
        payload = joblib.load(path)
        obj = cls(classifier=payload["classifier_key"])
        obj.model = payload["model"]
        obj._feature_names = payload["feature_names"]
        obj._label_encoder = payload["label_encoder"]
        obj._classes = payload["classes"]
        obj._fitted = True
        logger.info(f"Stage 2 model loaded from {path}")
        return obj

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _prepare_X(self, X: pd.DataFrame) -> np.ndarray:
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
        if self._feature_names:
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
        description="Stage 2: Train device-type multi-class classifier."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--label", type=str, default="device_category")
    parser.add_argument("--classifier", type=str, default="dt",
                        choices=list(CLASSIFIERS))
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--output", type=Path, default=MODELS_DIR / "stage2_multiclass.pkl")
    args = parser.parse_args()

    df = pd.read_csv(args.data, low_memory=False)
    meta_cols = [c for c in df.columns if c.startswith("_")]
    X = df.drop(columns=[args.label] + meta_cols)
    y = df[args.label]

    clf = DeviceTypeClassifier(classifier=args.classifier, n_cv_folds=args.cv_folds)

    with PhaseMonitor("stage2_training", verbose=True) as mon:
        cv_scores = clf.cross_validate(X, y)
        mon.add_note("cv_scores", cv_scores)
        clf.fit(X, y)

    logger.info(f"CV Results: {cv_scores}")
    clf.save(args.output)


if __name__ == "__main__":
    main()
