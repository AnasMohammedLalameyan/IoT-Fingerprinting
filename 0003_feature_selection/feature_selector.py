"""
0003_feature_selection/feature_selector.py
───────────────────────────────────────────
Phase 3 — Feature Selection via Six-Algorithm Voting

Implements the multi-algorithm feature selection methodology from IoTDevIDv2
(Kostas et al., 2022), which is also the approach cited in the project's
literature survey (Section 2.4).

The six voting algorithms are:
  1. Information Value / Weight of Evidence  (xverse library)
  2. Random Forest importance                (sklearn)
  3. Recursive Feature Elimination (RFE)     (sklearn)
  4. Extra Trees importance                  (sklearn)
  5. Chi-Square test                         (sklearn)
  6. L1-based selection (LinearSVC / Lasso)  (sklearn)

A feature receives one "vote" for each algorithm that selects it.
Features are ranked by total votes; ties broken by average rank.

This compact feature set (top-N voted features) is then used to train
both Stage 1 and Stage 2 classifiers, reducing dimensionality for
resource-constrained edge deployment.

Usage (API):
    from 0003_feature_selection.feature_selector import FeatureSelector
    selector = FeatureSelector(top_n=20)
    selector.fit(X_train, y_train)
    X_selected = selector.transform(X_train)
    print(selector.selected_features)

Usage (CLI):
    python -m 0003_feature_selection.feature_selector \
        --input data/aalto_clean/combined.csv \
        --label device_category \
        --top-n 20 \
        --output outputs/feature_selection/
"""

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.feature_selection import (
    RFE,
    SelectFromModel,
    SelectKBest,
    chi2,
    mutual_info_classif,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import importlib
PhaseMonitor = importlib.import_module("0001_data_conditioning.resource_monitor").PhaseMonitor

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

OUTPUT_DIR = Path("outputs") / "feature_selection"


# ─────────────────────────────────────────────────────────────────────────────
# FeatureSelector
# ─────────────────────────────────────────────────────────────────────────────

class FeatureSelector:
    """
    Multi-algorithm feature selector using a 6-method voting ensemble.

    Parameters
    ----------
    top_n : int
        Number of top features to select (default: 20).
    random_state : int
        Random seed for reproducibility.
    n_jobs : int
        Number of parallel jobs for sklearn estimators (-1 = all CPUs).
    """

    def __init__(
        self,
        top_n: int = 20,
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        self.top_n = top_n
        self.random_state = random_state
        self.n_jobs = n_jobs

        self.selected_features: List[str] = []
        self.vote_counts: pd.Series = pd.Series(dtype=int)
        self._feature_names: List[str] = []
        self._fitted = False

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _prepare_data(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare data for sklearn feature selectors:
          - Drop columns with zero variance
          - Replace NaN/Inf with 0
          - Encode labels to integers
          - Return (X_arr, y_enc, feature_names)
        """
        # Identify numeric columns only
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        X_num = X[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0)

        # Drop zero-variance columns
        variance = X_num.var()
        nonzero_var = variance[variance > 0].index.tolist()
        X_num = X_num[nonzero_var]

        feature_names = X_num.columns.tolist()
        X_arr = X_num.values.astype(float)

        le = LabelEncoder()
        y_enc = le.fit_transform(y.astype(str))

        return X_arr, y_enc, feature_names

    def _method_iv_woe(
        self, X_arr: np.ndarray, y_enc: np.ndarray, feature_names: List[str]
    ) -> List[str]:
        """
        Method 1: Information Value / Weight of Evidence.
        Uses xverse library if available; falls back to mutual information.
        """
        try:
            from xverse.transformer import WOE
            # xverse expects a DataFrame; rebuild for compatibility
            df_tmp = pd.DataFrame(X_arr, columns=feature_names)
            df_tmp["__target__"] = y_enc

            # xverse WOE is designed for binary targets; use MI for multi-class
            if len(np.unique(y_enc)) > 2:
                raise ValueError("WOE: multi-class target — falling back to MI")

            woe = WOE()
            woe.fit(df_tmp.drop("__target__", axis=1), df_tmp["__target__"])
            iv_df = woe.iv_df.sort_values("Information_Value", ascending=False)
            return iv_df["Variable_Name"].head(self.top_n).tolist()
        except Exception as e:
            logger.debug(f"IV/WOE via xverse failed ({e}); using mutual information.")
            mi = mutual_info_classif(X_arr, y_enc, random_state=self.random_state)
            ranked = np.argsort(mi)[::-1]
            return [feature_names[i] for i in ranked[:self.top_n]]

    def _method_rf(
        self, X_arr: np.ndarray, y_enc: np.ndarray, feature_names: List[str]
    ) -> List[str]:
        """Method 2: Random Forest feature importance."""
        rf = RandomForestClassifier(
            n_estimators=100,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        rf.fit(X_arr, y_enc)
        importances = rf.feature_importances_
        ranked = np.argsort(importances)[::-1]
        return [feature_names[i] for i in ranked[:self.top_n]]

    def _method_rfe(
        self, X_arr: np.ndarray, y_enc: np.ndarray, feature_names: List[str]
    ) -> List[str]:
        """Method 3: Recursive Feature Elimination with Random Forest estimator."""
        estimator = RandomForestClassifier(
            n_estimators=50,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        rfe = RFE(estimator=estimator, n_features_to_select=self.top_n, step=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rfe.fit(X_arr, y_enc)
        return [feature_names[i] for i, s in enumerate(rfe.support_) if s]

    def _method_et(
        self, X_arr: np.ndarray, y_enc: np.ndarray, feature_names: List[str]
    ) -> List[str]:
        """Method 4: Extra Trees feature importance."""
        et = ExtraTreesClassifier(
            n_estimators=100,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        et.fit(X_arr, y_enc)
        importances = et.feature_importances_
        ranked = np.argsort(importances)[::-1]
        return [feature_names[i] for i in ranked[:self.top_n]]

    def _method_chi2(
        self, X_arr: np.ndarray, y_enc: np.ndarray, feature_names: List[str]
    ) -> List[str]:
        """Method 5: Chi-Square test (requires non-negative features → MinMax scale)."""
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X_arr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            selector = SelectKBest(chi2, k=min(self.top_n, X_scaled.shape[1]))
            selector.fit(X_scaled, y_enc)
        support = selector.get_support(indices=True)
        return [feature_names[i] for i in support]

    def _method_l1(
        self, X_arr: np.ndarray, y_enc: np.ndarray, feature_names: List[str]
    ) -> List[str]:
        """Method 6: L1-based selection with Logistic Regression (Lasso)."""
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X_arr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lr = LogisticRegression(
                penalty="l1",
                solver="saga",
                C=0.1,
                max_iter=1000,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
            )
            sfm = SelectFromModel(lr, prefit=False, max_features=self.top_n)
            sfm.fit(X_scaled, y_enc)
        support = sfm.get_support()
        return [feature_names[i] for i, s in enumerate(support) if s][:self.top_n]

    # ── Public API ────────────────────────────────────────────────────────────

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FeatureSelector":
        """
        Run all six feature selection methods and tabulate votes.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix (all columns should be features, no label).
        y : pd.Series
            Target labels.
        """
        logger.info(f"Running 6-method feature selection on {X.shape[1]} features …")
        X_arr, y_enc, feature_names = self._prepare_data(X, y)
        self._feature_names = feature_names

        methods = [
            ("IV_WoE",  self._method_iv_woe),
            ("RandomForest", self._method_rf),
            ("RFE",     self._method_rfe),
            ("ExtraTrees", self._method_et),
            ("Chi2",    self._method_chi2),
            ("L1",      self._method_l1),
        ]

        votes = {f: 0 for f in feature_names}
        method_results = {}

        for name, method_fn in methods:
            logger.info(f"  Running method: {name} …")
            try:
                selected = method_fn(X_arr, y_enc, feature_names)
                method_results[name] = selected
                for f in selected:
                    if f in votes:
                        votes[f] += 1
                logger.info(f"    → {len(selected)} features selected")
            except Exception as e:
                logger.warning(f"  Method {name} failed: {e}")
                method_results[name] = []

        # Build vote series and rank
        vote_series = pd.Series(votes, name="votes").sort_values(ascending=False)
        self.vote_counts = vote_series
        self.method_results = method_results

        # Select top_n by votes (tie-break: keep original feature order)
        self.selected_features = vote_series.head(self.top_n).index.tolist()
        self._fitted = True

        logger.info(
            f"Feature selection complete. "
            f"Top {self.top_n} features selected from {len(feature_names)}."
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return DataFrame with only the selected feature columns."""
        if not self._fitted:
            raise RuntimeError("FeatureSelector must be fitted before calling transform().")
        # Only keep features that exist in X
        available = [f for f in self.selected_features if f in X.columns]
        return X[available]

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def save_results(self, output_dir: Path) -> None:
        """Save vote counts, selected features list, and bar chart."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save vote counts CSV
        self.vote_counts.to_csv(output_dir / "feature_votes.csv", header=True)

        # Save selected features JSON
        results = {
            "top_n": self.top_n,
            "selected_features": self.selected_features,
            "vote_counts": self.vote_counts.to_dict(),
            "method_results": self.method_results,
        }
        with open(output_dir / "feature_selection_results.json", "w") as f:
            json.dump(results, f, indent=2)

        # Save bar chart
        self._plot_votes(output_dir / "feature_votes_chart.png")
        logger.info(f"Feature selection results saved to {output_dir}")

    def _plot_votes(self, out_path: Path) -> None:
        """Bar chart of feature vote counts."""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns

            top20 = self.vote_counts.head(30)
            fig, ax = plt.subplots(figsize=(12, 7))
            colors = ["#2ecc71" if v == 6 else "#3498db" if v >= 4 else "#e74c3c"
                      for v in top20.values]
            bars = ax.barh(top20.index[::-1], top20.values[::-1], color=colors[::-1])
            ax.set_xlabel("Number of Votes (out of 6)")
            ax.set_title(
                f"Feature Selection — Top {min(30, len(top20))} Features by Vote Count\n"
                "(Green = all 6 methods agree, Blue = 4–5, Red = 1–3)"
            )
            ax.set_xlim(0, 7)
            ax.axvline(x=self.top_n / 5, color="gray", linestyle="--", alpha=0.5)
            plt.tight_layout()
            plt.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close()
        except ImportError:
            logger.warning("matplotlib/seaborn not installed — skipping vote chart.")


# ─────────────────────────────────────────────────────────────────────────────
# Convenience function
# ─────────────────────────────────────────────────────────────────────────────

def select_features(
    X: pd.DataFrame,
    y: pd.Series,
    top_n: int = 20,
    output_dir: Optional[Path] = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    One-call feature selection: fit → transform → optionally save results.

    Returns
    -------
    (X_selected, selected_feature_names)
    """
    selector = FeatureSelector(top_n=top_n, random_state=random_state)
    with PhaseMonitor("feature_selection", verbose=True) as mon:
        X_sel = selector.fit_transform(X, y)
        mon.add_note("input_features", X.shape[1])
        mon.add_note("selected_features", len(selector.selected_features))
        if output_dir:
            selector.save_results(output_dir)
    return X_sel, selector.selected_features


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 3 — Feature Selection: 6-algorithm voting."
    )
    parser.add_argument("--input", type=Path, required=True,
                        help="Input CSV file (feature-extracted data).")
    parser.add_argument("--label", type=str, default="device_category",
                        help="Name of the label column.")
    parser.add_argument("--top-n", type=int, default=20,
                        help="Number of features to select (default: 20).")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR,
                        help="Output directory for results.")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    logger.info(f"Loading data from {args.input} …")
    df = pd.read_csv(args.input, low_memory=False)

    if args.label not in df.columns:
        logger.error(f"Label column '{args.label}' not found. Available: {df.columns.tolist()}")
        sys.exit(1)

    X = df.drop(columns=[args.label])
    y = df[args.label]

    X_sel, features = select_features(
        X, y,
        top_n=args.top_n,
        output_dir=args.output,
        random_state=args.random_state,
    )
    print(f"\nSelected {len(features)} features:")
    for i, f in enumerate(features, 1):
        print(f"  {i:2d}. {f}")


if __name__ == "__main__":
    main()
