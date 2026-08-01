"""
0004_classification/model_evaluator.py
────────────────────────────────────────
Model Evaluation & Reporting

Generates detailed evaluation reports for the two-stage classifier,
comparing multiple algorithms across accuracy, F1, precision, recall,
and inference latency metrics.

Also produces:
  - Per-class accuracy breakdown
  - Confusion matrices
  - Metric comparison bar charts
  - Latex-formatted table for the project report

Usage:
    python -m 0004_classification.model_evaluator \
        --data data/aalto_clean/combined.csv \
        --label device_category \
        --stage 2 \
        --output outputs/evaluation/
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import importlib
stage1_mod = importlib.import_module("0004_classification.stage1_binary")
BinaryIoTClassifier, CLASSIFIERS = stage1_mod.BinaryIoTClassifier, stage1_mod.CLASSIFIERS
DeviceTypeClassifier = importlib.import_module("0004_classification.stage2_multiclass").DeviceTypeClassifier

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

OUTPUTS_DIR = Path("outputs") / "evaluation"


def evaluate_all_classifiers(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test:  pd.DataFrame,
    y_test:  pd.Series,
    stage: int = 2,
    cv_folds: int = 5,
    output_dir: Path = OUTPUTS_DIR,
) -> pd.DataFrame:
    """
    Train and evaluate all 6 classifiers on the provided dataset.
    Returns a summary DataFrame.

    Parameters
    ----------
    stage : int
        1 = binary classification, 2 = multi-class classification.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results = []

    for clf_key in CLASSIFIERS:
        logger.info(f"Evaluating {clf_key.upper()} …")
        try:
            if stage == 1:
                clf = BinaryIoTClassifier(classifier=clf_key, n_cv_folds=cv_folds)
            else:
                clf = DeviceTypeClassifier(classifier=clf_key, n_cv_folds=cv_folds)

            cv_scores = clf.cross_validate(X_train, y_train)
            clf.fit(X_train, y_train)
            eval_metrics = clf.evaluate(X_test, y_test, verbose=False)
            eval_metrics.update(cv_scores)
            all_results.append(eval_metrics)
        except Exception as e:
            logger.warning(f"  {clf_key} failed: {e}")

    results_df = pd.DataFrame(all_results)

    # Save JSON
    results_dict = results_df.to_dict(orient="records")
    with open(output_dir / f"stage{stage}_all_classifiers.json", "w") as f:
        json.dump(results_dict, f, indent=2, default=str)

    # Save CSV
    summary_cols = [
        "classifier", "accuracy", "f1_weighted",
        "precision_weighted", "recall_weighted",
        "mean_latency_ms", "accuracy_mean", "accuracy_std",
    ]
    available = [c for c in summary_cols if c in results_df.columns]
    results_df[available].to_csv(output_dir / f"stage{stage}_summary.csv", index=False)

    # Generate bar chart
    _plot_comparison(results_df, stage=stage, output_dir=output_dir)

    logger.info(f"Evaluation complete. Results saved to {output_dir}")
    return results_df


def _plot_comparison(
    results_df: pd.DataFrame, stage: int, output_dir: Path
) -> None:
    """Bar chart comparing all classifiers on accuracy and F1."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.ticker as ticker

        if results_df.empty:
            return

        metrics = ["accuracy", "f1_weighted", "precision_weighted", "recall_weighted"]
        metric_labels = ["Accuracy", "F1 (weighted)", "Precision", "Recall"]
        available_metrics = [(m, l) for m, l in zip(metrics, metric_labels) if m in results_df.columns]

        if not available_metrics:
            return

        classifiers = results_df["classifier"].tolist() if "classifier" in results_df else []
        n_clf = len(classifiers)
        n_metrics = len(available_metrics)

        fig, axes = plt.subplots(1, n_metrics, figsize=(4 * n_metrics, 5))
        if n_metrics == 1:
            axes = [axes]

        colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12", "#9b59b6", "#1abc9c"]

        for ax, (metric, label) in zip(axes, available_metrics):
            vals = results_df[metric].tolist()
            bars = ax.bar(classifiers, vals, color=colors[:n_clf], edgecolor="white", linewidth=0.5)
            ax.set_title(label, fontsize=11, fontweight="bold")
            ax.set_ylim(0, 1.05)
            ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
            ax.set_xlabel("Classifier")
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f"{val:.3f}",
                    ha="center", va="bottom", fontsize=8,
                )
            ax.tick_params(axis="x", rotation=30)

        stage_name = "Binary IoT/non-IoT" if stage == 1 else "Device-Type Multi-class"
        fig.suptitle(
            f"Stage {stage} — {stage_name} Classifier Comparison",
            fontsize=13, fontweight="bold", y=1.02,
        )
        plt.tight_layout()
        out_path = output_dir / f"stage{stage}_comparison.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Chart saved to {out_path}")
    except ImportError:
        logger.warning("matplotlib not installed — skipping comparison chart.")


def generate_latex_table(
    results_df: pd.DataFrame,
    stage: int,
    output_dir: Path = OUTPUTS_DIR,
) -> str:
    """
    Generate a LaTeX table of classifier results for the project report.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    cols = ["classifier", "accuracy", "f1_weighted", "precision_weighted",
            "recall_weighted", "mean_latency_ms"]
    available = [c for c in cols if c in results_df.columns]
    sub = results_df[available].copy()

    # Format numbers
    for col in available[1:]:
        if col != "classifier":
            sub[col] = sub[col].apply(lambda x: f"{x:.4f}" if isinstance(x, float) else str(x))

    headers = ["Classifier", "Accuracy", "F1", "Precision", "Recall", "Latency (ms)"]
    headers = headers[:len(available)]

    lines = [
        "\\begin{table}[h]",
        "\\centering",
        f"\\caption{{Stage {stage} Classifier Comparison}}",
        f"\\label{{tab:stage{stage}_comparison}}",
        "\\begin{tabular}{" + "l" + "c" * (len(available) - 1) + "}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for _, row in sub.iterrows():
        lines.append(" & ".join(str(row[c]) for c in available) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    latex = "\n".join(lines)
    out_path = output_dir / f"stage{stage}_latex_table.tex"
    out_path.write_text(latex)
    logger.info(f"LaTeX table saved to {out_path}")
    return latex


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all classifiers on a dataset.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--label", type=str, default="device_category")
    parser.add_argument("--stage", type=int, default=2, choices=[1, 2])
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--output", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--latex", action="store_true", help="Generate LaTeX table.")
    args = parser.parse_args()

    df = pd.read_csv(args.data, low_memory=False)
    meta_cols = [c for c in df.columns if c.startswith("_")]
    X = df.drop(columns=[args.label] + meta_cols, errors="ignore")
    y = df[args.label]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=42
    )

    results = evaluate_all_classifiers(
        X_train, y_train, X_test, y_test,
        stage=args.stage,
        cv_folds=args.cv_folds,
        output_dir=args.output,
    )

    if args.latex:
        generate_latex_table(results, stage=args.stage, output_dir=args.output)

    print("\nSummary:")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
