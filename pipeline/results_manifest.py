import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments import (
    CV_PROTOCOL,
    EXPERIMENTS_BY_KEY,
    N_SPLITS,
    KFOLD_SUMMARY_PATH,
    MANIFEST_PATH,
    PROJ_ROOT,
    SEED,
    THRESHOLD_SWEEP_DIR,
    rel,
)

FIELDNAMES = [
    "paper_item",
    "experiment",
    "description",
    "mean_f1",
    "std_f1",
    "mean_accuracy",
    "std_accuracy",
    "mean_auroc",
    "std_auroc",
    "n_folds",
    "seed",
    "protocol",
    "result_dir",
    "figure_file",
    "summary_file",
    "folds_file",
]


def mean(xs) -> float:
    return sum(xs) / len(xs)


def std(xs) -> float:
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


def kfold_rows():
    summary_path = KFOLD_SUMMARY_PATH
    if not summary_path.exists():
        raise SystemExit(
            f"{rel(summary_path)} not found - run pipeline/cross_validate_experiments.py first"
        )

    with open(summary_path) as f:
        summaries = json.load(f)

    for s in summaries:
        result_dir = PROJ_ROOT / s["result_dir"]
        yield {
            "paper_item": s["paper_item"],
            "experiment": s["key"],
            "description": EXPERIMENTS_BY_KEY[s["key"]].description,
            "mean_f1": f"{s['mean_f1']:.4f}",
            "std_f1": f"{s['std_f1']:.4f}",
            "mean_accuracy": f"{s['mean_accuracy']:.4f}",
            "std_accuracy": f"{s['std_accuracy']:.4f}",
            "mean_auroc": f"{s['mean_auroc']:.4f}",
            "std_auroc": f"{s['std_auroc']:.4f}",
            "n_folds": N_SPLITS,
            "seed": SEED,
            "protocol": CV_PROTOCOL,
            "result_dir": s["result_dir"],
            "figure_file": rel(result_dir / "cv_results.png"),
            "summary_file": rel(result_dir / "cv_outputs" / "summary.json"),
            "folds_file": rel(result_dir / "cv_outputs" / "folds.json"),
        }


def threshold_rows():
    summary_path = THRESHOLD_SWEEP_DIR / "threshold_sweep_summary.json"
    if not summary_path.exists():
        raise SystemExit(
            f"{rel(summary_path)} not found - run pipeline/confidence_threshold_sweep.py first"
        )

    with open(summary_path) as f:
        sweep = json.load(f)

    for threshold in sorted(sweep, key=float):
        s = sweep[threshold]
        result_dir = THRESHOLD_SWEEP_DIR / threshold
        with open(result_dir / "cv_outputs" / "summary.json") as f:
            per_fold = json.load(f)["per_fold_metrics"]

        accuracies, aurocs = per_fold["accuracy"], per_fold["auroc"]

        yield {
            "paper_item": f"Figures S3/S4 (Th {threshold})",
            "experiment": f"humanized_facial_threshold_{threshold}",
            "description": f"HITL FEFE confidence threshold {threshold}",
            "mean_f1": f"{s['mean_f1']:.4f}",
            "std_f1": f"{s['std_f1']:.4f}",
            "mean_accuracy": f"{mean(accuracies):.4f}",
            "std_accuracy": f"{std(accuracies):.4f}",
            "mean_auroc": f"{mean(aurocs):.4f}",
            "std_auroc": f"{std(aurocs):.4f}",
            "n_folds": N_SPLITS,
            "seed": SEED,
            "protocol": CV_PROTOCOL,
            "result_dir": rel(result_dir),
            "figure_file": ";".join([
                rel(THRESHOLD_SWEEP_DIR / "bootstrap_f1_distributions_corrected.png"),
                rel(THRESHOLD_SWEEP_DIR / "sensitivity_specificity_f1_corrected.png"),
            ]),
            "summary_file": rel(result_dir / "cv_outputs" / "summary.json"),
            "folds_file": rel(result_dir / "cv_outputs" / "folds.json"),
        }


def asset_rows():
    """Register paper figures that are generated from existing summaries."""
    assets = [
        ("Figure 3", "Threshold-dependent FEFE metrics", "results/threshold_exps/thresholds_exps/confidence_threshold_metrics_corrected.png"),
        ("Figure 4", "FEFE probability mass and intervention audit", "results/figure4/figure4.png"),
        ("Figure 8", "Aggregate multimodal metrics with confidence intervals", "results/multimodal_figures/figure8_metrics_ci.png"),
        ("Figure 9", "AI-only and HITL-enhanced confusion matrices", "results/multimodal_figures/figure9_confusion_matrices.png"),
        ("Figure 10", "Paired fold-level Wilcoxon comparisons", "results/multimodal_figures/figure10_paired_wilcoxon.png"),
        ("Figure S5", "Per-threshold precision-recall curves (0.1-0.9)", "results/threshold_exps/thresholds_exps"),
    ]
    empty = {field: "" for field in FIELDNAMES}
    for paper_item, description, figure_file in assets:
        row = dict(empty)
        row.update({"paper_item": paper_item, "experiment": "paper_asset", "description": description, "figure_file": figure_file})
        yield row


if __name__ == "__main__":
    rows = list(kfold_rows()) + list(threshold_rows()) + list(asset_rows())

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {rel(MANIFEST_PATH)}")
    for row in rows:
        print(
            f"  {row['paper_item']:<26} {row['experiment']:<38} "
            f"F1 {row['mean_f1']} +/- {row['std_f1']}"
        )
