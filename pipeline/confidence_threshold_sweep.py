import json
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments import (
    N_SPLITS,
    THRESHOLD_SWEEP_DIR,
    banner,
    get_config,
    get_labels_df,
    ordered_sample_ids,
    save_fold_membership,
    set_seeds,
    rel
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import Config
from unimodals.dataset import load_and_preprocess_data
from unimodals.evaluate import _pr_curve_auc
from unimodals.k_fold import k_fold_cross_validation

OUT_DIR = THRESHOLD_SWEEP_DIR


def per_fold_sensitivity_specificity(results):
    sensitivities, specificities = [], []
    for cm in results["confusion_matrices"]["per_fold"]:
        tn, fp, fn, tp = cm.ravel()
        sensitivities.append(tp / (tp + fn) if (tp + fn) else np.nan)
        specificities.append(tn / (tn + fp) if (tn + fp) else np.nan)
    return sensitivities, specificities


def plot_pr_curve_out_of_fold(y_true, y_score, out_dir):
    pr_auc, precision, recall = _pr_curve_auc(y_true, y_score)

    fig, ax = plt.subplots(figsize=(8.4, 5.6), dpi=100)
    ax.plot(
        recall, precision, color="blue", linewidth=1.5,
        label=f"Autism PR (Average Precision = {pr_auc:.2f})",
    )
    ax.set_title("Precision-Recall Curve", fontsize=13, fontweight="bold")
    ax.set_xlabel("Recall", fontsize=9)
    ax.set_ylabel("Precision", fontsize=9)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.tick_params(labelsize=9)
    ax.legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "pr_curve.png", dpi=100)
    plt.close(fig)
    return float(pr_auc)


def run_threshold(threshold, config, labels_df):
    feature_dir = config.HUMANIZED_FACIAL_FEATURES_DIR / "thresholds" / threshold

    banner(f"Confidence threshold {threshold}  |  {feature_dir}")

    features, labels = load_and_preprocess_data(feature_dir, labels_df)
    cv_out_dir = OUT_DIR / threshold / "cv_outputs"
    results = k_fold_cross_validation(
        features, labels, k=N_SPLITS, debug=False, save_dir=str(cv_out_dir)
    )
    save_fold_membership(cv_out_dir, ordered_sample_ids(feature_dir, labels_df), labels)

    pr_auc = plot_pr_curve_out_of_fold(
        np.concatenate(results["fold_labels"]),
        np.concatenate(results["fold_scores"]),
        OUT_DIR / threshold,
    )

    sensitivities, specificities = per_fold_sensitivity_specificity(results)
    summary = {
        "threshold": threshold,
        "pr_auc": pr_auc,
        "mean_f1": float(np.mean(results["f1_score"])),
        "std_f1": float(np.std(results["f1_score"])),
        "mean_sens": float(np.mean(sensitivities)),
        "std_sens": float(np.std(sensitivities)),
        "mean_spec": float(np.mean(specificities)),
        "std_spec": float(np.std(specificities)),
        "mean_auc": float(np.mean(results["auroc"])),
        "std_auc": float(np.std(results["auroc"])),
        "fold_f1": [float(v) for v in results["f1_score"]],
    }
    print(
        f">>> Th {threshold}: F1 {summary['mean_f1']:.4f} +/- {summary['std_f1']:.4f}"
        f" | Sens {summary['mean_sens']:.4f} | Spec {summary['mean_spec']:.4f}"
        f" | PR-AUC {pr_auc:.4f}"
    )
    return summary


def plot_f1_bars(results, out_dir):
    thresholds = sorted(results, key=float)
    means = [results[t]["mean_f1"] for t in thresholds]
    stds = [results[t]["std_f1"] for t in thresholds]

    fig, ax = plt.subplots(figsize=(20, 8), dpi=300)
    bars = ax.bar(
        thresholds,
        means,
        yerr=stds,
        capsize=5,
        color="#425751",
        edgecolor="black",
        width=0.6,
    )
    ax.set_xlabel(
        "More AI Features ←←← Confidence Threshold →→→ More Human Features", fontsize=18
    )
    ax.set_ylabel("F1 Score", fontsize=18)
    ax.tick_params(axis="both", labelsize=18)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for i, bar in enumerate(bars):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + stds[i] + 0.01,
            f"{means[i]:.3f} ± {stds[i]:.3f}",
            va="bottom",
            ha="center",
            fontsize=14,
        )
        ax.errorbar(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            yerr=stds[i],
            fmt="o",
            color="black",
            capsize=10,
            ecolor="black",
            elinewidth=2,
            capthick=2,
        )

    fig.tight_layout()
    fig.savefig(out_dir / "bootstrap_f1_distributions.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_sensitivity_specificity(results, out_dir):
    thresholds = sorted(results, key=float)
    x = np.arange(len(thresholds))
    bar_width = 0.34

    sens = [results[t]["mean_sens"] for t in thresholds]
    sens_std = [results[t]["std_sens"] for t in thresholds]
    spec = [results[t]["mean_spec"] for t in thresholds]
    spec_std = [results[t]["std_spec"] for t in thresholds]

    fig, ax = plt.subplots(figsize=(20, 8), dpi=300)
    sens_bars = ax.bar(
        x - bar_width / 2, sens, bar_width, yerr=sens_std, capsize=5,
        color="#d03535", label="Sensitivity", edgecolor="black", hatch="|",
    )
    spec_bars = ax.bar(
        x + bar_width / 2, spec, bar_width, yerr=spec_std, capsize=5,
        color="#eca31c", label="Specificity", edgecolor="black", hatch="-",
    )

    ax.set_xlabel(
        "More AI Features ←←← Confidence Threshold →→→ More Human Features", fontsize=18
    )
    ax.set_ylabel("Score", fontsize=18)
    ax.set_xticks(x)
    ax.set_xticklabels(thresholds, fontsize=18)
    ax.tick_params(axis="y", labelsize=18)
    ax.legend(fontsize=16)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for bars, values, errors in ((sens_bars, sens, sens_std), (spec_bars, spec, spec_std)):
        for i, bar in enumerate(bars):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                values[i] + errors[i] + 0.01,
                f"{values[i]:.2f} ± {errors[i]:.2f}",
                ha="center",
                va="bottom",
                fontsize=14,
            )

    fig.tight_layout()
    fig.savefig(out_dir / "sensitivity_specificity_f1.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_metric_lines(results, human_ratios, out_dir):
    thresholds = sorted(results, key=float)
    xs = [float(t) for t in thresholds]

    series = {
        "sens": ("Sensitivity", "o", "#2ca02c"),
        "spec": ("Specificity", "s", "#1f77b4"),
        "f1": ("F1-Score", "^", "#ff7f0e"),
        "auc": ("AUROC", "D", "#9467bd"),
    }
    key_map = {"sens": "sens", "spec": "spec", "f1": "f1", "auc": "auc"}

    fig, ax = plt.subplots(figsize=(20, 8), dpi=300)
    for key, (label, marker, color) in series.items():
        means = np.array([results[t][f"mean_{key_map[key]}"] for t in thresholds])
        stds = np.array([results[t][f"std_{key_map[key]}"] for t in thresholds])
        ax.plot(xs, means, marker=marker, linestyle="-", label=label, color=color)
        ax.fill_between(xs, means - stds, means + stds, color=color, alpha=0.1)

    ax.set_xlabel(
        "More AI Features ←←← Confidence Threshold →→→ More Human Features", fontsize=18
    )
    ax.set_ylabel("Score", fontsize=18)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:.1f}" for x in xs])
    ax.tick_params(axis="both", labelsize=18)
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(
        xs,
        [human_ratios[t]["overall_human_ratio"] for t in thresholds],
        linestyle="dotted",
        color="black",
        linewidth=1.5,
        label="Human Features %",
    )
    ax2.set_ylabel("Percentage of Human Features", fontsize=18)
    ax2.tick_params(axis="y", labelsize=18)

    ax.legend(loc="upper left", fontsize=14)
    ax2.legend(loc="upper right", fontsize=14)

    fig.savefig(out_dir / "confidence_threshold_metrics.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def load_human_ratios(thresholds_root):
    """Prefer corrected actual replacements when Figure 4 extraction exists."""
    corrected_path = RESULTS_DIR / "figure4" / "figure4_panel_b_intervention.csv"
    if corrected_path.exists():
        with corrected_path.open(newline="", encoding="utf-8") as handle:
            return {
                row["threshold"]: {
                    "overall_human_ratio": float(row["actual_replacement_percent"])
                }
                for row in csv.DictReader(handle)
            }

    with open(thresholds_root / "human_ratios.json") as handle:
        return json.load(handle)


def replot_threshold(threshold):
    cv_out_dir = OUT_DIR / threshold / "cv_outputs"
    with open(OUT_DIR / "threshold_sweep_summary.json") as f:
        summary = json.load(f)[threshold]

    folds = np.load(cv_out_dir / "cv_fold_outputs.npz")
    summary["pr_auc"] = plot_pr_curve_out_of_fold(
        np.concatenate(folds["fold_labels"]),
        np.concatenate(folds["fold_scores"]),
        OUT_DIR / threshold,
    )
    return summary


if __name__ == "__main__":
    plots_only = "--plots-only" in sys.argv

    set_seeds()

    config = get_config()
    labels_df = get_labels_df(config)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    thresholds_root = config.HUMANIZED_FACIAL_FEATURES_DIR / "thresholds"
    thresholds = sorted(
        (d for d in os.listdir(thresholds_root) if (thresholds_root / d).is_dir()),
        key=float,
    )

    human_ratios = load_human_ratios(thresholds_root)

    if plots_only:
        results = {t: replot_threshold(t) for t in thresholds}
    else:
        results = {t: run_threshold(t, config, labels_df) for t in thresholds}

    for threshold, summary in results.items():
        summary["overall_human_ratio"] = human_ratios[threshold]["overall_human_ratio"]

    plot_f1_bars(results, OUT_DIR)
    plot_sensitivity_specificity(results, OUT_DIR)
    plot_metric_lines(results, human_ratios, OUT_DIR)

    with open(OUT_DIR / "threshold_sweep_summary.json", "w") as f:
        json.dump(results, f, indent=2)

    banner("THRESHOLD SWEEP (mean +/- std of fold F1)")
    for threshold in sorted(results, key=float):
        s = results[threshold]
        print(
            f"Th {threshold}  F1 {s['mean_f1']:.4f} +/- {s['std_f1']:.4f}"
            f"  Sens {s['mean_sens']:.3f}  Spec {s['mean_spec']:.3f}"
            f"  PR-AUC {s['pr_auc']:.3f}  Human {s['overall_human_ratio']:.1f}%"
        )
    print(f"\nSaved figures and summary to {rel(OUT_DIR)}")
