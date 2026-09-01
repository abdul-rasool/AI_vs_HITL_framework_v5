import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments import MULTIMODAL_FIGURES_DIR, PAPER_COMPOSITES_DIR, RESULTS_DIR, rel

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from unimodals.statistics_utils import paired_statistical_test

OUT_DIR = MULTIMODAL_FIGURES_DIR

AI_SUMMARY = RESULTS_DIR / "ai_exps" / "ai_combined_exps" / "cv_outputs" / "summary.json"
HITL_SUMMARY = (
    RESULTS_DIR / "humanized_exps" / "humanized_combined_exps" / "cv_outputs" / "summary.json"
)

AI_COLOR = "#5B84B1"
HITL_COLOR = "#E08A54"
GAIN_COLOR = "#6BA368"


def load(path):
    with open(path) as f:
        return json.load(f)


def figure_8_confidence_intervals(ai, hitl, out_dir):
    metrics = ["accuracy", "sensitivity", "specificity", "f1_score", "auroc"]
    labels = ["Accuracy", "Sensitivity", "Specificity", "F1", "AUROC"]

    fig, ax = plt.subplots(figsize=(12, 5.4), dpi=300)
    x = np.arange(len(metrics))
    width = 0.38

    for offset, summary, color, label in (
        (-width / 2, ai, AI_COLOR, "AI-only"),
        (width / 2, hitl, HITL_COLOR, "HITL"),
    ):
        values = [summary["confidence_intervals"][m]["metric"] for m in metrics]
        lower = [
            v - summary["confidence_intervals"][m]["ci_lower"] for v, m in zip(values, metrics)
        ]
        upper = [
            summary["confidence_intervals"][m]["ci_upper"] - v for v, m in zip(values, metrics)
        ]
        bars = ax.bar(
            x + offset, values, width, yerr=[lower, upper], capsize=5,
            color=color, edgecolor="black", linewidth=0.6, label=label,
        )
        for i, bar in enumerate(bars):
            ci = summary["confidence_intervals"][metrics[i]]
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                ci["ci_upper"] + 0.015,
                f"{ci['metric']:.2f} ({ci['ci_lower']:.2f}-{ci['ci_upper']:.2f})",
                ha="center", va="bottom", fontsize=9, color="black",
            )

    ax.set_ylabel("Score", fontsize=13, color="black")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12, color="black")
    ax.set_ylim(0.0, 1.0)
    ax.tick_params(axis="y", labelsize=11, colors="black")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(fontsize=11, loc="lower left", frameon=True, labelcolor="black")

    fig.tight_layout()
    fig.savefig(out_dir / "figure8_metrics_ci.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_9_confusion_matrices(ai, hitl, out_dir):
    # Match the readable typography used by the threshold figures while
    # leaving enough horizontal space for both matrix labels.
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=300)
    for ax, summary, title in (
        (axes[0], ai, "AI-only"),
        (axes[1], hitl, "HITL-enhanced"),
    ):
        cm = np.array(summary["aggregate_confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            square=True,
            annot_kws={"size": 28},
            linewidths=1,
            linecolor="white",
            xticklabels=["Pred NT", "Pred ASD"],
            yticklabels=["True NT", "True ASD"],
            ax=ax,
        )
        ax.set_title(f"{title}\nConfusion Matrix (Counts)", fontsize=20, color="black")
        ax.set_xlabel("Predicted Label", fontsize=18, color="black")
        ax.set_ylabel("True Label", fontsize=18, color="black")
        ax.tick_params(labelsize=16, colors="black")
        plt.setp(ax.get_yticklabels(), rotation=90, va="center")

    fig.tight_layout()
    fig.savefig(out_dir / "figure9_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_10_paired_tests(ai, hitl, out_dir):
    metrics = ["accuracy", "precision", "recall", "f1_score", "auroc"]
    labels = ["Accuracy", "Precision", "Recall", "F1 Score", "AUROC"]

    fig, ax = plt.subplots(figsize=(16, 7), dpi=300)
    x = np.arange(len(metrics))
    width = 0.26

    for i, metric in enumerate(metrics):
        ai_vals = ai["per_fold_metrics"][metric]
        hitl_vals = hitl["per_fold_metrics"][metric]
        test = paired_statistical_test(ai_vals, hitl_vals)
        mean_ai, mean_hitl = test["mean_ai"], test["mean_hitl"]
        gain = mean_hitl - mean_ai

        for offset, value, color, label in (
            (-width, mean_ai, AI_COLOR, "AI-only"),
            (0.0, mean_hitl, HITL_COLOR, "HITL"),
            (width, gain, GAIN_COLOR, "Improvement (HITL - AI)"),
        ):
            ax.bar(
                x[i] + offset, value, width, color=color, edgecolor="black",
                linewidth=0.6, label=label if i == 0 else None,
            )

        ax.text(x[i] - width, mean_ai + 0.015, f"{mean_ai:.3f}", ha="center", fontsize=13, color="black")
        ax.text(x[i], mean_hitl + 0.015, f"{mean_hitl:.3f}", ha="center", fontsize=13, color="black")
        ax.text(x[i] + width, gain + 0.015, f"+{gain:.3f}", ha="center", fontsize=13, color="black")
        ax.text(
            x[i], mean_hitl + 0.075, f"p = {test['p_value']:.4f}",
            ha="center", fontsize=14, color="black",
        )

    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
    ax.set_ylabel("Score / Improvement", fontsize=18, color="black")
    ax.set_xlabel("Metrics", fontsize=18, color="black")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=16, color="black")
    ax.set_ylim(-0.05, 0.95)
    ax.tick_params(axis="y", labelsize=14, colors="black")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(fontsize=12, loc="upper left", labelcolor="black")

    fig.tight_layout()
    fig.savefig(out_dir / "figure10_paired_wilcoxon.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


COMPOSITE_PANELS = {
    "figure5_fefe.png": (
        RESULTS_DIR / "ai_exps" / "facial_ai_exps" / "cv_results.png",
        RESULTS_DIR / "humanized_exps" / "humanized_facial_exps_0.9" / "cv_results.png",
    ),
    "figure6_eg.png": (
        RESULTS_DIR / "ai_exps" / "gaze_ai_exps" / "cv_results.png",
        RESULTS_DIR / "humanized_exps" / "humanized_gaze_exps" / "cv_results.png",
    ),
    "figure7_multimodal.png": (
        RESULTS_DIR / "ai_exps" / "ai_combined_exps" / "cv_results.png",
        RESULTS_DIR / "humanized_exps" / "humanized_combined_exps" / "cv_results.png",
    ),
}


def build_composite(left, right, out_path):
    for panel in (left, right):
        if not panel.exists():
            raise SystemExit(
                f"missing panel {rel(panel)} - run cross_validate_experiments.py first"
            )

    fig, axes = plt.subplots(1, 2, figsize=(20, 7.6), dpi=200)
    for ax, image_path, label in ((axes[0], left, "(a)"), (axes[1], right, "(b)")):
        ax.imshow(mpimg.imread(image_path))
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel(label, fontsize=22, labelpad=10)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def build_composites():
    for filename, (left, right) in COMPOSITE_PANELS.items():
        build_composite(left, right, PAPER_COMPOSITES_DIR / filename)
        print(f"  composed {filename}")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ai, hitl = load(AI_SUMMARY), load(HITL_SUMMARY)

    figure_8_confidence_intervals(ai, hitl, OUT_DIR)
    figure_9_confusion_matrices(ai, hitl, OUT_DIR)
    figure_10_paired_tests(ai, hitl, OUT_DIR)
    print(f"Saved Figures 8-10 to {rel(OUT_DIR)}")

    print("Building two-panel composites for Figures 5, 6 and 7...")
    build_composites()
    print(f"Saved composites to {rel(PAPER_COMPOSITES_DIR)}")
