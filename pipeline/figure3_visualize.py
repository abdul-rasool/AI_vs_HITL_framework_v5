"""Regenerate Figure 3 with the corrected facial replacement percentages."""

import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJ_ROOT = Path(__file__).resolve().parent.parent
_results_path = Path(os.environ.get("RESULTS_DIR", "results")).expanduser()
RESULTS_DIR = _results_path if _results_path.is_absolute() else PROJ_ROOT / _results_path
THRESHOLD_DIR = RESULTS_DIR / "threshold_exps" / "thresholds_exps"
SUMMARY_PATH = THRESHOLD_DIR / "threshold_sweep_summary.json"
RATIO_PATH = RESULTS_DIR / "figure4" / "figure4_panel_b_intervention.csv"


def load_ratios() -> dict[str, float]:
    if not RATIO_PATH.exists():
        raise FileNotFoundError(
            f"Missing corrected replacement data: {RATIO_PATH}. "
            "Run pipeline/figure4_extract.py first."
        )
    with RATIO_PATH.open(newline="", encoding="utf-8") as handle:
        return {
            row["threshold"]: float(row["actual_replacement_percent"])
            for row in csv.DictReader(handle)
        }


def save_figure(fig: plt.Figure) -> None:
    for suffix, kwargs in ((".png", {"dpi": 300}), (".pdf", {}), (".svg", {})):
        fig.savefig(
            THRESHOLD_DIR / f"confidence_threshold_metrics_corrected{suffix}",
            bbox_inches="tight",
            **kwargs,
        )
    # Keep the original Figure 3 filename pointing to the corrected export.
    fig.savefig(THRESHOLD_DIR / "confidence_threshold_metrics.png", dpi=300, bbox_inches="tight")


def main() -> None:
    with SUMMARY_PATH.open(encoding="utf-8") as handle:
        results = json.load(handle)
    ratios = load_ratios()
    thresholds = sorted(results, key=float)
    xs = np.array([float(t) for t in thresholds])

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
        "More AI Features  <---  Confidence Threshold  --->  More Human Features",
        fontsize=18,
    )
    ax.set_ylabel("Score", fontsize=18)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:.1f}" for x in xs], fontsize=18)
    ax.tick_params(axis="y", labelsize=18)
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(
        xs,
        [ratios[t] for t in thresholds],
        linestyle="dotted",
        color="black",
        linewidth=1.5,
        label="Actual human replacements (%)",
    )
    ax2.set_ylabel("Actual human replacements (%)", fontsize=18)
    ax2.tick_params(axis="y", labelsize=18)

    ax.legend(loc="upper left", fontsize=14)
    ax2.legend(loc="upper right", fontsize=14)
    save_figure(fig)
    plt.close(fig)
    print(f"Saved corrected Figure 3 files to {THRESHOLD_DIR}")
    print("Replacement percentages:", ", ".join(f"{t}={ratios[t]:.1f}%" for t in thresholds))


if __name__ == "__main__":
    main()
