"""Create publication-quality Figure 4 panels from figure4_extract.py outputs."""

import csv
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJ_ROOT = Path(__file__).resolve().parent.parent
_results_path = Path(os.environ.get("RESULTS_DIR", "results")).expanduser()
RESULTS_DIR = _results_path if _results_path.is_absolute() else PROJ_ROOT / _results_path


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJ_ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


OUT_DIR = RESULTS_DIR / "figure4"
FONT_SIZE = 18
TITLE_SIZE = 20
LEGEND_SIZE = 16
VALUE_SIZE = 16


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def style_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#5a5a5a")
    ax.spines["bottom"].set_color("#5a5a5a")
    ax.tick_params(colors="#303030", labelsize=FONT_SIZE)
    ax.grid(axis="x", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)


def save_figure(fig, stem: str) -> None:
    for suffix, kwargs in (
        (".png", {"dpi": 600}),
        (".pdf", {}),
        (".svg", {}),
    ):
        fig.savefig(OUT_DIR / f"{stem}{suffix}", bbox_inches="tight", facecolor="white", **kwargs)


def panel_a(ax, rows: list[dict]) -> None:
    order = ["NPF", "neutral", "surprise", "sad", "happy", "fear", "disgust", "angry"]
    by_category = {row["category"]: row for row in rows}
    y = np.arange(len(order))
    height = 0.36
    ai = np.array([float(by_category[label]["ai_probability_mass"]) for label in order])
    human = np.array([float(by_category[label]["human_weighted_mass"]) for label in order])

    bars_ai = ax.barh(
        y - height / 2,
        ai,
        height,
        color="#e4b72f",
        edgecolor="#4c420c",
        linewidth=0.7,
        hatch="//",
        label="AI probability mass",
    )
    bars_human = ax.barh(
        y + height / 2,
        human,
        height,
        color="#e8755c",
        edgecolor="#6f2c21",
        linewidth=0.7,
        label="Weighted human-label mass",
    )

    for bars in (bars_ai, bars_human):
        for bar in bars:
            value = bar.get_width()
            if value > 0:
                ax.text(value + 3, bar.get_y() + bar.get_height() / 2, f"{value:.1f}", va="center", fontsize=VALUE_SIZE)

    ax.set_yticks(y)
    ax.set_yticklabels(["No/Partial Face" if label == "NPF" else label.title() for label in order], fontsize=FONT_SIZE)
    ax.set_xlabel("Aggregated class feature mass (not frame count)", fontsize=FONT_SIZE)
    ax.set_title("(a)", fontsize=TITLE_SIZE, pad=14, loc="center")
    ax.set_xlim(0, max(human.max(), ai.max()) * 1.18)
    ax.legend(loc="lower right", fontsize=LEGEND_SIZE, frameon=False)
    style_axes(ax)
    ax.invert_yaxis()


def panel_b(ax, ax_ratio, score_rows: list[dict], intervention_rows: list[dict]) -> None:
    x = np.arange(len(score_rows))
    counts = np.array([int(row["nonzero_ai_score_count"]) for row in score_rows])
    bars = ax.bar(
        x,
        counts,
        width=0.68,
        color="#5479a6",
        edgecolor="#263b55",
        linewidth=0.7,
        label="AI score frequency",
    )
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, count + counts.max() * 0.018, f"{count:,}", ha="center", va="bottom", fontsize=VALUE_SIZE)

    thresholds = np.array([float(row["threshold"]) for row in intervention_rows])
    ratio = np.array([float(row["actual_replacement_percent"]) for row in intervention_rows])
    ratio_x = thresholds * 10
    ax_ratio.plot(
        ratio_x,
        ratio,
        color="#c23b3b",
        marker="o",
        markersize=4.5,
        linewidth=1.8,
        label="Human replacements (%)",
        zorder=5,
    )
    for px, py in zip(ratio_x, ratio):
        # Lift the Th=0.2 label above the marker to avoid the adjacent blue bar label.
        if np.isclose(px, 2.0):
            label_offset = (0, 22)
            label_va = "bottom"
        else:
            label_offset = (0, -22)
            label_va = "top"
        ax_ratio.annotate(
            f"{py:.1f}",
            (px, py),
            xytext=label_offset,
            textcoords="offset points",
            ha="center",
            va=label_va,
            fontsize=VALUE_SIZE,
            color="#a22c2c",
        )

    labels = ["<0.1"] + [f"{value:.1f}" for value in np.arange(0.1, 1.01, 0.1)]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=FONT_SIZE)
    ax.set_xlabel("AI confidence-score bin", fontsize=FONT_SIZE)
    ax.set_ylabel("Nonzero AI class-score frequency", fontsize=FONT_SIZE, color="#304b6d")
    ax_ratio.set_ylabel("Frames changed by human replacement (%)", fontsize=FONT_SIZE, color="#a22c2c")
    ax.set_title("(b)", fontsize=TITLE_SIZE, pad=14, loc="center")
    ax.set_ylim(0, counts.max() * 1.18)
    ax_ratio.set_ylim(0, max(100, ratio.max() * 1.28))
    ax_ratio.set_xlim(-0.55, len(score_rows) - 0.45)
    ax_ratio.set_yticks(np.arange(0, 101, 20))
    ax.legend(loc="upper right", fontsize=LEGEND_SIZE, frameon=False)
    ax_ratio.legend(loc="upper left", fontsize=LEGEND_SIZE, frameon=False)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax_ratio.spines["top"].set_visible(False)
    ax_ratio.spines["left"].set_visible(False)
    ax_ratio.spines["right"].set_color("#a22c2c")
    ax_ratio.tick_params(axis="y", colors="#a22c2c", labelsize=FONT_SIZE)
    ax.tick_params(axis="y", colors="#304b6d", labelsize=FONT_SIZE)


def main() -> None:
    required = [
        OUT_DIR / "figure4_panel_a_distribution.csv",
        OUT_DIR / "figure4_panel_b_ai_score_bins.csv",
        OUT_DIR / "figure4_panel_b_intervention.csv",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise SystemExit("Run figure4_extract.py first; missing: " + ", ".join(map(str, missing)))

    rows_a = read_csv(required[0])
    rows_scores = read_csv(required[1])
    rows_intervention = read_csv(required[2])

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.dpi": 150,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(20, 8), gridspec_kw={"width_ratios": [1.03, 1.25]})
    panel_a(axes[0], rows_a)
    ratio_ax = axes[1].twinx()
    panel_b(axes[1], ratio_ax, rows_scores, rows_intervention)
    fig.subplots_adjust(wspace=0.45, left=0.08, right=0.93, bottom=0.20, top=0.87)
    save_figure(fig, "figure4")
    plt.close(fig)

    # Save panels separately for direct manuscript placement.
    fig_a, ax_a = plt.subplots(figsize=(10, 8))
    panel_a(ax_a, rows_a)
    fig_a.subplots_adjust(left=0.30, right=0.98, bottom=0.15, top=0.87)
    save_figure(fig_a, "figure4a_distribution")
    plt.close(fig_a)

    fig_b, ax_b = plt.subplots(figsize=(12, 8))
    ax_b_ratio = ax_b.twinx()
    panel_b(ax_b, ax_b_ratio, rows_scores, rows_intervention)
    fig_b.subplots_adjust(left=0.12, right=0.88, bottom=0.22, top=0.87)
    save_figure(fig_b, "figure4b_intervention")
    plt.close(fig_b)

    print(f"Saved Figure 4 PNG, PDF, and SVG files to {rel(OUT_DIR)}")


if __name__ == "__main__":
    main()
