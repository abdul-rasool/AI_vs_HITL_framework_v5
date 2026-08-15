"""Extract reproducible data for Figure 4 from the final feature matrices.

Panel (a) uses summed nonzero AI probability mass and weighted pure-human
feature mass. Panel (b) uses actual row changes between each AI matrix and its
stored threshold-specific humanized matrix. The legacy ratio JSON is retained
only as an audit comparison and is never used as the corrected value.
"""

import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJ_ROOT = Path(__file__).resolve().parent.parent
_results_path = Path(os.environ.get("RESULTS_DIR", "results")).expanduser()
RESULTS_DIR = _results_path if _results_path.is_absolute() else PROJ_ROOT / _results_path


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJ_ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


AI_COLUMNS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
NPF_COLUMN = "no_face_shown_or_only_partially_shown"
HUMAN_COLUMNS = AI_COLUMNS + [NPF_COLUMN]
THRESHOLDS = [f"0.{i}" for i in range(1, 10)]

AI_DIR = PROJ_ROOT / "features" / "AI" / "facial"
PURE_HUMAN_DIR = PROJ_ROOT / "features" / "pure_human" / "facial"
HUMANIZED_ROOT = PROJ_ROOT / "features" / "AI_Humanized" / "facial" / "thresholds"
LEGACY_RATIO_PATH = HUMANIZED_ROOT / "human_ratios.json"
OUT_DIR = RESULTS_DIR / "figure4"


def video_id(path: Path) -> int:
    match = re.search(r"clip_GuessWhat_(\d+)", path.name)
    if not match:
        raise ValueError(f"Cannot identify video number from {path.name}")
    return int(match.group(1))


def csv_map(directory: Path) -> dict[int, Path]:
    files = sorted(directory.glob("*.csv"), key=video_id)
    if not files:
        raise FileNotFoundError(f"No CSV files found in {directory}")
    mapped = {video_id(path): path for path in files}
    if len(mapped) != len(files):
        raise ValueError(f"Duplicate video IDs found in {directory}")
    return mapped


def read_matrix(path: Path, columns: list[str]) -> np.ndarray:
    frame = pd.read_csv(path)
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return frame[columns].apply(pd.to_numeric, errors="raise").fillna(0.0).to_numpy(float)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def extract_panel_a(ai_files: dict[int, Path], human_files: dict[int, Path]) -> tuple[list[dict], dict]:
    if set(ai_files) != set(human_files):
        raise ValueError("AI and pure-human feature folders contain different video IDs")

    ai_mass = np.zeros(len(AI_COLUMNS), dtype=float)
    ai_nonzero_counts = np.zeros(len(AI_COLUMNS), dtype=int)
    human_mass = np.zeros(len(HUMAN_COLUMNS), dtype=float)
    frame_count = 0

    for sample_id in sorted(ai_files):
        ai = read_matrix(ai_files[sample_id], AI_COLUMNS)
        human = read_matrix(human_files[sample_id], HUMAN_COLUMNS)
        if len(ai) != len(human):
            raise ValueError(f"Frame count mismatch for video {sample_id}")
        ai_mass += np.sum(np.where(ai > 0, ai, 0), axis=0)
        ai_nonzero_counts += np.count_nonzero(ai > 0, axis=0)
        human_mass += np.sum(human, axis=0)
        frame_count += len(ai)

    rows = []
    for index, label in enumerate(AI_COLUMNS):
        rows.append(
            {
                "category": label,
                "ai_probability_mass": round(float(ai_mass[index]), 10),
                "human_weighted_mass": round(float(human_mass[index]), 10),
                "ai_nonzero_score_count": int(ai_nonzero_counts[index]),
            }
        )
    rows.append(
        {
            "category": "NPF",
            "ai_probability_mass": 0.0,
            "human_weighted_mass": round(float(human_mass[-1]), 10),
            "ai_nonzero_score_count": 0,
        }
    )
    return rows, {
        "n_videos": len(ai_files),
        "n_frames": frame_count,
        "ai_mass_total": round(float(ai_mass.sum()), 10),
        "human_mass_total": round(float(human_mass.sum()), 10),
    }


def confidence_bins(ai_files: dict[int, Path]) -> list[dict]:
    values = []
    for path in ai_files.values():
        matrix = read_matrix(path, AI_COLUMNS)
        values.extend(matrix[matrix > 0].tolist())
    scores = np.asarray(values, dtype=float)
    # All nonzero scores are represented. Values below 0.1 share the first bin;
    # exact 1.0 scores remain in the final bin.
    bin_indices = np.clip(np.floor(scores * 10).astype(int), 0, 10)
    rows = []
    for index in range(11):
        if index == 0:
            label = "<0.1"
        elif index == 10:
            label = "1.0"
        else:
            label = f"{index / 10:.1f}"
        rows.append(
            {
                "bin_index": index,
                "bin_label": label,
                "nonzero_ai_score_count": int(np.sum(bin_indices == index)),
            }
        )
    return rows


def actual_replacement_rows(ai_files: dict[int, Path], threshold_dir: Path) -> dict:
    humanized_files = csv_map(threshold_dir)
    if set(ai_files) != set(humanized_files):
        raise ValueError(f"AI and humanized feature folders differ at {threshold_dir.name}")

    replaced = 0
    row_changed = 0
    low_confidence = 0
    total = 0
    threshold = float(threshold_dir.name)
    for sample_id in sorted(ai_files):
        ai = read_matrix(ai_files[sample_id], AI_COLUMNS)
        humanized = read_matrix(humanized_files[sample_id], AI_COLUMNS)
        if ai.shape != humanized.shape:
            raise ValueError(f"Shape mismatch for video {sample_id} at Th={threshold_dir.name}")
        row_changed += int(np.any(np.abs(ai - humanized) > 1e-12, axis=1).sum())
        ai_max = ai.max(axis=1)
        ai_label = ai.argmax(axis=1)
        low_mask = ai_max < threshold
        low_confidence += int(low_mask.sum())
        one_hot_human = (
            np.isclose(humanized.max(axis=1), 1.0, atol=1e-12)
            & (np.isclose(humanized, 1.0, atol=1e-12).sum(axis=1) == 1)
        )
        replaced += int(
            (low_mask & one_hot_human & (humanized.argmax(axis=1) != ai_label)).sum()
        )
        total += len(ai)

    legacy = {}
    if LEGACY_RATIO_PATH.exists():
        with LEGACY_RATIO_PATH.open(encoding="utf-8") as handle:
            legacy = json.load(handle).get(threshold_dir.name, {})

    return {
        "threshold": threshold_dir.name,
        "changed_frames": replaced,
        "row_changed_frames": row_changed,
        "low_confidence_frames": low_confidence,
        "retained_ai_frames": total - replaced,
        "total_frames": total,
        "actual_replacement_percent": round(100 * replaced / total, 4) if total else 0.0,
        "legacy_reported_percent": legacy.get("overall_human_ratio"),
        "legacy_reported_frames": legacy.get("total_human_annotations"),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ai_files = csv_map(AI_DIR)
    human_files = csv_map(PURE_HUMAN_DIR)

    panel_a, panel_a_meta = extract_panel_a(ai_files, human_files)
    write_csv(
        OUT_DIR / "figure4_panel_a_distribution.csv",
        panel_a,
        ["category", "ai_probability_mass", "human_weighted_mass", "ai_nonzero_score_count"],
    )

    score_bins = confidence_bins(ai_files)
    write_csv(
        OUT_DIR / "figure4_panel_b_ai_score_bins.csv",
        score_bins,
        ["bin_index", "bin_label", "nonzero_ai_score_count"],
    )

    intervention = [
        actual_replacement_rows(ai_files, HUMANIZED_ROOT / threshold)
        for threshold in THRESHOLDS
    ]
    write_csv(
        OUT_DIR / "figure4_panel_b_intervention.csv",
        intervention,
        [
            "threshold",
            "changed_frames",
            "row_changed_frames",
            "low_confidence_frames",
            "retained_ai_frames",
            "total_frames",
            "actual_replacement_percent",
            "legacy_reported_percent",
            "legacy_reported_frames",
        ],
    )

    metadata = {
        "source_project": str(PROJ_ROOT),
        "source_ai_features": str(AI_DIR),
        "source_pure_human_features": str(PURE_HUMAN_DIR),
        "source_humanized_features": str(HUMANIZED_ROOT),
        "panel_a_definition": "AI probability mass is the sum of positive FEFE probabilities; human mass is the sum of weighted pure-human feature columns, including NPF.",
        "panel_b_frequency_definition": "Counts of all positive AI class-probability values, binned by their lower confidence tenth; scores below 0.1 are grouped as <0.1.",
        "panel_b_replacement_definition": "A frame is replaced only when the original AI maximum is below the threshold and the stored humanized row is one-hot with a different dominant class. Row changes also include normalization of retained high-confidence AI rows and are reported separately.",
        "panel_a_metadata": panel_a_meta,
        "thresholds": THRESHOLDS,
    }
    with (OUT_DIR / "figure4_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"Extracted Figure 4 data to {rel(OUT_DIR)}")
    for row in intervention:
        print(
            f"Th {row['threshold']}: {row['changed_frames']}/{row['total_frames']} "
            f"actual label replacements ({row['actual_replacement_percent']:.2f}%), "
            f"all row changes {row['row_changed_frames']}"
        )


if __name__ == "__main__":
    main()
