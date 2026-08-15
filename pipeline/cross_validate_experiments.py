import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments import (
    EXPERIMENTS,
    KFOLD_SUMMARY_PATH,
    N_SPLITS,
    Experiment,
    banner,
    get_config,
    get_labels_df,
    ordered_sample_ids,
    rel,
    save_fold_membership,
    set_seeds,
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import Config
from unimodals.dataset import load_and_preprocess_data
from unimodals.k_fold import k_fold_cross_validation
from unimodals.visualize import CrossValidationPlotter


def run_experiment(experiment: Experiment, config: Config, labels_df: pd.DataFrame) -> dict:
    feature_dir = experiment.feature_dir(config)
    out_dir = experiment.out_dir(config)
    cv_out_dir = out_dir / "cv_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    banner(
        f"{experiment.key}  |  {experiment.paper_item}  |  {experiment.description}"
        f"\nfeatures: {feature_dir}"
    )

    features, labels = load_and_preprocess_data(feature_dir, labels_df)
    print(f"features {features.shape}, labels {labels.shape}")

    sample_ids = ordered_sample_ids(feature_dir, labels_df)
    if len(sample_ids) != len(labels):
        raise RuntimeError(
            f"{experiment.key}: sample id count {len(sample_ids)} != label count {len(labels)}"
        )

    results = k_fold_cross_validation(
        features, labels, k=N_SPLITS, debug=True, save_dir=str(cv_out_dir)
    )
    save_fold_membership(cv_out_dir, sample_ids, labels)

    plotter = CrossValidationPlotter(
        results,
        figsize=(14, 10),
        dpi=300,
        legend=experiment.legend,
        output_dir=out_dir,
    )
    plotter.plot_cv_results()
    plt.close("all")

    f1_scores = results["f1_score"]
    summary = {
        "key": experiment.key,
        "paper_item": experiment.paper_item,
        "description": experiment.description,
        "mean_f1": float(np.mean(f1_scores)),
        "std_f1": float(np.std(f1_scores)),
        "mean_accuracy": float(np.mean(results["accuracy"])),
        "std_accuracy": float(np.std(results["accuracy"])),
        "mean_recall": float(np.mean(results["recall"])),
        "std_recall": float(np.std(results["recall"])),
        "mean_precision": float(np.mean(results["precision"])),
        "std_precision": float(np.std(results["precision"])),
        "mean_auroc": float(np.mean(results["auroc"])),
        "std_auroc": float(np.std(results["auroc"])),
        "result_dir": rel(out_dir),
    }
    print(
        f"\n>>> {experiment.key}: F1 {summary['mean_f1']:.4f} +/- {summary['std_f1']:.4f}"
        f" | Acc {summary['mean_accuracy']:.4f} +/- {summary['std_accuracy']:.4f}"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        help="comma-separated experiment keys to run (default: all)",
    )
    args = parser.parse_args()

    selected = EXPERIMENTS
    if args.only:
        keys = {k.strip() for k in args.only.split(",") if k.strip()}
        unknown = keys - {e.key for e in EXPERIMENTS}
        if unknown:
            parser.error(f"unknown experiment keys: {sorted(unknown)}")
        selected = [e for e in EXPERIMENTS if e.key in keys]

    set_seeds()
    config = get_config()
    labels_df = get_labels_df(config)

    summaries = [run_experiment(e, config, labels_df) for e in selected]

    banner("SUMMARY (mean +/- std across 5 folds)")
    for s in summaries:
        print(
            f"{s['paper_item']:<12} {s['key']:<22} F1 {s['mean_f1']:.4f} +/- {s['std_f1']:.4f}"
        )

    if args.only and KFOLD_SUMMARY_PATH.exists():
        with open(KFOLD_SUMMARY_PATH) as f:
            existing = {s["key"]: s for s in json.load(f)}
        existing.update({s["key"]: s for s in summaries})
        summaries = [existing[e.key] for e in EXPERIMENTS if e.key in existing]

    with open(KFOLD_SUMMARY_PATH, "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nSaved {rel(KFOLD_SUMMARY_PATH)}")
