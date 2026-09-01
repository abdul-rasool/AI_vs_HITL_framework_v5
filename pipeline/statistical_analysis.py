import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments import RESULTS_DIR, TABLES_DIR, rel

import numpy as np
import pandas as pd

from unimodals.statistics_utils import paired_statistical_test

OUT_DIR = TABLES_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

AI_SUMMARY = RESULTS_DIR / "ai_exps" / "ai_combined_exps" / "cv_outputs" / "summary.json"
HITL_SUMMARY = RESULTS_DIR / "humanized_exps" / "humanized_combined_exps" / "cv_outputs" / "summary.json"


def load_summary(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def comment_5_small_n_note():
    """Comment 5: Print the small held-out set acknowledgment."""
    print("\n=== Comment 5: Small-N Acknowledgment ===")
    print("Pooled out-of-fold analysis: 100 video-level predictions across five folds; each fold held out 20 videos.")
    print("One misclassification changes the pooled accuracy by 0.01 (one percentage point).")
    print("All metrics are reported with 95% confidence intervals.")


def comment_5_ci_table(ai: dict, hitl: dict) -> pd.DataFrame:
    """Comment 5: Build a table of key metrics with 95% CIs for AI-only and HITL."""
    def ci_row(summary: dict, label: str) -> dict:
        ci = summary["confidence_intervals"]
        return {
            "Model": label,
            "Accuracy": f"{ci['accuracy']['metric']:.3f} ({ci['accuracy']['ci_lower']:.3f}-{ci['accuracy']['ci_upper']:.3f})",
            "Sensitivity": f"{ci['sensitivity']['metric']:.3f} ({ci['sensitivity']['ci_lower']:.3f}-{ci['sensitivity']['ci_upper']:.3f})",
            "Specificity": f"{ci['specificity']['metric']:.3f} ({ci['specificity']['ci_lower']:.3f}-{ci['specificity']['ci_upper']:.3f})",
            "F1": f"{ci['f1_score']['metric']:.3f} ({ci['f1_score']['ci_lower']:.3f}-{ci['f1_score']['ci_upper']:.3f})",
            "AUROC": f"{ci['auroc']['metric']:.3f} ({ci['auroc']['ci_lower']:.3f}-{ci['auroc']['ci_upper']:.3f})",
        }

    df = pd.DataFrame([ci_row(ai, "AI-only"), ci_row(hitl, "HITL")])
    print("\n--- Overall Metrics with 95% CI ---")
    print(df.to_string(index=False))
    return df


def comment_6_confusion_matrices(ai: dict, hitl: dict) -> pd.DataFrame:
    """Comment 6: Print and return aggregate + row-normalized confusion matrices."""
    print("\n=== Comment 6: Aggregate Confusion Matrices ===")

    def cm_pair(summary: dict, label: str):
        agg = np.array(summary["aggregate_confusion_matrix"])
        norm = np.array(summary["normalized_confusion_matrix"])
        cols = ["Pred NT", "Pred ASD"]
        idx = ["True NT", "True ASD"]
        agg_df = pd.DataFrame(agg, columns=cols, index=idx)
        norm_df = pd.DataFrame(norm.round(3), columns=cols, index=idx)
        print(f"\nAggregate CM ({label}) - raw counts summed across all folds:\n{agg_df}")
        print(f"\nRow-normalized CM ({label}) - sensitivity/specificity per row:\n{norm_df}")
        return agg_df, norm_df

    agg_ai, norm_ai = cm_pair(ai, "AI-only")
    agg_hitl, norm_hitl = cm_pair(hitl, "HITL")

    combined = pd.concat(
        {
            "AI_aggregate": agg_ai,
            "AI_normalized": norm_ai,
            "HITL_aggregate": agg_hitl,
            "HITL_normalized": norm_hitl,
        }
    )
    return combined


def comment_7_paired_tests(ai: dict, hitl: dict) -> pd.DataFrame:
    """Comment 7: Paired Wilcoxon signed-rank tests across 5 CV folds."""
    print("\n=== Comment 7: Paired AI vs HITL Statistical Tests (Wilcoxon, N=5 folds) ===")
    metrics = ["accuracy", "precision", "recall", "f1_score", "auroc"]
    rows = []
    for m in metrics:
        ai_vals = ai["per_fold_metrics"][m]
        hitl_vals = hitl["per_fold_metrics"][m]
        result = paired_statistical_test(ai_vals, hitl_vals)
        rows.append(
            {
                "Metric": m,
                "Mean AI": round(result["mean_ai"], 4),
                "Mean HITL": round(result["mean_hitl"], 4),
                "Mean Diff (AI-HITL)": round(result["mean_diff"], 4),
                "Wilcoxon p-value": round(result["p_value"], 4),
                "Significant (a=0.05)": result["significant"],
            }
        )

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(
        "\nNote: With N=5 folds, statistical power is limited. "
        "p-values indicate whether observed differences exceed noise."
    )
    return df


if __name__ == "__main__":
    ai = load_summary(AI_SUMMARY)
    hitl = load_summary(HITL_SUMMARY)

    comment_5_small_n_note()
    ci_df = comment_5_ci_table(ai, hitl)
    cm_df = comment_6_confusion_matrices(ai, hitl)
    paired_df = comment_7_paired_tests(ai, hitl)

    ci_df.to_csv(OUT_DIR / "overall_metrics_ci.csv", index=False)
    cm_df.to_csv(OUT_DIR / "confusion_matrices.csv")
    paired_df.to_csv(OUT_DIR / "paired_wilcoxon.csv", index=False)

    print(f"\nSaved tables to {rel(OUT_DIR)}/")
    print("  - overall_metrics_ci.csv  (Comment 5: metrics + 95% CI)")
    print("  - confusion_matrices.csv  (Comment 6: aggregate + normalized CMs)")
    print("  - paired_wilcoxon.csv     (Comment 7: paired Wilcoxon tests)")
