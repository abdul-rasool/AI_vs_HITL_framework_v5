import numpy as np
from math import sqrt
from scipy.stats import norm, t, wilcoxon


def proportion_confidence_interval(successes, n, alpha=0.05):
    """Wilson score 95% CI for a binomial proportion."""
    if n == 0:
        return {"metric": np.nan, "ci_lower": np.nan, "ci_upper": np.nan}

    z = norm.ppf(1 - alpha / 2)
    phat = successes / n
    denom = 1 + z**2 / n
    centre = phat + z**2 / (2 * n)
    half_width = z * sqrt((phat * (1 - phat) + z**2 / (4 * n)) / n)

    lower = max(0.0, (centre - half_width) / denom)
    upper = min(1.0, (centre + half_width) / denom)
    return {"metric": phat, "ci_lower": lower, "ci_upper": upper}


def bootstrap_metric_ci(y_true, metric_fn, y_pred=None, y_score=None, n_bootstrap=2000, alpha=0.05, random_state=42):
    """Bootstrap 95% CI for an arbitrary metric (F1, AUROC, etc.)."""
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return {"metric": np.nan, "ci_lower": np.nan, "ci_upper": np.nan}

    rng = np.random.default_rng(random_state)
    if y_pred is not None:
        y_pred = np.asarray(y_pred)
    if y_score is not None:
        y_score = np.asarray(y_score)

    point_estimate = metric_fn(y_true, y_pred, y_score)

    idx = np.arange(len(y_true))
    samples = []
    for _ in range(n_bootstrap):
        sample_idx = rng.choice(idx, size=len(idx), replace=True)
        yt = y_true[sample_idx]
        yp = y_pred[sample_idx] if y_pred is not None else None
        ys = y_score[sample_idx] if y_score is not None else None
        if len(np.unique(yt)) < 2:
            continue
        score = metric_fn(yt, yp, ys)
        if np.isfinite(score):
            samples.append(score)

    if len(samples) == 0:
        return {"metric": point_estimate, "ci_lower": np.nan, "ci_upper": np.nan}

    lower = np.percentile(samples, 100 * alpha / 2)
    upper = np.percentile(samples, 100 * (1 - alpha / 2))
    return {"metric": point_estimate, "ci_lower": lower, "ci_upper": upper}


def mean_confidence_interval(values, alpha=0.05):
    """t-based CI for the mean of fold metrics."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = np.mean(arr).item() if n > 0 else np.nan
    if n < 2:
        return {"mean": mean, "ci_lower": np.nan, "ci_upper": np.nan}

    se = np.std(arr, ddof=1) / np.sqrt(n)
    margin = t.ppf(1 - alpha / 2, df=n - 1) * se
    return {"mean": mean, "ci_lower": mean - margin, "ci_upper": mean + margin}


def paired_statistical_test(ai_values, hitl_values):
    """Paired Wilcoxon signed-rank test (two-sided) comparing AI vs HITL fold metrics."""
    ai = np.asarray(ai_values, dtype=float)
    hitl = np.asarray(hitl_values, dtype=float)
    diff = ai - hitl

    if np.all(diff == 0):
        p_value = 1.0
    else:
        _, p_value = wilcoxon(ai, hitl, zero_method="wilcox")

    return {
        "mean_ai": np.mean(ai).item(),
        "mean_hitl": np.mean(hitl).item(),
        "mean_diff": np.mean(diff).item(),
        "p_value": float(p_value),
        "significant": p_value < 0.05,
    }
