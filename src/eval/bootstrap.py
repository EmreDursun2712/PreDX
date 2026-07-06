"""Bootstrap confidence intervals for held-out test predictions.

Fit each model once on the deterministic train split, then resample the TEST
set with replacement B times and recompute the metric. The 2.5/97.5 percentiles
give a 95% CI around the reported point estimate (standard non-parametric
bootstrap of the evaluation set for a fixed model; no retraining per resample).

Speed: AUROC uses a tie-aware rank formula (Mann-Whitney U), far faster than
calling sklearn in a 1000-iteration loop on the large BRFSS test set (~340k).
B is adaptive: large test sets give very narrow CIs, so fewer resamples suffice.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import label_binarize


def fast_auroc(y_true_bin, scores):
    """Tie-aware binary AUROC via Mann-Whitney U. nan if one class only."""
    y = np.asarray(y_true_bin)
    n_pos = y.sum()
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    r = rankdata(scores)
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def adaptive_B(n, B_max):
    if n <= 2_000:
        return B_max
    if n <= 20_000:
        return 400
    if n <= 100_000:
        return 300
    if n <= 200_000:
        return 200
    return 100


def bootstrap_ci(y_true, proba, *, multiclass, classes=None,
                 B=1000, alpha=0.05, seed=42):
    """Return {metric: (point, lo, hi, n_used)} via percentile bootstrap."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    n = len(y_true)
    Beff = adaptive_B(n, B)

    if multiclass:
        yb = label_binarize(y_true, classes=classes)
        point = {
            "AUROC_macro_ovr": float(np.nanmean(
                [fast_auroc(yb[:, i], proba[:, i]) for i in range(len(classes))])),
            "AUPRC_macro": float(average_precision_score(yb, proba, average="macro")),
        }
        metric_names = list(point.keys())
        samples = {m: [] for m in metric_names}
        for _ in range(Beff):
            idx = rng.integers(0, n, size=n)
            yb_b = yb[idx]
            if (yb_b.sum(axis=0) == 0).any():
                continue
            pr_b = proba[idx]
            aurocs = [fast_auroc(yb_b[:, i], pr_b[:, i]) for i in range(len(classes))]
            samples["AUROC_macro_ovr"].append(float(np.nanmean(aurocs)))
            samples["AUPRC_macro"].append(
                float(average_precision_score(yb_b, pr_b, average="macro")))
    else:
        y01 = y_true.astype(int)
        point = {
            "AUROC": fast_auroc(y01, proba),
            "AUPRC": float(average_precision_score(y01, proba)),
        }
        metric_names = list(point.keys())
        samples = {m: [] for m in metric_names}
        for _ in range(Beff):
            idx = rng.integers(0, n, size=n)
            yb_b = y01[idx]
            if yb_b.sum() == 0 or yb_b.sum() == yb_b.size:
                continue
            pr_b = proba[idx]
            samples["AUROC"].append(fast_auroc(yb_b, pr_b))
            samples["AUPRC"].append(float(average_precision_score(yb_b, pr_b)))

    out = {}
    lo_q, hi_q = 100 * (alpha / 2), 100 * (1 - alpha / 2)
    for m in metric_names:
        arr = np.asarray(samples[m], dtype=float)
        lo, hi = np.percentile(arr, [lo_q, hi_q])
        out[m] = (float(point[m]), float(lo), float(hi), int(len(arr)))
    return out
