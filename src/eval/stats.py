"""Statistical tests for model comparison.

The headline tool is **DeLong's test** for comparing two ROC AUCs computed on the
*same* test set (correlated). The project's layered story ("L3 > L2 > L1") and the
"leakage-free vs diagnosis-aware ceiling" claim currently rest on *overlapping
bootstrap CIs*, which is a weaker, informal argument. DeLong gives a proper paired
p-value for "is AUROC_A significantly different from AUROC_B on these same
patients?" and an exact CI for a single AUROC.

Implementation is the fast O(n log n) midrank algorithm (DeLong 1988; Sun & Xu
2014), so it is cheap even on the ~340k-row BRFSS test set.

Pure numpy/scipy — no LightGBM/SHAP needed.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def _midrank(x: np.ndarray) -> np.ndarray:
    """Midranks of x (ties share the average rank), 1-indexed."""
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=float)
    out[order] = t
    return out


def _fast_delong(preds_sorted: np.ndarray, m: int):
    """Fast DeLong for k predictors on one label vector.

    Parameters
    ----------
    preds_sorted : (k, N) array, columns ordered so the m positives come first.
    m : number of positive samples.

    Returns
    -------
    aucs : (k,) AUROC per predictor.
    cov  : (k, k) covariance matrix of the AUROC estimates.
    """
    k, N = preds_sorted.shape
    n = N - m
    pos = preds_sorted[:, :m]
    neg = preds_sorted[:, m:]

    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, N))
    for r in range(k):
        tx[r] = _midrank(pos[r])
        ty[r] = _midrank(neg[r])
        tz[r] = _midrank(preds_sorted[r])

    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n            # placement values on positives
    v10 = 1.0 - (tz[:, m:] - ty) / m      # placement values on negatives
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    # np.cov collapses to a scalar for k=1; keep matrix shape.
    cov = np.atleast_2d(cov)
    return aucs, cov


def _structure(y_true, *probs):
    """Sort samples so positives come first; stack predictors as rows."""
    y = np.asarray(y_true).astype(int)
    if set(np.unique(y).tolist()) - {0, 1}:
        raise ValueError("y_true must be binary 0/1")
    order = np.argsort(-y, kind="stable")  # 1s before 0s
    m = int(y.sum())
    if m == 0 or m == len(y):
        raise ValueError("need both classes present")
    preds = np.vstack([np.asarray(p, dtype=float)[order] for p in probs])
    return preds, m


def auroc_ci(y_true, proba, alpha: float = 0.05) -> dict:
    """Single-model AUROC with a DeLong (asymptotic) confidence interval."""
    preds, m = _structure(y_true, proba)
    aucs, cov = _fast_delong(preds, m)
    auc = float(aucs[0])
    se = float(np.sqrt(cov[0, 0]))
    z = stats.norm.ppf(1 - alpha / 2)
    lo, hi = auc - z * se, auc + z * se
    return {
        "auroc": auc,
        "se": se,
        "ci_low": float(max(0.0, lo)),
        "ci_high": float(min(1.0, hi)),
        "alpha": alpha,
    }


def delong_test(y_true, proba_a, proba_b, alpha: float = 0.05) -> dict:
    """Paired DeLong test: is AUROC(A) different from AUROC(B) on the same set?

    Returns AUROCs, their difference, a two-sided p-value, and a CI for the
    difference. p < alpha => the two models discriminate significantly differently.
    """
    preds, m = _structure(y_true, proba_a, proba_b)
    aucs, cov = _fast_delong(preds, m)
    auc_a, auc_b = float(aucs[0]), float(aucs[1])
    diff = auc_a - auc_b
    var_diff = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    se = float(np.sqrt(var_diff)) if var_diff > 0 else 0.0
    if se == 0.0:
        z, p = 0.0, 1.0
    else:
        z = diff / se
        p = float(2 * stats.norm.sf(abs(z)))
    zc = stats.norm.ppf(1 - alpha / 2)
    return {
        "auroc_a": auc_a,
        "auroc_b": auc_b,
        "diff": float(diff),
        "se_diff": se,
        "z": float(z),
        "p_value": p,
        "ci_low": float(diff - zc * se),
        "ci_high": float(diff + zc * se),
        "significant": bool(p < alpha),
    }
