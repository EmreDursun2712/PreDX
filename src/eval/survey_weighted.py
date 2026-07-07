"""Survey-weighted evaluation for population-representative estimates.

BRFSS and NHANES are complex probability samples: each respondent carries a
sampling weight (NHANES `WTMEC2YR`, BRFSS `_LLCPWT`) and belongs to a stratum and
a primary sampling unit (PSU: NHANES `SDMVSTRA` / `SDMVPSU`). The baseline
pipeline ignores these, so its numbers describe *the respondent pool*, not the US
population — a headline limitation of the project.

This module provides:
  * weighted prevalence, AUROC, and Brier score, and
  * a **stratified cluster bootstrap** (resample PSUs within strata with
    replacement — the standard design-consistent variance estimator) for CIs.

Weighted AUROC uses the tie-corrected weighted Mann-Whitney statistic, computed
in O(n log n).

Pure numpy/pandas — runnable without LightGBM/SHAP.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def weighted_prevalence(y, w) -> float:
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    return float(np.sum(w * y) / np.sum(w))


def weighted_brier(y, proba, w) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(proba, dtype=float)
    w = np.asarray(w, dtype=float)
    return float(np.sum(w * (p - y) ** 2) / np.sum(w))


def weighted_auroc(y, proba, w) -> float:
    """Tie-corrected weighted AUROC (weighted Mann-Whitney U), O(n log n).

    AUC = sum_{i in +, j in -} w_i w_j (1[p_i>p_j] + 0.5*1[p_i==p_j]) / (W+ * W-)
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(proba, dtype=float)
    w = np.asarray(w, dtype=float)
    pos = y == 1
    neg = ~pos
    Wp = w[pos].sum()
    Wn = w[neg].sum()
    if Wp == 0 or Wn == 0:
        return np.nan

    order = np.argsort(p, kind="mergesort")
    ps, ys, ws = p[order], y[order], w[order]

    num = 0.0
    cum_neg_below = 0.0
    i = 0
    n = len(ps)
    while i < n:
        j = i
        while j < n and ps[j] == ps[i]:
            j += 1
        block = slice(i, j)
        wp_s = ws[block][ys[block] == 1].sum()  # positive weight at this score
        wn_s = ws[block][ys[block] == 0].sum()  # negative weight at this score
        num += wp_s * (cum_neg_below + 0.5 * wn_s)
        cum_neg_below += wn_s
        i = j
    return float(num / (Wp * Wn))


# ── design-consistent bootstrap ──────────────────────────────────────────────

def stratified_cluster_bootstrap(
    df: pd.DataFrame, metric_fn, *,
    y_col: str, p_col: str, w_col: str,
    strata_col: str, psu_col: str,
    B: int = 500, alpha: float = 0.05, seed: int = 42,
) -> dict:
    """Percentile CI for a weighted metric via stratified PSU resampling.

    Within each stratum, resample its PSUs with replacement (Rao–Wu style), keep
    all rows of the drawn PSUs, then recompute the weighted metric. This is the
    standard way to get design-consistent variance for a complex survey.

    `metric_fn(y, p, w) -> float`.
    """
    rng = np.random.default_rng(seed)
    y = df[y_col].to_numpy()
    p = df[p_col].to_numpy()
    w = df[w_col].to_numpy()
    point = float(metric_fn(y, p, w))

    # Pre-index rows by (stratum, psu).
    groups = df.groupby([strata_col, psu_col]).indices  # {(s,psu): row_idx array}
    strata_to_psus: dict = {}
    for (s, psu) in groups:
        strata_to_psus.setdefault(s, []).append((s, psu))

    samples = []
    for _ in range(B):
        take = []
        for s, psu_keys in strata_to_psus.items():
            k = len(psu_keys)
            if k == 0:
                continue
            picks = rng.integers(0, k, size=k)  # resample PSUs w/ replacement
            for idx in picks:
                take.append(groups[psu_keys[idx]])
        rows = np.concatenate(take)
        val = metric_fn(y[rows], p[rows], w[rows])
        if val == val:  # not nan
            samples.append(float(val))

    arr = np.asarray(samples, dtype=float)
    lo, hi = np.percentile(arr, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "B_effective": int(len(arr)),
    }


def weighted_report(
    df: pd.DataFrame, *,
    y_col: str, p_col: str, w_col: str,
    strata_col: str, psu_col: str,
    B: int = 500, seed: int = 42,
) -> pd.DataFrame:
    """Unweighted vs weighted prevalence/AUROC/Brier with design-based CIs."""
    y = df[y_col].to_numpy()
    p = df[p_col].to_numpy()
    w = df[w_col].to_numpy()
    ones = np.ones_like(w, dtype=float)

    rows = []
    metrics: list[tuple[str, Callable[..., float]]] = [
        ("prevalence", weighted_prevalence),
        ("AUROC", weighted_auroc),
        ("Brier", weighted_brier),
    ]
    for name, fn in metrics:
        unw = fn(y, p, ones) if name != "prevalence" else weighted_prevalence(y, ones)
        wt = stratified_cluster_bootstrap(
            df, (lambda a, b, c, _fn=fn: _fn(a, b, c)) if name != "prevalence"
            else (lambda a, b, c: weighted_prevalence(a, c)),
            y_col=y_col, p_col=p_col, w_col=w_col,
            strata_col=strata_col, psu_col=psu_col, B=B, seed=seed,
        )
        rows.append({
            "metric": name,
            "unweighted": round(float(unw), 4),
            "weighted": round(wt["point"], 4),
            "weighted_ci_low": round(wt["ci_low"], 4),
            "weighted_ci_high": round(wt["ci_high"], 4),
        })
    return pd.DataFrame(rows)
