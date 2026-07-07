"""Clinical-utility evaluation: operating points + decision-curve analysis.

AUROC answers "can the model rank patients?" but a *screening* tool makes a
binary refer/don't-refer decision at a chosen probability threshold, and its
value depends on the cost trade-off between missing a case (false negative) and
over-referring (false positive). Two standard clinical tools address this:

1. **Operating-point table** — sensitivity, specificity, PPV, NPV, F1 at a set of
   thresholds, plus the Youden-optimal threshold. This is what you actually set
   in deployment.
2. **Decision-curve analysis (DCA)** — net benefit across the plausible range of
   threshold probabilities, versus the "treat all" and "treat none" defaults
   (Vickers & Elkin 2006). A model is clinically useful only where its net-benefit
   curve sits above both defaults.

Pure numpy/pandas/sklearn — runnable without LightGBM/SHAP.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def confusion_at(y_true, proba, threshold: float):
    """Counts (tp, fp, fn, tn) when predicting positive iff proba >= threshold."""
    y = np.asarray(y_true).astype(int)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    return tp, fp, fn, tn


def operating_point(y_true, proba, threshold: float) -> dict:
    """Full set of screening metrics at one threshold."""
    tp, fp, fn, tn = confusion_at(y_true, proba, threshold)
    sens = tp / (tp + fn) if (tp + fn) else np.nan          # recall / TPR
    spec = tn / (tn + fp) if (tn + fp) else np.nan          # TNR
    ppv = tp / (tp + fp) if (tp + fp) else np.nan           # precision
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    f1 = (2 * ppv * sens / (ppv + sens)) if (ppv and sens and (ppv + sens)) else np.nan
    return {
        "threshold": round(float(threshold), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "ppv": round(ppv, 4) if ppv == ppv else np.nan,
        "npv": round(npv, 4) if npv == npv else np.nan,
        "f1": round(f1, 4) if f1 == f1 else np.nan,
        "youden_j": round((sens + spec - 1), 4) if (sens == sens and spec == spec) else np.nan,
        "flagged_rate": round((tp + fp) / len(y_true), 4),
    }


def operating_point_table(y_true, proba, thresholds=None) -> pd.DataFrame:
    """Screening metrics across a grid of thresholds (default 0.05..0.95)."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    return pd.DataFrame([operating_point(y_true, proba, t) for t in thresholds])


def best_threshold(y_true, proba, criterion: str = "youden") -> dict:
    """Threshold maximizing a criterion over the observed score grid.

    criterion: "youden" (sens+spec-1) or "f1".
    """
    scores = np.unique(np.asarray(proba))
    # candidate thresholds just above each distinct score + the extremes
    cands = np.concatenate([[0.0], scores, [1.0]])
    best, best_val = None, -np.inf
    for t in cands:
        op = operating_point(y_true, proba, t)
        val = op["youden_j"] if criterion == "youden" else op["f1"]
        if val == val and val > best_val:
            best_val, best = val, op
    # cands always contains 0.0 and 1.0, so best is set unless every score is NaN;
    # fall back to the 0.5 operating point to keep a concrete dict return.
    if best is None:
        best = operating_point(y_true, proba, 0.5)
    return best


def net_benefit(y_true, proba, pt: float) -> float:
    """Net benefit of the model at threshold probability `pt` (Vickers 2006).

    NB = TP/N - FP/N * (pt / (1 - pt))
    """
    n = len(y_true)
    if n == 0 or pt >= 1.0:
        return np.nan
    tp, fp, _, _ = confusion_at(y_true, proba, pt)
    return tp / n - fp / n * (pt / (1 - pt))


def decision_curve(y_true, proba, thresholds=None) -> pd.DataFrame:
    """Decision-curve analysis: net benefit of model vs treat-all vs treat-none.

    Returns a frame with columns: threshold, nb_model, nb_treat_all, nb_treat_none(=0).
    """
    if thresholds is None:
        thresholds = np.round(np.arange(0.01, 0.991, 0.01), 3)
    y = np.asarray(y_true).astype(int)
    prev = float(y.mean())
    rows = []
    for pt in thresholds:
        w = pt / (1 - pt)
        nb_all = prev - (1 - prev) * w          # treat everyone
        rows.append({
            "threshold": float(pt),
            "nb_model": net_benefit(y, proba, pt),
            "nb_treat_all": nb_all,
            "nb_treat_none": 0.0,
        })
    return pd.DataFrame(rows)


def plot_decision_curve(dca: pd.DataFrame, title: str, out_path: Path):
    """Render a decision curve (model vs the two default strategies)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(dca["threshold"], dca["nb_model"], label="Model", lw=2)
    ax.plot(dca["threshold"], dca["nb_treat_all"], "--", color="#888", label="Treat all")
    ax.plot(dca["threshold"], dca["nb_treat_none"], ":", color="#444", label="Treat none")
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title(title)
    lo = float(np.nanmin(dca["nb_model"]))
    ax.set_ylim(min(-0.02, lo), max(0.02, float(dca["nb_treat_all"].iloc[0])) + 0.02)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
