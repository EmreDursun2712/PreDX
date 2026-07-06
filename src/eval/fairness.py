"""Fairness mitigation: group-specific thresholds + per-group recalibration.

The subgroup-equity audit (`subgroup_audit.py`) *measures* disparities but does
not *act* on them. It found two real issues: (1) a fixed 0.5 threshold sits poorly
for older adults, where prevalence is very high, and (2) calibration/discrimination
differ by race. This module supplies the two standard post-hoc mitigations and
re-audits the result:

  * **Group-specific decision thresholds** — pick the operating threshold per group
    (Youden-optimal) instead of a single global 0.5, improving balanced accuracy
    where the base rate is skewed. (Threshold-independent AUROC is unchanged.)
  * **Per-group recalibration** — fit an isotonic map per group so that a predicted
    "30%" means the same thing in every subgroup, reducing per-group Brier/ECE.

These operate on arrays `(y_true, proba, group)`, so they are model-agnostic and
unit-testable without loading a trained model.

NOTE: recalibration here is fit and evaluated on the same array for a *demonstration*
audit; a deployment must fit the per-group maps on a separate calibration split
(as `calibration_cv.py` already does globally).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss

from src.eval.clinical_utility import best_threshold, operating_point

MIN_GROUP = 30  # below this a group falls back to the global threshold / no recal


def group_thresholds(y_true, proba, group, criterion="youden", default=0.5) -> dict:
    """Youden-optimal decision threshold per group (global default if too small)."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    g = np.asarray(group)
    out = {}
    for gv in pd.unique(g):
        mask = g == gv
        if mask.sum() < MIN_GROUP or len(np.unique(y[mask])) < 2:
            out[gv] = default
        else:
            out[gv] = float(best_threshold(y[mask], p[mask], criterion)["threshold"])
    return out


def apply_group_thresholds(proba, group, thresholds, default=0.5) -> np.ndarray:
    """Binary predictions using each group's own threshold."""
    p = np.asarray(proba, dtype=float)
    g = np.asarray(group)
    thr = np.array([thresholds.get(gv, default) for gv in g], dtype=float)
    return (p >= thr).astype(int)


def recalibrate_by_group(y_true, proba, group) -> np.ndarray:
    """Per-group isotonic recalibration (identity for groups that are too small)."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    g = np.asarray(group)
    out = p.copy()
    for gv in pd.unique(g):
        mask = g == gv
        if mask.sum() < MIN_GROUP or len(np.unique(y[mask])) < 2:
            continue
        iso = IsotonicRegression(out_of_bounds="clip")
        out[mask] = iso.fit_transform(p[mask], y[mask])
    return out


def audit_mitigation(y_true, proba, group, criterion="youden") -> pd.DataFrame:
    """Per-group before/after table for the two mitigations.

    Columns: group, n, prevalence, threshold(group-specific),
      balanced_acc @0.5, balanced_acc @group-thr,
      Brier(raw), Brier(recalibrated).
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    g = np.asarray(group)

    thr = group_thresholds(y, p, g, criterion)
    p_recal = recalibrate_by_group(y, p, g)

    rows = []
    for gv in pd.unique(g):
        mask = g == gv
        yg, pg = y[mask], p[mask]
        n, pos = int(mask.sum()), int(yg.sum())
        two_classes = 0 < pos < n
        pred_05 = (pg >= 0.5).astype(int)
        pred_gt = (pg >= thr[gv]).astype(int)
        rows.append({
            "group": gv,
            "n": n,
            "prevalence": round(float(yg.mean()), 3),
            "threshold": round(float(thr[gv]), 3),
            "bal_acc_0.5": round(balanced_accuracy_score(yg, pred_05), 3) if two_classes else np.nan,
            "bal_acc_grp": round(balanced_accuracy_score(yg, pred_gt), 3) if two_classes else np.nan,
            "brier_raw": round(float(brier_score_loss(yg, pg)), 4) if two_classes else np.nan,
            "brier_recal": round(float(brier_score_loss(yg, p_recal[mask])), 4) if two_classes else np.nan,
        })
    df = pd.DataFrame(rows)
    df["bal_acc_gain"] = (df["bal_acc_grp"] - df["bal_acc_0.5"]).round(3)
    df["brier_gain"] = (df["brier_raw"] - df["brier_recal"]).round(4)
    return df


def equity_gap(table: pd.DataFrame, col: str) -> float:
    """Max−min disparity of a column across groups (smaller is fairer)."""
    vals = table[col].dropna()
    return float(vals.max() - vals.min()) if len(vals) > 1 else np.nan
