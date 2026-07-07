"""Group-specific thresholds + per-group recalibration."""
import numpy as np

from src.eval.fairness import (
    audit_mitigation,
    equity_gap,
    group_thresholds,
    recalibrate_by_group,
)


def _skewed_groups(seed=4, n=800):
    rng = np.random.default_rng(seed)
    yA = (rng.random(n) < 0.2).astype(int)
    pA = np.clip(0.2 + 0.5 * yA + rng.normal(0, 0.2, n), 0, 1)
    yB = (rng.random(n) < 0.7).astype(int)
    pB = np.clip(0.15 + 0.4 * yB + rng.normal(0, 0.2, n), 0, 1)  # miscalibrated low
    y = np.r_[yA, yB]
    p = np.r_[pA, pB]
    g = np.r_[["A"] * n, ["B"] * n]
    return y, p, g


def test_group_thresholds_differ_with_base_rate():
    y, p, g = _skewed_groups()
    thr = group_thresholds(y, p, g)
    assert thr["B"] < thr["A"]  # higher-prevalence group gets a lower threshold


def test_group_thresholds_shrink_balacc_gap():
    y, p, g = _skewed_groups()
    tab = audit_mitigation(y, p, g)
    assert equity_gap(tab, "bal_acc_grp") <= equity_gap(tab, "bal_acc_0.5") + 1e-9


def test_recalibration_does_not_worsen_brier():
    y, p, g = _skewed_groups()
    pr = recalibrate_by_group(y, p, g)
    # in-sample isotonic can only reduce/keep squared error per group
    for gv in ["A", "B"]:
        m = g == gv
        assert np.mean((pr[m] - y[m]) ** 2) <= np.mean((p[m] - y[m]) ** 2) + 1e-9


def test_small_group_falls_back_to_default():
    y = np.array([1, 0, 1])
    p = np.array([0.9, 0.1, 0.8])
    g = np.array(["tiny", "tiny", "tiny"])
    assert group_thresholds(y, p, g, default=0.5)["tiny"] == 0.5
