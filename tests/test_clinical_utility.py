"""Operating points + decision-curve analysis."""
import numpy as np
from sklearn.metrics import precision_score, recall_score

from src.eval.clinical_utility import (
    best_threshold,
    decision_curve,
    net_benefit,
    operating_point,
    operating_point_table,
)


def _data(seed=1, n=1200):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    p = np.clip(0.5 * y + rng.normal(0.3, 0.25, n), 0, 1)
    return y, p


def test_sensitivity_specificity_match_sklearn():
    y, p = _data()
    op = operating_point(y, p, 0.5)
    pred = (p >= 0.5).astype(int)
    assert abs(op["sensitivity"] - recall_score(y, pred)) < 1e-4
    assert abs(op["ppv"] - precision_score(y, pred)) < 1e-4


def test_net_benefit_hand_calc_at_half():
    # at pt=0.5 the odds weight is 1 -> NB = (TP - FP)/N
    y, p = _data()
    tp = int(np.sum((p >= 0.5) & (y == 1)))
    fp = int(np.sum((p >= 0.5) & (y == 0)))
    assert abs(net_benefit(y, p, 0.5) - (tp - fp) / len(y)) < 1e-9


def test_treat_all_equals_prevalence_at_low_threshold():
    y, p = _data()
    dca = decision_curve(y, p)
    assert abs(dca.iloc[0]["nb_treat_all"] - y.mean()) < 0.01


def test_best_threshold_beats_or_ties_half_on_youden():
    y, p = _data()
    bt = best_threshold(y, p, "youden")
    assert bt["youden_j"] >= operating_point(y, p, 0.5)["youden_j"] - 1e-9


def test_operating_table_shape():
    y, p = _data()
    tbl = operating_point_table(y, p)
    assert {"sensitivity", "specificity", "ppv", "npv", "youden_j"} <= set(tbl.columns)
