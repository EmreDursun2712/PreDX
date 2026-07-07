"""Weighted metrics must match sklearn's sample_weight and a brute-force check."""
import numpy as np
from sklearn.metrics import roc_auc_score

from src.eval.survey_weighted import (
    weighted_auroc,
    weighted_brier,
    weighted_prevalence,
)


def _brute_auc(y, p, w):
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    num = den = 0.0
    for i in pos:
        for j in neg:
            num += w[i] * w[j] * ((p[i] > p[j]) + 0.5 * (p[i] == p[j]))
            den += w[i] * w[j]
    return num / den


def test_unweighted_equals_sklearn():
    rng = np.random.default_rng(2)
    n = 300
    y = rng.integers(0, 2, n)
    p = np.round(rng.random(n), 2)  # ties on purpose
    assert abs(weighted_auroc(y, p, np.ones(n)) - roc_auc_score(y, p)) < 1e-9


def test_weighted_matches_bruteforce_and_sklearn():
    rng = np.random.default_rng(3)
    n = 250
    y = rng.integers(0, 2, n)
    p = np.round(rng.random(n), 2)
    w = rng.uniform(0.5, 5, n)
    mine = weighted_auroc(y, p, w)
    assert abs(mine - _brute_auc(y, p, w)) < 1e-9
    assert abs(mine - roc_auc_score(y, p, sample_weight=w)) < 1e-9


def test_weighted_prevalence_and_brier():
    y = np.array([1, 0, 1, 0])
    w = np.array([3.0, 1.0, 1.0, 1.0])
    assert abs(weighted_prevalence(y, w) - 4.0 / 6.0) < 1e-9
    p = np.array([1.0, 0.0, 1.0, 0.0])
    assert abs(weighted_brier(y, p, w) - 0.0) < 1e-9
