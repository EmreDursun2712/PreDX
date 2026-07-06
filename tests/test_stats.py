"""DeLong test: AUROC must match sklearn; paired test must behave sanely."""
import numpy as np
from sklearn.metrics import roc_auc_score

from src.eval.stats import auroc_ci, delong_test


def _data(seed=0, n=1500):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    base = y + rng.normal(0, 1, n)
    pa = base + rng.normal(0, 0.5, n)   # stronger
    pb = base + rng.normal(0, 1.5, n)   # weaker
    return y, pa, pb


def test_auroc_matches_sklearn():
    y, pa, _ = _data()
    assert abs(auroc_ci(y, pa)["auroc"] - roc_auc_score(y, pa)) < 1e-9


def test_auroc_matches_sklearn_with_ties():
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([0.9, 0.9, 0.1, 0.5, 0.5, 0.1])
    assert abs(auroc_ci(y, p)["auroc"] - roc_auc_score(y, p)) < 1e-9


def test_ci_brackets_point():
    y, pa, _ = _data()
    r = auroc_ci(y, pa)
    assert r["ci_low"] < r["auroc"] < r["ci_high"]


def test_identical_models_not_significant():
    y, pa, _ = _data()
    t = delong_test(y, pa, pa)
    assert abs(t["diff"]) < 1e-9 and t["p_value"] > 0.99 and not t["significant"]


def test_stronger_model_is_significant():
    y, pa, pb = _data()
    t = delong_test(y, pa, pb)
    assert t["diff"] > 0 and t["p_value"] < 0.01 and t["significant"]
