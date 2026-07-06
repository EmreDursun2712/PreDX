"""Configurable preprocessor: both strategies must eliminate NaNs and keep shape."""
import numpy as np
import pandas as pd

from src.features.imputation import build_preprocessor


def _frame():
    return pd.DataFrame({
        "age": [30, np.nan, 50, 40, np.nan, 60, 45, 33],
        "bmi": [25, 30, np.nan, 28, 22, np.nan, 27, 31],
        "sex": [1, 2, 1, np.nan, 2, 1, 2, 1],
    })


def test_median_leaves_no_nan():
    df = _frame()
    pre = build_preprocessor(df.columns, categorical={"sex"}, numeric_impute="median")
    out = np.asarray(pre.fit_transform(df), dtype=float)
    assert not np.isnan(out).any()


def test_mice_leaves_no_nan():
    df = _frame()
    pre = build_preprocessor(df.columns, categorical={"sex"}, numeric_impute="mice")
    out = np.asarray(pre.fit_transform(df), dtype=float)
    assert not np.isnan(out).any()


def test_unknown_strategy_raises():
    df = _frame()
    try:
        build_preprocessor(df.columns, categorical={"sex"}, numeric_impute="bogus")
    except ValueError:
        return
    raise AssertionError("expected ValueError for unknown strategy")


def test_feature_names_split_num_cat():
    df = _frame()
    pre = build_preprocessor(df.columns, categorical={"sex"}, numeric_impute="median")
    pre.fit(df)
    names = list(pre.get_feature_names_out())
    assert any(n.startswith("num__") for n in names)
    assert any(n.startswith("cat__sex") for n in names)
