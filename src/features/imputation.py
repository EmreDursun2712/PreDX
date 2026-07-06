"""Configurable preprocessing with a choice of imputation strategy.

The baseline pipeline fills numerics with the **median** and categoricals with
the **mode**. For columns with heavy missingness (triglycerides ~53%, alcohol
~45%) that collapses real variability and weakens signal. This module adds a
**MICE** option (`IterativeImputer` — multivariate, models each column from the
others) so the two can be compared head-to-head.

Both strategies impute **inside** the pipeline, so fitting still cannot leak
across the train/test boundary — the project's core integrity guarantee is kept.

`build_preprocessor(...)` is a drop-in replacement for the ad-hoc
`make_preprocessor` in the training scripts, with `numeric_impute` switchable.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# IterativeImputer is still behind the experimental flag import in scikit-learn.
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

SEED = 42


def _numeric_imputer(strategy: str):
    """Return the numeric imputation step for the requested strategy."""
    if strategy in ("median", "mean", "most_frequent"):
        return SimpleImputer(strategy=strategy)
    if strategy in ("mice", "iterative"):
        # Modest, deterministic MICE: each feature regressed on the others.
        return IterativeImputer(
            max_iter=10, random_state=SEED, sample_posterior=False,
            initial_strategy="median",
        )
    raise ValueError(f"unknown numeric_impute strategy: {strategy!r}")


def build_preprocessor(
    features, categorical, *,
    numeric_impute: str = "median",
    scale: bool = True,
) -> ColumnTransformer:
    """ColumnTransformer: impute+scale numerics, impute+one-hot categoricals.

    Parameters
    ----------
    features : iterable of column names entering the model.
    categorical : set/collection of names that are categorical.
    numeric_impute : "median" (baseline) | "mice" | "mean" | "most_frequent".
    scale : standardize numerics (kept True for parity with the baseline).
    """
    cat = [c for c in features if c in categorical]
    num = [c for c in features if c not in categorical]

    num_steps = [("imp", _numeric_imputer(numeric_impute))]
    if scale:
        num_steps.append(("sc", StandardScaler()))

    return ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]), cat),
    ])
