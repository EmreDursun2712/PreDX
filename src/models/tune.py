"""Nested cross-validation + hyperparameter search.

The baseline trains on a single 80/20 split with fixed hyperparameters, so its
bootstrap CIs capture only *test-set* noise — not the variance from the training
split or from the hyperparameter choice. This module closes that gap:

  * `tune_hyperparams` — inner-CV search for the best hyperparameters. Uses
    **Optuna** (TPE) when installed, otherwise falls back to scikit-learn's
    `RandomizedSearchCV`, so it runs with or without the extra dependency.
  * `nested_cv_score` — an **outer** StratifiedKFold that re-tunes inside each
    fold and scores on the held-out fold, giving an (almost) unbiased estimate of
    generalization performance with a spread across folds.

Estimator-agnostic: works for logistic regression, random forest and LightGBM.
LR/RF run with the base scientific stack; LightGBM is used only if importable.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import SEED
from src.features.imputation import build_preprocessor

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _HAS_OPTUNA = True
except Exception:
    _HAS_OPTUNA = False


def make_estimator(name: str):
    """Base estimator with fixed, non-searched settings."""
    if name == "logreg":
        return LogisticRegression(max_iter=1000, class_weight="balanced",
                                  solver="lbfgs", random_state=SEED)
    if name == "random_forest":
        return RandomForestClassifier(n_jobs=-1, class_weight="balanced",
                                      random_state=SEED)
    if name == "lightgbm":
        import lightgbm as lgb  # lazy: optional dependency
        return lgb.LGBMClassifier(n_jobs=-1, class_weight="balanced",
                                  random_state=SEED, verbose=-1)
    raise ValueError(name)


# Search spaces expressed once; consumed by both back-ends.
#   sklearn : distribution objects for RandomizedSearchCV (params keyed clf__*)
#   optuna  : a function(trial) -> {param: value}
_SKLEARN_SPACE = {
    "logreg": {"clf__C": loguniform(1e-3, 1e2)},
    "random_forest": {
        "clf__n_estimators": randint(200, 600),
        "clf__max_depth": randint(3, 20),
        "clf__min_samples_leaf": randint(1, 20),
    },
    "lightgbm": {
        "clf__n_estimators": randint(200, 800),
        "clf__learning_rate": loguniform(1e-2, 2e-1),
        "clf__num_leaves": randint(15, 128),
        "clf__min_child_samples": randint(5, 60),
    },
}


def _optuna_params(name: str, trial) -> dict:
    if name == "logreg":
        return {"clf__C": trial.suggest_float("clf__C", 1e-3, 1e2, log=True)}
    if name == "random_forest":
        return {
            "clf__n_estimators": trial.suggest_int("clf__n_estimators", 200, 600),
            "clf__max_depth": trial.suggest_int("clf__max_depth", 3, 20),
            "clf__min_samples_leaf": trial.suggest_int("clf__min_samples_leaf", 1, 20),
        }
    if name == "lightgbm":
        return {
            "clf__n_estimators": trial.suggest_int("clf__n_estimators", 200, 800),
            "clf__learning_rate": trial.suggest_float("clf__learning_rate", 1e-2, 2e-1, log=True),
            "clf__num_leaves": trial.suggest_int("clf__num_leaves", 15, 128),
            "clf__min_child_samples": trial.suggest_int("clf__min_child_samples", 5, 60),
        }
    raise ValueError(name)


def build_pipeline(name: str, features, categorical, numeric_impute="median") -> Pipeline:
    return Pipeline([
        ("pre", build_preprocessor(features, categorical, numeric_impute=numeric_impute)),
        ("clf", make_estimator(name)),
    ])


def tune_hyperparams(name, X, y, features, categorical, *,
                     n_trials=30, cv=5, scoring="roc_auc",
                     numeric_impute="median", seed=SEED, use_optuna=None):
    """Return (best_params, best_cv_score) from an inner hyperparameter search."""
    use_optuna = _HAS_OPTUNA if use_optuna is None else use_optuna
    pipe = build_pipeline(name, features, categorical, numeric_impute)
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)

    if use_optuna:
        def objective(trial):
            params = _optuna_params(name, trial)
            pipe.set_params(**params)
            return cross_val_score(pipe, X, y, cv=skf, scoring=scoring, n_jobs=-1).mean()

        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        return dict(study.best_params), float(study.best_value)

    search = RandomizedSearchCV(
        pipe, _SKLEARN_SPACE[name], n_iter=n_trials, scoring=scoring,
        cv=skf, random_state=seed, n_jobs=-1, refit=False,
    )
    search.fit(X, y)
    return dict(search.best_params_), float(search.best_score_)


def nested_cv_score(name, X, y, features, categorical, *,
                    outer=5, inner=3, n_trials=20, scoring="roc_auc",
                    numeric_impute="median", seed=SEED):
    """Outer StratifiedKFold with per-fold re-tuning → unbiased generalization."""
    outer_cv = StratifiedKFold(n_splits=outer, shuffle=True, random_state=seed)
    X = X.reset_index(drop=True)
    y = np.asarray(y)
    fold_scores, fold_params = [], []
    for k, (tr, te) in enumerate(outer_cv.split(X, y)):
        best_params, _ = tune_hyperparams(
            name, X.iloc[tr], y[tr], features, categorical,
            n_trials=n_trials, cv=inner, scoring=scoring,
            numeric_impute=numeric_impute, seed=seed + k,
        )
        pipe = build_pipeline(name, features, categorical, numeric_impute)
        pipe.set_params(**best_params)
        pipe.fit(X.iloc[tr], y[tr])
        from sklearn.metrics import roc_auc_score
        proba = pipe.predict_proba(X.iloc[te])[:, list(pipe.classes_).index(1)]
        fold_scores.append(float(roc_auc_score(y[te], proba)))
        fold_params.append(best_params)
    return {
        "model": name,
        "outer_folds": outer,
        "mean_auroc": float(np.mean(fold_scores)),
        "std_auroc": float(np.std(fold_scores)),
        "fold_scores": [round(s, 4) for s in fold_scores],
        "backend": "optuna" if _HAS_OPTUNA else "sklearn",
    }


def main():
    """Tune LR/RF (+ LightGBM if available) on the NHANES multi-cycle L3 model."""
    from src.config import (
        NHANES_CATEGORICAL,
        NHANES_LAYERS_MAIN,
        NHANES_LEAKAGE,
        NHANES_PROC,
        OUTPUTS,
    )
    csv = NHANES_PROC / "nhanes_all_cycles_main_imputed.csv"
    if not csv.exists():
        print(f"MISSING: {csv}\nRun: make data")
        sys.exit(1)
    df = pd.read_csv(csv)
    feats = [f for f in NHANES_LAYERS_MAIN["L3_+lifestyle"]
             if f in df.columns and f not in NHANES_LEAKAGE]
    X = df[feats].copy()
    y = df["target_binary"].astype(int).to_numpy()

    # Headline families only: logistic regression (interpretable baseline) and
    # LightGBM (headline). Random forest is dropped here — nested-CV re-tunes it
    # inside every fold, and RF on the 55k-row multi-cycle set makes the search
    # impractically slow while never being the reported headline model. Add it
    # back explicitly if a full three-family nested comparison is needed.
    models = ["logreg"]
    try:
        import lightgbm  # noqa: F401
        models.append("lightgbm")
    except Exception:
        print("(lightgbm not installed — tuning LR only)")

    print(f"Tuning backend: {'optuna' if _HAS_OPTUNA else 'sklearn RandomizedSearchCV'}")
    rows = []
    for m in models:
        print(f"  nested CV: {m} ...", flush=True)
        rows.append(nested_cv_score(m, X, y, feats, NHANES_CATEGORICAL,
                                    outer=5, inner=3, n_trials=20))
    res = pd.DataFrame(rows)
    out = OUTPUTS / "nested_cv_tuning.csv"
    res.to_csv(out, index=False)
    print(res.to_string(index=False))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
