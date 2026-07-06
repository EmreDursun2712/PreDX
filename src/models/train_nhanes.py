"""NHANES J: Main (leakage-free) + Extended (diagnosis-aware) layered modeling."""
from __future__ import annotations
import sys, json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import shap

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import (NHANES_PROC, OUTPUTS, FIGURES, SEED,
                         CLASSES_3, CLASSES_BIN,
                         NHANES_LAYERS_MAIN, NHANES_LAYERS_EXTENDED,
                         NHANES_CATEGORICAL, NHANES_LEAKAGE)
from src.eval.metrics import (predict_proba_aligned, score_multiclass,
                                score_binary, plot_confusion, plot_roc_multi,
                                plot_roc_binary, plot_calibration)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_preprocessor(features):
    cat = [c for c in features if c in NHANES_CATEGORICAL]
    num = [c for c in features if c not in NHANES_CATEGORICAL]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc",  StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


def model_factory(name, multiclass=True):
    if name == "logreg":
        # sklearn 1.7+ removed `multi_class` (lbfgs auto-multinomial);
        # sklearn 1.8 deprecated `n_jobs` on LogisticRegression.
        return LogisticRegression(
            max_iter=500, class_weight="balanced",
            solver="lbfgs", random_state=SEED)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=2, n_jobs=-1,
            class_weight="balanced", random_state=SEED)
    if name == "lightgbm":
        return lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            min_child_samples=15, n_jobs=-1,
            class_weight="balanced", random_state=SEED, verbose=-1)
    raise ValueError(name)


def run_layered(df, layers, target_col, classes, multiclass, tag):
    print(f"\n=== {tag} ===")
    rows = []
    feats_all = sorted(set(sum(layers.values(), [])))
    feats_all = [c for c in feats_all if c in df.columns]
    X = df[feats_all].copy()
    y = df[target_col]
    # Cast numeric targets (e.g., binary 0/1) to int; leave string targets alone.
    # pandas 3.0+ uses string[pyarrow] dtype, not object — old `!= object` check
    # mis-fires here, so use is_numeric_dtype.
    if pd.api.types.is_numeric_dtype(y):
        y = y.astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    print(f"Train: {X_tr.shape}  Test: {X_te.shape}")

    last_lgbm_pipe = None
    for layer_name, feats in layers.items():
        feats = [f for f in feats if f in df.columns]
        # leakage guard for main model
        if "+diagnosis_aware" not in layer_name:
            feats = [f for f in feats if f not in NHANES_LEAKAGE
                     and f not in {"doctor_diabetes","doctor_prediabetes",
                                    "health_risk_diabetes","insulin_now","diabetes_pills"}]
        for model_name in ["logreg", "random_forest", "lightgbm"]:
            print(f"  fitting {layer_name:25s} {model_name:14s}", flush=True)
            pipe = Pipeline([("pre", make_preprocessor(feats)),
                             ("clf", model_factory(model_name, multiclass))])
            pipe.fit(X_tr[feats], y_tr)

            if multiclass:
                proba = predict_proba_aligned(pipe, X_te[feats], classes)
                metrics = score_multiclass(y_te, proba, classes)
            else:
                proba_pos = pipe.predict_proba(X_te[feats])[:, list(pipe.classes_).index(1)]
                metrics = score_binary(y_te.values, proba_pos)

            metrics["layer"] = layer_name
            metrics["model"] = model_name
            metrics["n_features"] = len(feats)
            rows.append(metrics)

            if model_name == "lightgbm":
                last_lgbm_pipe = (pipe, feats, X_te.copy())
                stem = f"nhanes_{tag}_{layer_name}_lgbm"
                if multiclass:
                    plot_roc_multi(y_te.values, proba, classes,
                                    f"NHANES {tag} | {layer_name} | LightGBM",
                                    FIGURES / f"{stem}_roc.png")
                    y_pred_lbl = np.array(classes)[proba.argmax(axis=1)]
                    plot_confusion(y_te.values, y_pred_lbl, classes,
                                    f"NHANES {tag} | {layer_name} | LightGBM",
                                    FIGURES / f"{stem}_confusion.png")
                else:
                    plot_roc_binary(y_te.values, proba_pos,
                                    f"NHANES {tag} | {layer_name} | LightGBM",
                                    FIGURES / f"{stem}_roc.png")
                    plot_calibration(y_te.values, proba_pos,
                                      f"Calibration: {tag} {layer_name}",
                                      FIGURES / f"{stem}_calibration.png")
                joblib.dump(pipe, OUTPUTS / f"model_nhanes_{tag}_{layer_name}_lgbm.joblib")

    # SHAP on the largest LightGBM
    if last_lgbm_pipe is not None:
        try:
            pipe, feats, X_te = last_lgbm_pipe
            pre = pipe.named_steps["pre"]
            clf = pipe.named_steps["clf"]
            Xp = pre.transform(X_te[feats])
            fn = pre.get_feature_names_out()
            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(Xp)
            shap.summary_plot(sv, Xp, feature_names=fn,
                              plot_type="bar",
                              class_names=classes if multiclass else None,
                              show=False, max_display=15)
            plt.tight_layout()
            plt.savefig(FIGURES / f"nhanes_{tag}_shap_bar.png", dpi=120, bbox_inches="tight")
            plt.close()
            print(f"  shap -> nhanes_{tag}_shap_bar.png")
        except Exception as e:
            print(f"  SHAP failed: {e}")

    return pd.DataFrame(rows)


def main():
    csv = NHANES_PROC / "nhanes_2017_2018_main_imputed.csv"
    if not csv.exists():
        print(f"MISSING: {csv}")
        print("Run: python -m src.data.nhanes_download && python -m src.data.nhanes_clean")
        sys.exit(1)
    df = pd.read_csv(csv)
    print("NHANES rows:", df.shape)

    all_rows = []
    # Main, 3-class
    r = run_layered(df, NHANES_LAYERS_MAIN, "target_3class", CLASSES_3,
                    multiclass=True, tag="main_3class")
    all_rows.append(r)

    # Main, binary
    r = run_layered(df, NHANES_LAYERS_MAIN, "target_binary", CLASSES_BIN,
                    multiclass=False, tag="main_binary")
    all_rows.append(r)

    # Extended (diagnosis-aware comparison model — leakage-aware)
    r = run_layered(df, NHANES_LAYERS_EXTENDED, "target_3class", CLASSES_3,
                    multiclass=True, tag="extended_3class")
    all_rows.append(r)

    results = pd.concat(all_rows, ignore_index=True)
    out = OUTPUTS / "nhanes_layered_results.csv"
    results.to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
