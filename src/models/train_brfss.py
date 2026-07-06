"""BRFSS layered modeling: 4 layers x 3 model families x 2 targets."""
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import (BRFSS_DIR, OUTPUTS, FIGURES, SEED,
                         CLASSES_3, CLASSES_BIN,
                         BRFSS_LAYERS, BRFSS_LAYERS_EXT, BRFSS_CATEGORICAL)
from src.eval.metrics import (predict_proba_aligned, score_multiclass,
                                score_binary, plot_confusion, plot_roc_multi,
                                plot_roc_binary, plot_calibration)

LABEL_3 = {0: "Normal", 1: "Prediabetes", 2: "Diabetes"}


def make_preprocessor(features):
    cat = [c for c in features if c in BRFSS_CATEGORICAL]
    num = [c for c in features if c not in BRFSS_CATEGORICAL]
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
            max_iter=300, class_weight="balanced",
            solver="lbfgs", random_state=SEED)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200, max_depth=15, n_jobs=-1,
            class_weight="balanced", random_state=SEED)
    if name == "lightgbm":
        return lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=63,
            min_child_samples=50, n_jobs=-1,
            class_weight="balanced", random_state=SEED, verbose=-1)
    raise ValueError(name)


def run_layered(df, layers, target_col, classes, multiclass, tag):
    print(f"\n=== {tag} ===")
    rows = []
    feats_all = sorted(set(sum(layers.values(), [])))
    X = df[[c for c in feats_all if c in df.columns]].copy()
    y = df[target_col].astype(int).map(LABEL_3) if multiclass else df[target_col].astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    print(f"Train: {X_tr.shape}  Test: {X_te.shape}")

    for layer_name, feats in layers.items():
        feats = [f for f in feats if f in df.columns]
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

            # Save plots for headline (LightGBM) only
            if model_name == "lightgbm":
                stem = f"brfss_{tag}_{layer_name}_lgbm"
                if multiclass:
                    plot_roc_multi(y_te.values, proba, classes,
                                    f"BRFSS {tag} | {layer_name} | LightGBM",
                                    FIGURES / f"{stem}_roc.png")
                    y_pred_lbl = np.array(classes)[proba.argmax(axis=1)]
                    plot_confusion(y_te.values, y_pred_lbl, classes,
                                    f"BRFSS {tag} | {layer_name} | LightGBM",
                                    FIGURES / f"{stem}_confusion.png")
                else:
                    plot_roc_binary(y_te.values, proba_pos,
                                    f"BRFSS {tag} | {layer_name} | LightGBM",
                                    FIGURES / f"{stem}_roc.png")
                    plot_calibration(y_te.values, proba_pos,
                                      f"Calibration: {tag} {layer_name}",
                                      FIGURES / f"{stem}_calibration.png")

                # Save the LightGBM full model
                joblib.dump(pipe, OUTPUTS / f"model_brfss_{tag}_{layer_name}_lgbm.joblib")

    return pd.DataFrame(rows)


def main():
    core = pd.read_csv(BRFSS_DIR / "brfss_core_2020_2023_imputed.csv")
    ext  = pd.read_csv(BRFSS_DIR / "brfss_extended_2020_2023_imputed.csv")
    print(f"core: {core.shape}   extended: {ext.shape}")

    all_rows = []

    # ---- Core, 3-class ----
    r = run_layered(core, BRFSS_LAYERS, "target", CLASSES_3,
                    multiclass=True, tag="core_3class")
    all_rows.append(r)

    # ---- Core, binary (early-risk: Normal vs Prediabetes∪Diabetes) ----
    core_bin = core.copy(); core_bin["target_bin"] = (core["target"] > 0).astype(int)
    r = run_layered(core_bin, BRFSS_LAYERS, "target_bin", CLASSES_BIN,
                    multiclass=False, tag="core_binary")
    all_rows.append(r)

    # ---- Extended (adds sleep_hours) ----
    r = run_layered(ext, BRFSS_LAYERS_EXT, "target", CLASSES_3,
                    multiclass=True, tag="extended_3class")
    all_rows.append(r)

    results = pd.concat(all_rows, ignore_index=True)
    out = OUTPUTS / "brfss_layered_results.csv"
    results.to_csv(out, index=False)
    print(f"\nWrote {out}")
    print(results.pivot_table(
        index=["layer"], columns=["model"],
        values=[c for c in results.columns if c.startswith("AUROC") or c == "AUROC"]
    ).round(3))


if __name__ == "__main__":
    main()
