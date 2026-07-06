"""NHANES multi-cycle (D 2005-06 ... L 2021-23) layered modeling.

Reads `nhanes_all_cycles_main_imputed.csv` produced by
`src.data.nhanes_multicycle` and runs the same layered Main + Extended
training the single-cycle script does, plus a per-cycle audit and a
held-out-cycle generalization test.

Outputs:
  outputs/nhanes_multicycle_results.csv
  outputs/nhanes_multicycle_holdout_results.csv
  outputs/figures/nhanes_mc_*.png
  outputs/model_nhanes_mc_*.joblib
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
import shap

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import (NHANES_PROC, OUTPUTS, FIGURES, SEED,
                         CLASSES_3, CLASSES_BIN,
                         NHANES_LAYERS_MAIN, NHANES_LAYERS_EXTENDED,
                         NHANES_CATEGORICAL, NHANES_LEAKAGE)
from src.eval.metrics import (predict_proba_aligned, score_multiclass,
                                score_binary, plot_confusion, plot_roc_multi,
                                plot_roc_binary, plot_calibration)
# reuse the preprocessor + model factory from train_nhanes
from src.models.train_nhanes import make_preprocessor, model_factory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline


def run_layered(df, layers, target_col, classes, multiclass, tag):
    print(f"\n=== {tag} ===")
    rows = []
    feats_all = sorted(set(sum(layers.values(), [])))
    feats_all = [c for c in feats_all if c in df.columns]
    X = df[feats_all].copy()
    y = df[target_col]
    # pandas 3.0+ uses string[pyarrow] dtype; cast only when numeric.
    if pd.api.types.is_numeric_dtype(y):
        y = y.astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    print(f"Train: {X_tr.shape}  Test: {X_te.shape}")

    last_lgbm_pipe = None
    for layer_name, feats in layers.items():
        feats = [f for f in feats if f in df.columns]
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
                last_lgbm_pipe = (pipe, feats, X_te.copy(), y_te.copy())
                stem = f"nhanes_mc_{tag}_{layer_name}_lgbm"
                if multiclass:
                    plot_roc_multi(y_te.values, proba, classes,
                                    f"NHANES MC {tag} | {layer_name} | LightGBM",
                                    FIGURES / f"{stem}_roc.png")
                    y_pred_lbl = np.array(classes)[proba.argmax(axis=1)]
                    plot_confusion(y_te.values, y_pred_lbl, classes,
                                    f"NHANES MC {tag} | {layer_name} | LightGBM",
                                    FIGURES / f"{stem}_confusion.png")
                else:
                    plot_roc_binary(y_te.values, proba_pos,
                                    f"NHANES MC {tag} | {layer_name} | LightGBM",
                                    FIGURES / f"{stem}_roc.png")
                    plot_calibration(y_te.values, proba_pos,
                                      f"Calibration MC: {tag} {layer_name}",
                                      FIGURES / f"{stem}_calibration.png")
                joblib.dump(pipe, OUTPUTS / f"model_nhanes_mc_{tag}_{layer_name}_lgbm.joblib")

    # SHAP on largest LightGBM
    if last_lgbm_pipe is not None:
        try:
            pipe, feats, X_te, _ = last_lgbm_pipe
            pre = pipe.named_steps["pre"]
            clf = pipe.named_steps["clf"]
            Xp = pre.transform(X_te[feats])
            fn = pre.get_feature_names_out()
            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(Xp)
            shap.summary_plot(sv, Xp, feature_names=fn, plot_type="bar",
                              class_names=classes if multiclass else None,
                              show=False, max_display=15)
            plt.tight_layout()
            plt.savefig(FIGURES / f"nhanes_mc_{tag}_shap_bar.png",
                        dpi=120, bbox_inches="tight")
            plt.close()
            print(f"  shap -> nhanes_mc_{tag}_shap_bar.png")
        except Exception as e:
            print(f"  SHAP failed: {e}")

    return pd.DataFrame(rows)


def held_out_cycle_test(df, holdout_cycle="L"):
    """Train on all cycles except `holdout_cycle`, test on holdout.
    Headline: LightGBM L3_+lifestyle, binary target."""
    print(f"\n=== Held-out cycle test (hold {holdout_cycle}) ===")
    layer = "L3_+lifestyle"
    feats = [f for f in NHANES_LAYERS_MAIN[layer]
             if f in df.columns and f not in NHANES_LEAKAGE
             and f not in {"doctor_diabetes","doctor_prediabetes",
                            "health_risk_diabetes","insulin_now","diabetes_pills"}]

    train = df[df["cycle"] != holdout_cycle].copy()
    test  = df[df["cycle"] == holdout_cycle].copy()
    if len(test) < 200:
        print(f"  too few rows in cycle {holdout_cycle} ({len(test)}); skipping")
        return pd.DataFrame()

    rows = []
    for target_col, classes, multiclass, tag in [
        ("target_3class", CLASSES_3, True,  "3class"),
        ("target_binary", CLASSES_BIN, False, "binary"),
    ]:
        y_tr = train[target_col]
        y_te = test[target_col]
        if pd.api.types.is_numeric_dtype(y_tr):
            y_tr = y_tr.astype(int)
            y_te = y_te.astype(int)
        for model_name in ["logreg", "random_forest", "lightgbm"]:
            print(f"  hold={holdout_cycle}  {tag:6s}  {model_name}", flush=True)
            pipe = Pipeline([("pre", make_preprocessor(feats)),
                             ("clf", model_factory(model_name, multiclass))])
            pipe.fit(train[feats], y_tr)
            if multiclass:
                proba = predict_proba_aligned(pipe, test[feats], classes)
                m = score_multiclass(y_te, proba, classes)
            else:
                proba_pos = pipe.predict_proba(test[feats])[:, list(pipe.classes_).index(1)]
                m = score_binary(y_te.values, proba_pos)
            m.update({"holdout_cycle": holdout_cycle, "target": tag,
                       "model": model_name, "n_train": len(train), "n_test": len(test)})
            rows.append(m)
    return pd.DataFrame(rows)


def main():
    csv = NHANES_PROC / "nhanes_all_cycles_main_imputed.csv"
    if not csv.exists():
        print(f"MISSING: {csv}")
        print("Run: python -m src.data.nhanes_multicycle")
        sys.exit(1)
    df = pd.read_csv(csv)
    print(f"NHANES multi-cycle rows: {df.shape}")
    print(f"cycles present: {sorted(df['cycle'].unique())}")
    print(df["cycle"].value_counts().sort_index().to_string())

    results = []
    results.append(run_layered(df, NHANES_LAYERS_MAIN, "target_3class", CLASSES_3,
                                multiclass=True, tag="main_3class"))
    results.append(run_layered(df, NHANES_LAYERS_MAIN, "target_binary", CLASSES_BIN,
                                multiclass=False, tag="main_binary"))
    results.append(run_layered(df, NHANES_LAYERS_EXTENDED, "target_3class", CLASSES_3,
                                multiclass=True, tag="extended_3class"))
    res = pd.concat(results, ignore_index=True)
    out = OUTPUTS / "nhanes_multicycle_results.csv"
    res.to_csv(out, index=False)
    print(f"\nWrote {out}")

    # Temporal generalization: train on D...P (2005-March 2020, all pre-pandemic),
    # test on L (2021-2023, post-pandemic). Headline argument: model trained on
    # pre-pandemic data still works on the newest post-pandemic cycle.
    holdout = held_out_cycle_test(df, holdout_cycle="L")
    if not holdout.empty:
        out2 = OUTPUTS / "nhanes_multicycle_holdout_results.csv"
        holdout.to_csv(out2, index=False)
        print(f"Wrote {out2}")


if __name__ == "__main__":
    main()
