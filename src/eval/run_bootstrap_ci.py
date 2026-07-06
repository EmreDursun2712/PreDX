"""Resumable percentile-bootstrap 95% CIs for the layered models.

WHY RESUMABLE: each shell call here runs in a PID namespace that dies when the
call returns (and is capped at ~45s), so the job cannot run to completion in one
shot. This runner keeps a ledger of finished units and a time budget per
invocation; call it repeatedly until it reports 0 remaining.

Design choices to stay within the per-call budget:
  * LightGBM is the reported headline model and its fitted pipelines are already
    saved as joblib -> we LOAD them (no refit) for BRFSS / NHANES-J / NHANES-MC.
  * logreg + random_forest are refit only on the small/medium NHANES datasets
    (fast); for BRFSS (1.7M rows) refitting RF alone exceeds the call budget, and
    with a ~340k test set the CI is ~+/-0.002 and essentially model-invariant, so
    BRFSS CIs are reported for the headline LightGBM only.
  * Temporal-holdout models were never saved, so all three families are refit
    there (trains on ~48.7k rows; fast enough).

Splits, feature sets and leakage guards mirror src/models/train_*.py exactly.

Outputs (appended incrementally):
  outputs/bootstrap_ci_all.csv   tidy: dataset,tag,layer,model,metric,point,ci_lo,ci_hi,...
  outputs/_ci_ledger.json        completed unit keys (for resume)
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import (BRFSS_DIR, NHANES_PROC, OUTPUTS, SEED,
                        CLASSES_3, CLASSES_BIN,
                        BRFSS_LAYERS, BRFSS_LAYERS_EXT,
                        NHANES_LAYERS_MAIN, NHANES_LAYERS_EXTENDED,
                        NHANES_LEAKAGE)
from src.eval.metrics import predict_proba_aligned
from src.eval.bootstrap import bootstrap_ci
from src.models.train_brfss import (make_preprocessor as brfss_pre,
                                     model_factory as brfss_model)
from src.models.train_nhanes import (make_preprocessor as nh_pre,
                                      model_factory as nh_model)

LABEL_3 = {0: "Normal", 1: "Prediabetes", 2: "Diabetes"}
DIAG_VARS = {"doctor_diabetes", "doctor_prediabetes",
             "health_risk_diabetes", "insulin_now", "diabetes_pills"}
B = 1000
BUDGET_S = 30.0
LEDGER = OUTPUTS / "_ci_ledger.json"
ALL_CSV = OUTPUTS / "bootstrap_ci_all.csv"
START = time.time()


# ---------- ledger ----------
def load_ledger():
    if LEDGER.exists():
        return set(json.loads(LEDGER.read_text()))
    return set()

def save_ledger(done):
    LEDGER.write_text(json.dumps(sorted(done)))

def append_rows(rows):
    df = pd.DataFrame(rows)
    header = not ALL_CSV.exists()
    df.to_csv(ALL_CSV, mode="a", header=header, index=False)


def emit(dataset, tag, layer, model, n_features, ci):
    rows = []
    for metric, (point, lo, hi, nb) in ci.items():
        rows.append({"dataset": dataset, "tag": tag, "layer": layer,
                     "model": model, "n_features": n_features, "metric": metric,
                     "point": round(point, 4), "ci_lo": round(lo, 4),
                     "ci_hi": round(hi, 4), "ci_width": round(hi - lo, 4),
                     "n_boot": nb})
    return rows


def feats_for(layers, layer_name, df_cols, leakage_guard):
    feats = [f for f in layers[layer_name] if f in df_cols]
    if leakage_guard and "+diagnosis_aware" not in layer_name:
        feats = [f for f in feats if f not in NHANES_LEAKAGE and f not in DIAG_VARS]
    return feats


def make_split(df, layers, target_kind, classes, multiclass):
    feats_all = sorted(set(sum(layers.values(), [])))
    feats_all = [c for c in feats_all if c in df.columns]
    X = df[feats_all].copy()
    if target_kind == "brfss3":
        y = df["target"].astype(int).map(LABEL_3)
    elif target_kind == "brfssbin":
        y = (df["target"] > 0).astype(int)
    else:
        y = df[target_kind]
        if pd.api.types.is_numeric_dtype(y):
            y = y.astype(int)
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)


def ci_from_pipe(pipe, X_te, feats, y_te, classes, multiclass):
    if multiclass:
        proba = predict_proba_aligned(pipe, X_te[feats], classes)
        return bootstrap_ci(y_te.values, proba, multiclass=True,
                            classes=classes, B=B, seed=SEED)
    pos = list(pipe.classes_).index(1)
    proba_pos = pipe.predict_proba(X_te[feats])[:, pos]
    return bootstrap_ci(y_te.values, proba_pos, multiclass=False, B=B, seed=SEED)


# ---------- unit catalogue ----------
# Each entry: (dataset, tag, multiclass, classes, target_kind, layers,
#              models, pre_fn, model_fn, leakage_guard, joblib_prefix_or_None)
def catalogue():
    cat = []
    # BRFSS: LightGBM only, loaded from joblib
    cat.append(("BRFSS", "core_3class", True, CLASSES_3, "brfss3",
                BRFSS_LAYERS, ["lightgbm"], brfss_pre, brfss_model, False,
                "model_brfss_core_3class_{layer}_lgbm.joblib"))
    cat.append(("BRFSS", "core_binary", False, CLASSES_BIN, "brfssbin",
                BRFSS_LAYERS, ["lightgbm"], brfss_pre, brfss_model, False,
                "model_brfss_core_binary_{layer}_lgbm.joblib"))
    cat.append(("BRFSS", "extended_3class", True, CLASSES_3, "brfss3",
                BRFSS_LAYERS_EXT, ["lightgbm"], brfss_pre, brfss_model, False,
                "model_brfss_extended_3class_{layer}_lgbm.joblib"))
    # NHANES J: all three families (lgbm loaded, others refit)
    cat.append(("NHANES_J", "main_3class", True, CLASSES_3, "target_3class",
                NHANES_LAYERS_MAIN, ["logreg", "random_forest", "lightgbm"],
                nh_pre, nh_model, True, "model_nhanes_main_3class_{layer}_lgbm.joblib"))
    cat.append(("NHANES_J", "main_binary", False, CLASSES_BIN, "target_binary",
                NHANES_LAYERS_MAIN, ["logreg", "random_forest", "lightgbm"],
                nh_pre, nh_model, True, "model_nhanes_main_binary_{layer}_lgbm.joblib"))
    cat.append(("NHANES_J", "extended_3class", True, CLASSES_3, "target_3class",
                NHANES_LAYERS_EXTENDED, ["logreg", "random_forest", "lightgbm"],
                nh_pre, nh_model, True, "model_nhanes_extended_3class_{layer}_lgbm.joblib"))
    # NHANES MC: all three families
    cat.append(("NHANES_MC", "main_3class", True, CLASSES_3, "target_3class",
                NHANES_LAYERS_MAIN, ["logreg", "random_forest", "lightgbm"],
                nh_pre, nh_model, True, "model_nhanes_mc_main_3class_{layer}_lgbm.joblib"))
    cat.append(("NHANES_MC", "main_binary", False, CLASSES_BIN, "target_binary",
                NHANES_LAYERS_MAIN, ["logreg", "random_forest", "lightgbm"],
                nh_pre, nh_model, True, "model_nhanes_mc_main_binary_{layer}_lgbm.joblib"))
    cat.append(("NHANES_MC", "extended_3class", True, CLASSES_3, "target_3class",
                NHANES_LAYERS_EXTENDED, ["logreg", "random_forest", "lightgbm"],
                nh_pre, nh_model, True, "model_nhanes_mc_extended_3class_{layer}_lgbm.joblib"))
    return cat


DATA_CACHE = {}
def get_df(dataset):
    if dataset in DATA_CACHE:
        return DATA_CACHE[dataset]
    if dataset == "BRFSS_core":
        df = pd.read_csv(BRFSS_DIR / "brfss_core_2020_2023_imputed.csv")
    elif dataset == "BRFSS_ext":
        df = pd.read_csv(BRFSS_DIR / "brfss_extended_2020_2023_imputed.csv")
    elif dataset == "NHANES_J":
        df = pd.read_csv(NHANES_PROC / "nhanes_2017_2018_main_imputed.csv")
    elif dataset == "NHANES_MC":
        df = pd.read_csv(NHANES_PROC / "nhanes_all_cycles_main_imputed.csv")
    DATA_CACHE[dataset] = df
    return df


def run_catalogue(done):
    SPLIT_CACHE = {}
    for (dataset, tag, multiclass, classes, target_kind, layers, models,
         pre_fn, model_fn, leakage_guard, jl_tmpl) in catalogue():
        # which df
        if dataset == "BRFSS":
            dkey = "BRFSS_ext" if tag == "extended_3class" else "BRFSS_core"
        else:
            dkey = dataset
        for layer_name in layers:
            for model_name in models:
                key = f"{dataset}|{tag}|{layer_name}|{model_name}"
                if key in done:
                    continue
                if time.time() - START > BUDGET_S:
                    return  # stop; resume next call
                df = get_df(dkey)
                sc_key = (dkey, tag)
                if sc_key not in SPLIT_CACHE:
                    SPLIT_CACHE[sc_key] = make_split(df, layers, target_kind,
                                                     classes, multiclass)
                X_tr, X_te, y_tr, y_te = SPLIT_CACHE[sc_key]
                feats = feats_for(layers, layer_name, df.columns, leakage_guard)

                t0 = time.time()
                pipe = None
                if model_name == "lightgbm" and jl_tmpl:
                    jp = OUTPUTS / jl_tmpl.format(layer=layer_name)
                    if jp.exists():
                        try:
                            pipe = joblib.load(jp)
                        except Exception as e:
                            print(f"  load failed {jp.name}: {e}; refitting")
                if pipe is None:
                    pipe = Pipeline([("pre", pre_fn(feats)),
                                     ("clf", model_fn(model_name, multiclass))])
                    pipe.fit(X_tr[feats], y_tr)
                ci = ci_from_pipe(pipe, X_te, feats, y_te, classes, multiclass)
                append_rows(emit(dataset, tag, layer_name, model_name, len(feats), ci))
                done.add(key); save_ledger(done)
                print(f"  done {key}  ({time.time()-t0:.1f}s)", flush=True)


def run_holdout(done):
    layer = "L3_+lifestyle"
    dataset = "NHANES_MC"
    df = get_df("NHANES_MC")
    feats = [f for f in NHANES_LAYERS_MAIN[layer]
             if f in df.columns and f not in NHANES_LEAKAGE and f not in DIAG_VARS]
    train = df[df["cycle"] != "L"]
    test = df[df["cycle"] == "L"]
    for target_col, classes, multiclass, tag in [
        ("target_3class", CLASSES_3, True, "holdout_3class"),
        ("target_binary", CLASSES_BIN, False, "holdout_binary"),
    ]:
        y_tr = train[target_col]; y_te = test[target_col]
        if pd.api.types.is_numeric_dtype(y_tr):
            y_tr = y_tr.astype(int); y_te = y_te.astype(int)
        for model_name in ["logreg", "random_forest", "lightgbm"]:
            key = f"{dataset}|{tag}|{layer}|{model_name}"
            if key in done:
                continue
            if time.time() - START > BUDGET_S:
                return
            t0 = time.time()
            pipe = Pipeline([("pre", nh_pre(feats)),
                             ("clf", nh_model(model_name, multiclass))])
            pipe.fit(train[feats], y_tr)
            if multiclass:
                proba = predict_proba_aligned(pipe, test[feats], classes)
                ci = bootstrap_ci(y_te.values, proba, multiclass=True,
                                  classes=classes, B=B, seed=SEED)
            else:
                pos = list(pipe.classes_).index(1)
                proba_pos = pipe.predict_proba(test[feats])[:, pos]
                ci = bootstrap_ci(y_te.values, proba_pos, multiclass=False, B=B, seed=SEED)
            append_rows(emit(dataset, tag, layer, model_name, len(feats), ci))
            done.add(key); save_ledger(done)
            print(f"  done {key}  ({time.time()-t0:.1f}s)", flush=True)


def total_units():
    n = 0
    for (_d, _t, _m, _c, _tk, layers, models, *_rest) in catalogue():
        n += len(layers) * len(models)
    n += 6  # holdout: 2 targets x 3 models
    return n


def main():
    done = load_ledger()
    run_catalogue(done)
    run_holdout(done)
    tot = total_units()
    remaining = tot - len(done)
    print(f"\nprogress: {len(done)}/{tot} done, {remaining} remaining", flush=True)
    if remaining <= 0:
        print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
