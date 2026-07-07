"""Faz-2: bilimsel titizlik araçlarını GERÇEK başlık modeline uygular.

`rigor_demo.py` araçları bir *logistic-regression vekili* üzerinde kanıtlar; bu
modül aynı araçları projenin gerçek **LightGBM** başlık model ailesine — üstelik
başlık veri seti olan **NHANES çok-döngü** (n=55k) üzerinde — uygular ve README/
rapor başlık sayılarını besleyen çıktıları üretir.

Değerlendirme, kalibrasyondaki ile aynı desendedir: DIŞ `StratifiedKFold(5)` ile
**out-of-fold** (OOF) tahminler. Tüm katmanlar AYNI fold yapısını kullandığından
tahminler *aynı hastalar* üzerinde eşleşir → DeLong'un eşli testi geçerlidir.
Imputation pipeline içindedir (fold-dışı sızıntı yok).

Üretilenler (tümü `outputs/`):
  rigor_headline_layer_auroc.csv     katman-başına OOF AUROC + DeLong CI (MC)
  rigor_headline_delong.json         ablation (L1<L2<L3) + tanı-farkında tavan (L3<L4)
  rigor_headline_mice_vs_median.json MICE vs medyan imputation (MC L3, DeLong)
  rigor_headline_survey_weighted.csv nüfus-temsili ağırlıklı metrikler (NHANES-J)
  rigor_headline_fairness_<dim>.csv  grup-özel eşik + recalibration (MC L3)

Çalıştırma:  python -m src.eval.rigor_headline   (make rigor-headline)
Not: LightGBM gerektirir (`.[train]`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import (
    NHANES_CATEGORICAL,
    NHANES_LAYERS_EXTENDED,
    NHANES_LAYERS_MAIN,
    NHANES_LEAKAGE,
    NHANES_PROC,
    OUTPUTS,
    SEED,
)
from src.eval.fairness import audit_mitigation, equity_gap
from src.eval.stats import auroc_ci, delong_test
from src.eval.survey_weighted import weighted_report
from src.features.imputation import build_preprocessor
from src.models.train_nhanes import make_preprocessor, model_factory

DIAG_VARS = {"doctor_diabetes", "doctor_prediabetes",
             "health_risk_diabetes", "insulin_now", "diabetes_pills"}
RACE_LAB = {1: "Mexican", 2: "Other Hispanic", 3: "White(NH)",
            4: "Black(NH)", 6: "Asian(NH)", 7: "Other/Multi"}
SEX_LAB = {1: "Male", 2: "Female"}

MC_RAW = "nhanes_all_cycles_main_RAW.csv"       # başlık veri seti (impute edilmemiş)
NJ_RAW = "nhanes_2017_2018_raw_clean.csv"       # tasarım kolonlu (survey weights)


def _leakage_free(df, layer_feats):
    """Bir katmanın sızıntısız (tarama) özellik listesi."""
    return [f for f in layer_feats
            if f in df.columns and f not in NHANES_LEAKAGE and f not in DIAG_VARS]


def _pos_col(y):
    return list(np.unique(y)).index(1)


def oof_lgbm(df, feats, y, skf, numeric_impute="median"):
    """Gerçek LightGBM ile out-of-fold P(risk altında). numeric_impute='mice' de olur."""
    if numeric_impute == "median":
        pre = make_preprocessor(feats)                       # başlık ile birebir
    else:
        pre = build_preprocessor(feats, NHANES_CATEGORICAL, numeric_impute=numeric_impute)
    pipe = Pipeline([("pre", pre), ("clf", model_factory("lightgbm", multiclass=False))])
    proba = cross_val_predict(pipe, df[feats], y, cv=skf,
                              method="predict_proba", n_jobs=1)
    return proba[:, _pos_col(y)]


# ── 1) Katman ablation + tanı-farkında tavan (gerçek LightGBM, MC) ────────────

def run_layers_and_delong(df, skf):
    y = df["target_binary"].astype(int).to_numpy()
    layers = {
        "L1": _leakage_free(df, NHANES_LAYERS_MAIN["L1_demographics"]),
        "L2": _leakage_free(df, NHANES_LAYERS_MAIN["L2_+anthro"]),
        "L3": _leakage_free(df, NHANES_LAYERS_MAIN["L3_+lifestyle"]),
        # Tavan: sızıntısız L3 + tanı-farkında değişkenler (yalnız üst-sınır kıyası)
        "L4_diag": [f for f in NHANES_LAYERS_EXTENDED["L4_+diagnosis_aware"]
                    if f in df.columns and (f not in NHANES_LEAKAGE or f in DIAG_VARS)],
    }
    probs, rows = {}, []
    for name, feats in layers.items():
        print(f"  OOF LightGBM {name:8s} ({len(feats)} feats) ...", flush=True)
        p = oof_lgbm(df, feats, y, skf)
        probs[name] = p
        ci = auroc_ci(y, p)
        rows.append({"layer": name, "n_features": len(feats), "n": len(y),
                     "auroc": round(ci["auroc"], 4),
                     "ci_low": round(ci["ci_low"], 4),
                     "ci_high": round(ci["ci_high"], 4)})
    layer_tab = pd.DataFrame(rows)
    layer_tab.to_csv(OUTPUTS / "rigor_headline_layer_auroc.csv", index=False)

    comparisons = {
        "L2_vs_L1": delong_test(y, probs["L2"], probs["L1"]),
        "L3_vs_L2": delong_test(y, probs["L3"], probs["L2"]),
        "L4diag_vs_L3": delong_test(y, probs["L4_diag"], probs["L3"]),  # tavan farkı
    }
    (OUTPUTS / "rigor_headline_delong.json").write_text(json.dumps(comparisons, indent=2))
    print("\n[Layer AUROC · real LightGBM OOF · MC]")
    print(layer_tab.to_string(index=False))
    print("\n[DeLong · paired · same patients]")
    for k, d in comparisons.items():
        print(f"  {k:14s} {d['auroc_a']:.4f} vs {d['auroc_b']:.4f} "
              f"| Δ={d['diff']:+.4f}  p={d['p_value']:.2e}  sig={d['significant']}")
    return probs, y


# ── 2) MICE vs medyan imputation (gerçek LightGBM, MC L3) ─────────────────────

def run_mice_vs_median(df, skf, p_median_l3):
    y = df["target_binary"].astype(int).to_numpy()
    feats = _leakage_free(df, NHANES_LAYERS_MAIN["L3_+lifestyle"])
    print("\n  OOF LightGBM L3 · MICE imputation ...", flush=True)
    p_mice = oof_lgbm(df, feats, y, skf, numeric_impute="mice")
    dl = delong_test(y, p_mice, p_median_l3)
    res = {
        "auroc_median": round(auroc_ci(y, p_median_l3)["auroc"], 4),
        "auroc_mice": round(auroc_ci(y, p_mice)["auroc"], 4),
        "delong_mice_vs_median": dl,
        "note": "High-missingness cols: triglycerides ~53%, alcohol ~45%.",
    }
    (OUTPUTS / "rigor_headline_mice_vs_median.json").write_text(json.dumps(res, indent=2))
    print(f"[MICE vs median · MC L3] median={res['auroc_median']:.4f} "
          f"mice={res['auroc_mice']:.4f}  Δ={dl['diff']:+.4f}  p={dl['p_value']:.2e} "
          f"sig={dl['significant']}")
    return res


# ── 3) Fairness mitigation (gerçek LightGBM, MC L3) ──────────────────────────

def run_fairness(df, p_l3, y):
    d = df.copy()
    d["sex_lab"] = d["sex"].map(SEX_LAB)
    d["race_lab"] = d["race"].map(RACE_LAB)
    # Explicit <18 bucket so minors (NHANES keeps age >= 12) form their own group
    # instead of a silent NaN — they are a real, reportable equity signal here.
    d["age_grp"] = pd.cut(d["age"], [0, 18, 40, 60, 200],
                          labels=["<18", "18-40", "41-60", "60+"])
    print("\n[Fairness mitigation · real LightGBM · MC L3]")
    for dim in ["sex_lab", "race_lab", "age_grp"]:
        tab = audit_mitigation(y, p_l3, d[dim].astype(str))
        tab.to_csv(OUTPUTS / f"rigor_headline_fairness_{dim}.csv", index=False)
        print(f"\n  · {dim}: balacc gap @0.5={equity_gap(tab, 'bal_acc_0.5'):.3f} "
              f"→ group-thr={equity_gap(tab, 'bal_acc_grp'):.3f}  "
              f"| Brier gap raw={equity_gap(tab, 'brier_raw'):.4f} "
              f"→ recal={equity_gap(tab, 'brier_recal'):.4f}")
        print(tab.to_string(index=False))


# ── 4) Survey-weighted (nüfus-temsili) — NHANES-J (tasarım kolonlu) ───────────

def run_survey_weighted():
    df = pd.read_csv(NHANES_PROC / NJ_RAW)
    need = ["WTMEC2YR", "SDMVSTRA", "SDMVPSU", "target_binary"]
    df = df.dropna(subset=need).reset_index(drop=True)
    feats = _leakage_free(df, NHANES_LAYERS_MAIN["L3_+lifestyle"])
    y = df["target_binary"].astype(int).to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    print("\n  OOF LightGBM L3 · NHANES-J (survey-weighted) ...", flush=True)
    p = oof_lgbm(df, feats, y, skf)
    d = df.copy()
    d["_y"], d["_p"] = y, p
    rep = weighted_report(d, y_col="_y", p_col="_p", w_col="WTMEC2YR",
                          strata_col="SDMVSTRA", psu_col="SDMVPSU", B=500)
    rep.to_csv(OUTPUTS / "rigor_headline_survey_weighted.csv", index=False)
    print("\n[Survey-weighted · real LightGBM · NHANES-J L3]")
    print(rep.to_string(index=False))
    return rep


def main():
    mc = NHANES_PROC / MC_RAW
    if not mc.exists():
        print(f"MISSING: {mc}\nRun: make data")
        sys.exit(1)
    df = pd.read_csv(mc)
    print(f"NHANES-MC (headline): n={len(df)}  "
          f"prevalence={df['target_binary'].astype(int).mean():.3f}")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    probs, y = run_layers_and_delong(df, skf)          # 1) ablation + ceiling
    run_mice_vs_median(df, skf, probs["L3"])           # 2) MICE vs median
    run_fairness(df, probs["L3"], y)                   # 3) fairness mitigation
    run_survey_weighted()                              # 4) survey weights (J)

    print("\nFaz-2 başlık titizlik çıktıları outputs/ altına yazıldı.")


if __name__ == "__main__":
    main()
