"""End-to-end demonstration of the Phase-1 rigor tools on real NHANES data.

Runs every new capability against `nhanes_2017_2018_main_imputed.csv` and writes
artifacts to `outputs/`:

  * DeLong test — is L3 significantly better than L2? (`rigor_delong.json`)
  * Survey-weighted prevalence / AUROC / Brier with design-based CIs
    (`rigor_survey_weighted.csv`)
  * Operating-point table + Youden threshold (`rigor_operating_points.csv`)
  * Decision-curve analysis (`rigor_decision_curve.csv` + figure)
  * Fairness mitigation by sex / race / age (`rigor_fairness_*.csv`)

To stay runnable **without LightGBM**, the demo uses a logistic-regression
surrogate with out-of-fold predictions (`cross_val_predict`) as the score source.
The exact same functions apply to the calibrated LightGBM models in the full
environment — this script proves the tooling on real project data end-to-end.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import (NHANES_PROC, OUTPUTS, FIGURES, SEED,
                        NHANES_CATEGORICAL, NHANES_LAYERS_MAIN, NHANES_LEAKAGE)
from src.features.imputation import build_preprocessor
from src.eval.stats import delong_test, auroc_ci
from src.eval.survey_weighted import weighted_report
from src.eval.clinical_utility import (operating_point_table, best_threshold,
                                       decision_curve, plot_decision_curve)
from src.eval.fairness import audit_mitigation, equity_gap

RACE_LAB = {1: "Mexican", 2: "Other Hispanic", 3: "White(NH)",
            4: "Black(NH)", 6: "Asian(NH)", 7: "Other/Multi"}
SEX_LAB = {1: "Male", 2: "Female"}


def _layer_feats(df, layer):
    return [f for f in NHANES_LAYERS_MAIN[layer]
            if f in df.columns and f not in NHANES_LEAKAGE]


def _oof_proba(df, feats, y):
    pipe = Pipeline([
        ("pre", build_preprocessor(feats, NHANES_CATEGORICAL, numeric_impute="median")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                   solver="lbfgs", random_state=SEED)),
    ])
    proba = cross_val_predict(pipe, df[feats], y, cv=5, method="predict_proba", n_jobs=1)
    return proba[:, list(np.unique(y)).index(1)]


def main():
    csv = NHANES_PROC / "nhanes_2017_2018_main_imputed.csv"
    if not csv.exists():
        print(f"MISSING: {csv}\nRun: make data")
        sys.exit(1)
    df = pd.read_csv(csv)
    df = df[df["age"] >= 18].reset_index(drop=True)
    y = df["target_binary"].astype(int).to_numpy()
    print(f"NHANES-J adults: n={len(df)}  prevalence={y.mean():.3f}")

    feats_l2 = _layer_feats(df, "L2_+anthro")
    feats_l3 = _layer_feats(df, "L3_+lifestyle")
    p_l2 = _oof_proba(df, feats_l2, y)
    p_l3 = _oof_proba(df, feats_l3, y)

    # 1) DeLong: L3 vs L2 (paired, same patients)
    dl = delong_test(y, p_l3, p_l2)
    ci3 = auroc_ci(y, p_l3)
    (OUTPUTS / "rigor_delong.json").write_text(json.dumps(
        {"L3_vs_L2": dl, "L3_auroc_ci": ci3}, indent=2))
    print(f"\n[DeLong] L3 AUROC={dl['auroc_a']:.3f} vs L2={dl['auroc_b']:.3f} "
          f"| diff={dl['diff']:+.3f} p={dl['p_value']:.2e} "
          f"significant={dl['significant']}")

    # 2) Survey-weighted (population-representative) metrics
    d = df.copy()
    d["_y"], d["_p"] = y, p_l3
    wrep = weighted_report(d, y_col="_y", p_col="_p", w_col="WTMEC2YR",
                           strata_col="SDMVSTRA", psu_col="SDMVPSU", B=300)
    wrep.to_csv(OUTPUTS / "rigor_survey_weighted.csv", index=False)
    print("\n[Survey-weighted]"); print(wrep.to_string(index=False))

    # 3) Operating points + Youden threshold
    opt = operating_point_table(y, p_l3)
    opt.to_csv(OUTPUTS / "rigor_operating_points.csv", index=False)
    bt = best_threshold(y, p_l3, "youden")
    print(f"\n[Operating point] Youden-optimal thr={bt['threshold']:.2f} "
          f"sens={bt['sensitivity']:.3f} spec={bt['specificity']:.3f}")

    # 4) Decision-curve analysis
    dca = decision_curve(y, p_l3)
    dca.to_csv(OUTPUTS / "rigor_decision_curve.csv", index=False)
    plot_decision_curve(dca, "Decision curve — NHANES-J L3 (logreg surrogate)",
                        FIGURES / "rigor_decision_curve.png")
    print(f"[DCA] wrote rigor_decision_curve.csv + figure")

    # 5) Fairness mitigation by sex / race / age
    d["sex_lab"] = d["sex"].map(SEX_LAB)
    d["race_lab"] = d["race"].map(RACE_LAB)
    d["age_grp"] = pd.cut(d["age"], [17, 40, 60, 200],
                          labels=["18-40", "41-60", "60+"])
    for dim in ["sex_lab", "race_lab", "age_grp"]:
        tab = audit_mitigation(y, p_l3, d[dim].astype(str))
        tab.to_csv(OUTPUTS / f"rigor_fairness_{dim}.csv", index=False)
        gap05 = equity_gap(tab, "bal_acc_0.5")
        gapgt = equity_gap(tab, "bal_acc_grp")
        print(f"\n[Fairness · {dim}] balacc gap 0.5={gap05:.3f} "
              f"-> group-thr={gapgt:.3f}")
        print(tab.to_string(index=False))

    print("\nAll Phase-1 rigor artifacts written to outputs/.")


if __name__ == "__main__":
    main()
