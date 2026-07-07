"""Cross-dataset transfer — the best external-validity proxy without non-US data.

The project's headline limitation is "US data only, no external validation". BRFSS
and NHANES are two *independent* CDC surveys with different sampling frames,
instruments and — crucially — different target definitions (BRFSS self-report,
at-risk prevalence ~15.5%; NHANES lab HbA1c, ~33.7%). Training on one and testing on
the other therefore probes generalization across **both** a population shift **and** a
label-definition shift at once — a strong external-validity stress test.

Because the two datasets share only a subset of features, both are projected onto a
**common canonical feature space** (age, sex, BMI, race, ever-smoked, physical
inactivity, heart disease, stroke, education band). AUROC is rank-based, so the
different at-risk prevalence does not invalidate the comparison (calibration would
shift; discrimination transfer is what we measure).

Outputs `outputs/cross_dataset_transfer.csv` and prints the 2×2 train/test matrix.
Run: `python -m src.eval.cross_dataset`  (make cross-validate). Needs LightGBM.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import BRFSS_DIR, NHANES_PROC, OUTPUTS, SEED
from src.eval.stats import auroc_ci
from src.models.train_nhanes import model_factory

# Canonical columns fed to the model (all numeric, no missing after harmonization).
CANON = ["age", "sex_male", "bmi", "smoker_ever", "inactive",
         "heart_disease", "stroke", "education_ord",
         "race_White", "race_Black", "race_Hispanic", "race_Asian", "race_Other"]

_BRFSS_RACE = {1: "White", 2: "Black", 8: "Hispanic", 4: "Asian",
               3: "Other", 5: "Other", 6: "Other", 7: "Other"}
_NHANES_RACE = {3: "White", 4: "Black", 1: "Hispanic", 2: "Hispanic",
                6: "Asian", 7: "Other"}
_RACE_CATS = ["White", "Black", "Hispanic", "Asian", "Other"]


def _one_hot_race(cat: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({f"race_{c}": (cat == c).astype(int) for c in _RACE_CATS})


def canonical_brfss(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["age"] = df["age"]
    out["sex_male"] = (df["sex"] == 1).astype(int)
    out["bmi"] = df["BMI"]
    out["smoker_ever"] = df["smoker"].isin([1, 2, 3]).astype(int)   # 4 = never
    out["inactive"] = (df["physical_activity"] == 2).astype(int)
    out["heart_disease"] = (df["heart_disease"] == 1).astype(int)
    out["stroke"] = (df["stroke"] == 1).astype(int)
    out["education_ord"] = df["education"].map(
        lambda e: 0 if e <= 3 else (1 if e <= 5 else 2))
    out = out.join(_one_hot_race(df["race"].map(_BRFSS_RACE)))
    out["y"] = (df["target"] > 0).astype(int)                       # Prediab ∪ Diab
    return out.dropna(subset=["age", "bmi"]).reset_index(drop=True)


def canonical_nhanes(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["age"] = df["age"]
    out["sex_male"] = (df["sex"] == 1).astype(int)
    out["bmi"] = df["BMI"]
    out["smoker_ever"] = (df["smoker"] == 1).astype(int)            # 2 = never
    out["inactive"] = ((df["phys_active_vigorous"] == 2) &
                       (df["phys_active_moderate"] == 2)).astype(int)
    out["heart_disease"] = (df["had_chd"] == 1).astype(int)
    out["stroke"] = (df["had_stroke"] == 1).astype(int)
    out["education_ord"] = df["education"].map(
        lambda e: 0 if e <= 2 else (1 if e <= 4 else 2))
    out = out.join(_one_hot_race(df["race"].map(_NHANES_RACE)))
    out["y"] = df["target_binary"].astype(int)
    return out.dropna(subset=["age", "bmi"]).reset_index(drop=True)


def _within_oof(frame: pd.DataFrame) -> dict:
    """5-fold out-of-fold AUROC within one dataset (canonical features)."""
    X, y = frame[CANON], frame["y"].to_numpy()
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    proba = cross_val_predict(model_factory("lightgbm", multiclass=False),
                              X, y, cv=skf, method="predict_proba", n_jobs=1)
    return auroc_ci(y, proba[:, list(np.unique(y)).index(1)])


def _transfer(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Train on all of `train`, score all of `test` (canonical features)."""
    clf = model_factory("lightgbm", multiclass=False)
    clf.fit(train[CANON], train["y"].to_numpy())
    p = clf.predict_proba(test[CANON])[:, list(clf.classes_).index(1)]
    return auroc_ci(test["y"].to_numpy(), p)


def main():
    bpath = BRFSS_DIR / "brfss_core_2020_2023_imputed.csv"
    npath = NHANES_PROC / "nhanes_all_cycles_main_imputed.csv"
    for p in (bpath, npath):
        if not p.exists():
            print(f"MISSING: {p}\nRun: make data (NHANES) / BRFSS cleaning notebook")
            sys.exit(1)

    # BRFSS is 1.7M rows; a random 150k sample keeps the true prevalence and gives
    # stable AUROC far faster (no class balancing — prevalence shift is the point).
    brfss = pd.read_csv(bpath)
    brfss = brfss.sample(n=min(150000, len(brfss)), random_state=SEED).reset_index(drop=True)
    nhanes = pd.read_csv(npath)

    B = canonical_brfss(brfss)
    N = canonical_nhanes(nhanes)
    print(f"BRFSS canonical: n={len(B)}  prev={B['y'].mean():.3f}")
    print(f"NHANES canonical: n={len(N)}  prev={N['y'].mean():.3f}")

    print("\nfitting within-BRFSS OOF ...", flush=True); wb = _within_oof(B)
    print("fitting within-NHANES OOF ...", flush=True); wn = _within_oof(N)
    print("transfer BRFSS→NHANES ...", flush=True);  b2n = _transfer(B, N)
    print("transfer NHANES→BRFSS ...", flush=True);  n2b = _transfer(N, B)

    rows = [
        {"train": "BRFSS", "test": "BRFSS", "kind": "within (OOF)", **wb},
        {"train": "NHANES", "test": "NHANES", "kind": "within (OOF)", **wn},
        {"train": "BRFSS", "test": "NHANES", "kind": "transfer", **b2n},
        {"train": "NHANES", "test": "BRFSS", "kind": "transfer", **n2b},
    ]
    res = pd.DataFrame(rows)[["train", "test", "kind", "auroc", "ci_low", "ci_high"]]
    res[["auroc", "ci_low", "ci_high"]] = res[["auroc", "ci_low", "ci_high"]].round(4)
    res.to_csv(OUTPUTS / "cross_dataset_transfer.csv", index=False)

    print("\n[Cross-dataset transfer · canonical common features · LightGBM]")
    print(res.to_string(index=False))
    print(f"\nWithin-BRFSS {wb['auroc']:.3f} · NHANES→BRFSS transfer {n2b['auroc']:.3f} "
          f"(retains {n2b['auroc']/wb['auroc']*100:.0f}%)")
    print(f"Within-NHANES {wn['auroc']:.3f} · BRFSS→NHANES transfer {b2n['auroc']:.3f} "
          f"(retains {b2n['auroc']/wn['auroc']*100:.0f}%)")
    print(f"\nWrote {OUTPUTS / 'cross_dataset_transfer.csv'}")


if __name__ == "__main__":
    main()
