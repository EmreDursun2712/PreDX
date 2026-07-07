"""Deeper validation of the headline model: calibration equity + clinical utility.

Two analyses that go beyond a single AUROC, both on out-of-fold predictions of the
**calibrated** NHANES multi-cycle L3 headline model (isotonic, honestly cross-fitted):

  1. **Subgroup calibration** — a globally-calibrated model can still be miscalibrated
     *within* a subgroup. We draw per-subgroup reliability curves and report per-group
     ECE for sex / race / age, so "30%" is checked to mean 30% in every group, not just
     on average. (Discrimination equity was covered in `rigor_headline`; this is the
     calibration counterpart.)
  2. **Decision-curve analysis** — net benefit vs treat-all / treat-none across the
     plausible threshold range (Vickers & Elkin 2006): does the tool add clinical value
     beyond a good AUROC?

Outputs: `outputs/subgroup_calibration_ece.csv`, `outputs/decision_curve_headline.csv`,
and figures under `outputs/figures/`. Run: `python -m src.eval.validation_depth`
(make validation-depth). Needs LightGBM.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import FIGURES, NHANES_PROC, OUTPUTS, SEED
from src.eval.calibration_cv import L3, ece, make_pipe
from src.eval.clinical_utility import decision_curve, plot_decision_curve

RACE_LAB = {1: "Mexican", 2: "Other Hisp.", 3: "White(NH)",
            4: "Black(NH)", 6: "Asian(NH)", 7: "Other/Multi"}
SEX_LAB = {1: "Male", 2: "Female"}
MC_RAW = "nhanes_all_cycles_main_RAW.csv"
MIN_GROUP = 200  # skip tiny groups for stable reliability curves


def calibrated_oof(df: pd.DataFrame) -> np.ndarray:
    """Row-aligned OOF probabilities from the isotonic-calibrated headline model."""
    X = df[L3]
    y = df["target_binary"].astype(int).to_numpy()
    est = CalibratedClassifierCV(make_pipe("lightgbm"), method="isotonic", cv=5)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    proba = cross_val_predict(est, X, y, cv=skf, method="predict_proba", n_jobs=1)
    return proba[:, list(np.unique(y)).index(1)]


def _subgroup_series(df: pd.DataFrame) -> dict[str, pd.Series]:
    age_grp = pd.cut(df["age"], [0, 18, 40, 60, 200],
                     labels=["<18", "18-40", "41-60", "60+"]).astype(str)
    return {"Sex": df["sex"].map(SEX_LAB),
            "Race": df["race"].map(RACE_LAB),
            "Age": age_grp}


def subgroup_calibration(df: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    y = df["target_binary"].astype(int).to_numpy()
    dims = _subgroup_series(df)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    rows = []
    for ax, (dim, series) in zip(axes, dims.items()):
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="perfect")
        for gv in sorted(series.dropna().unique()):
            m = (series == gv).to_numpy()
            if m.sum() < MIN_GROUP or len(np.unique(y[m])) < 2:
                continue
            e = ece(y[m], p[m])
            rows.append({"dimension": dim, "group": gv, "n": int(m.sum()),
                         "prevalence": round(float(y[m].mean()), 3), "ece": round(e, 4)})
            frac, mean_pred = calibration_curve(y[m], p[m], n_bins=8, strategy="quantile")
            ax.plot(mean_pred, frac, "o-", ms=3, lw=1.3, label=f"{gv} (ECE {e:.3f})")
        ax.set_title(f"Calibration by {dim}")
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observed frequency")
        ax.legend(fontsize=7, loc="upper left")
        ax.grid(alpha=.2)
    fig.suptitle("Subgroup calibration — NHANES-MC L3 (isotonic, OOF)", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES / "subgroup_calibration.png", dpi=120, bbox_inches="tight")
    plt.close()
    tab = pd.DataFrame(rows)
    tab.to_csv(OUTPUTS / "subgroup_calibration_ece.csv", index=False)
    return tab


def headline_decision_curve(df: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    y = df["target_binary"].astype(int).to_numpy()
    dca = decision_curve(y, p)
    dca.to_csv(OUTPUTS / "decision_curve_headline.csv", index=False)
    plot_decision_curve(dca, "Decision curve — NHANES-MC L3 (calibrated headline)",
                        FIGURES / "decision_curve_headline.png")
    return dca


def main():
    csv = NHANES_PROC / MC_RAW
    if not csv.exists():
        print(f"MISSING: {csv}\nRun: make data")
        sys.exit(1)
    df = pd.read_csv(csv)
    y = df["target_binary"].astype(int).to_numpy()
    print(f"NHANES-MC headline: n={len(df)} prev={y.mean():.3f}")
    print("computing calibrated OOF (isotonic, nested) ...", flush=True)
    p = calibrated_oof(df)
    print(f"overall calibrated ECE = {ece(y, p):.4f}")

    print("\n[Subgroup calibration · per-group ECE]")
    tab = subgroup_calibration(df, p)
    print(tab.to_string(index=False))

    dca = headline_decision_curve(df, p)
    pt = dca.loc[dca["nb_model"].idxmax()]
    print(f"\n[Decision curve] peak model net benefit at threshold "
          f"{pt['threshold']:.2f} (model {pt['nb_model']:.3f} vs "
          f"treat-all {pt['nb_treat_all']:.3f})")
    print("Wrote subgroup_calibration_ece.csv, decision_curve_headline.csv + figures.")


if __name__ == "__main__":
    main()
