# Model Card — PreDx Diabetes/Prediabetes Screening Models

**TR özet:** Bu belge, PreDx'in sevk edilen tarama modellerini standart *Model Card*
(Mitchell ve diğ., 2019) biçiminde belgeler: ne oldukları, hangi amaçla / hangi amaç
**dışında** kullanılmaları gerektiği, hangi veriyle eğitildikleri, ölçülen performans
(kalibrasyon, nested-CV, DeLong, survey-weighted, alt-grup eşitliği) ve etik uyarılar.
Tek cümlelik özet: **laboratuvar testi olmadan diyabet/prediyabet riskini tahmin eden,
sızıntısız ve kalibre bir tarama aracıdır — teşhis aracı değildir.**

> ⚠️ **Screening estimate, not a diagnosis.** These models must not be used for
> clinical decision-making. Diagnostic values (HbA1c, fasting glucose) are never
> model inputs.

---

## Model details

- **Developed by:** Group 13 — AML Final Project (academic / portfolio work, 2026).
- **Model type:** Supervised binary and 3-class classifiers in a scikit-learn
  `Pipeline` (median/mode imputation + scaling/one-hot **inside** the pipeline) with
  **isotonic probability calibration** (`CalibratedClassifierCV`, cv=5).
- **Model families:** Logistic Regression (interpretable baseline), Random Forest,
  and **LightGBM** (headline). `class_weight="balanced"`, `SEED=42`.
- **Targets:**
  - *Binary* — Normal vs At-Risk (Prediabetes ∪ Diabetes); the headline screening decision.
  - *3-class* — Normal / Prediabetes / Diabetes (ADA HbA1c cut-points: <5.7 / 5.7–6.4 / ≥6.5).
- **Feature layers (cumulative, leakage-free):** L1 demographics → L2 +anthropometrics
  → L3 +lifestyle/comorbidity → L4 +clinical (blood pressure, lipids; app-optional).
- **Served artifacts:** 22 calibrated models (16 NHANES L1–L4 × 2 targets, 6 BRFSS
  L1–L3 × 2 targets), loaded by the Streamlit app.
- **Version:** 0.1.0. **License:** proprietary — portfolio use only (see `LICENSE`).

## Intended use

- **Primary:** a lab-free **screening / triage** signal — "who should be encouraged to
  get an HbA1c / fasting-glucose test?" — from demographics, body measurements and
  lifestyle. Educational and portfolio demonstration of a rigorous ML pipeline.
- **Users:** the authors, reviewers, and learners inspecting methodology.
- **Out of scope (do not use for):** clinical diagnosis or treatment decisions; any
  real medical use; populations outside the US survey frame (no external validation);
  automated decision-making about individuals; anyone under 18 as a standalone tool
  (minors are present in the multi-cycle data and flagged as a distinct equity group).

## Factors

Evaluated subgroups: **sex**, **race/ethnicity** (NHANES coding), and **age band**
(<18, 18–40, 41–60, 60+). Diabetes base rate varies strongly across these (e.g. 14% at
18–40 vs 61% at 60+), which drives much of the between-group performance spread.

## Metrics & why

- **AUROC** (ranking / discrimination — the screening decision), with **DeLong** CIs
  and paired tests.
- **AUPRC, balanced accuracy, F1** (imbalance-aware operating performance).
- **Brier score + ECE + reliability curves** (calibration — a "30%" must mean 30%).
- **Decision-curve net benefit** (clinical utility beyond discrimination).
- **Survey-weighted** metrics (population representativeness).

## Evaluation data & quantitative results

Headline model = **NHANES multi-cycle, L3 (leakage-free lifestyle), LightGBM**
(n = 55,416; at-risk prevalence 0.337). Out-of-fold (5-fold) unless noted.

| Property | Value |
|---|---|
| Binary AUROC (single 80/20 split) | 0.835 [0.826, 0.843] |
| Binary AUROC (**nested CV**, outer 5 × inner 3, Optuna) | **0.841 ± 0.002** |
| Binary AUROC (calibrated OOF) | 0.840 · ECE 0.093 → **0.0045** |
| Layer ablation (paired DeLong) | L2>L1 p≈1e-130 · L3>L2 p≈1e-67 (all significant) |
| Diagnosis-aware ceiling (L4 vs L3) | 0.866 vs 0.838, Δ+0.028, p≈3e-239 (leakage-free captures ~97%) |
| MICE vs median imputation | no difference (Δ−0.0001, p=0.75) |
| Survey-weighted (NHANES-J L3) | prevalence 0.395→0.324; AUROC 0.820→0.814 (unchanged) |
| Temporal (pre-pandemic → post-pandemic L) | 0.820 [0.811, 0.829] vs 0.835 (CIs overlap) |

Full numbers: `reports/results_summary.md`, `reports/confidence_intervals.md`,
`reports/calibration_cv.md`, `reports/rigor_headline_results.md`.

## Ethical considerations, subgroup equity & mitigation

- **Race:** lowest discrimination in **Black (NH)** (AUROC 0.792 vs 0.820 overall) —
  the group with the highest diabetes rate. A classic equity signal (weaker where risk
  is most common); monitor before any use.
- **Age:** largest gap (AUROC 0.703 in 60+), **largely a base-rate effect**. Implemented
  mitigation: group-specific (Youden) thresholds **more than halve** the balanced-accuracy
  gap (0.147 → 0.066); per-group recalibration lowers Brier in every subgroup.
- **Self-report bias:** BRFSS targets are self-reported and miss undiagnosed diabetes
  (prediabetes is ~2.3% self-report vs ~23.8% by lab — the gap the tool addresses).
- **Population validity:** US survey data only; a Turkish user's inputs are mapped
  approximately to US coding — a real distribution-shift caveat.

## Caveats & recommendations

- Not calibrated per-subgroup by default; use per-group recalibration and group
  thresholds (provided in `src/eval/fairness.py`) before any subgroup-sensitive use.
- Cross-sectional: predicts current status, not future incidence.
- The `+diagnosis-aware` model is a research **upper bound only** — never a screening
  tool — and is never served by the app (enforced by `tests/test_leakage_guard.py`).
