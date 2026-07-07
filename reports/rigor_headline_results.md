# Scientific Rigor on the Real Headline Models — Phase 2

**TR özet:** Faz-1 (`scientific_rigor.md`) titizlik araçlarını bir *logistic-regression
vekili* üzerinde kanıtlamıştı. Faz-2, aynı araçları projenin **gerçek LightGBM başlık
model ailesine** — başlık veri seti olan **NHANES çok-döngü** (n=55.416) üzerinde —
uygular. Sonuç: (1) katman ablation'ı artık DeLong p-değerleriyle (örtüşen GA yerine),
(2) tanı-farkında tavan farkı p<10⁻²³⁸ ile anlamlı, (3) survey-weighted (nüfus-temsili)
değerlendirmede ayrıştırma korunuyor, (4) MICE, medyan imputation'a karşı ölçülebilir
kazanç sağlamıyor (LightGBM eksikliği zaten iyi yönetiyor), (5) yaşa göre eşitlik açığı
grup-özel eşiklerle yarıdan fazla kapanıyor. Tüm sayılar `make rigor-headline` ile
üretilir; `outputs/rigor_headline_*` altına yazılır.

Everything below is produced by `python -m src.eval.rigor_headline` (target
`make rigor-headline`) and is scored on **out-of-fold** predictions from the real
**LightGBM** model with the **same** `StratifiedKFold(5, seed=42)` used everywhere
else, so all layers are paired on the same patients (DeLong is valid) and imputation
stays inside each fold (no leakage). The L3 OOF AUROC reproduces the calibration
run's `mc_lgbm` number (0.838) to the digit — a cross-check that the pipeline is
identical to the shipped headline model.

---

## 1. Layered ablation with DeLong significance — the story is now tested, not eyeballed

Previously the "L3 > L2 > L1" claim rested on non-overlapping *bootstrap* CIs.
DeLong's paired test gives a proper p-value on the same patients.

**NHANES-MC, binary At-Risk, real LightGBM OOF (n = 55,416):**

| Layer | Features | AUROC | DeLong 95% CI |
|---|--:|--:|---|
| L1 · demographics | 3 | 0.797 | [0.793, 0.801] |
| L2 · + anthropometrics | 5 | 0.824 | [0.820, 0.827] |
| L3 · + lifestyle (leakage-free) | 22 | **0.838** | [0.835, 0.841] |
| L4 · + diagnosis-aware (ceiling) | 27 | 0.866 | [0.863, 0.870] |

| Comparison (paired DeLong) | Δ AUROC | p-value | Significant |
|---|--:|--:|:--:|
| L2 vs L1 | +0.0267 | 1.1 × 10⁻¹³⁰ | **Yes** |
| L3 vs L2 | +0.0144 | 1.0 × 10⁻⁶⁷ | **Yes** |
| L4 (diagnosis-aware) vs L3 | +0.0284 | 3.4 × 10⁻²³⁹ | **Yes** |

Every information block adds a statistically significant increment on the real
headline model. The **diagnosis-aware ceiling** is a real +0.028 over the
leakage-free L3 (p < 10⁻²³⁸) — the leakage-free screening model already captures
~97% of the ceiling AUROC *without* any diagnostic variable.

## 2. Survey-weighted, population-representative evaluation (real LightGBM)

Run on **NHANES-J** (the cycle that carries the design variables `WTMEC2YR`,
`SDMVSTRA`, `SDMVPSU`), L3, with a stratified PSU cluster bootstrap (B = 500).

| Metric | Unweighted | Weighted | 95% design CI |
|---|--:|--:|---|
| Prevalence | 0.395 | **0.324** | [0.311, 0.339] |
| AUROC | 0.820 | 0.814 | [0.802, 0.825] |
| Brier | 0.174 | 0.168 | [0.162, 0.174] |

The prevalence correction is large (the examined sample over-represents higher-risk
people), but **discrimination is essentially unchanged** under proper weighting —
the weighted AUROC CI contains the unweighted point. The model is not an artifact of
the sampling design.

## 3. MICE vs median imputation — an honest null result

MICE (`IterativeImputer`) was run head-to-head against median fill on the L3 model,
inside the pipeline, on the heavy-missingness columns (triglycerides ~53%, alcohol ~45%).

| Imputation | AUROC | DeLong vs median |
|---|--:|---|
| Median (baseline) | 0.8380 | — |
| MICE | 0.8378 | Δ = −0.0001, p = 0.75 |

**No measurable difference.** The gradient-boosted headline model already routes around
missingness natively, so the simpler median baseline is fully defensible — MICE adds
compute without adding signal here. (This is a *finding*, not a failure: it justifies
the baseline choice rather than leaving it as an untested limitation.)

## 4. Fairness mitigation on the real model

Group-specific (Youden) thresholds + per-group isotonic recalibration, NHANES-MC L3.

| Dimension | bal-acc gap @0.5 | @ group-specific thr | Brier gap raw → recal |
|---|--:|--:|---|
| Sex | 0.016 | 0.018 | 0.014 → 0.012 |
| Race | 0.052 | 0.055 | 0.042 → 0.040 |
| Age | **0.147** | **0.066** | 0.155 → 0.143 |

The **age** disparity — the project's largest, and (as the audit predicted)
base-rate driven — is **more than halved** by group-specific thresholds:
60+ balanced accuracy 0.563 → 0.648, 18–40 0.636 → 0.714, <18 0.531 → 0.661.
Per-group recalibration lowered Brier in **every** subgroup on every dimension.
The race gap widens slightly under group thresholds (small subgroups get noisy
per-group cut-points), so the safer universal mitigation there is per-group
**recalibration**, not per-group thresholds — the same conclusion the surrogate
demo reached, now confirmed on the real model.

## 5. Nested cross-validation of the headline number

`nested_cv_score` (outer 5-fold, inner 3-fold re-tuning, Optuna TPE) on the
NHANES-MC L3 model replaces the single 80/20 split, so the reported number carries
the training-split + hyperparameter variance the bootstrap CIs miss.

| Model | Nested-CV AUROC (mean ± std) | Per-fold |
|---|--:|---|
| **LightGBM (headline)** | **0.841 ± 0.002** | 0.837, 0.841, 0.841, 0.840, 0.844 |
| Logistic Regression | 0.834 ± 0.003 | 0.831, 0.836, 0.832, 0.834, 0.839 |

The single-split headline (0.835) is **confirmed, not inflated**: nested CV —
which re-tunes hyperparameters inside every outer fold, so it also absorbs
training-split and hyperparameter-choice variance — lands LightGBM at
**0.841 ± 0.002**. The tiny fold-to-fold spread (σ ≈ 0.002) shows the headline was
not a lucky split. Logistic regression trails by ~0.006, consistent with the
"why LogReg is competitive at this scale" note in the main results.

---

## Reproducing

```bash
make rigor-headline   # DeLong + survey-weighted + MICE + fairness on the real LightGBM
make tune             # nested-CV headline number (LogReg + LightGBM on NHANES-MC L3)
```

Artifacts: `outputs/rigor_headline_layer_auroc.csv`, `outputs/rigor_headline_delong.json`,
`outputs/rigor_headline_survey_weighted.csv`, `outputs/rigor_headline_mice_vs_median.json`,
`outputs/rigor_headline_fairness_{sex_lab,race_lab,age_grp}.csv`,
`outputs/nested_cv_tuning.csv`.
