# External Validation & Validation Depth — Phase 5

**TR özet:** Bu belge, projenin en büyük sınırlamasını — *"yalnızca ABD verisi, dış
doğrulama yok"* — mümkün olan en güçlü vekille kapatır: **çapraz-veri transferi**
(bir CDC anketinde eğit, diğerinde test et). Ayrıca ayrıştırmanın ötesine geçer:
**alt-grup kalibrasyon eğrileri** (kalibrasyon eşitliği) ve **decision-curve** analizi
(klinik fayda). Bulgu: modeller iki veri seti, iki ölçüm aracı ve iki farklı hedef
tanımı (öz-bildirim vs lab HbA1c) arasında **~%98 ayrıştırmayı koruyarak** transfer olur.

---

## 1. Cross-dataset transfer — external validity without non-US data

BRFSS and NHANES are **independent** CDC surveys: different sampling frames, different
instruments, and different target definitions (BRFSS self-report, at-risk prevalence
≈16%; NHANES lab HbA1c, ≈34%). Training on one and testing on the other therefore
stresses generalization across a **population shift and a label-definition shift at
once** — the strongest external-validity proxy available without a non-US cohort.

Both datasets are projected onto a **common canonical feature space** (13 features
present in both: age, sex, BMI, race [5 categories], ever-smoked, physical inactivity,
heart disease, stroke, education band). NHANES-only features (waist, blood pressure,
lipids) are excluded, so the within-dataset numbers here are **lower** than the
full-feature headline (BRFSS L3 0.805, NHANES-MC L3 0.838) — the comparison is
apples-to-apples *within the shared space*. AUROC is rank-based, so the different
prevalence does not invalidate it (calibration would shift; §2 examines that).

**LightGBM, common features (BRFSS n=150,000 sample · NHANES n=55,416):**

| Train | Test | Type | AUROC | 95% CI |
|---|---|---|--:|---|
| BRFSS | BRFSS | within (OOF) | 0.776 | [0.773, 0.779] |
| NHANES | NHANES | within (OOF) | 0.825 | [0.821, 0.828] |
| **BRFSS** | **NHANES** | **transfer** | **0.811** | [0.808, 0.815] |
| **NHANES** | **BRFSS** | **transfer** | **0.759** | [0.756, 0.762] |

- **NHANES → BRFSS** transfer 0.759 retains **98%** of within-BRFSS (0.776).
- **BRFSS → NHANES** transfer 0.811 retains **98%** of within-NHANES (0.825).

Both directions lose only ~0.015–0.017 AUROC despite the population, instrument **and**
target-definition change. The learned risk structure (age, BMI, smoking, inactivity,
comorbidity, education, race) is **not an artifact of one survey's design or its label
definition** — it transfers. This is the project's strongest available answer to
"would it generalize beyond the data it was trained on?".

Reproduce: `make cross-validate` → `outputs/cross_dataset_transfer.csv`.

## 2. Subgroup calibration — does "30%" mean 30% in every group?

Discrimination equity was audited in `rigor_headline_results.md`. A globally-calibrated
model can still be miscalibrated *within* a subgroup, which matters for a screening
score read as an absolute probability. Per-subgroup reliability curves + ECE on the
**isotonic-calibrated** NHANES-MC L3 out-of-fold predictions:

**Overall calibrated ECE = 0.0044** (matches the headline calibration run). Per-group:

| Dimension | Best-calibrated group | Worst-calibrated group | Range |
|---|---|---|---|
| Sex | Female 0.0070 | Male 0.0071 | essentially identical |
| Age | <18 0.0044 · 41–60 0.0062 | 60+ 0.0120 (prev 0.61) | 0.004–0.012 |
| Race | White(NH) 0.0057 | Asian(NH) 0.0192 (n=3,831) | 0.006–0.019 |

**Every subgroup's ECE is below 0.02** — the globally isotonic-calibrated model stays
calibrated *within* each group, so a displayed "30%" means ≈30% for men and women, every
age band, and every race group. The largest residual miscalibration is the smallest race
group (Asian NH), consistent with per-group recalibration being the safer fix there (as
`rigor_headline_results.md` recommended).

Figure: `outputs/figures/subgroup_calibration.png`.

## 3. Decision-curve analysis on the headline model

AUROC ranks patients; a screening tool makes a refer / don't-refer decision.
Net benefit vs treat-all / treat-none (Vickers & Elkin 2006) on the calibrated
headline OOF predictions:

The model's net benefit **exceeds both treat-all and treat-none across ~91%** of the
0.01–0.99 threshold range. At a 0.30 referral threshold it adds **+0.142** net benefit
over treat-all (0.196 vs 0.053); near the base rate (0.34) treat-all turns negative
(−0.004) while the model stays positive (0.179). The tool adds real decision value, not
just a good AUROC.

Figure: `outputs/figures/decision_curve_headline.png`.

Reproduce §2–3: `make validation-depth`.

---

## What this closes

The README previously listed *"US data only — no external validation"* as an open
limitation. Phase 5 replaces that with a measured result: **98% discrimination transfer
across two independent surveys and two target definitions**, plus calibration-equity and
clinical-utility evidence on the headline model. A true non-US cohort remains the only
stronger test, and is still out of scope for this dataset.
