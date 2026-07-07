# Scientific Rigor — Phase 1 additions

**TR özet:** Bu belge, projenin öz-değerlendirmesinde (`PROJE_DEGERLENDIRME.md`)
"gelecek iş" olarak bırakılan bilimsel eksikleri kapatan Faz-1 araçlarını
belgeler: (1) nested k-fold CV + hiperparametre araması, (2) MICE imputation
seçeneği, (3) survey-weighted (nüfus-temsili) değerlendirme, (4) klinik fayda
analizi (operating points + decision-curve), (5) AUROC farkları için DeLong testi,
(6) alt-grup eşitlik **düzeltmesi** (grup-özel eşik + grup-bazlı recalibration).
Tüm saf fonksiyonlar birim testleriyle (21/21) ve gerçek NHANES verisinde uçtan
uca (`make rigor`) doğrulandı.

This addendum turns the six items the project's own review listed as "future
work" into implemented, tested tooling. Every result below comes from
`python -m src.eval.rigor_demo` (target `make rigor`) run on the NHANES-J adult
sample (n = 5,261, at-risk prevalence 0.439). To stay runnable without LightGBM,
the demo scores with a **logistic-regression surrogate** using out-of-fold
predictions; the same functions apply unchanged to the calibrated LightGBM models
in the full environment.

> **Phase 2 — these tools have now been run on the real headline models.**
> The same DeLong / survey-weighted / MICE / fairness analyses were executed on the
> actual **LightGBM** headline family over the **NHANES multi-cycle** headline set
> (n = 55,416) via `make rigor-headline`. See **`rigor_headline_results.md`** for the
> real-model numbers; the surrogate below is retained only as the fast, dependency-free
> proof of the tooling. The real-model L3 OOF AUROC reproduces the shipped headline
> (0.838) exactly.

---

## 1. DeLong test for AUROC differences — `src/eval/stats.py`

The layered story ("L3 > L2 > L1") and the "leakage-free vs diagnosis-aware
ceiling" claim previously rested on **overlapping bootstrap CIs**, an informal
argument. DeLong's paired test gives a proper p-value for two AUROCs measured on
the *same* patients, plus an exact single-AUROC CI. Fast O(n log n) midrank
algorithm (DeLong 1988; Sun & Xu 2014).

| Comparison | AUROC | Δ | p-value | Significant |
|---|---|---|---|---|
| L3 vs L2 (NHANES-J, surrogate) | 0.817 vs 0.799 | +0.018 | 3.6 × 10⁻¹¹ | **Yes** |

The AUROC computed by the module matches `sklearn.roc_auc_score` to 1e-9
(including ties); identical models return Δ = 0, p = 1.

## 2. Survey-weighted, population-representative evaluation — `src/eval/survey_weighted.py`

The baseline ignores the sampling design, so its numbers describe the respondent
pool, not the population — a headline limitation. This module adds weighted
prevalence / AUROC / Brier (tie-corrected weighted Mann-Whitney for AUROC) and a
**stratified cluster bootstrap** (resample PSUs within strata — the standard
design-consistent variance estimator) using `WTMEC2YR`, `SDMVSTRA`, `SDMVPSU`.

| Metric | Unweighted | Weighted | 95% design CI |
|---|---|---|---|
| Prevalence | 0.439 | **0.347** | [0.332, 0.363] |
| AUROC | 0.817 | 0.822 | [0.810, 0.836] |
| Brier | 0.175 | 0.164 | [0.157, 0.170] |

The prevalence correction (0.439 → 0.347) is large: the examined sample
over-represents higher-risk groups. Discrimination is essentially unchanged under
weighting, which is reassuring. Weighted AUROC matches `sklearn`'s
`sample_weight` AUROC and an O(n²) brute-force check to 1e-9.

## 3. Clinical-utility analysis — `src/eval/clinical_utility.py`

AUROC ranks patients; a screening tool makes a refer/don't-refer decision. Added:
an **operating-point table** (sensitivity, specificity, PPV, NPV, F1, flagged-rate
at each threshold), the **Youden-optimal threshold**, and **decision-curve
analysis** (net benefit vs treat-all / treat-none; Vickers & Elkin 2006).

- Youden-optimal threshold ≈ **0.45** → sensitivity 0.827, specificity 0.671.
- The decision curve (`outputs/figures/rigor_decision_curve.png`) sits above both
  default strategies across the plausible threshold range — the tool adds net
  clinical benefit, not just a good AUROC.

## 4. MICE imputation option — `src/features/imputation.py`

`build_preprocessor(..., numeric_impute="mice")` swaps median fill for
`IterativeImputer` (multivariate), so the heavy-missingness columns
(triglycerides ~53%, alcohol ~45%) can be compared head-to-head. Imputation still
happens **inside** the pipeline, preserving the no-leakage guarantee. This is a
drop-in replacement for the ad-hoc `make_preprocessor` in the training scripts.

## 5. Nested CV + hyperparameter search — `src/models/tune.py`

Replaces the single 80/20 split + fixed hyperparameters. `nested_cv_score` runs an
**outer** StratifiedKFold that re-tunes inside each fold (**inner** CV), giving an
unbiased generalization estimate with a fold-to-fold spread — capturing the
training-split and hyperparameter variance the bootstrap CIs miss. Uses **Optuna**
(TPE) when installed, else falls back to `RandomizedSearchCV`, so it runs with or
without the extra dependency. `make tune` runs it on the NHANES L3 model.

## 6. Fairness **mitigation** (not just audit) — `src/eval/fairness.py`

The equity audit measured disparities; this acts on them and re-audits:

- **Group-specific thresholds** (Youden-optimal per group) instead of a global 0.5.
- **Per-group isotonic recalibration** so "30%" means the same in every subgroup.

| Dimension | Balanced-acc gap @0.5 | @ group-specific thr | Note |
|---|---|---|---|
| Age | 0.097 | **0.074** | 60+ balanced acc 0.581 → **0.646**; 18–40 0.595 → **0.720** |
| Sex | 0.029 | 0.031 | already negligible (matches audit) |
| Race | 0.047 | 0.077 | *widened* — see caveat |

**Honest caveat.** Group-specific thresholds helped the age disparity a lot (it is
base-rate driven, exactly as the audit predicted) but slightly *widened* the race
balanced-accuracy spread on this surrogate, because tiny groups (e.g. Other/Multi,
n = 274) get noisy per-group thresholds. Takeaway: apply group thresholds only
where a group is large and the gain is stable; **per-group recalibration is the
safer universal mitigation** — it reduced Brier in every subgroup here.

---

## Reproducing

```bash
make rigor      # DeLong + survey-weighted + decision-curve + fairness (runs today)
make tune       # nested-CV hyperparameter search (needs .[train] deps for LightGBM)
make test       # 21 unit tests for the pure functions
```

Artifacts: `outputs/rigor_delong.json`, `outputs/rigor_survey_weighted.csv`,
`outputs/rigor_operating_points.csv`, `outputs/rigor_decision_curve.csv`,
`outputs/rigor_fairness_*.csv`, `outputs/figures/rigor_decision_curve.png`.

**On the demo surrogate.** The numbers *in this file* use a logistic-regression
surrogate so the phase is runnable without the LightGBM stack. This is no longer the
end of the story: **Phase 2 (`rigor_headline_results.md`, `make rigor-headline`) runs
the identical analyses on the real calibrated LightGBM headline models**, so the
layered ablation now carries DeLong p-values, the diagnosis-aware ceiling gap is
significant at p < 10⁻²³⁸, survey-weighting leaves discrimination intact, MICE shows
no gain over the median baseline, and the age-fairness gap is more than halved by
group-specific thresholds — all on the actual headline model, not a surrogate.
