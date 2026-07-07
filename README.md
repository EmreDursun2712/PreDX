<a id="top"></a>
# 🩺 PreDx — Early Diabetes Risk Assessment (BRFSS + NHANES)

**A leakage-free, calibrated machine-learning pipeline that estimates diabetes / prediabetes risk *without a lab test*, plus a bilingual (TR / EN) Streamlit web app.**

![CI](https://img.shields.io/badge/CI-lint%20%C2%B7%20mypy%20%C2%B7%20pytest%20%C2%B7%20docker-2ea44f)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Tests](https://img.shields.io/badge/tests-38%20passing-2ea44f)
![Core coverage](https://img.shields.io/badge/core%20coverage-78%25-2ea44f)
![License](https://img.shields.io/badge/license-portfolio%20only-lightgrey)

<sub>CI runs on GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)): ruff lint · mypy · pytest + coverage gate · Docker build, on Python 3.11 & 3.12. Badges are static (this is an unpublished portfolio repo with no live Actions URL).</sub>

🌐 **English** · [Türkçe ↓](#-türkçe)

<p align="center">
  <img src="readme_assets/anim_layers.gif" alt="Layered AUROC animation" width="720">
</p>

> ⚠️ **This is a screening estimate, not a medical diagnosis.** Diagnostic values such as HbA1c and fasting glucose are **never** given to the model as inputs (hard leakage guard). If the result is *Moderate* or *High*, see a clinician and get an HbA1c / fasting-glucose test.

---

## Table of contents

- [What it does](#what-it-does)
- [Two datasets & the prediabetes gap](#two-datasets--the-prediabetes-gap)
- [Pipeline architecture](#pipeline-architecture)
- [Methodology](#methodology)
- [Headline results](#headline-results)
- [Calibration — turning scores into real probabilities](#calibration--turning-scores-into-real-probabilities)
- [Temporal generalization](#temporal-generalization-the-headline-claim)
- [Subgroup equity audit](#subgroup-equity-audit)
- [What drives the prediction](#what-drives-the-prediction)
- [The web app](#the-web-app)
- [Project structure](#project-structure)
- [Quick start & reproduction](#quick-start--reproduction)
- [Requirements](#requirements)
- [Limitations](#limitations)
- [References](#references)

---

## What it does

This project tackles one question: **how well can you flag someone at risk of diabetes or prediabetes using only information available *before* any blood test** — age, body measurements, and lifestyle?

It is built in two parts:

1. **A research pipeline** — layered modeling, probability calibration, bootstrap confidence intervals, a subgroup-equity audit, and a pre-/post-pandemic temporal holdout, run independently on two complementary public-health datasets.
2. **A bilingual Streamlit web app** — users enter a few details and instantly see a calibrated risk estimate (Low / Moderate / High) from every dataset and information layer.

The headline screening model (**NHANES multi-cycle, lifestyle layer**) reaches **binary AUROC 0.835 [0.826–0.843]**, at or above clinical screening tools such as FINDRISC (~0.74–0.78).

---

## Two datasets & the prediabetes gap

Two complementary CDC datasets are used — **never merged at the row level** (different sampling frames, instruments and target definitions). Independent models on each provide *convergent validity*: if the same features predict risk under both a self-reported and a biochemical target, the signal is more credible.

![Datasets and the prediabetes gap](readme_assets/fig_dataset_gap.png)

| Dataset | Years | N (cleaned) | Target | At-risk prevalence |
|---|---|---:|---|---:|
| **BRFSS** (core) | 2020–2023 | 1,700,965 | `DIABETE3/4` self-report | 15.9% |
| **NHANES-J** | 2017–2018 | 6,045 | Lab **HbA1c** (ADA) | 39.5% |
| **NHANES-MC** (8 cycles) | 2005–2023 | 55,416 | Lab **HbA1c** (ADA) | 33.7% |

**The prediabetes gap is itself a finding.** Prediabetes is **2.3%** in self-report (BRFSS) but **23.8%** by lab HbA1c (NHANES) — a ~10× gap. Most prediabetes is *undiagnosed*, which is exactly the gap a screening tool is meant to close.

NHANES-MC combines eight cycles (D 2005-06 → L 2021-23; the **P** Pre-Pandemic release supersedes cycle J). Variable harmonization handles the race-coding change (RIDRETH1 ↔ RIDRETH3), the sleep-variable rename, and the blood-pressure instrument switch (BPX → oscillometric BPXO from cycle P).

| Cycle | D | E | F | G | H | I | P | L |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Years | '05–06 | '07–08 | '09–10 | '11–12 | '13–14 | '15–16 | '17–'20 | '21–23 |
| N | 6,493 | 6,427 | 6,930 | 6,145 | 6,643 | 6,326 | 9,737 | 6,715 |

---

## Pipeline architecture

![Architecture](readme_assets/fig_architecture.png)

Raw survey files → cleaning with a hard leakage guard → cumulative feature layers → three model families → calibration & validation → a bilingual screening app.

---

## Methodology

### Leakage control (the core integrity guarantee)

Diabetes modeling is uniquely exposed to **target leakage** because several variables *define* or *co-occur with* the disease. These are placed in a hard-coded leakage set and **forbidden in every screening model**:

`LBXGH` (HbA1c — defines the target) · `LBXGLU` (fasting glucose) · `DIQ010` (ever told diabetes) · `DIQ160` (ever told prediabetes) · `DIQ170` (ever told at-risk) · `DIQ050` (taking insulin) · `DIQ070` (diabetic pills).

They reappear **only** in a clearly labeled *Extended (diagnosis-aware)* model used purely as an upper-bound benchmark — never as a screening tool.

### Layered (incremental) feature blocks

| Layer | Adds | Rationale |
|---|---|---|
| **L1** | Demographics (age, sex, race) | Cheapest possible triage |
| **L2** | + Anthropometrics (BMI, waist) | One clinic visit, no lab |
| **L3** | + Lifestyle / comorbidity (smoking, alcohol, activity, sleep, family history, heart disease/stroke, non-glycemic labs) | Full questionnaire |
| **L4** | + Clinical (blood pressure, cholesterol, triglycerides) | NHANES only, optional in the app |

### Targets, models & evaluation

- **Targets:** *Binary* (Normal vs At-Risk = Prediabetes ∪ Diabetes — the headline screening decision) and *3-class* (Normal / Prediabetes / Diabetes). NHANES uses ADA HbA1c cut-points: <5.7% Normal, 5.7–6.4% Prediabetes, ≥6.5% Diabetes.
- **Models:** Logistic Regression (interpretable baseline), Random Forest, **LightGBM** (headline). All with `class_weight="balanced"`, `SEED=42`, a single stratified 80/20 split.
- **Preprocessing** lives inside an sklearn `Pipeline`: median imputation + scaling for numerics, mode imputation + one-hot for categoricals — so fitting can never leak across the train/test boundary.
- **Metrics:** AUROC, AUPRC, balanced accuracy, macro/weighted F1, Brier score, calibration curves, plus bootstrap 95% CIs.

---

## Headline results

Discrimination improves monotonically as information is added — and the pattern **replicates across all three datasets**, the central convergent-validity result.

![Layered AUROC progression](readme_assets/fig_layered_auroc.png)

**Binary AUROC (best model per layer) with bootstrap 95% CI:**

| Dataset | L1 demographics | L2 + anthropometrics | L3 + lifestyle |
|---|---|---|---|
| BRFSS (n_test ≈ 340k) | 0.700 [0.698, 0.702] | 0.760 [0.758, 0.762] | **0.805 [0.804, 0.807]** |
| NHANES-J (n_test ≈ 1.2k) | 0.790 [0.766, 0.814] | 0.824 [0.800, 0.847] | **0.841 [0.819, 0.863]** |
| NHANES-MC (n_test ≈ 11k) | 0.793 [0.784, 0.801] | 0.821 [0.812, 0.828] | **0.835 [0.826, 0.843]** |

**Reading the ablation:** anthropometrics (BMI/waist) is the one block that separates significantly on its own across datasets; lifestyle adds a consistent but smaller increment. NHANES starts higher (its target is biochemical truth, not self-report) and saturates earlier; BRFSS starts lower but gains more from lifestyle data.

**Every increment is statistically significant (paired DeLong, real LightGBM OOF, NHANES-MC).** On the same patients, each block adds a significant increment — not just non-overlapping CIs: L2 vs L1 Δ +0.0267 (p ≈ 1×10⁻¹³⁰), L3 vs L2 Δ +0.0144 (p ≈ 1×10⁻⁶⁷). Full table in [`reports/rigor_headline_results.md`](reports/rigor_headline_results.md).

**The headline number is nested-CV confirmed, not a lucky split.** Nested cross-validation (outer 5-fold, inner 3-fold Optuna re-tuning) on NHANES-MC L3 — which also absorbs training-split and hyperparameter-choice variance — puts LightGBM at **0.841 ± 0.002**, matching the single-split 0.835 headline. The σ ≈ 0.002 spread shows the result is stable across folds.

**3-class & the diagnosis-aware ceiling (NHANES-MC, macro AUROC):** the leakage-free L3 model reaches **0.807–0.811**; adding diagnosis-aware variables (L4) lifts it to **0.860** — a gap of only **+0.049**. The leakage-free model already captures ~94% of the achievable signal *without* leaky variables. On the **binary** target the same ceiling is now tested with DeLong: leakage-free L3 **0.838** → diagnosis-aware L4 **0.866**, a real +0.028 (p ≈ 3×10⁻²³⁹) — the leakage-free screening model reaches ~97% of the diagnosis-aware ceiling's discrimination.

> **Why Logistic Regression sometimes wins.** On single-cycle NHANES-J (6k rows) logistic regression matches or beats LightGBM; only at multi-cycle scale (55k rows) do gradient-boosted trees take the lead. Reporting all three families shows the result was not "throw LightGBM at it and report the best."

---

## Calibration — turning scores into real probabilities

A screening score is only useful if "30%" really means *30 out of 100 such people are at risk*. Because models are trained with `class_weight="balanced"`, raw scores are inflated. Isotonic calibration (`CalibratedClassifierCV`, `cv=5`, with imputation **inside** each fold) fixes this with almost no loss of discrimination.

![Calibration before/after](readme_assets/fig_calibration.png)

| Model | n | Brier (before → after) | ECE (before → after) | AUROC (before → after) |
|---|---:|---|---|---|
| BRFSS · LightGBM | 50,000 | 0.182 → **0.111** | 0.232 → **0.003** | 0.802 → 0.803 |
| NHANES-J · LightGBM | 6,045 | 0.174 → **0.167** | 0.068 → **0.011** | 0.820 → 0.823 |
| NHANES-J · LogReg | 6,045 | 0.167 → **0.162** | 0.069 → **0.010** | 0.834 → 0.833 |
| NHANES-MC · LightGBM | 55,416 | 0.164 → **0.152** | 0.093 → **0.0045** | 0.838 → 0.840 |

Expected Calibration Error drops **6–80×**; AUROC is preserved (calibration is monotonic). The app serves these calibrated models, so the percentages it shows are **real probabilities**, not relative scores.

---

## Temporal generalization (the headline claim)

The strongest deployability evidence: train on **pre-pandemic** cycles (2005 – March 2020) and test on the **post-pandemic** cycle L (2021–2023).

![Temporal generalization](readme_assets/fig_temporal.png)

A model trained before the pandemic scores **AUROC 0.820 [0.811, 0.829]** on post-pandemic data — only **~0.015 below** the random-split baseline (0.835), and the confidence intervals **overlap**. The drop is within statistical noise: the underlying clinical risk structure (age, BMI, waist, lifestyle, comorbidities) is **stable across the pandemic disruption**. The tool is deployable in 2026 without retraining on post-pandemic data alone.

---

## Subgroup equity audit

Performance is measured separately by sex, race and age on the held-out adult test set (n = 9,564). Equity matters as much as headline accuracy.

![Subgroup equity](readme_assets/fig_subgroup_equity.png)

- **Sex** — negligible gap (ΔAUROC 0.023; women slightly better).
- **Race** — moderate, worth monitoring. The lowest performance is in the **Black (NH)** group (AUROC 0.792 vs 0.820 overall) — which also has the highest diabetes rate (~49%). A classic equity signal: weaker discrimination exactly where risk is most common.
- **Age** — the largest disparity (AUROC 0.703 in 60+), but **largely a base-rate effect**: diabetes prevalence rises from 14% (18–40) to 61% (60+), so ranking individuals gets intrinsically harder and a fixed 0.5 threshold sits poorly. Group-specific thresholds / calibration are recommended for older adults.

**Mitigation is implemented, not just recommended.** On the real headline model, group-specific (Youden) thresholds **more than halve** the age balanced-accuracy gap (0.147 → 0.066; 60+ 0.563 → 0.648), and per-group isotonic recalibration lowers Brier in every subgroup. Details in [`reports/rigor_headline_results.md`](reports/rigor_headline_results.md).

---

## What drives the prediction

SHAP/importance analysis on the leakage-free lifestyle model. **Age, waist/BMI and blood pressure dominate; lifestyle adds a meaningful tail** — the same rank order on both datasets.

![Feature importance](readme_assets/fig_feature_importance.png)

> These values show statistical association, **not medical causation**.

---

## The web app

A bilingual (Turkish / English) Streamlit interface. Fill in a short form → press **Estimate my risk** → see:

- **Headline result** — Low / Moderate / High, with bands anchored to BRFSS prevalence (~16%): **Low <20% · Moderate 20–40% · High >40%**.
- **Detailed 3-class estimate** — calibrated Normal / Prediabetes / Diabetes probabilities.
- **Layer-by-layer risk** — a separate estimate for each information layer (L1→L4) and each dataset.
- **Optional clinical panel** — blood pressure / lipids unlock the L4 NHANES models; glucose & HbA1c are shown only as a separate ADA clinical reference (never fed to the model).
- **"Understand the Model" page** — which inputs are used, the feature-importance chart, layer logic, the equity signal, and limitations.

The app loads **22 active calibrated models** (16 NHANES across L1–L4 × 2 targets, 6 BRFSS across L1–L3 × 2 targets) and is hardened to never crash on a model load failure — it points the user to `rebuild_models` instead.

```bash
pip install -r requirements.txt
streamlit run app.py     # opens http://localhost:8501
```

There is also a **standalone, self-contained premium web interface** at
[`web/index.html`](web/index.html) — a single file (zero external requests, TR/EN,
light+dark, animated risk gauge, SHAP-style personal contributions) that runs by just
opening it in a browser. It uses a transparent front-end scoring approximation for the
interactive demo; the Streamlit app serves the calibrated LightGBM models.

---

## Project structure

```
PreDx/
├── app.py                      Entry point — st.navigation router (TR/EN)
├── web/index.html              Standalone premium web UI (self-contained, TR/EN)
├── views/
│   ├── risk.py                 Main screen: user input + every model's estimate
│   └── modeli_anla.py          "Understand the Model" page
├── data/
│   ├── brfss/                  BRFSS cleaned + imputed CSVs (core + extended)
│   └── nhanes/
│       ├── raw/                CDC XPT modules (8 cycles)
│       └── processed/          Single-cycle (J) and multi-cycle (MC) CSVs
├── codebooks/                  BRFSS + NHANES variable dictionaries
├── src/
│   ├── config.py               Paths, constants, feature blocks, leakage list
│   ├── data/                   nhanes_download / nhanes_clean / nhanes_multicycle
│   ├── features/blocks.py      Layer 1–4 feature definitions
│   ├── models/                 train_brfss / train_nhanes / train_nhanes_multicycle
│   ├── eval/                   metrics · bootstrap · run_bootstrap_ci ·
│   │                           calibration_cv · subgroup_audit
│   └── app/                    predict_core · i18n · train_app_models ·
│                               train_calibrated_models · train_brfss_calibrated ·
│                               rebuild_models · make_importance_fig
├── outputs/                    Model .joblib files, result CSVs, figures
├── reports/                    methodology · results · CIs · calibration · equity · Q&A
├── readme_assets/              Figures & GIF used in this README
├── HOW_TO_RUN_APP.md           App run guide
├── MODEL_CARD.md               Model card — intended use, metrics, equity, caveats
├── DATASHEET.md                Dataset datasheet — BRFSS + NHANES
└── CITATION.cff                How to cite this project
```

---

## Quick start & reproduction

```bash
# 1. Dependencies (Python 3.11+ — see Requirements)
pip install -r requirements.txt

# 2. Download + clean NHANES (single- and multi-cycle)
python -m src.data.nhanes_download
python -m src.data.nhanes_clean
python -m src.data.nhanes_multicycle

# 3. Train the research models
python -m src.models.train_brfss
python -m src.models.train_nhanes
python -m src.models.train_nhanes_multicycle

# 4. Evaluation (resumable; re-run until complete)
python -m src.eval.run_bootstrap_ci
python -m src.eval.calibration_cv
python -m src.eval.subgroup_audit

# 5. Build the app models (4 layers + calibrated, with YOUR sklearn)
python -m src.app.rebuild_models

# 6. Launch
streamlit run app.py
```

**Version mismatch?** The shipped `.joblib` models were built with scikit-learn 1.9.0. On an older version you may see `AttributeError: 'SimpleImputer' object has no attribute '_fill_dtype'`. Fix it once with `python -m src.app.rebuild_models`, which rebuilds the app models with your local scikit-learn.

---

## Requirements

- **Python ≥ 3.11** (the shipped models were pickled with scikit-learn 1.9.0, which requires 3.11+).
- `scikit-learn ≥ 1.9`, `lightgbm ≥ 4.0`, `pandas ≥ 2.0`, `numpy ≥ 1.24`, `scipy ≥ 1.10`, `streamlit ≥ 1.30`, `matplotlib`, `seaborn`, `joblib`.
- `shap` is **optional** (used only for one explainability figure); everything else runs without it.

---

## Deployment & governance

**Run it as a container** (reproducible, non-root, health-checked):

```bash
make docker-up          # docker compose up --build → http://localhost:8501
```

**Deploy the app** (the path, though this portfolio build is intentionally not published):
- **Streamlit Community Cloud** — point it at this repo with `app.py` as the entry;
  add the calibrated `.joblib` models (kept out of git) via a release asset or
  `make rebuild-models` in a setup step.
- **Hugging Face Spaces** (Streamlit SDK) — same `app.py`; ship the models as Space
  files or an LFS-tracked release. A `Dockerfile` Space can reuse the one here as-is.

**Governance docs** (publishable-grade, standardized):
- [`MODEL_CARD.md`](MODEL_CARD.md) — intended use, metrics, subgroup equity, caveats (Mitchell et al.).
- [`DATASHEET.md`](DATASHEET.md) — BRFSS + NHANES composition, collection, cleaning (Gebru et al.).
- [`CITATION.cff`](CITATION.cff) — how to cite. · [`LICENSE`](LICENSE) — portfolio-only.
- **Reproducible data:** `make verify-data` checks the derived tables against
  [`data/CHECKSUMS.sha256`](data/CHECKSUMS.sha256).

---

## Limitations

1. **Survey weights** — the headline models are unweighted (they describe the respondent pool). A **survey-weighted evaluation** is now reported: population-representative prevalence 0.324 [0.311, 0.339] vs 0.395 unweighted, with **discrimination unchanged** (weighted AUROC 0.814, CI contains the unweighted 0.820). See [`reports/rigor_headline_results.md`](reports/rigor_headline_results.md).
2. **Simple imputation** (median / mode), inside each fold to avoid leakage — and now **shown to be sufficient**: MICE (`IterativeImputer`) gives no measurable gain on the headline model (Δ AUROC −0.0001, p = 0.75).
3. **US data only** — no non-US cohort. But **cross-dataset external validation** is now reported: a model trained on one CDC survey and tested on the other (different population, instrument **and** target definition) **retains ~98% of its discrimination** in both directions (see [`reports/external_validation.md`](reports/external_validation.md)). A true Türkiye/other-population cohort remains the only stronger test.
4. **Binary is easier than 3-class** — a high binary score is expected; prediabetes detection is the hard part.
5. **BRFSS is self-report** — it misses undiagnosed diabetes and does not include family history.
6. **Cross-sectional** — predicts current status, not future incidence (longitudinal modeling is future work).

---

## References

- **BRFSS** — CDC Behavioral Risk Factor Surveillance System, 2020–2023.
- **NHANES** — CDC/NCHS National Health and Nutrition Examination Survey, 2005–2023.
- **ADA HbA1c thresholds** — American Diabetes Association, *Standards of Medical Care in Diabetes*, 2023.
- **FINDRISC** — Lindström & Tuomilehto, *Diabetes Care*, 2003.
- **LightGBM** — Ke et al., *NeurIPS*, 2017. · **SHAP** — Lundberg & Lee, *NeurIPS*, 2017.

Detailed write-ups live in `reports/`: `methodology.md`, `results_summary.md`, `confidence_intervals.md`, `calibration_cv.md`, `subgroup_equity.md`, `oral_defense_qa.md`, `scientific_rigor.md`, **`rigor_headline_results.md`** (DeLong / survey-weighted / MICE / fairness on the real LightGBM headline models), and **`external_validation.md`** (cross-dataset transfer, subgroup calibration, decision-curve).

<br>

---
---

# 🇹🇷 Türkçe

# 🩺 PreDx — Erken Diyabet Risk Değerlendirmesi (BRFSS + NHANES)

**Diyabet / prediyabet riskini *laboratuvar testi olmadan* tahmin eden, sızıntısız (leakage-free) ve kalibre edilmiş bir makine öğrenmesi boru hattı; ayrıca iki dilli (TR / EN) Streamlit web uygulaması.**

🌐 [English ↑](#top) · **Türkçe**

<p align="center">
  <img src="readme_assets/anim_layers.gif" alt="Katmanlı AUROC animasyonu" width="720">
</p>

> ⚠️ **Bu bir tarama tahminidir, tıbbi teşhis değildir.** HbA1c ve açlık glukozu gibi tanı koyan değerler modele **asla** girdi olarak verilmez (sıkı sızıntı koruması). Sonuç *Orta* veya *Yüksek* çıkarsa bir hekime danışın ve HbA1c / açlık glikozu testi yaptırın.

---

## İçindekiler

- [Ne yapar?](#ne-yapar)
- [İki veri seti & prediyabet uçurumu](#i̇ki-veri-seti--prediyabet-uçurumu)
- [Boru hattı mimarisi](#boru-hattı-mimarisi)
- [Metodoloji](#metodoloji)
- [Başlıca sonuçlar](#başlıca-sonuçlar)
- [Kalibrasyon — skorları gerçek olasılığa çevirmek](#kalibrasyon--skorları-gerçek-olasılığa-çevirmek)
- [Zamansal genelleme](#zamansal-genelleme-başlık-iddia)
- [Alt-grup eşitlik denetimi](#alt-grup-eşitlik-denetimi)
- [Tahmini ne yönlendiriyor?](#tahmini-ne-yönlendiriyor)
- [Web uygulaması](#web-uygulaması)
- [Proje yapısı](#proje-yapısı)
- [Hızlı başlangıç & reprodüksiyon](#hızlı-başlangıç--reprodüksiyon)
- [Gereksinimler](#gereksinimler)
- [Sınırlamalar](#sınırlamalar)
- [Kaynaklar](#kaynaklar)

---

## Ne yapar?

Bu proje tek bir soruya odaklanır: **herhangi bir kan testinden *önce* elde edilebilen bilgilerle** — yaş, vücut ölçüleri ve yaşam tarzı — bir kişinin diyabet veya prediyabet riskini ne kadar iyi yakalayabiliriz?

İki parçadan oluşur:

1. **Araştırma boru hattı** — katmanlı modelleme, olasılık kalibrasyonu, bootstrap güven aralıkları, alt-grup eşitlik denetimi ve pandemi öncesi/sonrası zamansal holdout; iki tamamlayıcı kamu sağlık veri setinde bağımsız olarak çalıştırılır.
2. **İki dilli Streamlit web uygulaması** — kullanıcı birkaç bilgi girer ve her veri seti ile bilgi katmanı için kalibre edilmiş bir risk tahmini (Düşük / Orta / Yüksek) görür.

Başlık tarama modeli (**NHANES çok-döngü, yaşam tarzı katmanı**) **binary AUROC 0.835 [0.826–0.843]** değerine ulaşır — FINDRISC (~0.74–0.78) gibi klinik tarama araçlarının düzeyinde veya üzerinde.

---

## İki veri seti & prediyabet uçurumu

İki tamamlayıcı CDC veri seti kullanılır ve **satır düzeyinde asla birleştirilmez** (örneklem çerçeveleri, ölçüm araçları ve hedef tanımları farklıdır). Her birinde bağımsız modeller *yakınsak geçerlilik* sağlar: aynı özellikler hem öz-bildirim hem biyokimyasal hedef altında riski iyi tahmin ediyorsa, sinyal daha güvenilirdir.

![Veri setleri ve prediyabet uçurumu](readme_assets/fig_dataset_gap.png)

| Veri seti | Yıllar | N (temiz) | Hedef | Risk altı prevalans |
|---|---|---:|---|---:|
| **BRFSS** (core) | 2020–2023 | 1,700,965 | `DIABETE3/4` öz-bildirim | %15.9 |
| **NHANES-J** | 2017–2018 | 6,045 | Lab **HbA1c** (ADA) | %39.5 |
| **NHANES-MC** (8 döngü) | 2005–2023 | 55,416 | Lab **HbA1c** (ADA) | %33.7 |

**Prediyabet uçurumu başlı başına bir bulgudur.** Prediyabet öz-bildirimde (BRFSS) **%2.3**, ancak lab HbA1c ile (NHANES) **%23.8** — yaklaşık 10 kat fark. Prediyabetin çoğu *tanı konmamıştır*; bir tarama aracının kapatmayı hedeflediği boşluk tam da budur.

NHANES-MC sekiz döngüyü birleştirir (D 2005-06 → L 2021-23; **P** Pandemi-öncesi sürümü J döngüsünün yerini alır). Değişken uyumlaştırma; ırk kodlaması değişimini (RIDRETH1 ↔ RIDRETH3), uyku değişkeni yeniden adlandırmasını ve tansiyon cihazı geçişini (BPX → P döngüsünden itibaren osilometrik BPXO) ele alır.

| Döngü | D | E | F | G | H | I | P | L |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Yıllar | '05–06 | '07–08 | '09–10 | '11–12 | '13–14 | '15–16 | '17–'20 | '21–23 |
| N | 6,493 | 6,427 | 6,930 | 6,145 | 6,643 | 6,326 | 9,737 | 6,715 |

---

## Boru hattı mimarisi

![Mimari](readme_assets/fig_architecture.png)

Ham anket dosyaları → sıkı sızıntı korumalı temizlik → kümülatif özellik katmanları → üç model ailesi → kalibrasyon & doğrulama → iki dilli tarama uygulaması.

---

## Metodoloji

### Sızıntı kontrolü (temel bütünlük garantisi)

Diyabet modellemesi **hedef sızıntısına** benzersiz şekilde açıktır; çünkü bazı değişkenler hastalığı *tanımlar* veya onunla *birlikte görülür*. Bunlar sabit bir sızıntı kümesine konur ve **her tarama modelinde yasaktır**:

`LBXGH` (HbA1c — hedefi tanımlar) · `LBXGLU` (açlık glukozu) · `DIQ010` (diyabet tanısı söylendi mi) · `DIQ160` (prediyabet söylendi mi) · `DIQ170` (risk altında söylendi mi) · `DIQ050` (insülin kullanımı) · `DIQ070` (diyabet hapları).

Bunlar **yalnızca**, açıkça etiketlenmiş bir *Extended (tanı-farkında)* modelde, sadece üst-sınır kıyaslaması için yeniden ortaya çıkar — asla tarama aracı olarak değil.

### Katmanlı (artımlı) özellik blokları

| Katman | Eklenen | Gerekçe |
|---|---|---|
| **L1** | Demografik (yaş, cinsiyet, ırk) | Mümkün en ucuz triyaj |
| **L2** | + Vücut ölçüleri (BMI, bel) | Tek muayene, lab yok |
| **L3** | + Yaşam tarzı / komorbidite (sigara, alkol, aktivite, uyku, aile öyküsü, kalp hastalığı/felç, glisemik-olmayan lablar) | Tam anket |
| **L4** | + Klinik (tansiyon, kolesterol, trigliserid) | Yalnızca NHANES, uygulamada opsiyonel |

### Hedefler, modeller & değerlendirme

- **Hedefler:** *Binary* (Normal vs Riskli = Prediyabet ∪ Diyabet — başlık tarama kararı) ve *3-sınıf* (Normal / Prediyabet / Diyabet). NHANES, ADA HbA1c eşiklerini kullanır: <%5.7 Normal, %5.7–6.4 Prediyabet, ≥%6.5 Diyabet.
- **Modeller:** Lojistik Regresyon (yorumlanabilir taban), Random Forest, **LightGBM** (başlık). Hepsi `class_weight="balanced"`, `SEED=42`, tek katmanlı stratifiye 80/20 bölme ile.
- **Ön işleme** sklearn `Pipeline` içindedir: sayısallar için medyan impute + ölçekleme, kategorikler için mode impute + one-hot — böylece eğitim/test sınırı asla sızdırmaz.
- **Metrikler:** AUROC, AUPRC, balanced accuracy, makro/ağırlıklı F1, Brier skoru, kalibrasyon eğrileri, ve bootstrap %95 güven aralıkları.

---

## Başlıca sonuçlar

Bilgi eklendikçe ayrıştırma tekdüze biçimde artar — ve bu desen **üç veri setinde de tekrarlanır**, bu da temel yakınsak geçerlilik sonucudur.

![Katmanlı AUROC ilerlemesi](readme_assets/fig_layered_auroc.png)

**Binary AUROC (katman başına en iyi model) ve bootstrap %95 GA:**

| Veri seti | L1 demografik | L2 + vücut ölçüleri | L3 + yaşam tarzı |
|---|---|---|---|
| BRFSS (n_test ≈ 340k) | 0.700 [0.698, 0.702] | 0.760 [0.758, 0.762] | **0.805 [0.804, 0.807]** |
| NHANES-J (n_test ≈ 1.2k) | 0.790 [0.766, 0.814] | 0.824 [0.800, 0.847] | **0.841 [0.819, 0.863]** |
| NHANES-MC (n_test ≈ 11k) | 0.793 [0.784, 0.801] | 0.821 [0.812, 0.828] | **0.835 [0.826, 0.843]** |

**Ablasyonun okunması:** vücut ölçüleri (BMI/bel) tek başına anlamlı ayrışan tek bloktur; yaşam tarzı tutarlı ama daha küçük bir artış ekler. NHANES daha yüksekten başlar (hedefi biyokimyasal gerçektir) ve daha erken doygunlaşır; BRFSS daha düşükten başlar ama yaşam tarzı verisinden daha çok kazanır.

**3-sınıf & tanı-farkında tavan (NHANES-MC, makro AUROC):** sızıntısız L3 modeli **0.807–0.811** değerine ulaşır; tanı-farkında değişkenler (L4) bunu **0.860**'a çıkarır — yalnızca **+0.049**'luk bir fark. Sızıntısız model, sızdıran değişkenler *olmadan* ulaşılabilir sinyalin ~%94'ünü zaten yakalar.

> **Lojistik Regresyon neden bazen kazanır?** Tek-döngü NHANES-J'de (6k satır) lojistik regresyon LightGBM'i yakalar veya geçer; ancak çok-döngü ölçeğinde (55k satır) gradyan-artırmalı ağaçlar öne geçer. Üç aileyi de raporlamak, sonucun "LightGBM at, en iyisini raporla" olmadığını gösterir.

---

## Kalibrasyon — skorları gerçek olasılığa çevirmek

Bir tarama skoru ancak "%30" gerçekten *böyle 100 kişiden 30'u risklidir* anlamına geliyorsa işe yarar. Modeller `class_weight="balanced"` ile eğitildiği için ham skorlar şişkindir. İzotonik kalibrasyon (`CalibratedClassifierCV`, `cv=5`, imputation **her fold içinde**) bunu, ayrıştırmayı neredeyse hiç bozmadan düzeltir.

![Kalibrasyon öncesi/sonrası](readme_assets/fig_calibration.png)

| Model | n | Brier (önce → sonra) | ECE (önce → sonra) | AUROC (önce → sonra) |
|---|---:|---|---|---|
| BRFSS · LightGBM | 50,000 | 0.182 → **0.111** | 0.232 → **0.003** | 0.802 → 0.803 |
| NHANES-J · LightGBM | 6,045 | 0.174 → **0.167** | 0.068 → **0.011** | 0.820 → 0.823 |
| NHANES-J · LogReg | 6,045 | 0.167 → **0.162** | 0.069 → **0.010** | 0.834 → 0.833 |
| NHANES-MC · LightGBM | 55,416 | 0.164 → **0.152** | 0.093 → **0.0045** | 0.838 → 0.840 |

Beklenen Kalibrasyon Hatası (ECE) **6–80 kat** düşer; AUROC korunur (kalibrasyon monotondur). Uygulama bu kalibre modelleri sunar, dolayısıyla gösterdiği yüzdeler göreli skor değil **gerçek olasılıktır**.

---

## Zamansal genelleme (başlık iddia)

En güçlü dağıtılabilirlik kanıtı: **pandemi öncesi** döngülerde (2005 – Mart 2020) eğit, **pandemi sonrası** L döngüsünde (2021–2023) test et.

![Zamansal genelleme](readme_assets/fig_temporal.png)

Pandemiden önce eğitilen bir model, pandemi sonrası veride **AUROC 0.820 [0.811, 0.829]** alır — rastgele-bölme tabanından (0.835) yalnızca **~0.015 düşük** ve güven aralıkları **örtüşür**. Düşüş istatistiksel gürültü içindedir: temel klinik risk yapısı (yaş, BMI, bel, yaşam tarzı, komorbiditeler) **pandemi kesintisi boyunca kararlıdır**. Araç, yalnızca pandemi sonrası veride yeniden eğitilmeye gerek olmadan 2026'da dağıtılabilir.

---

## Alt-grup eşitlik denetimi

Performans; held-out yetişkin test setinde (n = 9.564) cinsiyet, ırk ve yaşa göre ayrı ayrı ölçülür. Eşitlik, başlık doğruluk kadar önemlidir.

![Alt-grup eşitliği](readme_assets/fig_subgroup_equity.png)

- **Cinsiyet** — ihmal edilebilir fark (ΔAUROC 0.023; kadınlarda hafif daha iyi).
- **Irk** — orta düzey, izlenmeli. En düşük performans **Siyahi (NH)** grubunda (AUROC 0.792, genel 0.820) — bu grup aynı zamanda en yüksek diyabet oranına sahip (~%49). Klasik bir eşitlik sinyali: riskin en yaygın olduğu yerde daha zayıf ayrıştırma.
- **Yaş** — en büyük eşitsizlik (60+ grubunda AUROC 0.703), ama **büyük ölçüde taban-oran etkisi**: diyabet prevalansı %14'ten (18–40) %61'e (60+) çıkar, dolayısıyla bireyleri sıralamak doğası gereği zorlaşır ve sabit 0.5 eşiği kötü konumlanır. Yaşlılar için grup-özel eşik / kalibrasyon önerilir.

---

## Tahmini ne yönlendiriyor?

Sızıntısız yaşam tarzı modeli üzerinde SHAP/önem analizi. **Yaş, bel/BMI ve tansiyon baskındır; yaşam tarzı anlamlı bir kuyruk ekler** — her iki veri setinde de aynı sıralama.

![Özellik önemi](readme_assets/fig_feature_importance.png)

> Bu değerler istatistiksel ilişkiyi gösterir, **tıbbi nedensellik değildir**.

---

## Web uygulaması

İki dilli (Türkçe / İngilizce) Streamlit arayüzü. Kısa formu doldur → **Riskimi hesapla** → şunları gör:

- **Başlık sonuç** — Düşük / Orta / Yüksek, BRFSS prevalansına (~%16) çapalı bantlarla: **Düşük <%20 · Orta %20–40 · Yüksek >%40**.
- **Ayrıntılı 3-sınıf tahmin** — kalibre Normal / Prediyabet / Diyabet olasılıkları.
- **Katman katman risk** — her bilgi katmanı (L1→L4) ve her veri seti için ayrı tahmin.
- **Opsiyonel klinik panel** — tansiyon / lipid değerleri L4 NHANES modellerini açar; glukoz & HbA1c yalnızca ayrı bir ADA klinik referansı olarak gösterilir (modele asla verilmez).
- **"Modeli Anla" sayfası** — hangi girdiler kullanılıyor, özellik önemi grafiği, katman mantığı, eşitlik sinyali ve sınırlamalar.

Uygulama **22 aktif kalibre model** yükler (L1–L4 × 2 hedef için 16 NHANES, L1–L3 × 2 hedef için 6 BRFSS) ve model yükleme hatasında çökmeyecek şekilde sağlamlaştırılmıştır — kullanıcıyı `rebuild_models`'a yönlendirir.

```bash
pip install -r requirements.txt
streamlit run app.py     # http://localhost:8501 açılır
```

Ayrıca **bağımsız, tek dosyalık premium web arayüzü** [`web/index.html`](web/index.html)
mevcut — sıfır dış istek, TR/EN, açık+koyu tema, animasyonlu risk göstergesi ve
SHAP-tarzı kişisel katkılarla, tarayıcıda açınca çalışır. Etkileşimli demo için şeffaf
bir istemci-tarafı skorlama yaklaşımı kullanır; Streamlit uygulaması kalibre LightGBM
modellerini sunar.

---

## Proje yapısı

```
PreDx/
├── app.py                      Giriş noktası — st.navigation router (TR/EN)
├── web/index.html              Bağımsız premium web arayüzü (tek dosya, TR/EN)
├── views/
│   ├── risk.py                 Ana ekran: kullanıcı girişi + tüm modellerin tahmini
│   └── modeli_anla.py          "Modeli Anla" sayfası
├── data/
│   ├── brfss/                  BRFSS temiz + impute CSV'ler (core + extended)
│   └── nhanes/
│       ├── raw/                CDC XPT modülleri (8 döngü)
│       └── processed/          Tek-döngü (J) ve çok-döngü (MC) CSV'ler
├── codebooks/                  BRFSS + NHANES değişken sözlükleri
├── src/
│   ├── config.py               Yollar, sabitler, özellik blokları, sızıntı listesi
│   ├── data/                   nhanes_download / nhanes_clean / nhanes_multicycle
│   ├── features/blocks.py      Katman 1–4 özellik tanımları
│   ├── models/                 train_brfss / train_nhanes / train_nhanes_multicycle
│   ├── eval/                   metrics · bootstrap · run_bootstrap_ci ·
│   │                           calibration_cv · subgroup_audit
│   └── app/                    predict_core · i18n · train_app_models ·
│                               train_calibrated_models · train_brfss_calibrated ·
│                               rebuild_models · make_importance_fig
├── outputs/                    Model .joblib dosyaları, sonuç CSV'leri, figürler
├── reports/                    metodoloji · sonuçlar · GA · kalibrasyon · eşitlik · S&C
├── readme_assets/              Bu README'de kullanılan figürler & GIF
├── HOW_TO_RUN_APP.md           Uygulama çalıştırma kılavuzu
├── MODEL_CARD.md               Model card — amaç, metrik, eşitlik, uyarılar
├── DATASHEET.md                Veri seti datasheet'i — BRFSS + NHANES
└── CITATION.cff                Bu proje nasıl atıf alır
```

---

## Hızlı başlangıç & reprodüksiyon

```bash
# 1. Bağımlılıklar (Python 3.11+ — bkz. Gereksinimler)
pip install -r requirements.txt

# 2. NHANES indir + temizle (tek- ve çok-döngü)
python -m src.data.nhanes_download
python -m src.data.nhanes_clean
python -m src.data.nhanes_multicycle

# 3. Araştırma modellerini eğit
python -m src.models.train_brfss
python -m src.models.train_nhanes
python -m src.models.train_nhanes_multicycle

# 4. Değerlendirme (devam-edebilir; bitene dek tekrar çağır)
python -m src.eval.run_bootstrap_ci
python -m src.eval.calibration_cv
python -m src.eval.subgroup_audit

# 5. Uygulama modellerini üret (4 katman + kalibre, SENİN sklearn'inle)
python -m src.app.rebuild_models

# 6. Başlat
streamlit run app.py
```

**Sürüm uyumsuzluğu mu?** Paylaşılan `.joblib` modelleri scikit-learn 1.9.0 ile üretildi. Daha eski bir sürümde `AttributeError: 'SimpleImputer' object has no attribute '_fill_dtype'` görebilirsin. Bir kez `python -m src.app.rebuild_models` çalıştırarak düzelt — bu, uygulama modellerini senin yerel scikit-learn'inle yeniden üretir.

---

## Gereksinimler

- **Python ≥ 3.11** (paylaşılan modeller scikit-learn 1.9.0 ile pickle edildi; bu da 3.11+ ister).
- `scikit-learn ≥ 1.9`, `lightgbm ≥ 4.0`, `pandas ≥ 2.0`, `numpy ≥ 1.24`, `scipy ≥ 1.10`, `streamlit ≥ 1.30`, `matplotlib`, `seaborn`, `joblib`.
- `shap` **opsiyoneldir** (yalnızca bir açıklanabilirlik figürü için); gerisi onsuz çalışır.

---

## Dağıtım & yönetişim

**Konteyner olarak çalıştır** (tekrarlanabilir, root-olmayan, health-check'li):

```bash
make docker-up          # docker compose up --build → http://localhost:8501
```

**Uygulamayı dağıt** (yol gösterimi; bu portfolyo sürümü kasıtlı olarak yayınlanmaz):
- **Streamlit Community Cloud** — repo'yu `app.py` giriş noktasıyla bağla; kalibre
  `.joblib` modellerini (git'te tutulmaz) bir release varlığı olarak ya da kurulum
  adımında `make rebuild-models` ile ekle.
- **Hugging Face Spaces** (Streamlit SDK) — aynı `app.py`; modelleri Space dosyası
  veya LFS-release olarak gönder. Docker Space, buradaki `Dockerfile`'ı olduğu gibi
  kullanabilir.

**Yönetişim belgeleri** (yayınlanabilir düzey, standart):
- [`MODEL_CARD.md`](MODEL_CARD.md) — amaç, metrikler, alt-grup eşitliği, uyarılar (Mitchell ve diğ.).
- [`DATASHEET.md`](DATASHEET.md) — BRFSS + NHANES içerik, toplama, temizlik (Gebru ve diğ.).
- [`CITATION.cff`](CITATION.cff) — nasıl atıf verilir. · [`LICENSE`](LICENSE) — yalnız portfolyo.
- **Tekrarlanabilir veri:** `make verify-data`, türetilmiş tabloları
  [`data/CHECKSUMS.sha256`](data/CHECKSUMS.sha256) ile karşılaştırır.

---

## Sınırlamalar

1. **Anket (survey) ağırlıkları** — başlık modeller ağırlıksızdır (yanıtlayıcı havuzunu tanımlar). Artık **survey-weighted değerlendirme** raporlanıyor: nüfus-temsili prevalans 0.324 [0.311, 0.339] (ağırlıksız 0.395), ve **ayrıştırma değişmiyor** (ağırlıklı AUROC 0.814, GA ağırlıksız 0.820'yi içeriyor). Bkz. [`reports/rigor_headline_results.md`](reports/rigor_headline_results.md).
2. **Basit imputation** (medyan / mode), her fold içinde — ve artık **yeterli olduğu gösterildi**: MICE (`IterativeImputer`) başlık modelde ölçülebilir kazanç sağlamıyor (Δ AUROC −0.0001, p = 0.75).
3. **Yalnızca ABD verisi** — ABD-dışı kohort yok. Ama artık **çapraz-veri dış doğrulama** raporlanıyor: bir CDC anketinde eğitilip diğerinde test edilen model (farklı nüfus, ölçüm aracı **ve** hedef tanımı) her iki yönde de **ayrıştırmanın ~%98'ini korur** (bkz. [`reports/external_validation.md`](reports/external_validation.md)). Gerçek bir Türkiye/başka-nüfus kohortu yalnızca daha güçlü bir testtir.
4. **Binary, 3-sınıftan kolaydır** — yüksek binary skor beklenir; zor olan kısım prediyabet tespitidir.
5. **BRFSS öz-bildirimdir** — tanı konmamış diyabeti kaçırır ve aile öyküsünü içermez.
6. **Kesitsel (cross-sectional)** — mevcut durumu tahmin eder, gelecekteki insidansı değil (uzunlamasına modelleme gelecek çalışmadır).

---

## Kaynaklar

- **BRFSS** — CDC Behavioral Risk Factor Surveillance System, 2020–2023.
- **NHANES** — CDC/NCHS National Health and Nutrition Examination Survey, 2005–2023.
- **ADA HbA1c eşikleri** — American Diabetes Association, *Standards of Medical Care in Diabetes*, 2023.
- **FINDRISC** — Lindström & Tuomilehto, *Diabetes Care*, 2003.
- **LightGBM** — Ke et al., *NeurIPS*, 2017. · **SHAP** — Lundberg & Lee, *NeurIPS*, 2017.

Ayrıntılı yazılar `reports/` altında: `methodology.md`, `results_summary.md`, `confidence_intervals.md`, `calibration_cv.md`, `subgroup_equity.md`, `oral_defense_qa.md`, `scientific_rigor.md`, **`rigor_headline_results.md`** (gerçek LightGBM başlık modelinde DeLong / survey-weighted / MICE / fairness), ve **`external_validation.md`** (çapraz-veri transfer, alt-grup kalibrasyon, decision-curve).
