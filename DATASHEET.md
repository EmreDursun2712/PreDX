# Datasheet — PreDx Datasets (BRFSS + NHANES)

**TR özet:** Bu belge, PreDx'in kullandığı iki kamu sağlık veri setini standart
*Datasheet for Datasets* (Gebru ve diğ., 2018) biçiminde belgeler: neden/nasıl
toplandıkları, neyi içerdikleri, nasıl temizlendikleri (sızıntı koruması, döngü
uyumlaştırma, eksik-değer doldurma), ne için kullanılabilecekleri ve dağıtım/bakım
koşulları. Veriler **kamuya açık, kimliksizleştirilmiş** ABD anketleridir; git'te
tutulmaz (~589 MB) ama `make data` ile yeniden üretilebilir.

Follows *Datasheets for Datasets* (Gebru et al., 2018). Two datasets are used
**independently** (never merged at the row level) for convergent validity.

---

## Motivation

- **Purpose:** train and evaluate a lab-free diabetes/prediabetes **screening** model,
  and study whether the same risk structure holds under a self-reported target (BRFSS)
  and a biochemical one (NHANES HbA1c).
- **Created by / funded by:** the underlying surveys are run by the **US CDC / NCHS**
  (public funding). This repository only *derives* cleaned analysis tables from them.

## Composition

| Dataset | Instrument | Years | N (cleaned) | Target source | At-risk prev. |
|---|---|---|---:|---|---:|
| **BRFSS** | telephone survey (self-report) | 2020–2023 | 1,700,965 | `DIABETE3/4` self-report | 15.9% |
| **NHANES-J** | exam + lab | 2017–2018 | 6,045 | lab **HbA1c** (ADA) | 39.5% |
| **NHANES-MC** | exam + lab, 8 cycles | 2005–2023 | 55,416 | lab **HbA1c** (ADA) | 33.7% |

- **Instances** are individual survey respondents (de-identified).
- **Labels:** 3-class Normal / Prediabetes / Diabetes (ADA HbA1c cut-points
  <5.7 / 5.7–6.4 / ≥6.5) and the binary Normal vs At-Risk collapse.
- **Features:** demographics (age, sex, race/ethnicity), anthropometrics (BMI, waist),
  lifestyle/comorbidity (smoking, alcohol, activity, sleep, family history, heart
  disease/stroke), and non-glycemic clinical labs (blood pressure, lipids).
- **Prediabetes gap (a finding, not a defect):** ~2.3% by self-report vs ~23.8% by lab
  HbA1c — most prediabetes is undiagnosed, which is exactly the screening target.
- **Known missingness (NHANES, entering the model):** triglycerides ~53%, alcohol ~45%,
  family history ~18%, comorbidities/education ~17%. Handled by in-pipeline imputation.
- **Sensitive attributes:** age, sex, race/ethnicity, income-poverty ratio are present
  and are used as features and as equity-audit factors.

## Collection process

- Collected by CDC/NCHS via their standard survey protocols (BRFSS: random-digit-dial
  telephone; NHANES: household interview + mobile examination center + laboratory).
- **Sampling design:** complex probability samples with weights, strata and PSUs
  (NHANES `WTMEC2YR`/`SDMVSTRA`/`SDMVPSU`; BRFSS `_LLCPWT`). The single-cycle NHANES-J
  processed table retains these; see `reports/rigor_headline_results.md` for the
  survey-weighted analysis.

## Preprocessing / cleaning / labeling

- "Refused / don't know" codes (7, 9, 77, 99) → `NaN`; gestational diabetes
  (`DIABETE4=2`) excluded. **The target is never imputed** — rows with missing HbA1c
  (or age < 12) are dropped.
- **Multi-cycle harmonization:** race `RIDRETH1 ↔ RIDRETH3`, sleep `SLD010H ↔ SLD012`,
  blood pressure manual `BPX ↔` oscillometric `BPXO` (post-2017 device change). Cycle
  **P** (Pre-Pandemic 2017–March 2020) supersedes cycle J after the COVID disruption.
- **Imputation:** numeric = median, categorical = mode — applied **inside** the model
  pipeline so fitting cannot leak across the train/test boundary. MICE was evaluated and
  gave no measurable gain (see the Model Card).
- **Leakage guard (core):** glycemic labs (HbA1c, fasting glucose) and diagnosis-aware
  questionnaire items (`DIQ010/050/070/160/170`, harmonized to `doctor_diabetes`,
  `insulin_now`, …) are **removed from every screening feature set**; they appear only
  in a research-only "diagnosis-aware ceiling" model. Enforced by
  `tests/test_leakage_guard.py`.

## Uses

- **Suitable for:** screening-model research, calibration/fairness/temporal-shift
  studies, teaching a leakage-disciplined pipeline.
- **Not suitable for:** clinical diagnosis; individual-level medical decisions;
  inference about non-US populations without external validation.
- **Splits used:** stratified 80/20; 5-fold CV for calibration; nested CV for tuning;
  pre-/post-pandemic temporal holdout.

## Distribution

- The raw and processed data are **not redistributed** in this repository (large, and
  freely available from CDC). Sources: BRFSS <https://www.cdc.gov/brfss/annual_data/>,
  NHANES <https://wwwn.cdc.gov/nchs/nhanes/>. Both are public, de-identified.

## Maintenance

- Regenerable end-to-end: `make data` downloads + cleans + harmonizes NHANES; BRFSS is
  rebuilt from `data/brfss/Cleaning_Process/…ipynb`. Exact-reproduction checksums of the
  derived tables live in `data/CHECKSUMS.sha256` (verify with `make verify-data`).
- This is a frozen academic snapshot; no ongoing update cadence is promised.
