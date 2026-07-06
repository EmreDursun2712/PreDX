<a id="top"></a>
# Results Summary

🌐 **English** · [Türkçe ↓](#turkce)

All numbers below are produced by `src/models/train_brfss.py` and `src/models/train_nhanes.py` from the imputed datasets, with a single stratified 80/20 split (`random_state=42`). Layered ablation: L1 = demographics, L2 = + anthropometrics, L3 = + lifestyle / comorbidity / labs. NHANES Extended adds L4 (+ diagnosis-aware variables) as a leakage-aware upper bound.

---

## 1. Datasets at a glance

| Dataset                    | Years      | N (after cleaning) | Target source              | Class distribution                                     |
|----------------------------|------------|--------------------|-----------------------------|--------------------------------------------------------|
| BRFSS (core, imputed)      | 2020–2023  | 1,700,965          | DIABETE3/4 (self-report)    | 84% Normal / 2% Prediabetes / 14% Diabetes (avg years) |
| NHANES J (imputed)         | 2017–2018  | 6,045              | LBXGH (HbA1c, ADA)          | 60.5% Normal / 27.0% Prediabetes / 12.4% Diabetes      |

The **prediabetes gap** between the two datasets (2% self-report vs 27% lab) is itself a headline finding: most prediabetes is undiagnosed, which is exactly the gap a screening tool is meant to close.

---

## 2. BRFSS — Headline metrics

### 2.1 core_binary (Normal vs At-Risk = Pre ∪ Diab)

| Layer            | Model         | AUROC | AUPRC | Balanced Acc | Macro F1 | Brier |
|------------------|---------------|------:|------:|-------------:|---------:|------:|
| L1_demographics  | logreg        | 0.690 | 0.264 | 0.638        | 0.533    | 0.225 |
| L1_demographics  | random_forest | 0.700 | 0.281 | 0.645        | 0.502    | 0.223 |
| L1_demographics  | lightgbm      | 0.700 | 0.281 | 0.645        | 0.502    | 0.223 |
| L2_+anthro       | logreg        | 0.751 | 0.340 | 0.684        | 0.581    | 0.207 |
| L2_+anthro       | random_forest | 0.756 | 0.348 | 0.690        | 0.580    | 0.201 |
| L2_+anthro       | lightgbm      | 0.760 | 0.354 | 0.693        | 0.577    | 0.204 |
| L3_+lifestyle    | logreg        | 0.796 | 0.402 | 0.724        | 0.628    | 0.188 |
| L3_+lifestyle    | random_forest | 0.801 | 0.418 | 0.729        | 0.623    | 0.184 |
| **L3_+lifestyle**| **lightgbm**  | **0.805** | **0.426** | **0.732** | **0.623** | 0.186 |

**Layer deltas (LightGBM AUROC):** L1 → L2 = **+0.060** (adding BMI), L2 → L3 = **+0.045** (adding lifestyle/comorbidity). Headline binary AUROC **0.805** is solid for a self-report target.

### 2.2 core_3class (Normal / Prediabetes / Diabetes)

| Layer            | Model         | AUROC (macro OVR) | AUPRC (macro) | Balanced Acc | Macro F1 |
|------------------|---------------|------------------:|--------------:|-------------:|---------:|
| L1_demographics  | logreg        | 0.662             | 0.392         | 0.440        | 0.351    |
| L1_demographics  | random_forest | 0.666             | 0.397         | 0.443        | 0.328    |
| L1_demographics  | lightgbm      | 0.667             | 0.397         | 0.444        | 0.328    |
| L2_+anthro       | logreg        | 0.719             | 0.423         | 0.477        | 0.384    |
| L2_+anthro       | random_forest | 0.704             | 0.419         | 0.469        | 0.378    |
| L2_+anthro       | lightgbm      | 0.721             | 0.426         | 0.477        | 0.379    |
| L3_+lifestyle    | logreg        | 0.755             | 0.450         | 0.510        | 0.415    |
| L3_+lifestyle    | random_forest | 0.752             | 0.453         | 0.511        | 0.416    |
| **L3_+lifestyle**| **lightgbm**  | **0.756**         | **0.456**     | **0.517**    | **0.412**|

The 3-class formulation is harder (prediabetes is rare in self-report — only ~2%). The model still learns ordinal structure (L1 → L3 macro AUROC gain of +0.089), but balanced accuracy plateaus near 0.52: a fundamental limit when one class is this rare. **Recommendation: report the binary formulation as the primary screening result; the 3-class table characterizes how class imbalance bites.**

### 2.3 extended_3class (+ sleep_hours)

| Layer                | Model         | AUROC (macro OVR) | AUPRC (macro) |
|----------------------|---------------|------------------:|--------------:|
| L3e_+lifestyle+sleep | logreg        | 0.754             | 0.450         |
| L3e_+lifestyle+sleep | random_forest | 0.753             | 0.453         |
| L3e_+lifestyle+sleep | lightgbm      | 0.757             | 0.455         |

**Sleep hours adds essentially nothing** (Δ AUROC ≈ +0.001 vs L3). Defensible interpretation: in this self-report dataset, sleep duration's marginal information is already captured by general_health and physical_activity. Worth keeping in the codebook as a tested null result rather than silently dropped.

---

## 3. NHANES J — Headline metrics

### 3.1 main_binary (HbA1c-derived, leakage-free)

| Layer            | Model         | AUROC | AUPRC | Balanced Acc | Macro F1 | Brier |
|------------------|---------------|------:|------:|-------------:|---------:|------:|
| L1_demographics  | logreg        | 0.790 | 0.653 | 0.734        | 0.724    | 0.187 |
| L1_demographics  | random_forest | 0.762 | 0.623 | 0.718        | 0.708    | 0.204 |
| L1_demographics  | lightgbm      | 0.777 | 0.648 | 0.726        | 0.715    | 0.193 |
| L2_+anthro       | logreg        | 0.824 | 0.720 | 0.750        | 0.738    | 0.172 |
| L2_+anthro       | random_forest | 0.803 | 0.681 | 0.734        | 0.727    | 0.179 |
| L2_+anthro       | lightgbm      | 0.804 | 0.686 | 0.742        | 0.736    | 0.182 |
| L3_+lifestyle    | logreg        | **0.837** | **0.747** | **0.765** | **0.755** | **0.166** |
| L3_+lifestyle    | random_forest | 0.839 | 0.750 | 0.756        | 0.747    | 0.163 |
| L3_+lifestyle    | lightgbm      | 0.825 | 0.731 | 0.740        | 0.735    | 0.174 |

**Layer deltas (LogReg AUROC):** L1 → L2 = **+0.034** (BMI + waist), L2 → L3 = **+0.013** (lifestyle/labs). Headline binary AUROC **0.837** — meaningfully higher than BRFSS's 0.805, as expected when the target is a biochemical measurement instead of self-report.

**Algorithm note.** Logistic regression *beats* LightGBM here. On 6 K rows with ~ 20 features after one-hot encoding, the gradient-boosted tree's flexibility offers no advantage and slightly overfits. This is a known pattern: tree ensembles need either large N or strong non-linear interactions to dominate. Worth calling out in the defense as evidence that we did not "just throw LightGBM at it and report the best."

### 3.2 main_3class (HbA1c, leakage-free)

| Layer            | Model         | AUROC (macro OVR) | AUPRC (macro) | Balanced Acc | Macro F1 |
|------------------|---------------|------------------:|--------------:|-------------:|---------:|
| L1_demographics  | logreg        | 0.739             | 0.493         | 0.502        | 0.451    |
| L1_demographics  | random_forest | 0.679             | 0.455         | 0.459        | 0.432    |
| L1_demographics  | lightgbm      | 0.708             | 0.470         | 0.485        | 0.448    |
| L2_+anthro       | logreg        | 0.764             | 0.527         | 0.544        | 0.499    |
| L2_+anthro       | random_forest | 0.736             | 0.494         | 0.505        | 0.491    |
| L2_+anthro       | lightgbm      | 0.738             | 0.501         | 0.503        | 0.489    |
| L3_+lifestyle    | logreg        | 0.777             | 0.544         | 0.582        | 0.537    |
| **L3_+lifestyle**| **random_forest** | **0.784**     | **0.553**     | **0.555**    | **0.539**|
| L3_+lifestyle    | lightgbm      | 0.768             | 0.522         | 0.517        | 0.512    |

Random Forest wins the headline 3-class metric (0.784 macro AUROC), with logistic regression close behind (0.777). Balanced accuracy improves substantially from L1 (0.502) to L3 (0.582) — a +16 % relative gain — meaning the model actually does better at calling prediabetes once lifestyle/labs are added, not just majority class.

### 3.3 extended_3class — diagnosis-aware **upper bound only**

| Layer                  | Model         | AUROC (macro OVR) | AUPRC (macro) | Balanced Acc | Macro F1 |
|------------------------|---------------|------------------:|--------------:|-------------:|---------:|
| L3_+lifestyle (Main)   | random_forest | 0.784             | 0.553         | 0.555        | 0.539    |
| L4_+diagnosis_aware    | logreg        | 0.850             | 0.681         | 0.700        | 0.667    |
| **L4_+diagnosis_aware**| **random_forest** | **0.850**     | **0.692**     | **0.712**    | **0.690**|
| L4_+diagnosis_aware    | lightgbm      | 0.843             | 0.683         | 0.668        | 0.658    |

**Δ (L4 − L3) = +0.066 AUROC (3-class macro).** This is the **headline leakage budget**: knowing prior diagnosis and treatment adds at most ~ 7 macro-AUROC points. Which means the leakage-free Main model is already capturing roughly 92 % of the achievable signal. **L4 is reported only as an upper bound; it is not a screening tool** because its features include the diagnostic outcome itself.

---

## 4. Cross-dataset convergent validity (headline narrative)

Both datasets show the **same monotonic L1 < L2 < L3** pattern with very similar feature-block deltas:

| Dataset  | L1 AUROC | L2 AUROC | L3 AUROC | L1→L2 | L2→L3 | L1→L3 |
|----------|---------:|---------:|---------:|------:|------:|------:|
| BRFSS (binary)   | 0.700 | 0.760 | 0.805 | +0.060 | +0.045 | +0.105 |
| NHANES (binary)  | 0.790 | 0.824 | 0.837 | +0.034 | +0.013 | +0.047 |

**Reading.** NHANES starts higher (its target is the biochemical truth, not self-report) and saturates earlier (adding lifestyle/labs gives smaller marginal gains because demographics + anthropometrics already explain much of the lab-defined risk). BRFSS starts lower but benefits more from lifestyle data — consistent with the idea that self-reported diagnosis status is partially driven by access-to-care factors that lifestyle variables (income, health behaviors) help compensate for. **Both datasets agree on the rank order of feature importance: age and BMI dominate, lifestyle adds a meaningful tail.**

---

## 4b. NHANES Multi-cycle (D 2005-06 ... L 2021-23) — scale-up

We extended the single-cycle pipeline to eight cycles: D (2005-06), E (2007-08), F (2009-10), G (2011-12), H (2013-14), I (2015-16), **P (Pre-Pandemic 2017–March 2020, CDC's official replacement for J)**, and L (2021-23, post-pandemic). Variable harmonization handled the RIDRETH1 ↔ RIDRETH3 race-coding change, the SLD010H → SLD012 sleep variable rename, and the BPX → BPXO transition (CDC switched from auscultatory to oscillometric blood pressure starting in cycle P). Final combined sample after age ≥ 12 and HbA1c filters: **n = 55,416 across eight cycles** (~9× the single-cycle J sample).

Class distribution shifts toward more balanced: **66.3 % Normal / 23.8 % Prediabetes / 9.9 % Diabetes**, slightly different from the single-cycle J profile because earlier cycles have lower diabetes prevalence (consistent with epidemiological trends).

### 4b.1 main_binary (HbA1c-derived, leakage-free)

| Layer            | Model         | AUROC | AUPRC | Balanced Acc | Macro F1 | Brier |
|------------------|---------------|------:|------:|-------------:|---------:|------:|
| L1_demographics  | logreg        | 0.792 | 0.609 | 0.732        | 0.712    | 0.187 |
| L1_demographics  | random_forest | 0.789 | 0.613 | 0.733        | 0.704    | 0.190 |
| L1_demographics  | lightgbm      | 0.793 | 0.618 | 0.736        | 0.708    | 0.189 |
| L2_+anthro       | logreg        | 0.818 | 0.671 | 0.750        | 0.728    | 0.176 |
| L2_+anthro       | random_forest | 0.803 | 0.641 | 0.731        | 0.716    | 0.177 |
| L2_+anthro       | lightgbm      | 0.821 | 0.676 | 0.750        | 0.725    | 0.174 |
| L3_+lifestyle    | logreg        | 0.830 | 0.697 | 0.758        | 0.737    | 0.169 |
| L3_+lifestyle    | random_forest | 0.832 | 0.700 | 0.757        | 0.742    | 0.161 |
| **L3_+lifestyle**| **lightgbm**  | **0.835** | **0.706** | **0.760** | **0.738** | **0.166** |

### 4b.2 main_3class (HbA1c, leakage-free)

| Layer            | Model         | AUROC (macro OVR) | AUPRC (macro) | Balanced Acc | Macro F1 |
|------------------|---------------|------------------:|--------------:|-------------:|---------:|
| L1_demographics  | logreg        | 0.764             | 0.503         | 0.525        | 0.464    |
| L1_demographics  | random_forest | 0.743             | 0.477         | 0.518        | 0.458    |
| L1_demographics  | lightgbm      | 0.754             | 0.487         | 0.527        | 0.460    |
| L2_+anthro       | logreg        | 0.787             | 0.527         | 0.571        | 0.508    |
| L2_+anthro       | random_forest | 0.764             | 0.500         | 0.526        | 0.501    |
| L2_+anthro       | lightgbm      | 0.779             | 0.515         | 0.562        | 0.502    |
| L3_+lifestyle    | logreg        | 0.803             | 0.557         | 0.605        | 0.541    |
| **L3_+lifestyle**| **random_forest** | **0.811**     | **0.566**     | **0.591**    | **0.570**|
| L3_+lifestyle    | lightgbm      | 0.807             | 0.563         | 0.601        | 0.549    |

### 4b.3 extended_3class — diagnosis-aware ceiling

| Layer                  | Model         | AUROC (macro OVR) | AUPRC (macro) | Balanced Acc | Macro F1 |
|------------------------|---------------|------------------:|--------------:|-------------:|---------:|
| L3_+lifestyle (Main)   | random_forest | 0.811             | 0.566         | 0.591        | 0.570    |
| L4_+diagnosis_aware    | logreg        | 0.855             | 0.695         | 0.719        | 0.677    |
| **L4_+diagnosis_aware**| **random_forest** | **0.860**     | **0.706**     | **0.710**    | **0.684**|
| L4_+diagnosis_aware    | lightgbm      | 0.856             | 0.696         | 0.713        | 0.674    |

### 4b.4 Single-cycle vs multi-cycle delta

| Metric                                              | Single cycle (J) | Multi-cycle (D–L) | Δ      |
|-----------------------------------------------------|-----------------:|------------------:|-------:|
| Main binary AUROC (best)                            | 0.837 (logreg)   | 0.835 (lightgbm)  | −0.002 |
| Main 3-class macro AUROC (best)                     | 0.784 (RF)       | 0.811 (RF)        | **+0.027** |
| L4 diagnosis-aware macro AUROC (best)               | 0.850            | 0.860             | +0.010 |
| L4 − L3 leakage gap (macro AUROC)                   | +0.066           | **+0.049**        | tighter |
| Class imbalance (Prediabetes share of test labels)  | 27 %             | 24 %              |   —    |

**Reading.** Binary screening AUROC is already saturated at ≈ 0.83-0.84 — the single-cycle J model captured nearly all the available signal. The 3-class macro AUROC, in contrast, jumped from 0.784 to 0.811 with 9× more data (and tree models took the lead from logistic regression, the expected pattern as N grows). The L4 − L3 leakage gap **narrowed** from +0.066 to +0.049, meaning the leakage-free Main model is even closer to the diagnosis-aware ceiling at scale — strong evidence that the feature blocks capture most of the practical signal without resorting to leaky variables.

### 4b.5 Temporal generalization: train pre-pandemic, test post-pandemic

Train on cycles D, E, F, G, H, I, P (2005 – March 2020, n_train = 48,701); test on cycle L (2021 – 2023, n_test = 6,715). All features are L3_+lifestyle (leakage-free).

| Target  | Model         | AUROC (binary or macro OVR) | AUPRC | Balanced Acc | Brier |
|---------|---------------|----------------------------:|------:|-------------:|------:|
| binary  | logreg        | 0.817                       | 0.673 | 0.742        | 0.170 |
| binary  | random_forest | 0.818                       | 0.677 | 0.738        | 0.166 |
| **binary** | **lightgbm** | **0.819**                   | **0.679** | **0.748**    | **0.169** |
| 3-class | logreg        | 0.791                       | 0.540 | 0.546        |   —   |
| 3-class | random_forest | 0.793                       | 0.547 | 0.511        |   —   |
| 3-class | lightgbm      | 0.791                       | 0.545 | 0.553        |   —   |

**Headline finding.** A model trained on **pre-pandemic** NHANES data and tested on **post-pandemic** cycle L achieves binary AUROC **0.819** — only **0.016 lower** than the same architecture evaluated under a random 80/20 split (0.835). This is a strong temporal-generalization signal: the underlying clinical risk structure (age, BMI, waist, lifestyle, comorbidities) is **stable across the pandemic disruption**. For a screening tool intended for deployment in 2026 and beyond, this is the most important result we can show.

---

## 5. Figures produced

ROC and confusion matrices (binary + 3-class) plus calibration plots for the headline LightGBM model are saved to `outputs/figures/`. Key files for the report:

- `brfss_core_binary_L3_+lifestyle_lgbm_roc.png` — BRFSS headline ROC
- `brfss_core_binary_L3_+lifestyle_lgbm_calibration.png` — calibration check
- `brfss_core_3class_L3_+lifestyle_lgbm_confusion.png` — class-by-class errors
- `nhanes_main_binary_L3_+lifestyle_lgbm_roc.png` — NHANES headline ROC
- `nhanes_main_binary_L3_+lifestyle_lgbm_calibration.png`
- `nhanes_main_3class_L3_+lifestyle_lgbm_confusion.png`
- `nhanes_extended_3class_L4_+diagnosis_aware_lgbm_confusion.png` — illustrates upper bound
- `nhanes_main_3class_shap_bar.png` — SHAP feature importance, Main model
- `nhanes_extended_3class_shap_bar.png` — SHAP feature importance, Extended (note diagnosis-aware variables dominate)
- `nhanes_mc_main_3class_*.png` — multi-cycle ROC, confusion, SHAP
- `nhanes_mc_main_binary_*.png` — multi-cycle binary ROC + calibration
- `nhanes_mc_extended_3class_*.png` — multi-cycle Extended (L4 ceiling)

---

## 6. Bottom-line recommendation

1. **Sweet-spot layer:** L3 (demographics + anthropometrics + lifestyle/comorbidity/labs). L2 already captures most of the signal in NHANES (BMI + waist is highly informative); L3 is the right operating point on both datasets.
2. **Sweet-spot algorithm:** LightGBM for BRFSS (large N favors gradient boosting); LightGBM for NHANES multi-cycle (55 K rows is finally enough for trees to dominate); logistic regression / random forest remain competitive on single-cycle NHANES (6 K rows). Reporting all three families lets the choice be defended either way.
3. **Sweet-spot target formulation:** Binary (Normal vs At-Risk). It is what a screening tool actually decides ("should we order a confirmatory HbA1c?"), it tolerates the rare-prediabetes problem, and it is where every variant peaks: BRFSS 0.805, NHANES J 0.837, NHANES multi-cycle **0.835**, NHANES temporal holdout **0.819**.
4. **Diagnosis-aware ceiling:** Adding prior-diagnosis variables in NHANES lifts macro 3-class AUROC by only **+0.049** in the multi-cycle run (tighter than the single-cycle +0.066). The leakage-free Main model is therefore near the practical ceiling — strong evidence that the feature engineering captures most of the available signal.
5. **Temporal generalization (multi-cycle headline):** Trained on D-P (2005-March 2020, pre-pandemic), the model achieves **binary AUROC 0.819 on the held-out post-pandemic cycle L (2021-23)** — only −0.016 below the random-split baseline. The clinical risk structure is stable across the pandemic disruption; the model is deployable in 2026 without re-training on post-pandemic data alone.
6. **Limitations to disclose in the defense:** survey weights not used; single train/test split (cross-validation is a planned extension); fixed hyperparameters; US-only data; the Extended L4 model is a benchmark only, never a screening tool.

<br>

---
---

<a id="turkce"></a>
# 🇹🇷 Türkçe

🌐 [English ↑](#top)

# Sonuç Özeti

Aşağıdaki tüm sayılar, impute edilmiş veri setlerinden, tek bir stratifiye 80/20 bölmeyle (`random_state=42`), `src/models/train_brfss.py` ve `src/models/train_nhanes.py` tarafından üretilmiştir. Katmanlı ablation: L1 = demografik, L2 = + antropometri, L3 = + yaşam tarzı / komorbidite / lablar. NHANES Extended, sızıntı-farkında bir üst sınır olarak L4'ü (+ tanı-farkında değişkenler) ekler.

---

## 1. Bir bakışta veri setleri

| Veri seti                  | Yıllar     | N (temizlik sonrası) | Hedef kaynağı              | Sınıf dağılımı                                          |
|----------------------------|------------|----------------------|-----------------------------|--------------------------------------------------------|
| BRFSS (core, impute)       | 2020–2023  | 1.700.965            | DIABETE3/4 (öz-bildirim)    | %84 Normal / %2 Prediyabet / %14 Diyabet (yıl ort.)    |
| NHANES J (impute)          | 2017–2018  | 6.045                | LBXGH (HbA1c, ADA)          | %60.5 Normal / %27.0 Prediyabet / %12.4 Diyabet        |

İki veri seti arasındaki **prediyabet uçurumu** (öz-bildirimde %2'ye karşı labda %27) başlı başına bir başlık bulgudur: prediyabetin çoğu tanı konmamıştır; bu da bir tarama aracının kapatmayı hedeflediği boşluktur.

---

## 2. BRFSS — Başlık metrikler

### 2.1 core_binary (Normal vs Riskli = Pre ∪ Diy)

| Katman           | Model         | AUROC | AUPRC | Balanced Acc | Macro F1 | Brier |
|------------------|---------------|------:|------:|-------------:|---------:|------:|
| L1_demographics  | logreg        | 0.690 | 0.264 | 0.638        | 0.533    | 0.225 |
| L1_demographics  | random_forest | 0.700 | 0.281 | 0.645        | 0.502    | 0.223 |
| L1_demographics  | lightgbm      | 0.700 | 0.281 | 0.645        | 0.502    | 0.223 |
| L2_+anthro       | logreg        | 0.751 | 0.340 | 0.684        | 0.581    | 0.207 |
| L2_+anthro       | random_forest | 0.756 | 0.348 | 0.690        | 0.580    | 0.201 |
| L2_+anthro       | lightgbm      | 0.760 | 0.354 | 0.693        | 0.577    | 0.204 |
| L3_+lifestyle    | logreg        | 0.796 | 0.402 | 0.724        | 0.628    | 0.188 |
| L3_+lifestyle    | random_forest | 0.801 | 0.418 | 0.729        | 0.623    | 0.184 |
| **L3_+lifestyle**| **lightgbm**  | **0.805** | **0.426** | **0.732** | **0.623** | 0.186 |

**Katman farkları (LightGBM AUROC):** L1 → L2 = **+0.060** (BMI eklenince), L2 → L3 = **+0.045** (yaşam tarzı/komorbidite eklenince). Başlık binary AUROC **0.805**, bir öz-bildirim hedefi için sağlamdır.

### 2.2 core_3class (Normal / Prediyabet / Diyabet)

| Katman           | Model         | AUROC (macro OVR) | AUPRC (macro) | Balanced Acc | Macro F1 |
|------------------|---------------|------------------:|--------------:|-------------:|---------:|
| L1_demographics  | logreg        | 0.662             | 0.392         | 0.440        | 0.351    |
| L1_demographics  | random_forest | 0.666             | 0.397         | 0.443        | 0.328    |
| L1_demographics  | lightgbm      | 0.667             | 0.397         | 0.444        | 0.328    |
| L2_+anthro       | logreg        | 0.719             | 0.423         | 0.477        | 0.384    |
| L2_+anthro       | random_forest | 0.704             | 0.419         | 0.469        | 0.378    |
| L2_+anthro       | lightgbm      | 0.721             | 0.426         | 0.477        | 0.379    |
| L3_+lifestyle    | logreg        | 0.755             | 0.450         | 0.510        | 0.415    |
| L3_+lifestyle    | random_forest | 0.752             | 0.453         | 0.511        | 0.416    |
| **L3_+lifestyle**| **lightgbm**  | **0.756**         | **0.456**     | **0.517**    | **0.412**|

3-sınıf formülasyonu daha zordur (öz-bildirimde prediyabet nadir — yalnızca ~%2). Model yine de sıralı (ordinal) yapı öğrenir (L1 → L3 macro AUROC kazanımı +0.089), ama balanced accuracy 0.52 civarında platoya ulaşır: bir sınıf bu kadar nadirken temel bir sınır. **Öneri: birincil tarama sonucu olarak binary formülasyonu raporlayın; 3-sınıf tablosu sınıf dengesizliğinin nasıl ısırdığını gösterir.**

### 2.3 extended_3class (+ uyku saati)

| Katman               | Model         | AUROC (macro OVR) | AUPRC (macro) |
|----------------------|---------------|------------------:|--------------:|
| L3e_+lifestyle+sleep | logreg        | 0.754             | 0.450         |
| L3e_+lifestyle+sleep | random_forest | 0.753             | 0.453         |
| L3e_+lifestyle+sleep | lightgbm      | 0.757             | 0.455         |

**Uyku saati neredeyse hiçbir şey eklemez** (L3'e göre Δ AUROC ≈ +0.001). Savunulabilir yorum: bu öz-bildirim veri setinde uyku süresinin marjinal bilgisi zaten general_health ve physical_activity tarafından yakalanıyor. Sessizce atılmak yerine test edilmiş bir "null sonuç" olarak codebook'ta tutmaya değer.

---

## 3. NHANES J — Başlık metrikler

### 3.1 main_binary (HbA1c-türevli, sızıntısız)

| Katman           | Model         | AUROC | AUPRC | Balanced Acc | Macro F1 | Brier |
|------------------|---------------|------:|------:|-------------:|---------:|------:|
| L1_demographics  | logreg        | 0.790 | 0.653 | 0.734        | 0.724    | 0.187 |
| L1_demographics  | random_forest | 0.762 | 0.623 | 0.718        | 0.708    | 0.204 |
| L1_demographics  | lightgbm      | 0.777 | 0.648 | 0.726        | 0.715    | 0.193 |
| L2_+anthro       | logreg        | 0.824 | 0.720 | 0.750        | 0.738    | 0.172 |
| L2_+anthro       | random_forest | 0.803 | 0.681 | 0.734        | 0.727    | 0.179 |
| L2_+anthro       | lightgbm      | 0.804 | 0.686 | 0.742        | 0.736    | 0.182 |
| L3_+lifestyle    | logreg        | **0.837** | **0.747** | **0.765** | **0.755** | **0.166** |
| L3_+lifestyle    | random_forest | 0.839 | 0.750 | 0.756        | 0.747    | 0.163 |
| L3_+lifestyle    | lightgbm      | 0.825 | 0.731 | 0.740        | 0.735    | 0.174 |

**Katman farkları (LogReg AUROC):** L1 → L2 = **+0.034** (BMI + bel), L2 → L3 = **+0.013** (yaşam tarzı/lablar). Başlık binary AUROC **0.837** — BRFSS'in 0.805'inden anlamlı ölçüde yüksek; hedef öz-bildirim yerine biyokimyasal ölçüm olduğunda beklenen budur.

**Algoritma notu.** Lojistik regresyon burada LightGBM'i *yener*. One-hot kodlama sonrası ~20 özellikli 6 bin satırda, gradyan-artırmalı ağacın esnekliği avantaj sağlamaz ve hafifçe ezberler. Bu bilinen bir paterndir: ağaç toplulukları baskın olmak için ya büyük N ya da güçlü doğrusal-olmayan etkileşimler ister. Savunmada "sadece LightGBM atıp en iyiyi raporlamadık" kanıtı olarak vurgulamaya değer.

### 3.2 main_3class (HbA1c, sızıntısız)

| Katman           | Model         | AUROC (macro OVR) | AUPRC (macro) | Balanced Acc | Macro F1 |
|------------------|---------------|------------------:|--------------:|-------------:|---------:|
| L1_demographics  | logreg        | 0.739             | 0.493         | 0.502        | 0.451    |
| L1_demographics  | random_forest | 0.679             | 0.455         | 0.459        | 0.432    |
| L1_demographics  | lightgbm      | 0.708             | 0.470         | 0.485        | 0.448    |
| L2_+anthro       | logreg        | 0.764             | 0.527         | 0.544        | 0.499    |
| L2_+anthro       | random_forest | 0.736             | 0.494         | 0.505        | 0.491    |
| L2_+anthro       | lightgbm      | 0.738             | 0.501         | 0.503        | 0.489    |
| L3_+lifestyle    | logreg        | 0.777             | 0.544         | 0.582        | 0.537    |
| **L3_+lifestyle**| **random_forest** | **0.784**     | **0.553**     | **0.555**    | **0.539**|
| L3_+lifestyle    | lightgbm      | 0.768             | 0.522         | 0.517        | 0.512    |

Random Forest başlık 3-sınıf metriğini kazanır (0.784 macro AUROC), lojistik regresyon hemen ardından (0.777). Balanced accuracy L1'den (0.502) L3'e (0.582) belirgin iyileşir — %16 göreli kazanım — yani model, yaşam tarzı/lablar eklenince prediyabeti çağırmada gerçekten daha iyi oluyor, sadece çoğunluk sınıfını değil.

### 3.3 extended_3class — tanı-farkında **yalnızca üst sınır**

| Katman                 | Model         | AUROC (macro OVR) | AUPRC (macro) | Balanced Acc | Macro F1 |
|------------------------|---------------|------------------:|--------------:|-------------:|---------:|
| L3_+lifestyle (Ana)    | random_forest | 0.784             | 0.553         | 0.555        | 0.539    |
| L4_+diagnosis_aware    | logreg        | 0.850             | 0.681         | 0.700        | 0.667    |
| **L4_+diagnosis_aware**| **random_forest** | **0.850**     | **0.692**     | **0.712**    | **0.690**|
| L4_+diagnosis_aware    | lightgbm      | 0.843             | 0.683         | 0.668        | 0.658    |

**Δ (L4 − L3) = +0.066 AUROC (3-sınıf macro).** Bu, **başlık sızıntı bütçesidir**: önceki tanı ve tedaviyi bilmek en fazla ~7 macro-AUROC puanı ekler. Yani sızıntısız Ana model, ulaşılabilir sinyalin kabaca %92'sini zaten yakalar. **L4 yalnızca bir üst sınır olarak raporlanır; bir tarama aracı değildir**, çünkü özellikleri tanısal sonucun kendisini içerir.

---

## 4. Veri setleri arası yakınsak geçerlilik (başlık anlatı)

Her iki veri seti de **aynı monoton L1 < L2 < L3** paternini, çok benzer özellik-bloğu farklarıyla gösterir:

| Veri seti | L1 AUROC | L2 AUROC | L3 AUROC | L1→L2 | L2→L3 | L1→L3 |
|----------|---------:|---------:|---------:|------:|------:|------:|
| BRFSS (binary)   | 0.700 | 0.760 | 0.805 | +0.060 | +0.045 | +0.105 |
| NHANES (binary)  | 0.790 | 0.824 | 0.837 | +0.034 | +0.013 | +0.047 |

**Okuma.** NHANES daha yüksekten başlar (hedefi öz-bildirim değil biyokimyasal gerçektir) ve daha erken doygunlaşır (yaşam tarzı/lablar eklemek daha küçük marjinal kazanç verir, çünkü demografik + antropometri lab-tanımlı riskin çoğunu zaten açıklar). BRFSS daha düşükten başlar ama yaşam tarzı verisinden daha çok yararlanır — öz-bildirimli tanı durumunun kısmen sağlık hizmetine erişim faktörlerince yönlendirildiği ve yaşam tarzı değişkenlerinin (gelir, sağlık davranışları) bunu telafi ettiği fikriyle uyumludur. **Her iki veri seti de özellik öneminin sıralamasında hemfikirdir: yaş ve BMI baskındır, yaşam tarzı anlamlı bir kuyruk ekler.**

---

## 4b. NHANES Çok-döngü (D 2005-06 ... L 2021-23) — ölçeklendirme

Tek-döngü boru hattını sekiz döngüye genişlettik: D (2005-06), E (2007-08), F (2009-10), G (2011-12), H (2013-14), I (2015-16), **P (Pandemi-öncesi 2017–Mart 2020, CDC'nin J yerine resmî sürümü)** ve L (2021-23, pandemi sonrası). Değişken harmonizasyonu RIDRETH1 ↔ RIDRETH3 ırk-kodlaması değişimini, SLD010H → SLD012 uyku değişkeni yeniden adlandırmasını ve BPX → BPXO geçişini (CDC, P döngüsünden itibaren oskültasyondan osilometrik kan basıncına geçti) ele aldı. Yaş ≥ 12 ve HbA1c filtreleri sonrası nihai birleşik örneklem: **sekiz döngüde n = 55.416** (tek-döngü J örnekleminin ~9 katı).

Sınıf dağılımı daha dengeliye kayar: **%66.3 Normal / %23.8 Prediyabet / %9.9 Diyabet**; tek-döngü J profilinden hafifçe farklı, çünkü erken döngülerde diyabet prevalansı daha düşük (epidemiyolojik eğilimlerle uyumlu).

### 4b.1 main_binary (HbA1c-türevli, sızıntısız)

| Katman           | Model         | AUROC | AUPRC | Balanced Acc | Macro F1 | Brier |
|------------------|---------------|------:|------:|-------------:|---------:|------:|
| L1_demographics  | logreg        | 0.792 | 0.609 | 0.732        | 0.712    | 0.187 |
| L1_demographics  | random_forest | 0.789 | 0.613 | 0.733        | 0.704    | 0.190 |
| L1_demographics  | lightgbm      | 0.793 | 0.618 | 0.736        | 0.708    | 0.189 |
| L2_+anthro       | logreg        | 0.818 | 0.671 | 0.750        | 0.728    | 0.176 |
| L2_+anthro       | random_forest | 0.803 | 0.641 | 0.731        | 0.716    | 0.177 |
| L2_+anthro       | lightgbm      | 0.821 | 0.676 | 0.750        | 0.725    | 0.174 |
| L3_+lifestyle    | logreg        | 0.830 | 0.697 | 0.758        | 0.737    | 0.169 |
| L3_+lifestyle    | random_forest | 0.832 | 0.700 | 0.757        | 0.742    | 0.161 |
| **L3_+lifestyle**| **lightgbm**  | **0.835** | **0.706** | **0.760** | **0.738** | **0.166** |

### 4b.2 main_3class (HbA1c, sızıntısız)

| Katman           | Model         | AUROC (macro OVR) | AUPRC (macro) | Balanced Acc | Macro F1 |
|------------------|---------------|------------------:|--------------:|-------------:|---------:|
| L1_demographics  | logreg        | 0.764             | 0.503         | 0.525        | 0.464    |
| L1_demographics  | random_forest | 0.743             | 0.477         | 0.518        | 0.458    |
| L1_demographics  | lightgbm      | 0.754             | 0.487         | 0.527        | 0.460    |
| L2_+anthro       | logreg        | 0.787             | 0.527         | 0.571        | 0.508    |
| L2_+anthro       | random_forest | 0.764             | 0.500         | 0.526        | 0.501    |
| L2_+anthro       | lightgbm      | 0.779             | 0.515         | 0.562        | 0.502    |
| L3_+lifestyle    | logreg        | 0.803             | 0.557         | 0.605        | 0.541    |
| **L3_+lifestyle**| **random_forest** | **0.811**     | **0.566**     | **0.591**    | **0.570**|
| L3_+lifestyle    | lightgbm      | 0.807             | 0.563         | 0.601        | 0.549    |

### 4b.3 extended_3class — tanı-farkında tavan

| Katman                 | Model         | AUROC (macro OVR) | AUPRC (macro) | Balanced Acc | Macro F1 |
|------------------------|---------------|------------------:|--------------:|-------------:|---------:|
| L3_+lifestyle (Ana)    | random_forest | 0.811             | 0.566         | 0.591        | 0.570    |
| L4_+diagnosis_aware    | logreg        | 0.855             | 0.695         | 0.719        | 0.677    |
| **L4_+diagnosis_aware**| **random_forest** | **0.860**     | **0.706**     | **0.710**    | **0.684**|
| L4_+diagnosis_aware    | lightgbm      | 0.856             | 0.696         | 0.713        | 0.674    |

### 4b.4 Tek-döngü vs çok-döngü farkı

| Metrik                                              | Tek döngü (J)    | Çok-döngü (D–L)   | Δ      |
|-----------------------------------------------------|-----------------:|------------------:|-------:|
| Ana binary AUROC (en iyi)                           | 0.837 (logreg)   | 0.835 (lightgbm)  | −0.002 |
| Ana 3-sınıf macro AUROC (en iyi)                    | 0.784 (RF)       | 0.811 (RF)        | **+0.027** |
| L4 tanı-farkında macro AUROC (en iyi)               | 0.850            | 0.860             | +0.010 |
| L4 − L3 sızıntı farkı (macro AUROC)                 | +0.066           | **+0.049**        | daha dar |
| Sınıf dengesizliği (test etiketlerinde Prediyabet payı) | %27          | %24               |   —    |

**Okuma.** Binary tarama AUROC'u zaten ≈ 0.83-0.84'te doygundur — tek-döngü J modeli mevcut sinyalin neredeyse tamamını yakaladı. 3-sınıf macro AUROC ise 9× daha fazla veriyle 0.784'ten 0.811'e sıçradı (ve N büyüdükçe beklendiği gibi ağaç modelleri lojistik regresyondan liderliği aldı). L4 − L3 sızıntı farkı +0.066'dan +0.049'a **daraldı**, yani sızıntısız Ana model ölçekte tanı-farkında tavana daha da yakın — özellik bloklarının sızdıran değişkenlere başvurmadan pratik sinyalin çoğunu yakaladığının güçlü kanıtı.

### 4b.5 Zamansal genelleme: pandemi öncesi eğit, pandemi sonrası test et

D, E, F, G, H, I, P döngülerinde eğit (2005 – Mart 2020, n_train = 48.701); L döngüsünde test et (2021 – 2023, n_test = 6.715). Tüm özellikler L3_+lifestyle (sızıntısız).

| Hedef   | Model         | AUROC (binary veya macro OVR) | AUPRC | Balanced Acc | Brier |
|---------|---------------|------------------------------:|------:|-------------:|------:|
| binary  | logreg        | 0.817                         | 0.673 | 0.742        | 0.170 |
| binary  | random_forest | 0.818                         | 0.677 | 0.738        | 0.166 |
| **binary** | **lightgbm** | **0.819**                    | **0.679** | **0.748**   | **0.169** |
| 3-sınıf | logreg        | 0.791                         | 0.540 | 0.546        |   —   |
| 3-sınıf | random_forest | 0.793                         | 0.547 | 0.511        |   —   |
| 3-sınıf | lightgbm      | 0.791                         | 0.545 | 0.553        |   —   |

**Başlık bulgu.** **Pandemi öncesi** NHANES verisiyle eğitilip **pandemi sonrası** L döngüsünde test edilen bir model, binary AUROC **0.819** elde eder — aynı mimarinin rastgele 80/20 bölmedeki (0.835) değerinden yalnızca **0.016 daha düşük**. Bu güçlü bir zamansal-genelleme sinyalidir: altta yatan klinik risk yapısı (yaş, BMI, bel, yaşam tarzı, komorbiditeler) **pandemi kesintisi boyunca kararlıdır**. 2026 ve sonrasında dağıtılması amaçlanan bir tarama aracı için gösterebileceğimiz en önemli sonuç budur.

---

## 5. Üretilen figürler

Başlık LightGBM modeli için ROC ve confusion matrisleri (binary + 3-sınıf) ile kalibrasyon grafikleri `outputs/figures/` altına kaydedilir. Rapor için kilit dosyalar:

- `brfss_core_binary_L3_+lifestyle_lgbm_roc.png` — BRFSS başlık ROC
- `brfss_core_binary_L3_+lifestyle_lgbm_calibration.png` — kalibrasyon kontrolü
- `brfss_core_3class_L3_+lifestyle_lgbm_confusion.png` — sınıf-sınıf hatalar
- `nhanes_main_binary_L3_+lifestyle_lgbm_roc.png` — NHANES başlık ROC
- `nhanes_main_binary_L3_+lifestyle_lgbm_calibration.png`
- `nhanes_main_3class_L3_+lifestyle_lgbm_confusion.png`
- `nhanes_extended_3class_L4_+diagnosis_aware_lgbm_confusion.png` — üst sınırı gösterir
- `nhanes_main_3class_shap_bar.png` — SHAP özellik önemi, Ana model
- `nhanes_extended_3class_shap_bar.png` — SHAP özellik önemi, Extended (tanı-farkında değişkenlerin baskınlığına dikkat)
- `nhanes_mc_main_3class_*.png` — çok-döngü ROC, confusion, SHAP
- `nhanes_mc_main_binary_*.png` — çok-döngü binary ROC + kalibrasyon
- `nhanes_mc_extended_3class_*.png` — çok-döngü Extended (L4 tavan)

---

## 6. Nihai öneri

1. **En uygun katman:** L3 (demografik + antropometri + yaşam tarzı/komorbidite/lablar). NHANES'te L2 sinyalin çoğunu zaten yakalar (BMI + bel çok bilgilendiricidir); L3 her iki veri setinde de doğru çalışma noktasıdır.
2. **En uygun algoritma:** BRFSS için LightGBM (büyük N gradyan artırmayı destekler); NHANES çok-döngü için LightGBM (55 bin satır nihayet ağaçların baskın olmasına yeter); tek-döngü NHANES'te (6 bin satır) lojistik regresyon / random forest rekabetçi kalır. Üç aileyi de raporlamak, seçimin her iki yönde savunulmasını sağlar.
3. **En uygun hedef formülasyonu:** Binary (Normal vs Riskli). Bir tarama aracının fiilen verdiği karar budur ("doğrulayıcı HbA1c isteyelim mi?"), nadir-prediyabet sorununu tolere eder ve her varyantın zirve yaptığı yerdir: BRFSS 0.805, NHANES J 0.837, NHANES çok-döngü **0.835**, NHANES zamansal holdout **0.819**.
4. **Tanı-farkında tavan:** NHANES'te önceki-tanı değişkenlerini eklemek macro 3-sınıf AUROC'u çok-döngü çalışmasında yalnızca **+0.049** yükseltir (tek-döngü +0.066'dan daha dar). Sızıntısız Ana model bu nedenle pratik tavana yakındır — özellik mühendisliğinin mevcut sinyalin çoğunu yakaladığının güçlü kanıtı.
5. **Zamansal genelleme (çok-döngü başlık):** D-P'de (2005-Mart 2020, pandemi öncesi) eğitilen model, held-out pandemi sonrası L döngüsünde (2021-23) **binary AUROC 0.819** elde eder — rastgele-bölme tabanından yalnızca −0.016 düşük. Klinik risk yapısı pandemi kesintisi boyunca kararlıdır; model yalnızca pandemi sonrası veride yeniden eğitilmeye gerek olmadan 2026'da dağıtılabilir.
6. **Savunmada açıklanacak sınırlamalar:** anket ağırlıkları kullanılmadı; tek eğitim/test bölmesi (çapraz doğrulama planlı bir uzantıdır); sabit hiperparametreler; yalnızca ABD verisi; Extended L4 modeli yalnızca bir kıyas ölçütüdür, asla bir tarama aracı değil.
