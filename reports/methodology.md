<a id="top"></a>
# Methodology — Early Diabetes Risk Assessment Using BRFSS and NHANES

🌐 **English** · [Türkçe ↓](#turkce)

## 1. Project Framing

This project develops a **cross-sectional, screening-oriented** machine-learning pipeline for early identification of individuals at risk of prediabetes or diabetes. The work is structured in two layers:

- **Layer A (this report)** — cross-sectional classification using two complementary public-health datasets.
- **Layer B (future)** — longitudinal time-to-event modeling once follow-up data become available.

The design is deliberately **conservative**: the goal is not to replace clinical diagnosis but to provide a population-level **triage tool** that flags individuals who would benefit from confirmatory laboratory testing (HbA1c or fasting plasma glucose).

## 2. Data Sources

### 2.1 BRFSS (Behavioral Risk Factor Surveillance System), 2020–2023
- **Operator:** US Centers for Disease Control and Prevention (CDC).
- **Population:** non-institutionalized US adults aged ≥ 18, telephone survey.
- **Sample size used:** 1,700,965 observations across four years after harmonization.
- **Target source:** `DIABETE3` / `DIABETE4` self-report (recoded to 0 = Normal, 1 = Prediabetes, 2 = Diabetes; gestational and "borderline" handled per CDC convention).
- **Role:** breadth — large, demographically diverse, but self-reported and therefore subject to recall and access-to-care bias.

### 2.2 NHANES (National Health and Nutrition Examination Survey), cycle J (2017–2018)
- **Operator:** US National Center for Health Statistics (NCHS).
- **Population:** nationally representative US civilian non-institutionalized population, in-person examination with biospecimens.
- **Sample size used:** subset of cycle J participants aged ≥ 12 with valid HbA1c (≈ 6,000 after filters).
- **Target source:** laboratory **HbA1c** (variable `LBXGH`), categorized per American Diabetes Association (ADA) thresholds:
  - HbA1c < 5.7 % → Normal
  - 5.7 % ≤ HbA1c < 6.5 % → Prediabetes
  - HbA1c ≥ 6.5 % → Diabetes
- **Role:** depth — biochemical gold standard, but ~ 300× smaller and clinic-recruited.

### 2.3 Why two datasets and no row-level merge
The two datasets are **complementary, not mergeable**: BRFSS is a telephone behavioral survey with self-reported diabetes status; NHANES is an examination survey with laboratory measurements. Their sampling frames, instruments, and target definitions differ. Joining them at the row level would conflate measurement modalities. Instead, we train and evaluate **independent models on each dataset** and present them side-by-side as evidence of **convergent validity**: if the same feature blocks predict diabetes risk well under both self-report and biochemical targets, the underlying signal is more credible.

## 3. Target Definitions

| Dataset | Source variable | 3-class target                                       | Binary target                 |
|---------|-----------------|------------------------------------------------------|-------------------------------|
| BRFSS   | DIABETE3/4      | 0 Normal / 1 Prediabetes / 2 Diabetes                | 0 Normal / 1 At-Risk (Pre∪Diab) |
| NHANES  | LBXGH (HbA1c)   | < 5.7 / 5.7–< 6.5 / ≥ 6.5 (ADA) → Normal/Pre/Diab    | Normal / At-Risk              |

The **binary target** is the headline screening formulation because Prediabetes is rare in BRFSS (≈ 2 %) and conflated with Diabetes in clinical pathways anyway: both warrant intervention.

## 4. Leakage Control

Target leakage is the single largest threat to validity in diabetes modeling because several variables either **define** or **directly co-occur with** the disease state. The following NHANES variables are placed in a hard **leakage set** (`NHANES_LEAKAGE` in `src/config.py`):

- `LBXGH` (HbA1c) — defines the target.
- `LBXGLU` (fasting glucose) — also diagnostic per ADA.
- `DIQ010` (ever told you have diabetes), `DIQ160` (ever told prediabetes), `DIQ170` (ever told at risk for diabetes) — direct self-report of the outcome.
- `DIQ050` (taking insulin), `DIQ070` (taking diabetic pills) — treatment, which is a consequence of diagnosis.

These variables are **forbidden in the Main model**. They reappear only in a clearly labeled **Extended (diagnosis-aware) comparison model**, whose purpose is to quantify the upper bound on achievable performance when prior diagnosis is known — i.e., what the model can do for someone already in the system, as opposed to undiagnosed screening.

For BRFSS, the analogous leakage variable is the target itself (`DIABETE3/4`); no separate cleaning of derived features is required because the supplied harmonized CSV does not contain treatment or repeat-diagnosis columns.

## 5. Feature Blocks and Layered Modeling

To make the contribution of each information category visible and to support a clean ablation story, features are organized in **cumulative layers**:

### BRFSS layers
- **L1 — Demographics:** age, sex, race.
- **L2 — + Anthropometrics:** L1 + BMI.
- **L3 — + Lifestyle / Clinical history:** L2 + education, income, smoker, heavy_drinker, physical_activity, general_health, heart_disease, stroke.
- **L3e — Extended (+ sleep_hours):** L3 + sleep_hours (only available in the extended CSV).

### NHANES Main layers (leakage-free)
- **L1 — Demographics:** age, sex, race.
- **L2 — + Anthropometrics:** L1 + BMI, waist circumference.
- **L3 — + Lifestyle / Comorbidity / Labs (non-glycemic):** L2 + education, income-to-poverty ratio, smoker, drinks per day, vigorous and moderate physical activity, sleep hours, family history of diabetes, prior CHF / CHD / stroke, systolic and diastolic blood pressure, total cholesterol, HDL, triglycerides, possibly-pregnant flag.

### NHANES Extended layer (diagnosis-aware, for comparison only)
- **L4 — + Diagnosis-aware:** L3 + `doctor_diabetes`, `doctor_prediabetes`, `health_risk_diabetes`, `insulin_now`, `diabetes_pills`. **This model is reported separately and never compared as a screening tool.** It serves only to illustrate the performance ceiling when prior diagnosis is known.

This layered design is implemented in `src/config.py` (BRFSS_LAYERS, BRFSS_LAYERS_EXT, NHANES_LAYERS_MAIN, NHANES_LAYERS_EXTENDED) and consumed by `src/models/train_brfss.py` and `src/models/train_nhanes.py`.

## 6. Preprocessing

A single sklearn `ColumnTransformer` is used per layer (see `make_preprocessor` in both training scripts):

- **Numeric columns:** median imputation → standardization (`StandardScaler`).
- **Categorical columns:** mode imputation → one-hot encoding (`OneHotEncoder(handle_unknown="ignore")`).

NHANES is additionally subject to upstream cleaning (`src/data/nhanes_clean.py`):
- "Refused" / "Don't know" codes (7, 9 and survey-specific 777/999) are mapped to `NaN` before imputation.
- BMI is clipped to physiological range (12–80 kg/m²); waist circumference to 40–200 cm.
- Rows with missing HbA1c are dropped (target undefined).
- Age filter: ≥ 12 years (HbA1c is clinically meaningful from adolescence in the user's specification).
- Possibly-pregnant flag derived from `RIDEXPRG`.

The cleaned, imputed NHANES file is written to `data/nhanes/processed/nhanes_2017_2018_main_imputed.csv`. A missingness audit is saved alongside as `nhanes_missingness_audit.csv`.

## 7. Models

Three model families are fitted **at every layer of every target on every dataset**, giving a full grid of comparisons:

1. **Logistic Regression** — interpretable baseline with `class_weight="balanced"`, multinomial for 3-class targets, L2 regularization with default C.
2. **Random Forest** — non-linear, handles interactions natively; balanced class weights, 200–300 trees, modest depth.
3. **LightGBM** — gradient-boosted decision trees, current best-in-class on tabular data; chosen as the **headline model** for downstream figures and SHAP.

Hyperparameters are deliberately **fixed and conservative** (no tuning grid search in this layer of work). The aim is a clean, reproducible comparison across layers and datasets rather than chasing the last point of AUROC. Future work should apply nested cross-validation with hyperparameter search.

## 8. Evaluation

A single test split is held out per dataset and target (stratified, 20 %, `random_state=42`). All layers and all models are evaluated on the **same test set** to make comparison meaningful.

Metrics computed (`src/eval/metrics.py`):

- **3-class:** macro-averaged one-vs-rest AUROC, macro AUPRC, balanced accuracy, macro and weighted F1, per-class Brier score, confusion matrix.
- **Binary:** AUROC, AUPRC, balanced accuracy, macro and weighted F1, Brier score, calibration curve (10 bins).
- **Figures:** ROC curves (per-class for multi-class), confusion matrix, calibration plot for binary models, SHAP summary bar for the largest NHANES LightGBM.

Why these metrics:
- **AUROC + AUPRC** together: AUPRC is more informative under severe class imbalance (Prediabetes ≈ 2 %).
- **Balanced accuracy + Macro F1**: prevent the majority class from masking failure on Prediabetes / Diabetes.
- **Brier + Calibration curve**: a screening tool's score must be **interpretable as a probability**; uncalibrated outputs are dangerous in clinical contexts.

## 9. Reproducibility

- All random seeds set to `42` (`SEED` in `src/config.py`).
- All preprocessing steps live inside `sklearn.Pipeline`, so train-time fitting and test-time transformation cannot drift apart.
- Fitted LightGBM models are persisted to `outputs/model_*.joblib` for downstream inspection.
- The full pipeline can be re-run by:
  ```
  python -m src.data.nhanes_download
  python -m src.data.nhanes_clean
  python -m src.models.train_brfss
  python -m src.models.train_nhanes
  ```
- The `notebooks/` directory (`01_exploration_visualization`, `02_preprocessing`, `03_modeling_evaluation`) walks through the flow; `make data && make train && make eval` reproduces it end to end.

## 10. Limitations

1. **No use of survey weights in model fitting.** BRFSS (`_LLCPWT`) and NHANES (`WTMEC2YR`) provide post-stratification weights for population-representative inference; we use the raw observations to keep the sklearn workflow standard. Results therefore generalize to the **respondent pool**, not formally to the US population. This is the most important caveat for a final report.
2. **Self-report bias in BRFSS.** Undiagnosed individuals are misclassified as Normal; under-served populations are systematically under-represented in the Diabetes class. Comparing against NHANES HbA1c provides partial reassurance.
3. **Cross-sectional design.** We predict current status, not incidence. Layer B (future) addresses this with time-to-event modeling.
4. **Single train/test split.** No cross-validated confidence intervals in the base run; bootstrap CIs and k-fold calibration were added as extensions (see `confidence_intervals.md`, `calibration_cv.md`).
5. **Hyperparameters are fixed.** Performance is a lower bound on what a tuned model could achieve.
6. **No external validation.** Models trained on US data are not validated outside the US.
7. **Subgroup performance** is audited separately in `subgroup_equity.md` (race, sex, age).

## 11. Ethical Considerations

- The Extended (diagnosis-aware) NHANES model is **never** to be deployed as a screening tool; it is presented purely as a performance ceiling.
- Predictions from any model in this project are **probabilistic risk scores**, not diagnoses. Any downstream use must (a) be reviewed by a clinician, (b) include a confirmatory laboratory test before any treatment decision, and (c) report subgroup performance to avoid amplifying existing health disparities.
- The BRFSS and NHANES public-use files are de-identified by their respective agencies; no additional re-identification is attempted.

## 12. References (Methodological)

- American Diabetes Association. *Standards of Medical Care in Diabetes*. Diabetes Care, current edition — used for HbA1c cutpoints.
- CDC BRFSS Annual Survey Data documentation, 2020–2023.
- CDC NHANES 2017–2018 Documentation, cycle J modules: DEMO_J, BMX_J, DIQ_J, GHB_J, GLU_J, BPX_J, TCHOL_J, HDL_J, TRIGLY_J, SMQ_J, ALQ_J, PAQ_J, SLQ_J, MCQ_J.
- Ke et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017.
- Lundberg & Lee. *A Unified Approach to Interpreting Model Predictions* (SHAP). NeurIPS 2017.

<br>

---
---

<a id="turkce"></a>
# 🇹🇷 Türkçe

🌐 [English ↑](#top)

# Metodoloji — BRFSS ve NHANES ile Erken Diyabet Risk Değerlendirmesi

## 1. Proje Çerçevesi

Bu proje, prediyabet veya diyabet riski taşıyan kişilerin erken belirlenmesi için **kesitsel (cross-sectional), tarama odaklı** bir makine öğrenmesi boru hattı geliştirir. Çalışma iki katmanda yapılandırılmıştır:

- **Katman A (bu rapor)** — iki tamamlayıcı kamu sağlık veri setiyle kesitsel sınıflandırma.
- **Katman B (gelecek)** — takip verisi elde edildiğinde uzunlamasına (longitudinal) sağkalım/olaya-kadar-süre modellemesi.

Tasarım bilinçli olarak **muhafazakârdır**: amaç klinik tanının yerini almak değil, doğrulayıcı laboratuvar testinden (HbA1c veya açlık plazma glukozu) fayda görecek kişileri işaretleyen, nüfus düzeyinde bir **triyaj aracı** sunmaktır.

## 2. Veri Kaynakları

### 2.1 BRFSS (Behavioral Risk Factor Surveillance System), 2020–2023
- **Yürütücü:** ABD Hastalık Kontrol ve Önleme Merkezleri (CDC).
- **Nüfus:** kurumsal olmayan, ≥ 18 yaş ABD yetişkinleri; telefon anketi.
- **Kullanılan örneklem:** harmonizasyon sonrası dört yıl boyunca 1.700.965 gözlem.
- **Hedef kaynağı:** `DIABETE3` / `DIABETE4` öz-bildirimi (0 = Normal, 1 = Prediyabet, 2 = Diyabet olarak yeniden kodlandı; gebelik ve "sınırda" yanıtlar CDC kuralına göre ele alındı).
- **Rolü:** genişlik — büyük, demografik olarak çeşitli; ama öz-bildirim olduğundan hatırlama ve sağlık hizmetine erişim yanlılığına açık.

### 2.2 NHANES (National Health and Nutrition Examination Survey), döngü J (2017–2018)
- **Yürütücü:** ABD Ulusal Sağlık İstatistikleri Merkezi (NCHS).
- **Nüfus:** ulusal düzeyde temsili ABD sivil, kurumsal olmayan nüfus; biyolojik örnekli yüz yüze muayene.
- **Kullanılan örneklem:** ≥ 12 yaş ve geçerli HbA1c'ye sahip döngü J katılımcıları (filtreler sonrası ≈ 6.000).
- **Hedef kaynağı:** laboratuvar **HbA1c** (değişken `LBXGH`), American Diabetes Association (ADA) eşiklerine göre kategorize edilir:
  - HbA1c < %5.7 → Normal
  - %5.7 ≤ HbA1c < %6.5 → Prediyabet
  - HbA1c ≥ %6.5 → Diyabet
- **Rolü:** derinlik — biyokimyasal altın standart; ama ~300× daha küçük ve klinik üzerinden toplanmış.

### 2.3 Neden iki veri seti ve neden satır düzeyinde birleştirme yok
İki veri seti **tamamlayıcıdır, birleştirilebilir değildir**: BRFSS, öz-bildirimli diyabet durumu içeren bir telefon davranış anketidir; NHANES ise laboratuvar ölçümleri olan bir muayene anketidir. Örneklem çerçeveleri, ölçüm araçları ve hedef tanımları farklıdır. Satır düzeyinde birleştirmek ölçüm yöntemlerini karıştırır. Bunun yerine **her veri setinde bağımsız modeller** eğitip değerlendirir ve bunları **yakınsak geçerlilik (convergent validity)** kanıtı olarak yan yana sunarız: aynı özellik blokları hem öz-bildirim hem biyokimyasal hedef altında diyabet riskini iyi tahmin ediyorsa, altta yatan sinyal daha güvenilirdir.

## 3. Hedef Tanımları

| Veri seti | Kaynak değişken | 3-sınıf hedef                                       | Binary hedef                 |
|-----------|-----------------|------------------------------------------------------|-------------------------------|
| BRFSS     | DIABETE3/4      | 0 Normal / 1 Prediyabet / 2 Diyabet                 | 0 Normal / 1 Riskli (Pre∪Diy) |
| NHANES    | LBXGH (HbA1c)   | < 5.7 / 5.7–< 6.5 / ≥ 6.5 (ADA) → Normal/Pre/Diy    | Normal / Riskli              |

**Binary hedef** başlık tarama formülasyonudur; çünkü prediyabet BRFSS'te nadirdir (≈ %2) ve klinik yollarda zaten diyabetle birlikte ele alınır: ikisi de müdahale gerektirir.

## 4. Sızıntı (Leakage) Kontrolü

Hedef sızıntısı, diyabet modellemesinde geçerliliğe yönelik en büyük tehdittir; çünkü bazı değişkenler hastalık durumunu ya **tanımlar** ya da onunla **doğrudan birlikte görülür**. Şu NHANES değişkenleri sabit bir **sızıntı kümesine** konur (`src/config.py` içinde `NHANES_LEAKAGE`):

- `LBXGH` (HbA1c) — hedefi tanımlar.
- `LBXGLU` (açlık glukozu) — ADA'ya göre tanısal.
- `DIQ010` (diyabet tanısı söylendi mi), `DIQ160` (prediyabet söylendi mi), `DIQ170` (risk altında söylendi mi) — sonucun doğrudan öz-bildirimi.
- `DIQ050` (insülin kullanımı), `DIQ070` (diyabet hapı kullanımı) — tanının sonucu olan tedavi.

Bu değişkenler **Ana modelde yasaktır**. Yalnızca açıkça etiketlenmiş bir **Extended (tanı-farkında) karşılaştırma modelinde** yeniden görünürler; bu modelin amacı, önceki tanı bilindiğinde ulaşılabilecek performansın üst sınırını ölçmektir — yani sistemde zaten kayıtlı biri için modelin neler yapabileceğini, tanı konmamış tarama durumunun aksine.

BRFSS için benzer sızıntı değişkeni hedefin kendisidir (`DIABETE3/4`); sağlanan harmonize CSV tedavi veya tekrar-tanı kolonları içermediğinden türetilmiş özelliklerin ayrıca temizlenmesine gerek yoktur.

## 5. Özellik Blokları ve Katmanlı Modelleme

Her bilgi kategorisinin katkısını görünür kılmak ve temiz bir ablation hikâyesi sağlamak için özellikler **kümülatif katmanlar** halinde düzenlenir:

### BRFSS katmanları
- **L1 — Demografik:** yaş, cinsiyet, ırk.
- **L2 — + Antropometri:** L1 + BMI.
- **L3 — + Yaşam tarzı / Klinik geçmiş:** L2 + eğitim, gelir, sigara, ağır içici, fiziksel aktivite, genel sağlık, kalp hastalığı, felç.
- **L3e — Extended (+ uyku saati):** L3 + sleep_hours (yalnızca extended CSV'de mevcut).

### NHANES Ana katmanları (sızıntısız)
- **L1 — Demografik:** yaş, cinsiyet, ırk.
- **L2 — + Antropometri:** L1 + BMI, bel çevresi.
- **L3 — + Yaşam tarzı / Komorbidite / Lablar (glisemik olmayan):** L2 + eğitim, gelir-yoksulluk oranı, sigara, günlük içki sayısı, yoğun ve orta fiziksel aktivite, uyku saati, ailede diyabet öyküsü, geçmiş KKY / KKH / felç, sistolik ve diyastolik kan basıncı, total kolesterol, HDL, trigliserid, gebelik-ihtimali bayrağı.

### NHANES Extended katmanı (tanı-farkında, yalnızca karşılaştırma için)
- **L4 — + Tanı-farkında:** L3 + `doctor_diabetes`, `doctor_prediabetes`, `health_risk_diabetes`, `insulin_now`, `diabetes_pills`. **Bu model ayrı raporlanır ve asla bir tarama aracı olarak karşılaştırılmaz.** Yalnızca önceki tanı bilindiğinde performans tavanını göstermeye yarar.

Bu katmanlı tasarım `src/config.py` içinde tanımlanır (BRFSS_LAYERS, BRFSS_LAYERS_EXT, NHANES_LAYERS_MAIN, NHANES_LAYERS_EXTENDED) ve `src/models/train_brfss.py` ile `src/models/train_nhanes.py` tarafından kullanılır.

## 6. Ön İşleme

Her katman için tek bir sklearn `ColumnTransformer` kullanılır (her iki eğitim betiğindeki `make_preprocessor`):

- **Sayısal kolonlar:** medyan imputation → standardizasyon (`StandardScaler`).
- **Kategorik kolonlar:** mod imputation → one-hot kodlama (`OneHotEncoder(handle_unknown="ignore")`).

NHANES ayrıca üst-akış temizliğine tabidir (`src/data/nhanes_clean.py`):
- "Refused" / "Don't know" kodları (7, 9 ve ankete özgü 777/999) imputation öncesi `NaN`'a eşlenir.
- BMI fizyolojik aralığa (12–80 kg/m²), bel çevresi 40–200 cm'e kırpılır.
- HbA1c eksik olan satırlar atılır (hedef tanımsız).
- Yaş filtresi: ≥ 12 yıl (HbA1c, kullanıcı şartnamesinde ergenlikten itibaren klinik olarak anlamlı kabul edilir).
- Gebelik-ihtimali bayrağı `RIDEXPRG`'den türetilir.

Temizlenmiş, impute edilmiş NHANES dosyası `data/nhanes/processed/nhanes_2017_2018_main_imputed.csv` olarak yazılır. Yanında bir eksiklik denetimi `nhanes_missingness_audit.csv` olarak kaydedilir.

## 7. Modeller

Üç model ailesi, **her veri setinde her hedefin her katmanında** eğitilir; bu da tam bir karşılaştırma ızgarası verir:

1. **Lojistik Regresyon** — `class_weight="balanced"` ile yorumlanabilir taban; 3-sınıf hedeflerde çok terimli (multinomial), varsayılan C ile L2 düzenlileştirme.
2. **Random Forest** — doğrusal olmayan, etkileşimleri doğal ele alan; dengeli sınıf ağırlıkları, 200–300 ağaç, ölçülü derinlik.
3. **LightGBM** — gradyan-artırmalı karar ağaçları, tablosal veride güncel en iyi sınıf; alt-akış figürleri ve SHAP için **başlık model** olarak seçildi.

Hiperparametreler bilinçli olarak **sabit ve muhafazakârdır** (bu çalışma katmanında ızgara araması yoktur). Amaç, son bir AUROC puanını kovalamak değil; katmanlar ve veri setleri arasında temiz, tekrarlanabilir bir karşılaştırmadır. Gelecek çalışma, hiperparametre aramalı iç içe çapraz doğrulama uygulamalıdır.

## 8. Değerlendirme

Her veri seti ve hedef için tek bir test bölmesi ayrılır (stratifiye, %20, `random_state=42`). Tüm katmanlar ve tüm modeller **aynı test setinde** değerlendirilir; böylece karşılaştırma anlamlı olur.

Hesaplanan metrikler (`src/eval/metrics.py`):

- **3-sınıf:** makro-ortalamalı bire-karşı-hepsi AUROC, makro AUPRC, balanced accuracy, makro ve ağırlıklı F1, sınıf başına Brier skoru, confusion matrix.
- **Binary:** AUROC, AUPRC, balanced accuracy, makro ve ağırlıklı F1, Brier skoru, kalibrasyon eğrisi (10 bölme).
- **Figürler:** ROC eğrileri (çok-sınıfta sınıf başına), confusion matrix, binary modeller için kalibrasyon grafiği, en büyük NHANES LightGBM için SHAP özet çubuğu.

Bu metriklerin nedeni:
- **AUROC + AUPRC** birlikte: AUPRC, şiddetli sınıf dengesizliğinde (Prediyabet ≈ %2) daha bilgilendiricidir.
- **Balanced accuracy + Makro F1**: çoğunluk sınıfının Prediyabet / Diyabet üzerindeki başarısızlığı maskelemesini önler.
- **Brier + Kalibrasyon eğrisi**: bir tarama aracının skoru **olasılık olarak yorumlanabilir** olmalıdır; kalibre edilmemiş çıktılar klinik bağlamda tehlikelidir.

## 9. Tekrarlanabilirlik

- Tüm rastgele tohumlar `42`'ye ayarlı (`src/config.py` içinde `SEED`).
- Tüm ön-işleme adımları `sklearn.Pipeline` içinde yaşar; böylece eğitim-zamanı fit ile test-zamanı dönüşüm birbirinden sapamaz.
- Eğitilmiş LightGBM modelleri inceleme için `outputs/model_*.joblib` olarak kalıcılaştırılır.
- Tam boru hattı şu komutlarla yeniden çalıştırılabilir:
  ```
  python -m src.data.nhanes_download
  python -m src.data.nhanes_clean
  python -m src.models.train_brfss
  python -m src.models.train_nhanes
  ```
- `notebooks/` klasörü (`01_exploration_visualization`, `02_preprocessing`, `03_modeling_evaluation`) akışı gösterir; `make data && make train && make eval` uçtan uca yeniden üretir.

## 10. Sınırlamalar

1. **Model eğitiminde anket (survey) ağırlıkları kullanılmadı.** BRFSS (`_LLCPWT`) ve NHANES (`WTMEC2YR`), nüfus-temsili çıkarım için son-tabakalama ağırlıkları sağlar; sklearn iş akışını standart tutmak için ham gözlemleri kullanıyoruz. Sonuçlar bu nedenle **yanıtlayıcı havuzuna** genellenir, resmî olarak ABD nüfusuna değil. Bu, bir nihai rapor için en önemli uyarıdır.
2. **BRFSS'te öz-bildirim yanlılığı.** Tanı konmamış kişiler Normal olarak yanlış sınıflanır; hizmete erişimi az nüfuslar Diyabet sınıfında sistematik olarak az temsil edilir. NHANES HbA1c ile karşılaştırma kısmî güvence sağlar.
3. **Kesitsel tasarım.** Mevcut durumu tahmin ederiz, insidansı değil. Katman B (gelecek) bunu olaya-kadar-süre modellemesiyle ele alır.
4. **Tek eğitim/test bölmesi.** Temel çalışmada çapraz-doğrulanmış güven aralığı yoktu; bootstrap GA'lar ve k-fold kalibrasyon ek olarak eklendi (bkz. `confidence_intervals.md`, `calibration_cv.md`).
5. **Hiperparametreler sabittir.** Performans, ayarlanmış bir modelin başarabileceğinin alt sınırıdır.
6. **Dış doğrulama yok.** ABD verisiyle eğitilen modeller ABD dışında doğrulanmamıştır.
7. **Alt-grup performansı** `subgroup_equity.md` içinde ayrıca denetlenir (ırk, cinsiyet, yaş).

## 11. Etik Hususlar

- Extended (tanı-farkında) NHANES modeli **asla** bir tarama aracı olarak dağıtılmamalıdır; yalnızca bir performans tavanı olarak sunulur.
- Bu projedeki herhangi bir modelin tahminleri **olasılıksal risk skorlarıdır**, tanı değildir. Herhangi bir alt-akış kullanımı (a) bir klinisyen tarafından gözden geçirilmeli, (b) herhangi bir tedavi kararı öncesi doğrulayıcı bir laboratuvar testi içermeli ve (c) mevcut sağlık eşitsizliklerini büyütmemek için alt-grup performansını raporlamalıdır.
- BRFSS ve NHANES kamuya açık dosyaları ilgili kurumlarca kimliksizleştirilmiştir; ek bir yeniden-kimliklendirme denenmez.

## 12. Kaynaklar (Metodolojik)

- American Diabetes Association. *Standards of Medical Care in Diabetes*. Diabetes Care, güncel baskı — HbA1c kesim noktaları için kullanıldı.
- CDC BRFSS Yıllık Anket Verisi dokümantasyonu, 2020–2023.
- CDC NHANES 2017–2018 Dokümantasyonu, döngü J modülleri: DEMO_J, BMX_J, DIQ_J, GHB_J, GLU_J, BPX_J, TCHOL_J, HDL_J, TRIGLY_J, SMQ_J, ALQ_J, PAQ_J, SLQ_J, MCQ_J.
- Ke vd. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017.
- Lundberg & Lee. *A Unified Approach to Interpreting Model Predictions* (SHAP). NeurIPS 2017.
