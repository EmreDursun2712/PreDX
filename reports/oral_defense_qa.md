<a id="top"></a>
# Oral Defense — Anticipated Questions & Answers

🌐 **English** · [Türkçe ↓](#turkce)

Use this as a study guide before the jury. Each Q is followed by a short defensible answer; expand verbally as needed. The goal is to demonstrate that **every methodological choice was deliberate**.

---

## A. Framing and choice of datasets

**Q1. Why two datasets instead of one?**
BRFSS gives **breadth** (1.7 M rows, four years, demographically diverse) but uses self-reported diabetes status with known under-recognition. NHANES gives **depth** (laboratory HbA1c, the clinical gold standard) but is ~ 300× smaller. Running parallel pipelines on both is a **convergent-validity** design: if the same feature blocks predict diabetes risk under both targets, the signal is more credible than either dataset alone.

**Q2. Why not merge the two datasets row-by-row?**
The sampling frames, instruments, and target definitions are different. BRFSS is a telephone behavioral survey; NHANES is an in-person examination with biospecimens. The two have no common respondent ID and their target columns measure different things (self-report vs. laboratory). Joining at the row level would create a chimera that does not correspond to any real population.

**Q3. Why HbA1c and not fasting plasma glucose for the NHANES target?**
ADA accepts either, but HbA1c (`LBXGH`) is preferred for screening because (a) it does not require fasting, (b) it reflects 2–3-month average glycemia rather than a single time point, and (c) NHANES collects HbA1c on a larger fraction of participants than fasting glucose (which requires a morning subsample with verified fast). Fasting glucose (`LBXGLU`) is correspondingly placed in the leakage set: had we used it as a feature, we would be predicting the target with one of its own diagnostic criteria.

**Q4. Why cycle J (2017–2018) for NHANES and not multi-cycle?**
Single-cycle keeps measurement protocols consistent and avoids cross-cycle variable harmonization. The multi-cycle extension was subsequently completed (8 cycles, 2005–2023, n = 55,416) and became the reported headline; it primarily adds sample size and statistical reliability without changing the methodological design. The decision is recorded in `src/config.py`.

---

## B. Target definition and leakage

**Q5. How exactly is the NHANES target derived?**
Per ADA: HbA1c < 5.7 % → Normal; 5.7 ≤ HbA1c < 6.5 → Prediabetes; HbA1c ≥ 6.5 → Diabetes. The binary target collapses Prediabetes ∪ Diabetes into "At-Risk". Code: `derive_target()` in `src/data/nhanes_clean.py`.

**Q6. What is the BRFSS target and how is it recoded?**
`DIABETE3` (≤ 2021) and `DIABETE4` (2022+) are harmonized to 0 = Normal, 1 = Prediabetes (includes "borderline / pre-diabetes" responses), 2 = Diabetes. Gestational diabetes only is treated as Normal for screening purposes per CDC convention. The harmonized column is named `target` in the supplied CSV.

**Q7. How do you prevent target leakage?**
A hard-coded set `NHANES_LEAKAGE = {LBXGH, LBXGLU, DIQ010, DIQ050, DIQ070, DIQ160, DIQ170}` is enforced in `train_nhanes.py`: any layer whose name does not contain "diagnosis_aware" has those columns stripped before fitting. The Main model is therefore guaranteed leakage-free by construction. The Extended (diagnosis-aware) model is explicitly labeled as such and reported as a separate ceiling, not as a screening tool.

**Q8. Why is `DIQ170` (told you are at risk) leakage and not a feature?**
Because it is a downstream artifact of being **already in the clinical pipeline** — a doctor only tells you "you are at risk" after measuring something diagnostic. Including it would let the model exploit the fact that the system already flagged this person, which defeats the point of an early screening tool.

**Q9. Are there leakage paths through BMI or blood pressure?**
No. BMI and BP are causal **antecedents** of diabetes risk, not consequences of diagnosis. They are measured in essentially every adult clinical encounter regardless of diabetes status, so including them is consistent with a real-world screening scenario.

---

## C. Modeling design

**Q10. Why three model families and not just one?**
- Logistic regression: interpretable baseline; coefficients map directly to log-odds; runs in seconds; sets a "floor" performance.
- Random forest: non-linear, captures interactions, robust to monotonic transforms; sanity-check on whether non-linearity helps.
- LightGBM: state-of-the-art on tabular data; the headline model for figures and SHAP.

Reporting all three lets the jury see the **complexity premium** — how much performance is gained by moving from linear to tree-ensemble methods.

**Q11. Why layered (incremental) feature blocks?**
Layered modeling makes the **marginal contribution** of each information category visible. If L1 (demographics) already achieves 70 % of L3's AUROC, that is itself a finding: a triage tool with only age, sex, and race is already useful. Conversely, if L3 adds a large jump, that justifies the cost of collecting lifestyle and clinical-history data.

**Q12. Why fix hyperparameters instead of grid-searching?**
For a single-shot comparison across layers and datasets, a fixed conservative grid removes one source of variance from the comparison. Adding nested CV with hyperparameter tuning is a clearly scoped extension and is noted as a limitation. The reported metrics are therefore a **lower bound** on what a tuned model could achieve.

**Q13. Why `class_weight="balanced"` instead of resampling?**
`class_weight="balanced"` re-weights the loss without changing the empirical class distribution, which preserves calibration better than over-/under-sampling. It also keeps the training pipeline a single sklearn `Pipeline`, which is easier to reason about and ship.

**Q14. Why a single train/test split instead of k-fold CV?**
Practical compute envelope for the base comparison. The 20 % stratified hold-out at SEED 42 is fixed across all layers and models, which makes within-dataset comparisons valid. A 5-fold CV with bootstrap confidence intervals and calibration was subsequently added (see `confidence_intervals.md`, `calibration_cv.md`).

---

## D. Evaluation choices

**Q15. Why AUROC and AUPRC, not just accuracy?**
Accuracy is misleading under class imbalance (a constant-"Normal" predictor scores ~ 85 % on BRFSS). AUROC is threshold-free and rank-based; AUPRC is more sensitive to the minority class and is the right primary metric when Prediabetes is ~ 2 %. We report both and macro-average across classes for the 3-class case.

**Q16. Why balanced accuracy and macro F1 in addition?**
AUROC is threshold-free, but a deployed model has to pick a threshold. Balanced accuracy and macro F1 evaluate the model **at its argmax decision**, weighting each class equally — directly probing whether the model can actually call Prediabetes.

**Q17. Why Brier score and calibration plots?**
A screening tool's output is most useful if it is **interpretable as a probability**: a clinician needs to know whether "score 0.7" really means a 70 % chance of being at risk. Brier (lower is better) measures the squared error of predicted probabilities; the calibration curve plots predicted vs. observed frequency by decile. Tree ensembles like LightGBM are often miscalibrated; isotonic calibration was applied (see `calibration_cv.md`).

**Q18. How is SHAP used and why TreeExplainer?**
`shap.TreeExplainer` is exact and fast for tree ensembles (no sampling-based approximation). We produce a SHAP bar summary on the largest NHANES LightGBM, showing the mean absolute SHAP value per feature. This is the standard way to identify which features the model actually relies on, after preprocessing.

---

## E. Class imbalance

**Q19. Prediabetes is 2 % in BRFSS — is that not a fatal problem?**
It is a real problem and the reason we report multiple metrics. Mitigations: (a) `class_weight="balanced"` in every model, (b) macro-averaged AUROC/AUPRC and macro F1 so Prediabetes counts equally, (c) the **binary target** (Normal vs At-Risk = Pre ∪ Diab), which sidesteps the Prediabetes-detection problem by acknowledging that for a screening tool, "needs a confirmatory test" is the actionable decision. The binary formulation is what we recommend as the headline screening output.

**Q20. Why not SMOTE for the minority class?**
SMOTE synthesizes data in feature space; with one-hot encoded categoricals and standardized numerics, the synthesized rows are not guaranteed to be realistic. Re-weighting the loss is a more conservative choice and does not corrupt calibration.

---

## F. Reproducibility and engineering

**Q21. How reproducible is this pipeline?**
- All random seeds set to 42 (`SEED` in `src/config.py`).
- Preprocessing lives inside `sklearn.Pipeline` so it cannot drift between train and test.
- All cleaning logic is in one file (`src/data/nhanes_clean.py`) with per-module functions and a single `assemble()` call.
- Fitted models are persisted to `outputs/model_*.joblib`.
- The full pipeline can be re-run with a handful of commands (see `README.md` → Quick start, or the `Makefile`: `make data && make train && make eval`).
- The `notebooks/` directory (`01_exploration_visualization`, `02_preprocessing`, `03_modeling_evaluation`) walks through the flow step by step.

**Q22. What if a NHANES module is missing or its URL changes?**
`src/data/nhanes_download.py` catches per-file failures with a warning and continues. Module URLs are centralized in `src/config.py` (`NHANES_BASE_URL` + `NHANES_MODULES` dict); a change in CDC hosting requires one edit in one file.

---

## G. Generalizability and ethics

**Q23. Do these results generalize to my country / clinic?**
No — both datasets are US-based and oversample certain demographics (especially BRFSS, by state). The most you can claim is generalization to the respondent pool of the surveys. External validation on local data is required before any clinical use.

**Q24. Why are survey weights not used in model fitting?**
sklearn's `Pipeline` does not natively accept sample weights at every step; doing it correctly (`fit_params={"clf__sample_weight": w_train}` plus stratification by `_STSTR` / `SDMVSTRA`) is a clean extension but adds engineering complexity. We disclose this as a limitation and note that the reported metrics describe the model's performance on the **respondent pool**, not the post-stratified target population.

**Q25. What is the ethical risk of deploying this model?**
Three risks: (1) **disparate calibration** across race, sex, or income subgroups — could over- or under-flag specific groups; (2) **deployment without clinician review** — the model produces a probability, not a diagnosis; (3) **drift** — diabetes prevalence and risk-factor distributions change over time, so any deployed model needs continuous monitoring. The subgroup equity audit (`subgroup_equity.md`) is the first step toward addressing risk (1).

**Q26. Why is the Extended (diagnosis-aware) model not the headline?**
Because its features include direct prior diagnoses (`doctor_diabetes`, `doctor_prediabetes`) and treatment (`insulin_now`, `diabetes_pills`). A model that uses prior diagnosis to predict the corresponding HbA1c-derived label is solving a **trivial** problem and is misleading as a screening tool. We report it only as an upper bound to show what knowledge of prior care would add.

---

## H. Future work (Layer B)

**Q27. What does Layer B actually look like?**
Layer B is the longitudinal extension: with repeat measurements per individual (e.g., NHANES-linked mortality follow-up, or a future paired BRFSS-style panel), we would replace the cross-sectional classifier with a **time-to-event model**: Cox proportional hazards as a baseline, Random Survival Forest and DeepSurv as non-linear alternatives, evaluated with the concordance index (C-index) and time-dependent AUROC. Layer A's feature blocks would carry over directly.

**Q28. What other extensions are most valuable?**
In rough priority order: (1) survey-weighted training and stratified evaluation, (2) k-fold CV with bootstrap confidence intervals (done), (3) calibration via Platt or isotonic scaling (done), (4) subgroup equity audit (done), (5) hyperparameter search per layer, (6) external validation on a non-US dataset, (7) interpretable variant via Explainable Boosting Machines (EBM) for the clinical-handoff version.

---

## I. Likely "gotcha" questions

**Q29. Your BRFSS AUROC is high. Are you sure it is not because of self-report leakage?**
Self-report **is** the target in BRFSS, not a feature; the input features are demographics, anthropometrics, and behaviors. No BRFSS feature is downstream of the diagnosis label. The model can still exploit correlations (e.g., respondents already on medications may report different lifestyle patterns), but there is no direct label leakage.

**Q30. Why didn't you try deep learning?**
On tabular data of this size and structure, gradient-boosted trees outperform or match deep models in nearly all published benchmarks (Grinsztajn et al., 2022). Adding a neural model would have raised compute and tuning cost without an expected accuracy gain. If asked to extend, a tabular Transformer (FT-Transformer, SAINT) is the natural baseline.

**Q31. Your prediabetes prevalence in NHANES differs hugely from BRFSS — which one is "right"?**
NHANES is closer to ground truth because it uses HbA1c, the biochemical criterion. BRFSS reflects what people **know** about their own status — which is heavily shaped by access to care. The gap between the two is itself a finding: **most prediabetes is undiagnosed**, which is exactly the gap a screening tool is meant to close.

**Q32. What is the single most important contribution of this project?**
A clean, leakage-free, layered comparison of three model families on two complementary diabetes datasets, with explicit separation of (a) what a true screening tool can achieve (Main, leakage-free) versus (b) what knowing prior diagnosis would add (Extended). The convergence of the two datasets on the same dominant predictors, plus a pre-/post-pandemic temporal holdout that holds up under confidence intervals, is the empirical headline.

<br>

---
---

<a id="turkce"></a>
# 🇹🇷 Türkçe

🌐 [English ↑](#top)

# Sözlü Savunma — Beklenen Sorular & Cevaplar

Bunu jüri öncesi çalışma kılavuzu olarak kullanın. Her soru, kısa ve savunulabilir bir cevapla izlenir; gerektikçe sözlü olarak genişletin. Amaç, **her metodolojik seçimin bilinçli olduğunu** göstermektir.

---

## A. Çerçeveleme ve veri seti seçimi

**S1. Neden tek değil iki veri seti?**
BRFSS **genişlik** sağlar (1,7 M satır, dört yıl, demografik olarak çeşitli) ama bilinen az-tanınmalı öz-bildirimli diyabet durumunu kullanır. NHANES **derinlik** sağlar (laboratuvar HbA1c, klinik altın standart) ama ~300× daha küçüktür. İkisinde paralel boru hatları çalıştırmak bir **yakınsak-geçerlilik** tasarımıdır: aynı özellik blokları her iki hedef altında diyabet riskini tahmin ediyorsa, sinyal tek bir veri setinden daha güvenilirdir.

**S2. Neden iki veri seti satır satır birleştirilmedi?**
Örneklem çerçeveleri, ölçüm araçları ve hedef tanımları farklıdır. BRFSS bir telefon davranış anketidir; NHANES biyolojik örnekli yüz yüze muayenedir. İkisinin ortak bir yanıtlayıcı kimliği yoktur ve hedef kolonları farklı şeyler ölçer (öz-bildirim vs. laboratuvar). Satır düzeyinde birleştirmek, gerçek hiçbir nüfusa karşılık gelmeyen bir kimera yaratır.

**S3. NHANES hedefi için neden açlık plazma glukozu değil HbA1c?**
ADA her ikisini de kabul eder, ama tarama için HbA1c (`LBXGH`) tercih edilir: (a) açlık gerektirmez, (b) tek bir an yerine 2–3 aylık ortalama glisemiyi yansıtır ve (c) NHANES, HbA1c'yi açlık glukozundan (doğrulanmış açlıkla sabah alt-örneklemi gerektirir) daha yüksek oranda toplar. Açlık glukozu (`LBXGLU`) buna göre sızıntı kümesine konur: özellik olarak kullansaydık, hedefi kendi tanı kriterlerinden biriyle tahmin etmiş olurduk.

**S4. NHANES için neden çok-döngü değil döngü J (2017–2018)?**
Tek-döngü ölçüm protokollerini tutarlı tutar ve döngüler arası değişken harmonizasyonundan kaçınır. Çok-döngü uzantısı sonradan tamamlandı (8 döngü, 2005–2023, n = 55.416) ve raporlanan başlık oldu; öncelikle örneklem büyüklüğü ve istatistiksel güvenilirlik ekler, metodolojik tasarımı değiştirmez. Karar `src/config.py` içinde kayıtlıdır.

---

## B. Hedef tanımı ve sızıntı

**S5. NHANES hedefi tam olarak nasıl türetiliyor?**
ADA'ya göre: HbA1c < %5.7 → Normal; %5.7 ≤ HbA1c < %6.5 → Prediyabet; HbA1c ≥ %6.5 → Diyabet. Binary hedef, Prediyabet ∪ Diyabet'i "Riskli" olarak birleştirir. Kod: `src/data/nhanes_clean.py` içinde `derive_target()`.

**S6. BRFSS hedefi nedir ve nasıl yeniden kodlanır?**
`DIABETE3` (≤ 2021) ve `DIABETE4` (2022+), 0 = Normal, 1 = Prediyabet ("sınırda / pre-diyabet" yanıtlarını içerir), 2 = Diyabet olarak harmonize edilir. Yalnızca gebelik diyabeti, CDC kuralına göre tarama amacıyla Normal kabul edilir. Harmonize kolon, sağlanan CSV'de `target` olarak adlandırılır.

**S7. Hedef sızıntısını nasıl önlüyorsunuz?**
`train_nhanes.py` içinde sabit bir küme uygulanır: `NHANES_LEAKAGE = {LBXGH, LBXGLU, DIQ010, DIQ050, DIQ070, DIQ160, DIQ170}`; adı "diagnosis_aware" içermeyen her katman, fit öncesi bu kolonları çıkarır. Ana model bu nedenle yapısı gereği sızıntısızdır. Extended (tanı-farkında) model açıkça öyle etiketlenir ve bir tarama aracı olarak değil, ayrı bir tavan olarak raporlanır.

**S8. `DIQ170` (risk altında olduğun söylendi) neden sızıntı, neden özellik değil?**
Çünkü **zaten klinik boru hattında olmanın** alt-akış eseridir — bir doktor ancak tanısal bir şey ölçtükten sonra "risk altındasın" der. Bunu dâhil etmek, modelin sistemin bu kişiyi zaten işaretlediği gerçeğini kullanmasına izin verir; bu da erken tarama aracının amacını boşa çıkarır.

**S9. BMI veya tansiyon üzerinden sızıntı yolu var mı?**
Hayır. BMI ve tansiyon, diyabet riskinin nedensel **öncülleridir**, tanının sonuçları değil. Diyabet durumundan bağımsız olarak neredeyse her yetişkin klinik karşılaşmada ölçülürler; dolayısıyla onları dâhil etmek gerçek dünya tarama senaryosuyla tutarlıdır.

---

## C. Modelleme tasarımı

**S10. Neden tek değil üç model ailesi?**
- Lojistik regresyon: yorumlanabilir taban; katsayılar doğrudan log-odds'a eşlenir; saniyeler içinde çalışır; bir "taban" performans belirler.
- Random forest: doğrusal olmayan, etkileşimleri yakalar, monoton dönüşümlere dayanıklı; doğrusal-olmamanın yardım edip etmediğine dair akıl-sağlığı kontrolü.
- LightGBM: tablosal veride en gelişmiş; figürler ve SHAP için başlık model.

Üçünü de raporlamak jürinin **karmaşıklık primini** görmesini sağlar — doğrusaldan ağaç-topluluğu yöntemlerine geçince ne kadar performans kazanıldığını.

**S11. Neden katmanlı (artımlı) özellik blokları?**
Katmanlı modelleme her bilgi kategorisinin **marjinal katkısını** görünür kılar. L1 (demografik) zaten L3'ün AUROC'unun %70'ine ulaşıyorsa, bu başlı başına bir bulgudur: yalnızca yaş, cinsiyet ve ırkla bir triyaj aracı bile kullanışlıdır. Tersine, L3 büyük bir sıçrama ekliyorsa, bu yaşam tarzı ve klinik-geçmiş verisi toplamanın maliyetini haklı çıkarır.

**S12. Neden ızgara araması yerine sabit hiperparametreler?**
Katmanlar ve veri setleri arasında tek-seferlik bir karşılaştırma için sabit, muhafazakâr bir ızgara, karşılaştırmadan bir varyans kaynağını kaldırır. Hiperparametre ayarlı iç içe CV eklemek açıkça kapsamlı bir uzantıdır ve sınırlama olarak belirtilmiştir. Raporlanan metrikler bu nedenle ayarlanmış bir modelin başarabileceğinin **alt sınırıdır**.

**S13. Neden yeniden örnekleme yerine `class_weight="balanced"`?**
`class_weight="balanced"`, ampirik sınıf dağılımını değiştirmeden kaybı yeniden ağırlıklandırır; bu da kalibrasyonu aşırı/eksik örneklemeden daha iyi korur. Ayrıca eğitim boru hattını tek bir sklearn `Pipeline` olarak tutar; bu da akıl yürütmesi ve dağıtması daha kolaydır.

**S14. Neden k-fold CV yerine tek eğitim/test bölmesi?**
Temel karşılaştırma için pratik hesaplama bütçesi. SEED 42'deki %20 stratifiye held-out tüm katman ve modellerde sabittir; bu da veri seti içi karşılaştırmaları geçerli kılar. Bootstrap güven aralıkları ve kalibrasyonlu 5-fold CV sonradan eklendi (bkz. `confidence_intervals.md`, `calibration_cv.md`).

---

## D. Değerlendirme seçimleri

**S15. Neden sadece doğruluk değil AUROC ve AUPRC?**
Doğruluk sınıf dengesizliğinde yanıltıcıdır (sabit-"Normal" tahmincisi BRFSS'te ~%85 alır). AUROC eşikten bağımsız ve sıralama-temellidir; AUPRC azınlık sınıfına daha duyarlıdır ve Prediyabet ~%2 olduğunda doğru birincil metriktir. İkisini de raporlar ve 3-sınıf durumda sınıflar arası makro-ortalama alırız.

**S16. Neden ek olarak balanced accuracy ve macro F1?**
AUROC eşikten bağımsızdır, ama dağıtılan bir modelin bir eşik seçmesi gerekir. Balanced accuracy ve macro F1, modeli **argmax kararında** değerlendirir ve her sınıfa eşit ağırlık verir — modelin gerçekten Prediyabeti çağırıp çağıramadığını doğrudan yoklar.

**S17. Neden Brier skoru ve kalibrasyon grafikleri?**
Bir tarama aracının çıktısı **olasılık olarak yorumlanabilir** olduğunda en kullanışlıdır: bir klinisyen "skor 0.7"nin gerçekten %70 risk anlamına gelip gelmediğini bilmelidir. Brier (düşük iyi) tahmin edilen olasılıkların kare hatasını ölçer; kalibrasyon eğrisi tahmin edilen vs. gözlenen sıklığı ondalık dilimlerle çizer. LightGBM gibi ağaç toplulukları sıklıkla kalibre değildir; izotonik kalibrasyon uygulandı (bkz. `calibration_cv.md`).

**S18. SHAP nasıl ve neden TreeExplainer ile kullanılıyor?**
`shap.TreeExplainer` ağaç toplulukları için kesin ve hızlıdır (örnekleme-temelli yaklaşım yok). En büyük NHANES LightGBM üzerinde, özellik başına ortalama mutlak SHAP değerini gösteren bir SHAP çubuk özeti üretiriz. Bu, ön işlemden sonra modelin fiilen hangi özelliklere dayandığını belirlemenin standart yoludur.

---

## E. Sınıf dengesizliği

**S19. BRFSS'te Prediyabet %2 — bu ölümcül bir sorun değil mi?**
Gerçek bir sorundur ve birden çok metrik raporlamamızın nedenidir. Hafifletmeler: (a) her modelde `class_weight="balanced"`, (b) makro-ortalamalı AUROC/AUPRC ve macro F1 ki Prediyabet eşit sayılsın, (c) **binary hedef** (Normal vs Riskli = Pre ∪ Diy); bu, bir tarama aracı için eyleme dönük kararın "doğrulayıcı teste ihtiyaç var" olduğunu kabul ederek Prediyabet-tespiti sorununu aşar. Binary formülasyonu başlık tarama çıktısı olarak önerdiğimiz şeydir.

**S20. Azınlık sınıfı için neden SMOTE değil?**
SMOTE özellik uzayında veri sentezler; one-hot kodlu kategorikler ve standardize edilmiş sayısallarla, sentezlenen satırların gerçekçi olduğu garanti edilemez. Kaybı yeniden ağırlıklandırmak daha muhafazakâr bir seçimdir ve kalibrasyonu bozmaz.

---

## F. Tekrarlanabilirlik ve mühendislik

**S21. Bu boru hattı ne kadar tekrarlanabilir?**
- Tüm rastgele tohumlar 42'ye ayarlı (`src/config.py` içinde `SEED`).
- Ön işleme `sklearn.Pipeline` içinde yaşar; böylece eğitim ve test arasında sapamaz.
- Tüm temizlik mantığı tek bir dosyadadır (`src/data/nhanes_clean.py`); modül başına fonksiyonlar ve tek bir `assemble()` çağrısıyla.
- Eğitilmiş modeller `outputs/model_*.joblib` olarak kalıcılaştırılır.
- Tam boru hattı birkaç komutla yeniden çalıştırılabilir (bkz. `README.md` → Hızlı başlangıç, veya `Makefile`: `make data && make train && make eval`).
- `notebooks/` klasörü (`01_exploration_visualization`, `02_preprocessing`, `03_modeling_evaluation`) akışı adım adım gösterir.

**S22. Bir NHANES modülü eksikse veya URL'si değişirse?**
`src/data/nhanes_download.py` dosya başına hataları bir uyarıyla yakalar ve devam eder. Modül URL'leri `src/config.py` içinde merkezîdir (`NHANES_BASE_URL` + `NHANES_MODULES` sözlüğü); CDC barındırmasındaki bir değişiklik tek dosyada tek düzenleme gerektirir.

---

## G. Genellenebilirlik ve etik

**S23. Bu sonuçlar ülkeme / kliniğime genellenir mi?**
Hayır — her iki veri seti ABD-temellidir ve bazı demografileri fazla-örnekler (özellikle BRFSS, eyalete göre). En fazla, anketlerin yanıtlayıcı havuzuna genelleme iddia edebilirsiniz. Herhangi bir klinik kullanım öncesi yerel veride dış doğrulama gerekir.

**S24. Model eğitiminde neden anket ağırlıkları kullanılmıyor?**
sklearn'in `Pipeline`'ı her adımda örneklem ağırlıklarını doğal kabul etmez; bunu doğru yapmak (`fit_params={"clf__sample_weight": w_train}` artı `_STSTR` / `SDMVSTRA` ile stratifikasyon) temiz bir uzantıdır ama mühendislik karmaşıklığı ekler. Bunu bir sınırlama olarak açıklar ve raporlanan metriklerin, son-tabakalanmış hedef nüfusu değil, **yanıtlayıcı havuzundaki** model performansını tanımladığını belirtiriz.

**S25. Bu modeli dağıtmanın etik riski nedir?**
Üç risk: (1) ırk, cinsiyet veya gelir alt gruplarında **farklı kalibrasyon** — belirli grupları fazla veya eksik işaretleyebilir; (2) **klinisyen incelemesi olmadan dağıtım** — model bir olasılık üretir, tanı değil; (3) **kayma (drift)** — diyabet prevalansı ve risk-faktörü dağılımları zamanla değişir, dolayısıyla dağıtılan her model sürekli izleme ister. Alt-grup eşitlik denetimi (`subgroup_equity.md`), (1) numaralı riski ele almaya yönelik ilk adımdır.

**S26. Extended (tanı-farkında) model neden başlık değil?**
Çünkü özellikleri doğrudan önceki tanıları (`doctor_diabetes`, `doctor_prediabetes`) ve tedaviyi (`insulin_now`, `diabetes_pills`) içerir. Önceki tanıyı kullanarak karşılık gelen HbA1c-türevli etiketi tahmin eden bir model **basit** bir problem çözer ve bir tarama aracı olarak yanıltıcıdır. Yalnızca önceki bakım bilgisinin ne katacağını göstermek için bir üst sınır olarak raporlarız.

---

## H. Gelecek çalışma (Katman B)

**S27. Katman B fiilen nasıl görünüyor?**
Katman B uzunlamasına uzantıdır: kişi başına tekrar ölçümlerle (ör. NHANES-bağlantılı ölüm takibi veya gelecekte eşleştirilmiş BRFSS tarzı bir panel), kesitsel sınıflandırıcıyı bir **olaya-kadar-süre modeli** ile değiştirirdik: taban olarak Cox orantılı tehlikeler, doğrusal-olmayan alternatifler olarak Random Survival Forest ve DeepSurv; konkordans indeksi (C-index) ve zamana-bağlı AUROC ile değerlendirilir. Katman A'nın özellik blokları doğrudan taşınırdı.

**S28. Başka hangi uzantılar en değerli?**
Kabaca öncelik sırasıyla: (1) anket-ağırlıklı eğitim ve tabakalanmış değerlendirme, (2) bootstrap güven aralıklı k-fold CV (yapıldı), (3) Platt veya izotonik ölçeklemeyle kalibrasyon (yapıldı), (4) alt-grup eşitlik denetimi (yapıldı), (5) katman başına hiperparametre araması, (6) ABD-dışı veri setinde dış doğrulama, (7) klinik-devir sürümü için Explainable Boosting Machines (EBM) ile yorumlanabilir varyant.

---

## I. Olası "kapan" soruları

**S29. BRFSS AUROC'unuz yüksek. Bunun öz-bildirim sızıntısından olmadığından emin misiniz?**
Öz-bildirim BRFSS'te hedeftir, bir özellik değil; girdi özellikleri demografik, antropometrik ve davranışlardır. Hiçbir BRFSS özelliği tanı etiketinin alt-akışında değildir. Model yine korelasyonları kullanabilir (ör. zaten ilaç kullanan yanıtlayıcılar farklı yaşam tarzı paternleri bildirebilir), ama doğrudan etiket sızıntısı yoktur.

**S30. Neden derin öğrenme denemediniz?**
Bu boyut ve yapıdaki tablosal veride, gradyan-artırmalı ağaçlar yayınlanmış neredeyse tüm kıyaslamalarda derin modelleri geçer veya eşitler (Grinsztajn vd., 2022). Bir sinir ağı eklemek, beklenen bir doğruluk kazancı olmadan hesaplama ve ayarlama maliyetini artırırdı. Genişletme istenirse, tablosal bir Transformer (FT-Transformer, SAINT) doğal tabandır.

**S31. NHANES'teki prediyabet prevalansınız BRFSS'ten çok farklı — hangisi "doğru"?**
NHANES gerçeğe daha yakındır çünkü biyokimyasal kriter olan HbA1c'yi kullanır. BRFSS, insanların kendi durumları hakkında **bildiklerini** yansıtır — ki bu büyük ölçüde sağlık hizmetine erişimle şekillenir. İkisi arasındaki fark başlı başına bir bulgudur: **prediyabetin çoğu tanı konmamıştır**, ki bu da bir tarama aracının kapatmayı hedeflediği boşluktur.

**S32. Bu projenin tek en önemli katkısı nedir?**
İki tamamlayıcı diyabet veri setinde üç model ailesinin temiz, sızıntısız, katmanlı bir karşılaştırması; (a) gerçek bir tarama aracının başarabileceği (Ana, sızıntısız) ile (b) önceki tanıyı bilmenin ne katacağı (Extended) arasında açık bir ayrımla. İki veri setinin aynı baskın tahmincilerde yakınsaması, artı güven aralıkları altında ayakta kalan pandemi öncesi/sonrası zamansal holdout, ampirik başlıktır.
