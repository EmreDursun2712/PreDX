<a id="top"></a>
# Early Diabetes Risk Assessment — Project Deep-Dive, Strengths and Weaknesses

🌐 **English** · [Türkçe ↓](#turkce)

This document explains the project from start to finish, summarizes the results with real numbers, and honestly assesses the project's strengths and weaknesses. It can be read standalone: it tells you what the project is, what it does, and how good it is, without looking at the code or any other file.

---

## 1. Problem and idea

The goal is to predict a person's diabetes risk early, using **only demographic, anthropometric and lifestyle information — without a blood test (HbA1c / fasting glucose)**. The logic: an HbA1c test confirms the diagnosis but is not applied routinely to everyone; if we can predict well "who should be tested" from cheap, accessible information, this becomes a practical **screening** tool.

That is why the model's core rule is: **measurements that define the diagnosis are never used as inputs.** This is what turns the model from a questionnaire asking "do you have diabetes?" into a system that predicts "is your diabetes risk high?" from indirect cues.

---

## 2. Data sources

The project uses **two independent, complementary US public-health datasets**. They are not merged; they are processed with separate pipelines and their results compared (convergent validity).

**BRFSS (Behavioral Risk Factor Surveillance System), 2020–2023 — breadth source.**
Telephone survey; self-report data. Four years combined: **1,700,965 people.**
Class distribution: Normal 1,430,834 · Diabetes 230,654 · Prediabetes 39,477. Prediabetes is only ~2% — this imbalance lowers 3-class performance and explains why the project's headline is the **binary (Normal vs At-Risk)** formulation.

**NHANES (National Health and Nutrition Examination Survey) — depth source.**
Examination + laboratory data; the target is derived from the real **HbA1c** measurement (ADA thresholds: <5.7% Normal, 5.7–6.4% Prediabetes, ≥6.5% Diabetes).
- **Single cycle (J, 2017–2018):** **6,045** used out of a raw 9,254 rows. (The excluded 3,209 rows ≈ 35%: either age < 12 or no HbA1c measurement — rows where the target cannot be defined.)
- **Multi-cycle (D 2005-06 → L 2021-23, 8 cycles):** **55,416** rows total. Instead of cycle J, CDC's post-COVID-disruption combined file **P (Pre-Pandemic, 2017–March 2020)** was used (9,737 rows) — it is a superset of J and creates no overlap.

**Train/test actually used in each model (80/20 stratified split):**

| Dataset | Train | Test |
|---|---|---|
| BRFSS | ~1,360,772 | ~340,193 |
| NHANES J | 4,836 | 1,209 |
| NHANES multi-cycle | 44,332 | 11,083 |

---

## 3. Data preparation and missing values

All "refused / don't know" codes (7, 9, 77, 99) were converted to NaN; gestational diabetes (BRFSS DIABETE4=2) was excluded. In the multi-cycle run, variable names were harmonized (e.g. race RIDRETH1↔RIDRETH3, sleep SLD010H↔SLD012, blood pressure old manual **BPX** ↔ new oscillometric **BPXO** — a post-2017 device change).

**Imputation:** numeric variables filled with the **median**, categorical with the **mode**. This was applied both in the data-preparation stage and in the model pipeline (`SimpleImputer median/most_frequent`) — a double safeguard. **The target was never imputed**; if missing, the row was dropped.

Highest missingness among the columns entering the model: triglycerides 53%, alcohol 45%, family history 18%, comorbidities and education ~17%. Three very-missing variables (diabetes_pills 75%, LDL 54%, fasting glucose 52%) were not taken into the model anyway, being either leakage or non-features.

---

## 4. Methodology — the design backbone

Four design decisions separate this from an ordinary "single model, single score" study:

**(a) Leakage guard.** These variables are never used in the main model: HbA1c (LBXGH), fasting glucose (LBXGLU) and diabetes-questionnaire items (DIQ010/050/070/160/170 — "did a doctor say diabetes", "are you taking insulin", etc.). They are used only in the **L4 "diagnosis-aware" upper-bound comparison model**; that model is not a screening tool but the answer to "how good could a model with labs at most be?"

**(b) Layered (incremental) features.** Information is added block by block, so each block's marginal contribution is visible — a clean ablation story:
- **L1** = demographics (age, sex, race)
- **L2** = + body measures (BMI, waist)
- **L3** = + lifestyle (smoking, alcohol, activity, sleep, education, income, family history, comorbidities)
- **L4** = + clinical (blood pressure, cholesterol, triglycerides)

**(c) Two target formulations.** Both 3-class (Normal/Prediabetes/Diabetes) and binary (Normal vs At-Risk). Binary is the headline metric because it represents the decision a screening tool actually makes and is less affected by class imbalance.

**(d) Three model families.** Logistic Regression, Random Forest, LightGBM. SEED=42, `class_weight='balanced'`, a single 80/20 stratified split, fixed hyperparameters.

---

## 5. Results

**Binary AUROC (discriminating the At-Risk class), best model per layer, with 95% confidence interval:**

| Dataset | L1 | L2 | L3 |
|---|---|---|---|
| BRFSS | 0.700 [0.698, 0.702] | 0.760 | **0.805 [0.804, 0.807]** |
| NHANES J | 0.790 | 0.824 | **0.841 [0.819, 0.863]** |
| NHANES multi-cycle | 0.793 | 0.821 | **0.835 [0.826, 0.843]** |

Interpretation: 0.5 is a coin flip, 1.0 is perfect. Achieving **0.80–0.84 without a blood test** is a respectable result, above the established non-invasive screening tools in the literature (FINDRISC, ADA risk test ~0.70–0.78). Performance rises monotonically at every layer; the biggest jump comes from **BMI/waist at L2**.

**3-class macro AUROC:** BRFSS L3 0.756 · NHANES J 0.784 · multi-cycle 0.811. More data (multi-cycle) brought tree models to the fore and raised 3-class performance.

**L4 diagnosis-aware ceiling:** 3-class macro AUROC ~0.857 in NHANES J, ~0.863 in multi-cycle. The gap between this ceiling and L3 is real (the confidence intervals do not overlap) — that is, adding lab/diagnosis information yields a measurable gain, but the leakage-free model already captures most of that ceiling.

**Strongest finding — temporal generalization.** A model trained on pre-pandemic cycles (D–P, 2005–March 2020) and tested on the newest post-pandemic cycle (L, 2021–2023) gives **0.819–0.820 [0.811, 0.829]** binary AUROC. Compared with the 0.835 [0.826, 0.843] on a random split, the **confidence intervals overlap** — so the ~0.015 pre/post-pandemic drop is statistically within noise. The clinical risk structure is stable despite the pandemic and the passing years; the model is usable in 2026. This is the defense's most solid argument.

**Statistical robustness.** A 95% confidence interval was added to all 90 models via bootstrap (resampling) (152 rows). Interval width depends on test-set size: BRFSS ±0.002 (340K test), multi-cycle ±0.008, NHANES J ±0.022 (only 1,209 test). This numerically shows why multi-cycle, rather than single cycle, is the more reliable depth source.

---

## 6. Application (Streamlit web interface)

The project goes beyond a notebook and offers a **working prediction tool**. The user enters their own information; the trained models show the prediction. Highlights:
- **Clean 4 layers** (L1–L4); if no clinical data is entered, L4 is not computed and stays inactive as "no clinical data".
- The final class (Normal/Prediabetes/Diabetes) is shown prominently; the probability distribution and technical table are secondary.
- **ADA clinical reference:** if HbA1c/glucose is entered — these do not enter the model (leakage) — the direct clinical class per thresholds is shown in a separate box.
- Income is mapped **relative to the minimum wage** instead of absolute currency (the scale closest to the NHANES poverty ratio); BMI is auto-computed; alcohol is asked in two steps.

Important caveat: because the models are trained with `class_weight='balanced'`, the displayed percentage is a **relative risk score, not a calibrated absolute probability** (in the base version). In the interface the band (Low/Moderate/High) is foregrounded and the "not a diagnosis" warning is everywhere. (Note: calibrated models were subsequently added — see `calibration_cv.md`.)

---

## 7. Strengths

**Methodological discipline.** The leakage guard is rigorous and consistent with the project's goal (lab-free early screening). The project puts at its center a point most student projects miss.

**Layered ablation.** The monotonic L1→L4 rise transparently shows which information block adds what; that both datasets give the same pattern is convergent validity.

**Two complementary datasets.** BRFSS's scale (1.7M) together with NHANES's lab-diagnosis precision; both yield mutually corroborating results.

**Temporal generalization test.** A pre→post-pandemic holdout, moreover with a confidence interval, is a real distribution-shift test and shows the model learned structure, not memorization.

**Statistical rigor.** Bootstrap confidence intervals make the bare point estimates defensible; they answer "is the 0.805 vs 0.835 difference meaningful?"

**Complete delivery chain.** Code, codebooks, several reports (methodology, results summary, a 32-question jury defense), a Colab notebook, and a working web app. Reproducible (fixed seed, public data).

**Result quality.** 0.80–0.84 AUROC without labs, above established tools.

---

## 8. Weaknesses and limitations

**No cross-validation in the base run.** A single 80/20 split, fixed hyperparameters. The confidence intervals measure only **test-set** uncertainty; they do not measure variability from the training split or hyperparameter choice. The single highest-return improvement is **k-fold CV + hyperparameter search**. (A 5-fold CV with calibration was subsequently added — see `calibration_cv.md`.)

**Simple imputation.** Filling high-missingness columns (triglycerides 53%, alcohol 45%) with median/mode reduces the real variability in those columns and weakens the signal. **Multivariate imputation (MICE / IterativeImputer)** would be more robust.

**Survey weights not used.** BRFSS (_LLCPWT) and NHANES (WTMEC2YR) sampling weights were not included in the model; therefore the predictions are **not population-representative**. Correct use requires appropriate stratification.

**Calibration (in the base version).** `class_weight='balanced'` shifts probabilities relative to the true prevalence; the outputs are relative scores, not absolute probabilities. Clinical use requires Platt/isotonic calibration. (This was subsequently added — see `calibration_cv.md`.)

**Prediabetes weak in 3-class.** Especially in BRFSS, since prediabetes is ~2%, this class cannot be captured strongly (3-class balanced accuracy ~0.50–0.58). This is a consequence of the data distribution more than a model flaw, but it is a limitation.

**Subgroup equity audit.** Calibration and performance differences across race/sex/income subgroups — an important fairness gap in health models — are audited in `subgroup_equity.md`.

**No external validation and domain shift.** The models were trained on US data. The app maps a Turkish user's inputs (race, income) approximately to the US encoding; the direction is right, but this is a real distribution-shift caveat. No external validation on non-US data was done.

---

## 9. Overall assessment and next steps

At the scale of an undergraduate/master's thesis this is **strong, defensible work** — clearly above the typical "single data, single model, single AUROC" project. The methodology is thought-through (leakage discipline, layered ablation, temporal generalization, confidence intervals), the deliverables are complete, and the limitations are listed honestly without being hidden. For a jury, this maturity is as valuable as the results themselves.

It is not a publishable clinical tool — that would require CV, calibration, survey weights, external validation and an equity audit; but the project does not claim to be, and explicitly leaves all of these as future work.

**Priority order to take it to the next level:** (1) k-fold cross-validation + hyperparameter search, (2) probability calibration (Platt/isotonic), (3) MICE imputation, (4) subgroup equity audit, (5) survey-weighted evaluation, (6) if possible, external validation on non-US data.

---

*This document is based on the numbers in the project's actual output files. The "screening estimate, not a medical diagnosis" warning applies to all use.*

<br>

---
---

<a id="turkce"></a>
# 🇹🇷 Türkçe

🌐 [English ↑](#top)

# Erken Diyabet Risk Değerlendirmesi — Proje Derin İnceleme, Güçlü ve Zayıf Yanlar

Bu belge projeyi baştan sona açıklar, sonuçları gerçek sayılarla özetler ve projenin güçlü ile zayıf yanlarını dürüstçe değerlendirir. Tek başına okunabilir: kod veya başka dosyaya bakmadan projenin ne olduğunu, ne yaptığını ve ne kadar iyi olduğunu anlatır.

---

## 1. Problem ve fikir

Amaç, bir kişinin **kan testi (HbA1c / açlık glikozu) yapılmadan**, yalnızca demografik, antropometrik ve yaşam tarzı bilgileriyle diyabet riskini erkenden tahmin etmektir. Mantık şudur: HbA1c testi tanıyı kesinleştirir ama herkese rutin uygulanmaz; eğer ucuz, erişilebilir bilgilerle "kimin test edilmesi gerektiğini" iyi tahmin edebilirsek, bu pratik bir **tarama** aracı olur.

Bu yüzden modelin temel kuralı: **tanıyı tanımlayan ölçümler asla girdi olarak kullanılmaz.** Modeli "diyabetin var mı?" diye soran bir ankete değil, "diyabet riskin yüksek mi?" diye dolaylı ipuçlarından tahmin yapan bir sisteme dönüştüren şey budur.

---

## 2. Veri kaynakları

Proje, birbirini tamamlayan **iki bağımsız ABD halk sağlığı veri seti** kullanır. Bunlar birleştirilmez; ayrı pipeline'larla işlenip sonuçları karşılaştırılır (yakınsak doğrulama / convergent validity).

**BRFSS (Behavioral Risk Factor Surveillance System), 2020–2023 — genişlik kaynağı.**
Telefon anketi; kendi-beyan verisi. Dört yıl birleştirilmiş: **1.700.965 kişi.**
Sınıf dağılımı: Normal 1.430.834 · Diyabet 230.654 · Prediyabet 39.477. Prediyabet yalnızca ~%2 — bu dengesizlik 3-sınıflı performansı düşürür ve projenin neden **binary (Normal vs Riskli)** formülasyonu başlık aldığını açıklar.

**NHANES (National Health and Nutrition Examination Survey) — derinlik kaynağı.**
Muayene + laboratuvar verisi; hedef gerçek **HbA1c** ölçümünden türetilir (ADA eşikleri: <%5.7 Normal, %5.7–6.4 Prediyabet, ≥%6.5 Diyabet).
- **Tek döngü (J, 2017–2018):** ham 9.254 satırdan **6.045** kullanıldı. (Dışlanan 3.209 satır ≈ %35: ya yaş < 12 ya da HbA1c ölçümü yok — hedef tanımlanamayan satırlar.)
- **Çok döngü (D 2005-06 → L 2021-23, 8 döngü):** toplam **55.416** satır. Döngü J yerine, CDC'nin COVID kesintisinden sonra yayınladığı **P (Pre-Pandemic, 2017–Mart 2020)** birleşik dosyası kullanıldı (9.737 satır) — J'nin üst kümesidir, çakışma yaratmaz.

**Her modelde fiilen kullanılan eğitim/test (80/20 stratifiye bölme):**

| Veri seti | Eğitim | Test |
|---|---|---|
| BRFSS | ~1.360.772 | ~340.193 |
| NHANES J | 4.836 | 1.209 |
| NHANES çok-döngü | 44.332 | 11.083 |

---

## 3. Veri hazırlama ve eksik değerler

Tüm "refused / don't know" kodları (7, 9, 77, 99) NaN'a çevrildi; gebelik diyabeti (BRFSS DIABETE4=2) dışlandı. Çok döngüde değişken isimleri harmonize edildi (ör. ırk RIDRETH1↔RIDRETH3, uyku SLD010H↔SLD012, kan basıncı eski manuel **BPX** ↔ yeni osilometrik **BPXO** — 2017 sonrası cihaz değişikliği).

**Eksik değer doldurma (imputation):** sayısal değişkenler **medyan**, kategorik değişkenler **mod** ile dolduruldu. Bu hem veri hazırlama aşamasında hem de model pipeline'ında (`SimpleImputer median/most_frequent`) uygulandı — çift güvence. **Hedef asla impute edilmedi**; eksikse satır atıldı.

Modele giren kolonlarda en yüksek eksiklik: triglycerides %53, alkol %45, aile öyküsü %18, komorbiditeler ve eğitim ~%17. Çok eksik üç değişken (diabetes_pills %75, LDL %54, açlık glukoz %52) zaten ya sızıntı ya da özellik olmadığı için modele alınmadı.

---

## 4. Metodoloji — projenin tasarım omurgası

Projeyi sıradan bir "tek model, tek skor" çalışmasından ayıran dört tasarım kararı:

**(a) Sızıntı koruması (leakage guard).** Şu değişkenler ana modelde asla kullanılmaz: HbA1c (LBXGH), açlık glukozu (LBXGLU) ve diyabet anketi soruları (DIQ010/050/070/160/170 — "doktor diyabet dedi mi", "insülin alıyor musun" vb.). Bunlar yalnızca **L4 "tanı-farkında" üst-sınır kıyas modelinde** kullanılır; o model bir tarama aracı değil, "lab'lı bir model en fazla ne kadar iyi olurdu" sorusunun cevabıdır.

**(b) Katmanlı (incremental) özellikler.** Bilgi blok blok eklenir, böylece her bloğun marjinal katkısı görünür olur — temiz bir ablation hikayesi:
- **L1** = demografik (yaş, cinsiyet, ırk)
- **L2** = + vücut ölçüleri (BMI, bel)
- **L3** = + yaşam tarzı (sigara, alkol, aktivite, uyku, eğitim, gelir, aile öyküsü, komorbiditeler)
- **L4** = + klinik (tansiyon, kolesterol, trigliserid)

**(c) İki hedef formülasyonu.** Hem 3-sınıf (Normal/Prediyabet/Diyabet) hem binary (Normal vs Riskli). Binary, bir tarama aracının fiilen verdiği kararı temsil ettiği ve sınıf dengesizliğinden daha az etkilendiği için başlık metriktir.

**(d) Üç model ailesi.** Lojistik Regresyon, Random Forest, LightGBM. SEED=42, `class_weight='balanced'`, tek 80/20 stratifiye bölme, sabit hiperparametreler.

---

## 5. Sonuçlar

**Binary AUROC (Riskli sınıfını ayırt etme), katman katman en iyi model, %95 güven aralığıyla:**

| Veri seti | L1 | L2 | L3 |
|---|---|---|---|
| BRFSS | 0.700 [0.698, 0.702] | 0.760 | **0.805 [0.804, 0.807]** |
| NHANES J | 0.790 | 0.824 | **0.841 [0.819, 0.863]** |
| NHANES çok-döngü | 0.793 | 0.821 | **0.835 [0.826, 0.843]** |

Yorum: 0.5 yazı-tura, 1.0 kusursuz. Kan testi olmadan **0.80–0.84** elde etmek, literatürdeki yerleşik non-invaziv tarama araçlarının (FINDRISC, ADA risk testi ~0.70–0.78) üzerinde, saygın bir sonuçtur. Her katmanda performans monoton artar; en büyük sıçramayı **L2'de BMI/bel** verir.

**3-sınıf macro AUROC:** BRFSS L3 0.756 · NHANES J 0.784 · çok-döngü 0.811. Daha çok veri (çok-döngü), ağaç modellerini öne çıkarıp 3-sınıf performansını yükseltti.

**L4 tanı-farkında tavan:** 3-sınıf macro AUROC NHANES J'de ~0.857, çok-döngüde ~0.863. Bu tavan ile L3 arasındaki fark gerçektir (güven aralıkları örtüşmez) — yani lab/tanı bilgisi eklemek ölçülebilir bir kazanç sağlar, ama sızıntı-free model bu tavanın büyük kısmını zaten yakalar.

**En güçlü bulgu — zamansal genelleme.** Pandemi öncesi döngülerde (D–P, 2005–Mart 2020) eğitilip pandemi sonrası en yeni döngüde (L, 2021–2023) test edilen model **0.819–0.820 [0.811, 0.829]** binary AUROC verir. Rastgele bölmedeki 0.835 [0.826, 0.843] ile karşılaştırıldığında **güven aralıkları örtüşür** — yani pandemi öncesi/sonrası ~0.015'lik düşüş istatistiksel olarak gürültü içindedir. Klinik risk yapısı pandemiye ve geçen yıllara rağmen kararlıdır; model 2026'da kullanılabilir. Bu, savunmanın en sağlam argümanıdır.

**İstatistiksel sağlamlık.** 90 modelin tamamına bootstrap (yeniden örnekleme) ile %95 güven aralığı eklendi (152 satır). Aralık genişliği test seti büyüklüğüne bağlıdır: BRFSS ±0.002 (340K test), çok-döngü ±0.008, NHANES J ±0.022 (yalnızca 1.209 test). Bu, derinlik kaynağı olarak tek döngü yerine çok-döngünün neden daha güvenilir olduğunu sayısal olarak gösterir.

---

## 6. Uygulama (Streamlit web arayüzü)

Proje bir not defterinin ötesine geçip **çalışan bir tahmin aracı** sunar. Kullanıcı kendi bilgilerini girer; eğitilmiş modeller tahminini gösterir. Öne çıkanlar:
- **Temiz 4 katman** (L1–L4); klinik veri girilmezse L4 hesaplanmaz, "klinik veri yok" diye pasif kalır.
- Nihai sınıf (Normal/Prediyabet/Diyabet) baskın şekilde gösterilir; olasılık dağılımı ve teknik tablo ikincil.
- **ADA klinik referansı:** HbA1c/glukoz girilirse — bunlar modele girmez (sızıntı) — eşiklere göre doğrudan klinik sınıf ayrı bir kutuda gösterilir.
- Gelir, mutlak TL yerine **asgari ücrete göreli** (NHANES yoksulluk-oranına en yakın ölçek) eşlendi; BMI otomatik hesaplanır; alkol iki aşamalı sorulur.

Önemli uyarı: modeller `class_weight='balanced'` ile eğitildiği için gösterilen yüzde **kalibre mutlak olasılık değil, göreli risk skorudur** (temel sürümde). Arayüzde bant (Düşük/Orta/Yüksek) ön plandadır ve "teşhis değildir" uyarısı her yerde bulunur. (Not: kalibre modeller sonradan eklendi — bkz. `calibration_cv.md`.)

---

## 7. Güçlü yanlar

**Metodolojik disiplin.** Sızıntı koruması titizdir ve projenin amacıyla (lab'sız erken tarama) tutarlıdır. Çoğu öğrenci projesinde gözden kaçan bu noktayı proje merkeze koyar.

**Katmanlı ablation.** L1→L4 monoton artış, hangi bilgi bloğunun ne kattığını şeffaf gösterir; iki veri setinde aynı paterni vermesi yakınsak doğrulamadır.

**İki tamamlayıcı veri seti.** BRFSS'in ölçeği (1.7M) ile NHANES'in lab-tanı kesinliği bir arada; ikisi de birbirini doğrular yönde sonuç verir.

**Zamansal genelleme testi.** Pandemi öncesi→sonrası holdout, üstelik güven aralığıyla, gerçek bir dağılım-kayması (distribution shift) testidir ve modelin ezber değil yapı öğrendiğini gösterir.

**İstatistiksel titizlik.** Bootstrap güven aralıkları, çıplak nokta tahminlerini savunulabilir kılar; "0.805 ile 0.835 farkı anlamlı mı?" sorusuna cevap verir.

**Tam teslimat zinciri.** Kod, codebook'lar, üç rapor (metodoloji, sonuç özeti, 32 soruluk jüri savunması), Colab not defteri ve çalışan bir web uygulaması. Tekrarlanabilir (sabit seed, kamuya açık veri).

**Sonuç kalitesi.** Lab'sız 0.80–0.84 AUROC, yerleşik araçların üstünde.

---

## 8. Zayıf yanlar ve sınırlamalar

**Çapraz doğrulama yok (temel çalışmada).** Tek 80/20 bölme, sabit hiperparametreler. Güven aralıkları yalnızca **test seti** belirsizliğini ölçer; eğitim bölmesi veya hiperparametre seçiminden gelen değişkenliği ölçmez. En yüksek getirili tek iyileştirme **k-fold CV + hiperparametre araması**dır. (Kalibrasyonlu 5-fold CV sonradan eklendi — bkz. `calibration_cv.md`.)

**Basit imputation.** Yüksek-eksiklikli kolonlarda (triglycerides %53, alkol %45) medyan/mod ile doldurmak o sütunlardaki gerçek değişkenliği azaltır ve sinyali zayıflatır. **Çok-değişkenli imputation (MICE / IterativeImputer)** daha sağlam olurdu.

**Survey weight'ler kullanılmadı.** BRFSS (_LLCPWT) ve NHANES (WTMEC2YR) örnekleme ağırlıkları modele dahil edilmedi; bu yüzden tahminler **nüfus-temsili değildir**. Doğru kullanımı uygun stratifikasyon gerektirir.

**Kalibrasyon (temel sürümde).** `class_weight='balanced'` olasılıkları gerçek prevalansa göre kaydırır; çıktılar göreli skordur, mutlak olasılık değildir. Klinik kullanım için Platt/isotonic kalibrasyon gerekir. (Bu sonradan eklendi — bkz. `calibration_cv.md`.)

**3-sınıfta prediyabet zayıf.** Özellikle BRFSS'te prediyabet ~%2 olduğundan bu sınıf güçlü yakalanamıyor (3-sınıf balanced accuracy ~0.50–0.58). Bu bir model kusurundan çok veri dağılımının sonucudur, ama bir sınırlamadır.

**Alt-grup eşitlik denetimi.** Irk/cinsiyet/gelir alt gruplarında kalibrasyon ve performans farkları — sağlık modellerinde önemli bir adalet boşluğu — `subgroup_equity.md` içinde denetlenir.

**Dış doğrulama yok ve domain-shift.** Modeller ABD verisiyle eğitildi. Uygulama Türk kullanıcının girdilerini (ırk, gelir) ABD kodlamasına yaklaşık olarak eşler; yönü doğru olsa da bu gerçek bir dağılım-kayması uyarısıdır. ABD-dışı veriyle dış doğrulama yapılmadı.

---

## 9. Genel değerlendirme ve sonraki adımlar

Lisans/yüksek lisans tezi ölçeğinde bu **güçlü, savunulabilir bir iştir** — tipik "tek veri, tek model, tek AUROC" projesinin belirgin üstünde. Metodoloji düşünülmüş (sızıntı disiplini, katmanlı ablation, zamansal genelleme, güven aralıkları), teslimatlar tamdır ve sınırlamalar gizlenmeden dürüstçe listelenmiştir. Bir jüri için bu olgunluk, sonuçların kendisi kadar değerlidir.

Yayınlanabilir bir klinik araç değildir — bunun için CV, kalibrasyon, survey weight'ler, dış doğrulama ve eşitlik denetimi gerekir; ama proje bunu iddia da etmez, hepsini açıkça gelecek iş olarak bırakır.

**Bir üst seviyeye taşıyacak öncelik sırası:** (1) k-fold çapraz doğrulama + hiperparametre araması, (2) olasılık kalibrasyonu (Platt/isotonic), (3) MICE imputation, (4) alt-grup eşitlik denetimi, (5) survey-weighted değerlendirme, (6) mümkünse ABD-dışı dış doğrulama.

---

*Bu belge projenin gerçek çıktı dosyalarındaki sayılara dayanır. "Tarama tahminidir, tıbbi teşhis değildir" uyarısı tüm kullanım için geçerlidir.*
