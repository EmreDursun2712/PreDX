<a id="top"></a>
# k-Fold Cross-Validation + Probability Calibration

🌐 **English** · [Türkçe ↓](#turkce)

**Added:** 2026-06-07 · **Code:** `src/eval/calibration_cv.py`

This module applies two methodological improvements together: honest cross-validated evaluation and probability calibration. Two critical points were handled with particular care.

## Design

**(1) Imputation inside the pipeline — not outside the fold.** Evaluation is performed on the **raw (un-imputed)** data, not the globally imputed CSVs (`nhanes_2017_2018_raw_clean.csv` and the regenerated `nhanes_all_cycles_main_RAW.csv`, which contain real missingness such as triglycerides 53–58% and alcohol 45–49%). The median/mode imputer is a step of the pipeline, so in each fold it is fit only on that fold's training part. This eliminates leakage caused by out-of-fold (global) imputation.

**(2) Calibration via `CalibratedClassifierCV(cv=5)` — not `cv='prefit'`.** The base model and the calibrator are not fit on the same data; an inner 5-fold split is used (the base model is trained on 4 folds, the calibrator is fit on the held-out fold, repeated in a loop). The calibration method is isotonic.

**Evaluation scheme — nested CV.** An outer `StratifiedKFold(5)` produces honest, cross-validated out-of-fold predictions. On each outer-training part, both an uncalibrated pipeline and `CalibratedClassifierCV(pipeline, cv=5)` are fit separately and used to predict on the outer-test part. No data is used for both fitting and its own evaluation.

Models: NHANES J and NHANES multi-cycle, binary target (Normal vs At-Risk), layer L3 (leakage-free). LightGBM and Logistic Regression.

## Results

| Model | n | Brier (before → after) | ECE (before → after) | AUROC (before → after) |
|---|---|---|---|---|
| NHANES-J · LightGBM | 6,045 | 0.174 → **0.167** | 0.068 → **0.011** | 0.820 → 0.823 |
| NHANES-J · LogReg | 6,045 | 0.167 → **0.162** | 0.069 → **0.010** | 0.834 → 0.833 |
| NHANES-MC · LightGBM | 55,416 | 0.164 → **0.152** | 0.093 → **0.0045** | 0.838 → 0.840 |

Three findings:

**Calibration worked, and clearly so.** Expected Calibration Error (ECE) dropped ~6–20× in every model; the Brier score improved. The reliability diagrams (figures) show this visually: before calibration (red) the curve sits **below** the diagonal — the model systematically **overstates** risk; this is a direct consequence of training with `class_weight='balanced'`. After calibration (green) the curve sits almost exactly on the diagonal.

**Discrimination (AUROC) was preserved.** Because calibration is a monotonic transform, ranking power barely changed (±0.003). That is, calibration fixed the reliability of the probabilities without harming the model's ability to discriminate — exactly the desired behavior.

**Cross-validation confirmed the single-split results.** The AUROCs obtained with 5-fold CV (NHANES-J ~0.82, multi-cycle ~0.84) agree with the values previously reported with a single 80/20 split; so the earlier results did not come from a lucky split.

## Practical meaning

In the previous version the app presented probabilities as "relative scores" (not absolute probability) because of `class_weight='balanced'`. This calibration brings those scores close to true probabilities: when a calibrated model says "30%", roughly 30% of people in that group really are at risk. If desired, the calibrated model can be integrated into the app to make the percentages directly interpretable.

## Outputs

- `outputs/calibration_metrics.csv` — Brier / ECE / AUROC, before and after calibration
- `outputs/figures/calibration_{nj_lgbm,nj_logreg,mc_lgbm}.png` — reliability diagram + probability histogram
- `outputs/_calib_oof_*.csv` — collected out-of-fold predictions (reproducibility)
- Code: `src/eval/calibration_cv.py` (resumable; nested CV + calibration)

<br>

---
---

<a id="turkce"></a>
# 🇹🇷 Türkçe

🌐 [English ↑](#top)

# k-Fold Çapraz Doğrulama + Olasılık Kalibrasyonu

**Eklendi:** 2026-06-07 · **Kod:** `src/eval/calibration_cv.py`

Bu modül iki metodolojik iyileştirmeyi birlikte uygular: dürüst çapraz-doğrulanmış değerlendirme ve olasılık kalibrasyonu. İki kritik nokta özellikle dikkate alınmıştır.

## Tasarım

**(1) Imputation pipeline içinde — fold dışında değil.** Değerlendirme, global olarak impute edilmiş CSV'lerle değil, **ham (impute edilmemiş)** verilerle yapılır (`nhanes_2017_2018_raw_clean.csv` ve yeniden üretilen `nhanes_all_cycles_main_RAW.csv`; bunlarda triglycerides %53–58, alkol %45–49 gibi gerçek eksiklik vardır). Median/mode imputer pipeline'ın bir adımıdır; dolayısıyla her fold'da yalnızca o fold'un eğitim kısmına fit edilir. Böylece fold-dışı imputation kaynaklı sızıntı ortadan kalkar.

**(2) Kalibrasyon `CalibratedClassifierCV(cv=5)` ile — `cv='prefit'` değil.** Taban model ile kalibratör aynı veri üzerinde fit edilmez; iç 5-fold ayrımı kullanılır (taban model 4 fold'da eğitilir, kalibratör dışarıda tutulan fold'da fit edilir, döngü ile tekrarlanır). Kalibrasyon yöntemi isotonic.

**Değerlendirme şeması — iç içe (nested) CV.** Dış `StratifiedKFold(5)` dürüst, çapraz-doğrulanmış out-of-fold tahminler üretir. Her dış-eğitim parçasında hem kalibrasyonsuz pipeline hem de `CalibratedClassifierCV(pipeline, cv=5)` ayrı ayrı fit edilip dış-test parçasında tahmin yapılır. Hiçbir veri hem fit hem de kendi değerlendirmesi için kullanılmaz.

Modeller: NHANES J ve NHANES çok-döngü, binary hedef (Normal vs Riskli), L3 katmanı (sızıntı-free). LightGBM ve Lojistik Regresyon.

## Sonuçlar

| Model | n | Brier (öncesi → sonrası) | ECE (öncesi → sonrası) | AUROC (öncesi → sonrası) |
|---|---|---|---|---|
| NHANES-J · LightGBM | 6.045 | 0.174 → **0.167** | 0.068 → **0.011** | 0.820 → 0.823 |
| NHANES-J · LogReg | 6.045 | 0.167 → **0.162** | 0.069 → **0.010** | 0.834 → 0.833 |
| NHANES-MC · LightGBM | 55.416 | 0.164 → **0.152** | 0.093 → **0.0045** | 0.838 → 0.840 |

Üç bulgu:

**Kalibrasyon çalıştı, üstelik belirgin.** Beklenen kalibrasyon hatası (ECE) her modelde ~6–20 kat düştü; Brier skoru iyileşti. Reliability diagramları (figürler) bunu görsel olarak gösteriyor: kalibrasyon öncesi (kırmızı) eğri köşegenin **altında** kalıyor — model riski sistematik olarak **abartıyor**; bu, `class_weight='balanced'` ile eğitmenin doğrudan sonucudur. Kalibrasyon sonrası (yeşil) eğri köşegene neredeyse tam oturuyor.

**Ayrıştırma (AUROC) korundu.** Kalibrasyon monoton bir dönüşüm olduğu için sıralama gücü neredeyse hiç değişmedi (±0.003). Yani kalibrasyon, modelin ayırt etme yeteneğini bozmadan olasılıkların güvenilirliğini düzeltti — tam istenen davranış.

**Çapraz doğrulama, tek-split sonuçlarını doğruladı.** 5-fold CV ile elde edilen AUROC'lar (NHANES-J ~0.82, çok-döngü ~0.84) daha önce tek 80/20 split ile raporlanan değerlerle uyumlu; yani önceki sonuçlar şanslı bir bölünmeden gelmiyor.

## Pratik anlamı

Önceki sürümde uygulama, `class_weight='balanced'` nedeniyle olasılıkları "göreli skor" olarak sunuyordu (mutlak olasılık değil). Bu kalibrasyon, o skorları gerçek olasılıklara yaklaştırır: kalibre edilmiş bir model "%30" dediğinde, o gruptaki kişilerin gerçekten ~%30'u riskli demektir. İstenirse kalibre edilmiş model uygulamaya entegre edilip yüzdeler doğrudan yorumlanabilir hale getirilebilir.

## Çıktılar

- `outputs/calibration_metrics.csv` — Brier / ECE / AUROC, kalibrasyon öncesi ve sonrası
- `outputs/figures/calibration_{nj_lgbm,nj_logreg,mc_lgbm}.png` — reliability diagram + olasılık histogramı
- `outputs/_calib_oof_*.csv` — toplanan out-of-fold tahminleri (tekrar üretilebilirlik)
- Kod: `src/eval/calibration_cv.py` (devam-edebilir; iç içe CV + kalibrasyon)
