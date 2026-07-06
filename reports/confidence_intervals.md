<a id="top"></a>
# Confidence Intervals — Bootstrap 95% CIs for the Layered Models

🌐 **English** · [Türkçe ↓](#turkce)

**Added:** 2026-06-06 · **Method:** non-parametric percentile bootstrap of the held-out test set · **Resamples (B):** 1000 for n ≤ 2,000, then adaptively reduced (400 / 300 / 200 / 100) as the test set grows, because larger test sets already pin the metric down tightly · **Seed:** 42

This document puts a 95% confidence interval around every headline number in `results_summary.md`. The point estimates here reproduce the originally reported values exactly for the saved LightGBM models (loaded, not refit) and to within ~0.01 for the refit Logistic Regression / Random Forest models (small numerical differences from the scikit-learn version used at first training). All intervals bracket their point estimate, and no point falls outside its CI.

## What the interval means (and does not)

The CI is obtained by resampling the **test set** with replacement and recomputing the metric, holding the fitted model fixed. It therefore quantifies how much each reported score would wobble under resampling of the evaluation data — the dominant source of uncertainty when a single 80/20 split is used. It does **not** capture variability from re-drawing the train split or from hyperparameter choice; those remain listed as separate planned extensions (k-fold CV, hyperparameter search). The interval should be read as "how precisely is this score measured on this test set," not "how would the whole pipeline vary end to end."

## Headline: binary AUROC (Normal vs At-Risk), best model per layer

| Dataset | L1 demographics | L2 +anthropometrics | L3 +lifestyle |
|---|---|---|---|
| BRFSS (n_test ≈ 340k) | 0.700 [0.698, 0.702] | 0.760 [0.758, 0.762] | **0.805 [0.804, 0.807]** |
| NHANES J (n_test ≈ 1.2k) | 0.790 [0.766, 0.814] | 0.824 [0.800, 0.847] | **0.841 [0.819, 0.863]** |
| NHANES MC (n_test ≈ 11k) | 0.793 [0.784, 0.801] | 0.821 [0.812, 0.828] | **0.835 [0.826, 0.843]** |

The interval width is governed almost entirely by test-set size: BRFSS intervals are ±0.001 (340k test rows), NHANES multi-cycle ±0.008, and NHANES J ±0.022 (only ~1,200 test rows). This is the key reason the multi-cycle dataset, not single-cycle NHANES J, is the more statistically reliable depth source.

## Temporal holdout — the central generalization claim

| Model | Binary AUROC (train pre-pandemic D–P → test post-pandemic L) |
|---|---|
| Logistic Regression | 0.818 [0.808, 0.827] |
| Random Forest | 0.819 [0.810, 0.828] |
| LightGBM | 0.820 [0.811, 0.829] |

Compared against the same model evaluated on a random split of the multi-cycle data (LightGBM L3, 0.835 [0.826, 0.843]), the temporal-holdout interval **overlaps** the random-split interval (0.829 vs 0.826). In other words, the ≈0.015 drop from training pre-pandemic and testing post-pandemic is **within statistical noise** — the model's discrimination is statistically indistinguishable before and after the pandemic disruption. With CIs attached, this is a stronger version of the deployability argument than the bare point estimate.

## Are the layer gains statistically distinguishable?

Reading off whether adjacent layers' CIs overlap:

- **BRFSS:** L1 → L2 → L3 gains are all clearly significant (no overlap), though with a 340k test set even tiny gaps separate cleanly.
- **NHANES multi-cycle:** L1 → L2 is significant (0.801 vs 0.812, no overlap); L2 → L3 overlaps slightly (0.828 vs 0.826), so the lifestyle block's marginal gain is suggestive but not individually significant.
- **NHANES J:** every adjacent pair overlaps — with only ~1,200 test rows the per-layer increments are not individually distinguishable on this dataset alone. The convergent direction across all three datasets, not single-cycle significance, is what carries the ablation story.

A defensible framing for the jury: *anthropometrics (BMI/waist) is the one block that separates significantly on its own across datasets; the lifestyle block adds a consistent but smaller increment that reaches significance only where the test set is large enough to resolve it.*

## 3-class macro AUROC and the diagnosis-aware ceiling

| Quantity | NHANES J | NHANES MC |
|---|---|---|
| L3 lifestyle, 3-class macro AUROC (LightGBM) | 0.767 [0.747, 0.789] | 0.807 [0.801, 0.814] |
| L4 diagnosis-aware ceiling, 3-class macro AUROC (Random Forest) | 0.857 [0.840, 0.874] | 0.863 [0.857, 0.869] |

The L4 "diagnosis-aware" upper bound sits well above its leakage-free L3 counterpart and the intervals do not overlap, confirming the ceiling is real rather than noise — while remaining, by design, only a benchmark and never a screening model (it uses the leakage-guarded variables `LBXGH`, `LBXGLU`, `DIQ*`).

## Files

- `outputs/bootstrap_ci_all.csv` — every CI (152 rows: dataset, tag, layer, model, metric, point, ci_lo, ci_hi, ci_width, n_boot)
- `outputs/brfss_layered_ci.csv`, `outputs/nhanes_layered_ci.csv`, `outputs/nhanes_multicycle_ci.csv`, `outputs/nhanes_multicycle_holdout_ci.csv` — per-dataset slices
- Code: `src/eval/bootstrap.py` (CI engine) and `src/eval/run_bootstrap_ci.py` (resumable runner mirroring the exact training splits, feature sets and leakage guards)

<br>

---
---

<a id="turkce"></a>
# 🇹🇷 Türkçe

🌐 [English ↑](#top)

# Güven Aralıkları — Katmanlı Modeller için Bootstrap %95 GA

**Eklendi:** 2026-06-06 · **Yöntem:** held-out test setinin parametrik olmayan yüzdelik bootstrap'ı · **Yeniden örnekleme (B):** n ≤ 2.000 için 1000, sonra test seti büyüdükçe uyarlamalı olarak azaltılır (400 / 300 / 200 / 100); çünkü büyük test setleri metriği zaten sıkıca sabitler · **Seed:** 42

Bu belge, `results_summary.md` içindeki her başlık sayının etrafına %95 güven aralığı koyar. Buradaki nokta tahminleri, kaydedilmiş LightGBM modelleri için (yeniden eğitilmeden, yüklenerek) orijinal raporlanan değerleri birebir; yeniden eğitilen Lojistik Regresyon / Random Forest modelleri için ise ~0.01 içinde yeniden üretir (ilk eğitimde kullanılan scikit-learn sürümünden kaynaklı küçük sayısal farklar). Tüm aralıklar kendi nokta tahminini kapsar ve hiçbir nokta kendi GA'sının dışına düşmez.

## Aralık ne anlama gelir (ve gelmez)

GA, **test setini** yerine koyarak yeniden örnekleyip metriği yeniden hesaplayarak, eğitilmiş modeli sabit tutarak elde edilir. Bu nedenle, tek bir 80/20 bölme kullanıldığında belirsizliğin baskın kaynağı olan değerlendirme verisinin yeniden örneklenmesi altında her raporlanan skorun ne kadar oynayacağını ölçer. Eğitim bölmesini yeniden çekmekten veya hiperparametre seçiminden gelen değişkenliği **yakalamaz**; bunlar ayrı planlı uzantılar olarak listelenir (k-fold CV, hiperparametre araması). Aralık, "bu skor bu test setinde ne kadar hassas ölçülüyor" olarak okunmalıdır, "tüm boru hattı uçtan uca nasıl değişirdi" olarak değil.

## Başlık: binary AUROC (Normal vs Riskli), katman başına en iyi model

| Veri seti | L1 demografik | L2 +antropometri | L3 +yaşam tarzı |
|---|---|---|---|
| BRFSS (n_test ≈ 340k) | 0.700 [0.698, 0.702] | 0.760 [0.758, 0.762] | **0.805 [0.804, 0.807]** |
| NHANES J (n_test ≈ 1.2k) | 0.790 [0.766, 0.814] | 0.824 [0.800, 0.847] | **0.841 [0.819, 0.863]** |
| NHANES MC (n_test ≈ 11k) | 0.793 [0.784, 0.801] | 0.821 [0.812, 0.828] | **0.835 [0.826, 0.843]** |

Aralık genişliği neredeyse tamamen test seti büyüklüğüne göre belirlenir: BRFSS aralıkları ±0.001 (340k test satırı), NHANES çok-döngü ±0.008 ve NHANES J ±0.022 (yalnızca ~1.200 test satırı). Bu, derinlik kaynağı olarak tek-döngü NHANES J yerine çok-döngü veri setinin neden istatistiksel olarak daha güvenilir olduğunun temel nedenidir.

## Zamansal holdout — merkezî genelleme iddiası

| Model | Binary AUROC (pandemi öncesi D–P'de eğit → pandemi sonrası L'de test) |
|---|---|
| Lojistik Regresyon | 0.818 [0.808, 0.827] |
| Random Forest | 0.819 [0.810, 0.828] |
| LightGBM | 0.820 [0.811, 0.829] |

Çok-döngü verisinin rastgele bölmesinde değerlendirilen aynı modelle (LightGBM L3, 0.835 [0.826, 0.843]) karşılaştırıldığında, zamansal-holdout aralığı rastgele-bölme aralığıyla **örtüşür** (0.829 vs 0.826). Başka deyişle, pandemi öncesi eğitip pandemi sonrası test etmekten kaynaklanan ≈0.015'lik düşüş **istatistiksel gürültü içindedir** — modelin ayrıştırması pandemi kesintisinden önce ve sonra istatistiksel olarak ayırt edilemez. GA'lar eklendiğinde bu, çıplak nokta tahminden daha güçlü bir dağıtılabilirlik argümanıdır.

## Katman kazanımları istatistiksel olarak ayırt edilebilir mi?

Komşu katmanların GA'larının örtüşüp örtüşmediğine bakıldığında:

- **BRFSS:** L1 → L2 → L3 kazanımlarının tümü açıkça anlamlı (örtüşme yok); ancak 340k test setiyle çok küçük farklar bile temiz ayrışır.
- **NHANES çok-döngü:** L1 → L2 anlamlı (0.801 vs 0.812, örtüşme yok); L2 → L3 hafifçe örtüşür (0.828 vs 0.826), yani yaşam tarzı bloğunun marjinal kazanımı düşündürücü ama tek başına anlamlı değil.
- **NHANES J:** her komşu çift örtüşür — yalnızca ~1.200 test satırıyla katman başına artışlar bu veri setinde tek başına ayırt edilemez. Ablation hikâyesini taşıyan şey, tek-döngü anlamlılığı değil, üç veri setindeki yakınsak yöndür.

Jüri için savunulabilir bir çerçeve: *antropometri (BMI/bel), veri setleri arasında tek başına anlamlı ayrışan tek bloktur; yaşam tarzı bloğu tutarlı ama daha küçük bir artış ekler ve yalnızca test setinin yeterince büyük olduğu yerde anlamlılığa ulaşır.*

## 3-sınıf macro AUROC ve tanı-farkında tavan

| Büyüklük | NHANES J | NHANES MC |
|---|---|---|
| L3 yaşam tarzı, 3-sınıf macro AUROC (LightGBM) | 0.767 [0.747, 0.789] | 0.807 [0.801, 0.814] |
| L4 tanı-farkında tavan, 3-sınıf macro AUROC (Random Forest) | 0.857 [0.840, 0.874] | 0.863 [0.857, 0.869] |

L4 "tanı-farkında" üst sınırı, sızıntısız L3 karşılığının belirgin üzerindedir ve aralıklar örtüşmez; bu da tavanın gürültü değil gerçek olduğunu doğrular — ama tasarım gereği yalnızca bir kıyas ölçütüdür, asla bir tarama modeli değil (sızıntı-korumalı `LBXGH`, `LBXGLU`, `DIQ*` değişkenlerini kullanır).

## Dosyalar

- `outputs/bootstrap_ci_all.csv` — tüm GA'lar (152 satır: dataset, tag, layer, model, metric, point, ci_lo, ci_hi, ci_width, n_boot)
- `outputs/brfss_layered_ci.csv`, `outputs/nhanes_layered_ci.csv`, `outputs/nhanes_multicycle_ci.csv`, `outputs/nhanes_multicycle_holdout_ci.csv` — veri seti başına dilimler
- Kod: `src/eval/bootstrap.py` (GA motoru) ve `src/eval/run_bootstrap_ci.py` (tam eğitim bölmelerini, özellik setlerini ve sızıntı korumalarını yansıtan, devam-edebilir çalıştırıcı)
