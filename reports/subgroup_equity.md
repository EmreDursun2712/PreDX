<a id="top"></a>
# Subgroup Equity Audit — NHANES Multi-Cycle

🌐 **English** · [Türkçe ↓](#turkce)

**Model:** NHANES multi-cycle, binary L3 (the reported headline model) · **Test set:** held-out 20% (SEED=42), adults only (18+), n = 9,564 · **Code:** `src/eval/subgroup_audit.py`

Whether the model's performance is equal across demographic subgroups was measured with three separate metrics: AUROC (discrimination), Brier (calibration error, lower is better), balanced accuracy (threshold 0.5).

## Results

| Dimension | Group | n | Diabetes/at-risk rate | AUROC | Brier | Balanced Acc |
|---|---|---|---|---|---|---|
| **Overall** | All adults | 9,564 | 0.377 | 0.820 | 0.180 | 0.743 |
| Sex | Male | 4,590 | 0.390 | 0.808 | 0.189 | 0.731 |
| Sex | Female | 4,974 | 0.365 | 0.831 | 0.172 | 0.753 |
| Race | Mexican American | 1,455 | 0.370 | 0.823 | 0.179 | 0.751 |
| Race | Other Hispanic | 973 | 0.401 | 0.830 | 0.180 | 0.745 |
| Race | White (NH) | 4,029 | 0.321 | 0.816 | 0.174 | 0.742 |
| Race | **Black (NH)** | 2,007 | 0.494 | **0.792** | 0.198 | **0.702** |
| Race | Asian (NH) | 665 | 0.370 | 0.832 | 0.177 | 0.752 |
| Race | Other/Multi-racial | 435 | 0.336 | 0.841 | 0.165 | 0.785 |
| Age | 18–40 | 3,547 | 0.142 | 0.780 | 0.112 | 0.605 |
| Age | 41–60 | 3,037 | 0.421 | 0.762 | 0.214 | 0.684 |
| Age | **60+** | 2,980 | 0.612 | **0.703** | **0.225** | **0.564** |

**Subgroup disparity (max − min):**

| Dimension | AUROC | Brier | Balanced Acc |
|---|---|---|---|
| Sex | 0.023 | 0.017 | 0.022 |
| Race | 0.049 | 0.033 | 0.083 |
| Age group | **0.077** | **0.113** | **0.120** |

## Interpretation

**Sex — negligible difference.** The AUROC gap is 0.023; slightly better for women. No equity concern.

**Race — moderate, with one point to watch.** The lowest performance is in the **Black (NH)** subgroup: AUROC 0.792 (overall 0.820), balanced accuracy 0.702. This group also has the highest diabetes rate (49%). So the model discriminates relatively **more weakly** in the group where risk is most common — a classic equity concern. The gap is not catastrophic, but it is a finding worth reporting and monitoring.

**Age — the largest disparity, but largely a base-rate effect.** Performance drops markedly with age: in the 60+ group AUROC is 0.703, balanced accuracy 0.564 (near coin-flip). The main reason is that the diabetes rate jumps from 14% to 61% with age: if almost everyone in a group is at risk, ranking individuals as "at-risk / not" becomes inherently harder and a fixed 0.5 threshold is poorly positioned for that group. So this is not entirely "unfairness," it is partly a statistical phenomenon — but its practical consequence matters: **the model is least discriminative exactly where risk is highest (older adults).** Group-specific thresholds or calibration provide clear benefit for this group (the drop in balanced accuracy shows the 0.5 threshold is in the wrong place for the high-prevalence group).

## Limitations and recommendations

This audit was done on the reported (uncalibrated) headline model; with the calibrated model the Brier values improve, but the **relative** pattern across subgroups is most likely preserved. In small subgroups (Asian n=665, Other n=435) the estimates are noisier. Recommended improvements: (1) group-specific decision thresholds or group-based calibration (especially for age), (2) continued monitoring of performance in the older and Black subgroups, (3) subgroup comparison with confidence intervals (bootstrap) to test the significance of the differences.

## Outputs

- `outputs/subgroup_equity_mc.csv` — all subgroup metrics
- `outputs/figures/subgroup_equity_mc.png` — 3-panel bar chart (with overall reference lines)

<br>

---
---

<a id="turkce"></a>
# 🇹🇷 Türkçe

🌐 [English ↑](#top)

# Alt-Grup Eşitlik Denetimi — NHANES Çok-Döngü

**Model:** NHANES çok-döngü, binary L3 (raporlanan başlık model) · **Test seti:** held-out %20 (SEED=42), yalnızca yetişkinler (18+), n = 9.564 · **Kod:** `src/eval/subgroup_audit.py`

Modelin performansının demografik alt-gruplarda eşit olup olmadığı, üç metrikle ayrı ayrı ölçüldü: AUROC (ayrıştırma), Brier (kalibrasyon hatası, düşük iyi), balanced accuracy (eşik 0.5).

## Sonuçlar

| Boyut | Grup | n | Diyabet/risk oranı | AUROC | Brier | Balanced Acc |
|---|---|---|---|---|---|---|
| **Genel** | Tüm yetişkinler | 9.564 | 0.377 | 0.820 | 0.180 | 0.743 |
| Cinsiyet | Erkek | 4.590 | 0.390 | 0.808 | 0.189 | 0.731 |
| Cinsiyet | Kadın | 4.974 | 0.365 | 0.831 | 0.172 | 0.753 |
| Irk | Meksika kökenli | 1.455 | 0.370 | 0.823 | 0.179 | 0.751 |
| Irk | Diğer Hispanik | 973 | 0.401 | 0.830 | 0.180 | 0.745 |
| Irk | Beyaz (NH) | 4.029 | 0.321 | 0.816 | 0.174 | 0.742 |
| Irk | **Siyahi (NH)** | 2.007 | 0.494 | **0.792** | 0.198 | **0.702** |
| Irk | Asyalı (NH) | 665 | 0.370 | 0.832 | 0.177 | 0.752 |
| Irk | Diğer/Çok ırklı | 435 | 0.336 | 0.841 | 0.165 | 0.785 |
| Yaş | 18–40 | 3.547 | 0.142 | 0.780 | 0.112 | 0.605 |
| Yaş | 41–60 | 3.037 | 0.421 | 0.762 | 0.214 | 0.684 |
| Yaş | **60+** | 2.980 | 0.612 | **0.703** | **0.225** | **0.564** |

**Alt-grup farkı (maks − min):**

| Boyut | AUROC | Brier | Balanced Acc |
|---|---|---|---|
| Cinsiyet | 0.023 | 0.017 | 0.022 |
| Irk | 0.049 | 0.033 | 0.083 |
| Yaş grubu | **0.077** | **0.113** | **0.120** |

## Yorum

**Cinsiyet — fark ihmal edilebilir.** AUROC farkı 0.023; kadınlarda hafifçe daha iyi. Eşitlik açısından sorun yok.

**Irk — orta düzey, dikkat edilmesi gereken bir nokta var.** En düşük performans **Siyahi (NH)** alt-grubunda: AUROC 0.792 (genel 0.820), balanced accuracy 0.702. Bu grup aynı zamanda en yüksek diyabet oranına sahip (%49). Yani model, riskin en yaygın olduğu grupta görece **daha zayıf** ayrıştırıyor — klasik bir eşitlik kaygısı. Fark felaket düzeyde değil ama raporlanması ve izlenmesi gereken bir bulgu.

**Yaş — en büyük eşitsizlik, ama büyük ölçüde taban-oran etkisi.** Performans yaşla belirgin düşüyor: 60+ grubunda AUROC 0.703, balanced accuracy 0.564 (neredeyse yazı-tura). Bunun temel nedeni, diyabet oranının yaşla %14 → %61'e fırlamasıdır: bir grupta neredeyse herkes riskliyse, kişileri "riskli/değil" diye sıralamak doğası gereği zorlaşır ve sabit 0.5 eşiği o grup için kötü konumlanır. Yani bu tamamen "haksızlık" değil, kısmen istatistiksel bir olgudur — ama pratik sonucu önemli: **model, riskin en yüksek olduğu yerde (yaşlılar) en az ayırt edici.** Bu grupta grup-özel eşik veya kalibrasyon belirgin fayda sağlar (balanced accuracy'deki düşüş, 0.5 eşiğinin yüksek-prevalans grupta yanlış yerde olduğunu gösteriyor).

## Sınırlamalar ve öneriler

Bu denetim raporlanan (kalibrasyonsuz) başlık modeli üzerinde yapıldı; kalibre modelle Brier değerleri iyileşir ama alt-gruplar arası **göreli** desen büyük olasılıkla korunur. Küçük alt-gruplarda (Asyalı n=665, Diğer n=435) tahminler daha gürültülüdür. Önerilen iyileştirmeler: (1) grup-özel karar eşikleri ya da grup-bazlı kalibrasyon (özellikle yaş için), (2) yaşlı ve Siyahi alt-gruplarında performansı izlemeye devam etmek, (3) güven aralıklı alt-grup karşılaştırması (bootstrap) ile farkların anlamlılığını test etmek.

## Çıktılar

- `outputs/subgroup_equity_mc.csv` — tüm alt-grup metrikleri
- `outputs/figures/subgroup_equity_mc.png` — 3 panelli çubuk grafik (genel referans çizgileriyle)
