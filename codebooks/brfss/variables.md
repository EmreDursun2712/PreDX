# BRFSS Variable Codebook (2020–2023 harmonized)

Bu dosya `data/brfss/brfss_{core,extended}_2020_2023_imputed.csv` içindeki sütunları açıklar.
Tüm değerler integer-coded; orijinal BRFSS kodlamasından (DIABETE4 vb.) önceden recode edilmiş.

## Hedef ve Yıl

| Sütun | Anlam | Değer |
|---|---|---|
| `SEQNO` | BRFSS respondent ID (her yıl benzersiz; yıllar arası değil) | int |
| `year` | Anket yılı | 2020, 2021, 2022, 2023 |
| `target` | Diyabet sınıfı (DIABETE4'ten türetilmiş) | 0=No, 1=Prediabetes, 2=Diabetes |

> `DIABETE4 == 2` (sadece gebelikte) ve `7/9` (refused/DK) dışlanmıştır.

## Tasarım Değişkenleri (feature DEĞİL)

| Sütun | Anlam |
|---|---|
| `sample_weight` | `_LLCPWT` final weight (post-stratification) |
| `strata` | `_STSTR` design stratum |
| `psu` | `_PSU` primary sampling unit |

## Demografik

| Sütun | Anlam | Değer |
|---|---|---|
| `age` | Yaş (yıl) | 18–80; 80 = "80+" topkodlu |
| `sex` | Cinsiyet | 1=Male, 2=Female |
| `race` | Race/ethnicity (`_RACE` / `_RACE1` harmonize) | 1=White NH, 2=Black NH, 3=AI/AN, 4=Asian NH, 5=NH/PI, 6=Other, 7=Multiracial, 8=Hispanic |

## Anthropometric

| Sütun | Anlam | Değer |
|---|---|---|
| `BMI` | Body mass index (kg/m²) | `_BMI5 / 100` (orijinal 100x scale) |

## Sosyo-ekonomik

| Sütun | Anlam | Değer |
|---|---|---|
| `education` | Eğitim düzeyi (`EDUCA`) | 1=<High school grade … 6=College graduate |
| `income` | Gelir kategorisi (`INCOME2`/`INCOME3`) | 1=<$10K … 11=≥$200K (kategoriler yıla göre değişir) |

## Lifestyle

| Sütun | Anlam | Değer |
|---|---|---|
| `smoker` | Sigara durumu (`_SMOKER3`) | 1=Current daily, 2=Current some-day, 3=Former, 4=Never |
| `heavy_drinker` | Ağır içici (`_RFDRHV5`/`_RFDRHV7`) | 1=No, 2=Yes |
| `physical_activity` | Son 30 günde herhangi PA (`_TOTINDA`) | 1=Yes, 2=No |
| `sleep_hours` | Genelde uyku saati (`SLEPTIM1`) | 1–24 (yalnızca extended dosyada) |

## Sağlık Durumu

| Sütun | Anlam | Değer |
|---|---|---|
| `general_health` | Genel sağlık değerlendirmesi (`GENHLTH`) | 1=Excellent … 5=Poor |
| `heart_disease` | Kalp hastalığı (`_MICHD` veya türetilmiş) | 1=Yes, 2=No |
| `stroke` | Felç öyküsü (`CVDSTRK3`) | 1=Yes, 2=No |

## Notlar

- Tüm `7=Refused`, `9=Don't know`, `77/99` kodları ham veride NaN'a recode edilmiş; sonra median/mode ile imputed.
- Yıla göre değişen sütun isimleri (DIABETE3↔DIABETE4, SEX↔SEX1↔SEXVAR, `_RACE`↔`_RACE1`, `INCOME2`↔`INCOME3`, `_RFHYPE5`↔`_RFHYPE6`, `_RFDRHV5`↔`_RFDRHV7`) harmonize edilmiş.
- `_BMI5` orijinalde BMI×100 olarak saklanır; CSV'de zaten 100'e bölünmüş.
