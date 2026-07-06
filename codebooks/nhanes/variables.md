# NHANES 2017–2018 (Cycle J) Variable Codebook

`data/nhanes/processed/nhanes_2017_2018_*.csv` içindeki sütunlar.

## Kimlik ve Tasarım

| Sütun | Kaynak | Anlam |
|---|---|---|
| `SEQN` | DEMO_J | Respondent ID (modüller arası merge anahtarı) |
| `WTMEC2YR` | DEMO_J | MEC exam weight |
| `WTINT2YR` | DEMO_J | Interview weight |
| `SDMVPSU` | DEMO_J | Sampling PSU |
| `SDMVSTRA` | DEMO_J | Sampling stratum |

## Hedef (HbA1c'den türetilmiş)

| Sütun | Anlam | Tanım |
|---|---|---|
| `HbA1c` | LBXGH (%) | **Sadece target üretimi için; feature DEĞİL** |
| `target_3class` | 3-class | `<5.7`=Normal, `5.7–<6.5`=Prediabetes, `≥6.5`=Diabetes |
| `target_binary` | 2-class | 0=Normal, 1=Prediabetes∪Diabetes |

## Demografik (DEMO_J)

| Sütun | Kaynak | Anlam | Değer |
|---|---|---|---|
| `age` | RIDAGEYR | Yaş | 0–80 (80 = "80+" topkodlu) |
| `sex` | RIAGENDR | Cinsiyet | 1=Male, 2=Female |
| `race` | RIDRETH3 | Race/ethnicity | 1=Mexican Am, 2=Other Hispanic, 3=White NH, 4=Black NH, 6=Asian NH, 7=Other |
| `education` | DMDEDUC2 | Eğitim (≥20 yaş) | 1=<9th … 5=College graduate |
| `income_poverty_ratio` | INDFMPIR | Family income/poverty | 0–5 (5+ topkodlu) |
| `possibly_pregnant` | RIDEXPRG | Gebelik flag | 0=No/NA, 1=Possibly pregnant |

## Body Measurements (BMX_J)

| Sütun | Kaynak | Anlam |
|---|---|---|
| `BMI` | BMXBMI | Body mass index (kg/m²) |
| `waist` | BMXWAIST | Bel çevresi (cm) |
| `height` | BMXHT | Boy (cm) |
| `weight` | BMXWT | Kilo (kg) |

## Diyabet Sorusu (DIQ_J) — **LEAKAGE; main modelde KULLANILMAZ**

| Sütun | Kaynak | Anlam | Değer |
|---|---|---|---|
| `doctor_diabetes` | DIQ010 | Hekim diyabet teşhisi koydu mu? | 1=Yes, 2=No, 3=Borderline |
| `doctor_prediabetes` | DIQ160 | Hekim prediabetes dedi mi? | 1=Yes, 2=No |
| `health_risk_diabetes` | DIQ170 | Diyabet riski söylendi mi? | 1=Yes, 2=No |
| `insulin_now` | DIQ050 | İnsülin alıyor musun? | 1=Yes, 2=No |
| `diabetes_pills` | DIQ070 | Diyabet hapı alıyor musun? | 1=Yes, 2=No |

> Bu beş değişken Extended modelde karşılaştırma için kullanılır, Main modelde KULLANILMAZ.

## Glikoz (GHB_J + GLU_J) — **LEAKAGE; feature DEĞİL**

| Sütun | Kaynak | Anlam |
|---|---|---|
| `HbA1c` | LBXGH | Glycated hemoglobin (%) — target tanımı |
| `fasting_glucose` | LBXGLU | Fasting plasma glucose (mg/dL) — ADA tanımına dahil |

## Vital Signs (BPX_J)

| Sütun | Kaynak | Anlam |
|---|---|---|
| `sbp` | mean(BPXSY1–3) | Sistolik kan basıncı |
| `dbp` | mean(BPXDI1–3) | Diastolik kan basıncı (0 değer → NaN: cuff failure) |

## Lipid Paneli (TCHOL_J, HDL_J, TRIGLY_J)

| Sütun | Kaynak | Anlam |
|---|---|---|
| `total_chol` | LBXTC | Total cholesterol (mg/dL) |
| `hdl` | LBDHDD | HDL (mg/dL) |
| `triglycerides` | LBXTR | Triglycerides (mg/dL) |
| `ldl` | LBDLDL | LDL (yalnız fasting alt-örneklemde) |

## Lifestyle

| Sütun | Kaynak | Anlam | Değer |
|---|---|---|---|
| `smoker` | SMQ020 | Hayatınızda 100+ sigara içtiniz mi? | 1=Yes, 2=No |
| `drinks_per_day` | ALQ130 | İçen günlerde ortalama içki sayısı | 1–25; 777/999=NaN |
| `phys_active_vigorous` | PAQ605 | Şiddetli işe bağlı PA | 1=Yes, 2=No |
| `phys_active_moderate` | PAQ620 | Orta işe bağlı PA | 1=Yes, 2=No |
| `sleep_hours` | SLD012 | Hafta içi uyku saati | 2–14 |

## Tıbbi Geçmiş (MCQ_J)

| Sütun | Kaynak | Anlam |
|---|---|---|
| `family_hx_diabetes` | MCQ300C | Birinci derece akrabada diyabet var mı? |
| `had_chf` | MCQ160B | Konjestif kalp yetmezliği |
| `had_chd` | MCQ160C | Koroner kalp hastalığı |
| `had_stroke` | MCQ160F | Felç öyküsü |

## Notlar

- `7=Refused`, `9=Don't know` → NaN
- `RIDEXPRG` sadece 20–44 yaş kadınlara sorulur; eksik = "not asked", NaN; `possibly_pregnant` flag türetilir.
- Yaş filtresi `≥12` uygulanır (HbA1c bu yaştan itibaren güvenilir).
- HbA1c boş olan satırlar target tanımlanamadığı için dışlanır.
- DEMO ana tablo; BMX/DIQ/GHB/GLU/BPX/lipidler/lifestyle/MCQ left-join.
