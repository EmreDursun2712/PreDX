"""Kullanıcı girdilerini modellerin kodlamasına çevirir ve TEMİZ 4 katmanı çalıştırır.

Katman: L1 demografik · L2 +vücut · L3 +yaşam tarzı (KLİNİK YOK) · L4 +klinik
  * BRFSS yalnızca L1–L3 verir (klinik lab yok, KALİBRE EDİLMEDİ).
  * NHANES (J ve çok-döngü) L1–L4; KALİBRE sürüm (model_appcal_*) varsa tercih edilir
    → predict_proba gerçek (kalibre) olasılık verir. Yoksa model_app_* (kalibresiz).
  * L4 yalnızca kullanıcı klinik değer girdiyse hesaplanır.

Teşhis değildir.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# CalibratedClassifierCV + LightGBM tahmininde çıkan zararsız uyarıyı sustur
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import BRFSS_LAYERS, CLASSES_3, OUTPUTS

RACE = {
    "Beyaz":            (1, 3),
    "Siyahi":           (2, 4),
    "Hispanik/Latino":  (8, 2),
    "Asyalı":           (4, 6),
    "Diğer/Karışık":    (6, 7),
}
EDU = {"İlk/Ortaokul": (2, 1), "Lise": (4, 3), "Üniversite+": (6, 5)}
INCOME = {
    # Asgari ücrete göreli (NHANES yoksulluk-oranına en yakın ölçek).
    "Asgari ücretin altı":        (2, 0.7),
    "Asgari ücretin 1–2 katı":    (4, 1.5),
    "Asgari ücretin 2–4 katı":    (7, 3.0),
    "Asgari ücretin 4 katından fazla": (10, 5.0),
}
SMOKE = {"Hiç içmedim": (4, 2), "Bıraktım": (3, 1), "Halen içiyorum": (1, 1)}
ACTIVITY = ["Hareketsiz", "Orta düzey", "Yoğun"]
GENHEALTH = {"Mükemmel": 1, "Çok iyi": 2, "İyi": 3, "Orta": 4, "Kötü": 5}

APP_L1 = ["age", "sex", "race"]
APP_L2 = APP_L1 + ["BMI", "waist"]
APP_L3 = APP_L2 + ["education", "income_poverty_ratio", "smoker", "drinks_per_day",
                   "phys_active_vigorous", "phys_active_moderate", "sleep_hours",
                   "family_hx_diabetes", "had_chf", "had_chd", "had_stroke",
                   "possibly_pregnant"]
CLINICAL = ["sbp", "dbp", "total_chol", "hdl", "triglycerides"]
APP_L4 = APP_L3 + CLINICAL
APP_LAYERS = {"L1": APP_L1, "L2": APP_L2, "L3": APP_L3, "L4": APP_L4}

BRFSS_MAP = {
    "L1": ("L1_demographics", BRFSS_LAYERS["L1_demographics"]),
    "L2": ("L2_+anthro",      BRFSS_LAYERS["L2_+anthro"]),
    "L3": ("L3_+lifestyle",   BRFSS_LAYERS["L3_+lifestyle"]),
}
LAYER_TR = {"L1": "L1 · Demografik", "L2": "L2 · + Vücut",
            "L3": "L3 · + Yaşam tarzı", "L4": "L4 · + Klinik"}


def bmi(height_cm, weight_kg):
    if not height_cm or not weight_kg:
        return np.nan
    return float(weight_kg) / (float(height_cm) / 100.0) ** 2


def _na(v):
    return np.nan if v in (None, "", 0) else float(v)


# Bel ~ BMI doğrusal regresyonu (NHANES gerçek ölçüm, yetişkin, cinsiyete göre).
# bel = a + b*BMI ; tutarlılık aralığı = beklenen ± 1.5*residual_SD
WAIST_FIT = {
    "Erkek": (30.29, 2.465, 6.27),   # n=21.827, r=0.92
    "Kadın": (35.77, 2.087, 6.56),   # n=23.260, r=0.92
}


def waist_expected_range(bmi, sex_label, k=1.5):
    """Verilen BMI ve cinsiyet için beklenen bel aralığı.
    Döner (alt, üst, beklenen) cm — bmi yoksa None."""
    if not bmi or sex_label not in WAIST_FIT:
        return None
    a, b, sd = WAIST_FIT[sex_label]
    exp = a + b * float(bmi)
    return (round(exp - k * sd), round(exp + k * sd), round(exp))


def has_clinical(h: dict) -> bool:
    return any(h.get(k) not in (None, "", 0) for k in CLINICAL)


def build_rows(h: dict):
    b_race, n_race = RACE[h["race"]]
    b_edu, n_edu = EDU[h["education"]]
    b_inc, n_inc = INCOME[h["income"]]
    b_smk, n_smk = SMOKE[h["smoke"]]
    act = h["activity"]
    sex = 1 if h["sex"] == "Erkek" else 2
    body = bmi(h.get("height_cm"), h.get("weight_kg"))
    dpd = h.get("drinks_per_day") or 0          # içtiğin günlerde kadeh sayısı
    alc_days = h.get("alc_days_per_week") or 0   # haftada içme günü
    weekly = dpd * alc_days

    brfss = {
        "age": h["age"], "sex": sex, "race": b_race, "BMI": body,
        "education": b_edu, "income": b_inc, "smoker": b_smk,
        "heavy_drinker": 2 if weekly > (14 if sex == 1 else 7) else 1,
        "physical_activity": 2 if act == "Hareketsiz" else 1,
        "general_health": GENHEALTH[h["general_health"]],
        "heart_disease": 1 if h["heart"] else 2,
        "stroke": 1 if h["stroke"] else 2,
        "sleep_hours": h.get("sleep_hours", np.nan),
    }
    nhanes = {
        "age": h["age"], "sex": sex, "race": n_race, "BMI": body,
        "waist": _na(h.get("waist_cm")),
        "education": n_edu, "income_poverty_ratio": n_inc, "smoker": n_smk,
        "drinks_per_day": (round(dpd) if dpd > 0 else np.nan),
        "phys_active_vigorous": 1 if act == "Yoğun" else 2,
        "phys_active_moderate": 1 if act in ("Orta düzey", "Yoğun") else 2,
        "sleep_hours": h.get("sleep_hours", np.nan),
        "family_hx_diabetes": 1 if h["family_hx"] else 2,
        "had_chf": 1 if h.get("heart_failure") else 2,
        "had_chd": 1 if h["heart"] else 2,
        "had_stroke": 1 if h["stroke"] else 2,
        "sbp": _na(h.get("sbp")), "dbp": _na(h.get("dbp")),
        "total_chol": _na(h.get("total_chol")), "hdl": _na(h.get("hdl")),
        "triglycerides": _na(h.get("triglycerides")),
        "possibly_pregnant": 1 if h.get("pregnant") else 0,
    }
    return brfss, nhanes


def registry():
    reg = []
    def add(file, dataset, kind, layer, feats, source, calibrated=False):
        p = OUTPUTS / file
        if p.exists():
            reg.append(dict(file=str(p), dataset=dataset, kind=kind, layer=layer,
                            feats=list(feats), source=source,
                            clinical=(layer == "L4"), calibrated=calibrated))
    # BRFSS L1-L3: KALİBRE (model_brfsscal_*) varsa tercih et, yoksa kalibresiz
    for layer, (suffix, feats) in BRFSS_MAP.items():
        for kind in ("binary", "3class"):
            cal = OUTPUTS / f"model_brfsscal_core_{kind}_{suffix}_lgbm.joblib"
            if cal.exists():
                add(cal.name, "BRFSS", kind, layer, feats, "brfss", calibrated=True)
            else:
                add(f"model_brfss_core_{kind}_{suffix}_lgbm.joblib", "BRFSS", kind, layer, feats, "brfss")
    # NHANES L1-L4: KALİBRE (model_appcal_*) varsa tercih et, yoksa kalibresiz
    for ds_key, ds_name in [("nhanes_j", "NHANES-J"), ("nhanes_mc", "NHANES-MC")]:
        for layer, feats in APP_LAYERS.items():
            for kind in ("binary", "3class"):
                cal = OUTPUTS / f"model_appcal_{ds_key}_{kind}_{layer}_lgbm.joblib"
                if cal.exists():
                    add(cal.name, ds_name, kind, layer, feats, "nhanes", calibrated=True)
                else:
                    add(f"model_app_{ds_key}_{kind}_{layer}_lgbm.joblib", ds_name, kind,
                        layer, feats, "nhanes")
    return reg


_CACHE = {}
def _load(file):
    if file not in _CACHE:
        _CACHE[file] = joblib.load(file)
    return _CACHE[file]


def risk_band(p):
    if p < 0.20:  return "Düşük"
    if p < 0.50:  return "Orta"
    return "Yüksek"


def predict_all(h: dict):
    """Tüm modelleri çalıştır. L4, klinik veri yoksa atlanır (skipped=True)."""
    brfss, nhanes = build_rows(h)
    b_df = pd.DataFrame([brfss]); n_df = pd.DataFrame([nhanes])
    clin = has_clinical(h)
    out = []
    for m in registry():
        rec = dict(dataset=m["dataset"], kind=m["kind"], layer=m["layer"],
                   clinical=m["clinical"], calibrated=m.get("calibrated", False))
        if m["clinical"] and not clin:
            rec["skipped"] = True
            out.append(rec)
            continue
        src = b_df if m["source"] == "brfss" else n_df
        try:
            pipe = _load(m["file"])
            proba = pipe.predict_proba(src[m["feats"]])[0]
        except Exception:
            # sürüm uyumsuzluğu vb. → bu modeli atla, uygulamayı çökertme
            rec["skipped"] = True
            rec["load_error"] = True
            out.append(rec)
            continue
        classes = list(pipe.classes_)
        if m["kind"] == "binary":
            p = float(proba[classes.index(1)])
            rec.update(at_risk=p, band=risk_band(p), skipped=False)
        else:
            order = {str(c): float(proba[i]) for i, c in enumerate(classes)}
            rec.update({c: order.get(c, 0.0) for c in CLASSES_3}, skipped=False)
        out.append(rec)
    return out
