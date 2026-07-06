"""Uygulamaya özel TEMİZ 4 katmanlı NHANES modelleri.

Tez modellerinden bağımsızdır (onlar diskte aynı kalır). Buradaki tek fark
katman tanımı: yaşam tarzı (L3) ile klinik lab'lar (L4) AYRI katmanlardır.

  L1 = demografik           : age, sex, race
  L2 = + vücut              : + BMI, waist
  L3 = + yaşam tarzı        : + eğitim/gelir/sigara/alkol/aktivite/uyku/
                              aile öyküsü/komorbidite/gebelik   (KLİNİK YOK)
  L4 = + klinik             : + sbp, dbp, total_chol, hdl, triglycerides

Sızıntı (HbA1c/glukoz/DIQ) hiçbir katmanda kullanılmaz.
LightGBM, 3-sınıf + binary, NHANES-J ve NHANES çok-döngü için.
Idempotent: var olan dosyayı atlar.

Çalıştırma:  python -m src.app.train_app_models
"""
from __future__ import annotations
import sys
from pathlib import Path

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import NHANES_PROC, OUTPUTS, SEED, CLASSES_3, CLASSES_BIN
from src.models.train_nhanes import make_preprocessor, model_factory

APP_L1 = ["age", "sex", "race"]
APP_L2 = APP_L1 + ["BMI", "waist"]
APP_L3 = APP_L2 + ["education", "income_poverty_ratio", "smoker", "drinks_per_day",
                   "phys_active_vigorous", "phys_active_moderate", "sleep_hours",
                   "family_hx_diabetes", "had_chf", "had_chd", "had_stroke",
                   "possibly_pregnant"]
CLINICAL = ["sbp", "dbp", "total_chol", "hdl", "triglycerides"]
APP_L4 = APP_L3 + CLINICAL

APP_LAYERS = {"L1": APP_L1, "L2": APP_L2, "L3": APP_L3, "L4": APP_L4}

DATASETS = {
    "nhanes_j":  NHANES_PROC / "nhanes_2017_2018_main_imputed.csv",
    "nhanes_mc": NHANES_PROC / "nhanes_all_cycles_main_imputed.csv",
}


def train_one(df, feats, target_col, multiclass):
    X = df[feats].copy()
    y = df[target_col]
    if pd.api.types.is_numeric_dtype(y):
        y = y.astype(int)
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.20,
                                        stratify=y, random_state=SEED)
    pipe = Pipeline([("pre", make_preprocessor(feats)),
                     ("clf", model_factory("lightgbm", multiclass))])
    pipe.fit(X_tr[feats], y_tr)
    return pipe


def main():
    made = 0
    for ds_key, path in DATASETS.items():
        df = pd.read_csv(path)
        for kind, target_col, multiclass in [("3class", "target_3class", True),
                                             ("binary", "target_binary", False)]:
            for layer, feats in APP_LAYERS.items():
                feats = [f for f in feats if f in df.columns]
                out = OUTPUTS / f"model_app_{ds_key}_{kind}_{layer}_lgbm.joblib"
                if out.exists():
                    continue
                pipe = train_one(df, feats, target_col, multiclass)
                joblib.dump(pipe, out)
                made += 1
                print(f"saved {out.name}  ({len(feats)} feats)", flush=True)
    print(f"done; {made} new model(s).", flush=True)


if __name__ == "__main__":
    main()
