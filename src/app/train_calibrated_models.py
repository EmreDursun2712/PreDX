"""Uygulamaya özel KALİBRE edilmiş 4 katmanlı NHANES modelleri.

Her model = CalibratedClassifierCV(pipeline, method='isotonic', cv=5), TÜM veri
üzerinde fit edilir (dağıtım için). cv=5 olduğundan taban model ile kalibratör
aynı veride fit edilmez. Ham (impute edilmemiş) veri kullanılır; median/mode
imputer pipeline içindedir, böylece fold-dışı imputation sızıntısı olmaz.

Sonuç: predict_proba artık KALİBRE olasılık verir (gerçek frekansa yakın).
Idempotent (var olanı atlar), bütçe korumalı. Çalıştırma:
  python -m src.app.train_calibrated_models   (bitene dek tekrar çağır)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.app.predict_core import APP_LAYERS
from src.config import NHANES_PROC, OUTPUTS
from src.models.train_nhanes import make_preprocessor, model_factory

BUDGET_S = 32.0
START = time.time()

DATASETS = {  # ds_key: (ham CSV, ...)
    "nhanes_j":  "nhanes_2017_2018_raw_clean.csv",
    "nhanes_mc": "nhanes_all_cycles_main_RAW.csv",
}
KINDS = {"binary": ("target_binary", False), "3class": ("target_3class", True)}


def main():
    made = 0
    cache = {}
    for ds_key, csv in DATASETS.items():
        for kind, (target_col, multiclass) in KINDS.items():
            for layer, feats in APP_LAYERS.items():
                out = OUTPUTS / f"model_appcal_{ds_key}_{kind}_{layer}_lgbm.joblib"
                if out.exists():
                    continue
                if time.time() - START > BUDGET_S:
                    print(f"bütçe doldu; {made} model yapıldı, devam için tekrar çağır.",
                          flush=True)
                    return
                if csv not in cache:
                    cache[csv] = pd.read_csv(NHANES_PROC / csv)
                df = cache[csv]
                fs = [f for f in feats if f in df.columns]
                X = df[fs]
                y = df[target_col]
                if pd.api.types.is_numeric_dtype(y):
                    y = y.astype(int)
                base = Pipeline([("pre", make_preprocessor(fs)),
                                 ("clf", model_factory("lightgbm", multiclass))])
                cal = CalibratedClassifierCV(estimator=base, method="isotonic", cv=5)
                cal.fit(X, y)
                joblib.dump(cal, out)
                made += 1
                print(f"saved {out.name}  ({len(fs)} feats, {len(df)} satır)", flush=True)
    print(f"DONE; {made} new calibrated model(s).", flush=True)


if __name__ == "__main__":
    main()
