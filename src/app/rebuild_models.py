"""Uygulama modellerini YEREL scikit-learn sürümünle yeniden üretir.

NEDEN: Uygulamaya özel NHANES modelleri (model_app_*, model_appcal_*) farklı bir
scikit-learn sürümüyle kaydedilmiş olabilir; bu, yükleme sırasında
'SimpleImputer object has no attribute _fill_dtype' gibi sürüm-uyumsuzluk
hatalarına yol açar. Bu script eski dosyaları silip senin makinendeki sürümle
(Python 3.11 / sklearn 1.9) yeniden eğitir — böylece pickle uyumu garanti olur.

ÇALIŞTIRMA (kendi makinende, proje klasöründe):
    python -m src.app.rebuild_models

BRFSS ve tez modelleri (model_brfss_*, model_nhanes_*) zaten senin makinende
eğitildiği için onlara dokunulmaz.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import NHANES_CYCLES, NHANES_PROC, OUTPUTS


def ensure_raw_multicycle():
    """Impute edilmemiş çok-döngü çerçevesi yoksa üret (kalibrasyon için gerekli)."""
    out = NHANES_PROC / "nhanes_all_cycles_main_RAW.csv"
    if out.exists():
        print(f"  RAW çok-döngü mevcut: {out.name}")
        return
    print("  RAW çok-döngü üretiliyor (XPT'lerden, impute YOK)...")
    from src.data.nhanes_multicycle import clean_cycle, derive_target, filter_rows
    frames = []
    for code, (year, token, style) in NHANES_CYCLES.items():
        df = clean_cycle(token, style, year)
        if df is None or df.empty or "HbA1c" not in df.columns:
            continue
        df = derive_target(df)
        df = filter_rows(df)
        frames.append(df)
    comb = pd.concat(frames, ignore_index=True, sort=False)
    comb.to_csv(out, index=False)
    print(f"  yazıldı: {out.name} ({len(comb)} satır)")


def main():
    print(">> Eski (uyumsuz olabilecek) app modelleri siliniyor...")
    removed = 0
    for pat in ("model_app_*.joblib", "model_appcal_*.joblib", "model_brfsscal_*.joblib"):
        for f in OUTPUTS.glob(pat):
            f.unlink(); removed += 1
    print(f"   silinen: {removed} dosya")

    print(">> RAW çok-döngü kontrolü...")
    ensure_raw_multicycle()

    print(">> 4 katmanlı (kalibresiz) NHANES modelleri eğitiliyor...")
    import importlib

    import src.app.train_app_models as tam
    importlib.reload(tam)
    tam.main()

    print(">> KALİBRE NHANES modelleri eğitiliyor (CalibratedClassifierCV, cv=5)...")
    import src.app.train_calibrated_models as tcm
    importlib.reload(tcm)
    # bütçe sınırını kaldır (yerel makinede süre sınırı yok)
    tcm.BUDGET_S = float("inf")
    tcm.START = __import__("time").time()
    tcm.main()

    print(">> KALİBRE BRFSS modelleri eğitiliyor (200K örneklem, CalibratedClassifierCV cv=5)...")
    import src.app.train_brfss_calibrated as tbc
    importlib.reload(tbc)
    tbc.BUDGET_S = float("inf")
    tbc.START = __import__("time").time()
    tbc.main()

    n_app = len(list(OUTPUTS.glob("model_app_*.joblib")))
    n_cal = len(list(OUTPUTS.glob("model_appcal_*.joblib")))
    n_bcal = len(list(OUTPUTS.glob("model_brfsscal_*.joblib")))
    print(f"\n>> BİTTİ. model_app_*: {n_app}, model_appcal_*: {n_cal}, "
          f"model_brfsscal_*: {n_bcal} (beklenen 16 + 16 + 6). "
          f"Artık 'streamlit run app.py' çalışmalı.")


if __name__ == "__main__":
    main()
