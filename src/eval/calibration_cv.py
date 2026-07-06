"""k-fold çapraz doğrulama + olasılık kalibrasyonu (binary, başlık modeller).

Tasarım (iki gereksinim de karşılanır):
  (1) Imputation PIPELINE İÇİNDE. Ham (impute edilmemiş) veri kullanılır; her
      fold'da imputer yalnızca o fold'un eğitim kısmına fit edilir → fold-dışı
      (global) imputation kaynaklı sızıntı YOK.
  (2) Kalibrasyon CalibratedClassifierCV(cv=5) ile — cv='prefit' DEĞİL. Yani
      taban model ile kalibratör AYNI veride fit edilmez; iç 5-fold ayrımı kullanılır.

Değerlendirme: DIŞ StratifiedKFold(5) ile dürüst, çapraz-doğrulanmış tahminler
(out-of-fold). Her dış-train üzerinde:
  - kalibrasyonsuz: pipeline fit → dış-test olasılıkları
  - kalibreli:     CalibratedClassifierCV(pipeline, cv=5, isotonic) fit → dış-test
Tüm dış fold'ların OOF tahminleri toplanıp kalibrasyon ÖNCESİ/SONRASI karşılaştırılır.

Çıktılar:
  outputs/calibration_metrics.csv         (Brier/AUROC/ECE öncesi-sonrası)
  outputs/figures/calibration_<unit>.png  (reliability diagram + olasılık histogramı)
  outputs/_calib_oof_<unit>.csv           (toplanan OOF tahminleri)
  outputs/_calib_ledger.json              (devam için tamamlanan fold'lar)

Resumable: her çağrı bütçe (≈30 sn) dolana dek bekleyen (unit, fold) işler;
tüm fold'lar bitince o unit için metrik + figür üretir. Bitene dek tekrar çağır.
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import (NHANES_PROC, OUTPUTS, FIGURES, SEED,
                        NHANES_LAYERS_MAIN, NHANES_LEAKAGE)
from src.models.train_nhanes import make_preprocessor, model_factory

DIAG_VARS = {"doctor_diabetes", "doctor_prediabetes",
             "health_risk_diabetes", "insulin_now", "diabetes_pills"}
OUTER_K = 5
INNER_CV = 5
METHOD = "isotonic"
BUDGET_S = 30.0
LEDGER = OUTPUTS / "_calib_ledger.json"
METRICS = OUTPUTS / "calibration_metrics.csv"
START = time.time()

L3 = [f for f in NHANES_LAYERS_MAIN["L3_+lifestyle"]
      if f not in NHANES_LEAKAGE and f not in DIAG_VARS]

# unit -> (görünen ad, ham CSV, model)
UNITS = {
    "nj_lgbm":   ("NHANES-J · LightGBM",  "nhanes_2017_2018_raw_clean.csv", "lightgbm"),
    "nj_logreg": ("NHANES-J · LogReg",    "nhanes_2017_2018_raw_clean.csv", "logreg"),
    "mc_lgbm":   ("NHANES-MC · LightGBM", "nhanes_all_cycles_main_RAW.csv", "lightgbm"),
}


def load_ledger():
    return set(json.loads(LEDGER.read_text())) if LEDGER.exists() else set()

def save_ledger(s):
    LEDGER.write_text(json.dumps(sorted(s)))

def make_pipe(model):
    return Pipeline([("pre", make_preprocessor(L3)),
                     ("clf", model_factory(model, multiclass=False))])

def oof_path(unit):
    return OUTPUTS / f"_calib_oof_{unit}.csv"


def process_fold(unit, csv, model, fold, tr, te, X, y):
    pipe = make_pipe(model)
    pipe.fit(X.iloc[tr][L3], y[tr])
    p_uncal = pipe.predict_proba(X.iloc[te][L3])[:, list(pipe.classes_).index(1)]

    cal = CalibratedClassifierCV(estimator=make_pipe(model), method=METHOD, cv=INNER_CV)
    cal.fit(X.iloc[tr][L3], y[tr])
    p_cal = cal.predict_proba(X.iloc[te][L3])[:, list(cal.classes_).index(1)]

    rows = pd.DataFrame({"fold": fold, "y": y[te], "p_uncal": p_uncal, "p_cal": p_cal})
    op = oof_path(unit)
    rows.to_csv(op, mode="a", header=not op.exists(), index=False)


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if m.sum():
            e += (m.mean()) * abs(y[m].mean() - p[m].mean())
    return float(e)


def finalize(unit):
    name, csv, model = UNITS[unit]
    df = pd.read_csv(oof_path(unit))
    y = df["y"].values.astype(int)
    pu, pc = df["p_uncal"].values, df["p_cal"].values
    row = {
        "unit": unit, "model": name, "n": len(y),
        "brier_uncal": round(brier_score_loss(y, pu), 4),
        "brier_cal":   round(brier_score_loss(y, pc), 4),
        "auroc_uncal": round(roc_auc_score(y, pu), 4),
        "auroc_cal":   round(roc_auc_score(y, pc), 4),
        "ece_uncal":   round(ece(y, pu), 4),
        "ece_cal":     round(ece(y, pc), 4),
    }
    hdr = not METRICS.exists()
    pd.DataFrame([row]).to_csv(METRICS, mode="a", header=hdr, index=False)

    # reliability diagram + histogram
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(5.5, 6.5),
                                  gridspec_kw={"height_ratios": [3, 1]})
    for p, lab, c in [(pu, "Kalibrasyon öncesi", "#ef4444"),
                      (pc, "Kalibrasyon sonrası", "#22c55e")]:
        frac, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac, "o-", color=c, label=lab)
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Kusursuz kalibrasyon")
    ax.set_xlabel("Tahmin edilen olasılık"); ax.set_ylabel("Gözlenen sıklık")
    ax.set_title(f"Reliability diagram — {name}\n"
                 f"Brier {row['brier_uncal']} → {row['brier_cal']}  ·  "
                 f"AUROC {row['auroc_uncal']}→{row['auroc_cal']}")
    ax.legend(loc="upper left", fontsize=8); ax.grid(alpha=.2)
    ax2.hist(pu, bins=20, alpha=.5, color="#ef4444", label="öncesi")
    ax2.hist(pc, bins=20, alpha=.5, color="#22c55e", label="sonrası")
    ax2.set_xlabel("Tahmin edilen olasılık"); ax2.set_ylabel("Sayı")
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES / f"calibration_{unit}.png", dpi=120)
    plt.close()
    print(f"  FINAL {unit}: Brier {row['brier_uncal']}→{row['brier_cal']}  "
          f"ECE {row['ece_uncal']}→{row['ece_cal']}  AUROC {row['auroc_uncal']}→{row['auroc_cal']}",
          flush=True)


def main():
    done = load_ledger()
    data_cache = {}
    for unit, (name, csv, model) in UNITS.items():
        if csv not in data_cache:
            d = pd.read_csv(NHANES_PROC / csv)
            data_cache[csv] = d
        df = data_cache[csv]
        X = df[L3].copy()
        y = df["target_binary"].astype(int).values
        skf = StratifiedKFold(n_splits=OUTER_K, shuffle=True, random_state=SEED)
        folds = list(skf.split(X, y))
        for fold, (tr, te) in enumerate(folds):
            key = f"{unit}|{fold}"
            if key in done:
                continue
            if time.time() - START > BUDGET_S:
                print(f"bütçe doldu; {len(done)} fold tamam.", flush=True)
                return
            t0 = time.time()
            process_fold(unit, csv, model, fold, tr, te, X, y)
            done.add(key); save_ledger(done)
            print(f"  {unit} fold {fold} bitti ({time.time()-t0:.1f}s)", flush=True)
        # tüm fold'lar bitti mi → finalize
        if all(f"{unit}|{i}" in done for i in range(OUTER_K)) and f"{unit}|FINAL" not in done:
            if time.time() - START > BUDGET_S:
                return
            finalize(unit)
            done.add(f"{unit}|FINAL"); save_ledger(done)

    remaining = [f"{u}|{i}" for u in UNITS for i in range(OUTER_K) if f"{u}|{i}" not in done]
    if not remaining and all(f"{u}|FINAL" in done for u in UNITS):
        print("TÜMÜ TAMAM.", flush=True)
    else:
        print(f"kalan fold: {len(remaining)}", flush=True)


if __name__ == "__main__":
    main()
