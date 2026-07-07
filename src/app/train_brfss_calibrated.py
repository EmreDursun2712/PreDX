"""BRFSS modellerini KALİBRE et — 200K stratifiye örneklem + CalibratedClassifierCV.

NHANES'tekiyle aynı yöntem: CalibratedClassifierCV(taban_pipeline, method='isotonic',
cv=5). BRFSS 1.7M satır olduğu için kalibratör, hedefe göre STRATIFIYE 200K örnekleme
fit edilir (12 özellikle ayrıştırma neredeyse hiç düşmez, kalibrasyon için yeterli).
cv=5 → taban model ile kalibratör aynı veride fit edilmez.

Çıktı: outputs/model_brfsscal_core_{binary,3class}_{layer}_lgbm.joblib
Doğrulama: binary L3 için ayrı held-out üzerinde Brier/ECE öncesi-sonrası + reliability.

Çalıştırma:  python -m src.app.train_brfss_calibrated   (bitene dek tekrar çağır)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import BRFSS_DIR, BRFSS_LAYERS, FIGURES, OUTPUTS, SEED
from src.models.train_brfss import make_preprocessor, model_factory

SUBSAMPLE = 200_000
METHOD = "isotonic"
BUDGET_S = 35.0
START = time.time()
LABEL_3 = {0: "Normal", 1: "Prediabetes", 2: "Diabetes"}

# (kind, dosya_eki, feats, multiclass)
UNITS = []
for layer, feats in BRFSS_LAYERS.items():
    UNITS.append(("binary", layer, feats, False))
    UNITS.append(("3class", layer, feats, True))

_CSV = None
def core():
    global _CSV
    if _CSV is None:
        cols = sorted(set(sum(BRFSS_LAYERS.values(), []))) + ["target"]
        _CSV = pd.read_csv(BRFSS_DIR / "brfss_core_2020_2023_imputed.csv", usecols=cols)
    return _CSV


def make_xy(df, feats, multiclass):
    X = df[feats]
    if multiclass:
        y = df["target"].astype(int).map(LABEL_3)
    else:
        y = (df["target"] > 0).astype(int)
    return X, y


def subsample(X, y, n=SUBSAMPLE):
    if len(X) <= n:
        return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=SEED)
    return Xs, ys


def ece(y, p, bins=10):
    y = np.asarray(y).astype(int); p = np.asarray(p)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if m.sum():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def eval_binary_l3():
    """binary L3: ayrı held-out üzerinde kalibrasyon öncesi/sonrası + reliability."""
    feats = BRFSS_LAYERS["L3_+lifestyle"]
    X, y = make_xy(core(), feats, False)
    # fit-örneklemi (200K) + ayrı test (50K), çakışmasız
    Xfit, Xrest, yfit, yrest = train_test_split(X, y, train_size=SUBSAMPLE,
                                                stratify=y, random_state=SEED)
    Xte, _, yte, _ = train_test_split(Xrest, yrest, train_size=50_000,
                                      stratify=yrest, random_state=SEED)
    base = Pipeline([("pre", make_preprocessor(feats)),
                     ("clf", model_factory("lightgbm", False))]).fit(Xfit[feats], yfit)
    p_un = base.predict_proba(Xte[feats])[:, list(base.classes_).index(1)]
    cal = CalibratedClassifierCV(
        Pipeline([("pre", make_preprocessor(feats)),
                  ("clf", model_factory("lightgbm", False))]),
        method=METHOD, cv=5).fit(Xfit[feats], yfit)
    p_ca = cal.predict_proba(Xte[feats])[:, list(cal.classes_).index(1)]
    row = {"unit": "brfss_lgbm", "model": "BRFSS · LightGBM (200K)", "n": len(yte),
           "brier_uncal": round(brier_score_loss(yte, p_un), 4),
           "brier_cal": round(brier_score_loss(yte, p_ca), 4),
           "auroc_uncal": round(roc_auc_score(yte, p_un), 4),
           "auroc_cal": round(roc_auc_score(yte, p_ca), 4),
           "ece_uncal": round(ece(yte, p_un), 4), "ece_cal": round(ece(yte, p_ca), 4)}
    mfile = OUTPUTS / "calibration_metrics.csv"
    pd.DataFrame([row]).to_csv(mfile, mode="a", header=not mfile.exists(), index=False)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for p, lab, c in [(p_un, "Kalibrasyon öncesi", "#ef4444"),
                      (p_ca, "Kalibrasyon sonrası", "#22c55e")]:
        frac, mp = calibration_curve(yte, p, n_bins=10, strategy="quantile")
        ax.plot(mp, frac, "o-", color=c, label=lab)
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Kusursuz")
    ax.set_xlabel("Tahmin edilen olasılık"); ax.set_ylabel("Gözlenen sıklık")
    ax.set_title(f"BRFSS L3 reliability (200K fit / 50K test)\n"
                 f"Brier {row['brier_uncal']}→{row['brier_cal']} · "
                 f"ECE {row['ece_uncal']}→{row['ece_cal']}")
    ax.legend(fontsize=8); ax.grid(alpha=.2); plt.tight_layout()
    plt.savefig(FIGURES / "calibration_brfss_lgbm.png", dpi=120); plt.close()
    print(f"  EVAL binary L3: Brier {row['brier_uncal']}→{row['brier_cal']}  "
          f"ECE {row['ece_uncal']}→{row['ece_cal']}  AUROC {row['auroc_uncal']}→{row['auroc_cal']}",
          flush=True)


def main():
    made = 0
    for kind, layer, feats, multiclass in UNITS:
        out = OUTPUTS / f"model_brfsscal_core_{kind}_{layer}_lgbm.joblib"
        if out.exists():
            continue
        if time.time() - START > BUDGET_S:
            print(f"bütçe doldu; {made} model. Devam için tekrar çağır.", flush=True)
            return
        X, y = make_xy(core(), feats, multiclass)
        Xs, ys = subsample(X, y)
        cal = CalibratedClassifierCV(
            Pipeline([("pre", make_preprocessor(feats)),
                      ("clf", model_factory("lightgbm", multiclass))]),
            method=METHOD, cv=5).fit(Xs[feats], ys)
        joblib.dump(cal, out)
        made += 1
        print(f"saved {out.name}  (fit n={len(Xs)})", flush=True)
    # tüm modeller bitti → değerlendirme (bir kez)
    if all((OUTPUTS / f"model_brfsscal_core_{k}_{l}_lgbm.joblib").exists()
           for k, l, _, _ in UNITS):
        if not (FIGURES / "calibration_brfss_lgbm.png").exists():
            if time.time() - START <= BUDGET_S:
                eval_binary_l3()
        print("TÜM BRFSS KALİBRE MODELLERİ HAZIR.", flush=True)


if __name__ == "__main__":
    main()
