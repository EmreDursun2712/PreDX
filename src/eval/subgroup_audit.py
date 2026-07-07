"""Alt-grup eşitlik denetimi — NHANES çok-döngü, binary başlık modeli (L3).

Modelin held-out test seti (SEED=42, %20) üzerinde; yetişkinler (18+) için
ırk, cinsiyet ve yaş grubu bazında ayrı ayrı:
  - AUROC (ayrıştırma), Brier (kalibrasyon hatası), balanced accuracy (eşik 0.5)
Çıktı: tablo (CSV) + 3 panelli çubuk grafik (genel referans çizgileriyle).

Çalıştırma:  python -m src.eval.subgroup_audit
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import FIGURES, NHANES_LAYERS_MAIN, NHANES_LEAKAGE, NHANES_PROC, OUTPUTS, SEED

DIAG = {"doctor_diabetes", "doctor_prediabetes", "health_risk_diabetes",
        "insulin_now", "diabetes_pills"}
RACE_TR = {1: "Meksika kökenli", 2: "Diğer Hispanik", 3: "Beyaz (NH)",
           4: "Siyahi (NH)", 6: "Asyalı (NH)", 7: "Diğer/Çok ırklı"}
SEX_TR = {1: "Erkek", 2: "Kadın"}
MIN_N = 30  # AUROC için minimum alt-grup büyüklüğü


def age_group(a):
    if a <= 40: return "18–40"
    if a <= 60: return "41–60"
    return "60+"


def metrics(y, p):
    y = np.asarray(y).astype(int); p = np.asarray(p)
    pred = (p >= 0.5).astype(int)
    n = len(y); pos = int(y.sum())
    auroc = (roc_auc_score(y, p) if (0 < pos < n and n >= MIN_N) else np.nan)
    return {
        "n": n, "pozitif_oran": round(y.mean(), 3),
        "AUROC": round(auroc, 3) if not np.isnan(auroc) else np.nan,
        "Brier": round(brier_score_loss(y, p), 3),
        "Balanced_Acc": round(balanced_accuracy_score(y, pred), 3) if 0 < pos < n else np.nan,
    }


def main():
    df = pd.read_csv(NHANES_PROC / "nhanes_all_cycles_main_imputed.csv")
    # raporlanan binary L3 split'i birebir yeniden üret
    feats_all = sorted(set(sum(NHANES_LAYERS_MAIN.values(), [])))
    feats_all = [c for c in feats_all if c in df.columns]
    X = df[feats_all].copy()
    y = df["target_binary"].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20,
                                              stratify=y, random_state=SEED)
    L3 = [f for f in NHANES_LAYERS_MAIN["L3_+lifestyle"]
          if f not in NHANES_LEAKAGE and f not in DIAG]
    pipe = joblib.load(OUTPUTS / "model_nhanes_mc_main_binary_L3_+lifestyle_lgbm.joblib")
    p_te = pipe.predict_proba(X_te[L3])[:, list(pipe.classes_).index(1)]

    te = X_te.copy()
    te["_y"] = y_te.values
    te["_p"] = p_te
    te = te[te["age"] >= 18].copy()   # yetişkinler

    rows = []
    ov = metrics(te["_y"], te["_p"]); ov.update(boyut="GENEL", grup="Tüm yetişkinler")
    rows.append(ov)
    for code, lab in SEX_TR.items():
        sub = te[te["sex"] == code]
        if len(sub): rows.append({**metrics(sub["_y"], sub["_p"]), "boyut": "Cinsiyet", "grup": lab})
    for code, lab in RACE_TR.items():
        sub = te[te["race"] == code]
        if len(sub): rows.append({**metrics(sub["_y"], sub["_p"]), "boyut": "Irk", "grup": lab})
    for g in ["18–40", "41–60", "60+"]:
        sub = te[te["age"].apply(age_group) == g]
        if len(sub): rows.append({**metrics(sub["_y"], sub["_p"]), "boyut": "Yaş grubu", "grup": g})

    res = pd.DataFrame(rows)[["boyut", "grup", "n", "pozitif_oran",
                              "AUROC", "Brier", "Balanced_Acc"]]
    out_csv = OUTPUTS / "subgroup_equity_mc.csv"
    res.to_csv(out_csv, index=False)
    print(res.to_string(index=False))

    # disparity (maks-min) her boyut için
    print("\nAlt-grup farkı (maks − min):")
    for dim in ["Cinsiyet", "Irk", "Yaş grubu"]:
        d = res[res.boyut == dim]
        for met in ["AUROC", "Brier", "Balanced_Acc"]:
            vals = d[met].dropna()
            if len(vals) > 1:
                print(f"  {dim:10s} {met:13s} Δ = {vals.max()-vals.min():.3f}")

    # --- çubuk grafik: 3 panel ---
    plot = res[res.boyut != "GENEL"].copy()
    dim_color = {"Cinsiyet": "#3b82f6", "Irk": "#f59e0b", "Yaş grubu": "#22c55e"}
    colors = plot["boyut"].map(dim_color).tolist()
    labels = [f"{g}\n(n={n})" for g, n in zip(plot["grup"], plot["n"])]
    overall = {m: ov[m] for m in ["AUROC", "Brier", "Balanced_Acc"]}

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    for ax, met, ttl in zip(axes, ["AUROC", "Brier", "Balanced_Acc"],
                            ["AUROC (ayrıştırma — yüksek iyi)",
                             "Brier (kalibrasyon hatası — düşük iyi)",
                             "Balanced Accuracy (eşik 0.5 — yüksek iyi)"]):
        vals = plot[met].values
        ax.bar(range(len(plot)), vals, color=colors, edgecolor="#222")
        ax.axhline(overall[met], ls="--", color="#888",
                   label=f"Genel = {overall[met]}")
        for i, v in enumerate(vals):
            if not np.isnan(v):
                ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel(met); ax.set_title(ttl, fontsize=10, loc="left")
        ax.legend(fontsize=8, loc="lower right"); ax.grid(axis="y", alpha=.2)
    axes[-1].set_xticks(range(len(plot)))
    axes[-1].set_xticklabels(labels, fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in dim_color.values()]
    axes[0].legend(handles, list(dim_color.keys()) + ["Genel"],
                   fontsize=8, loc="lower left", ncol=2)
    fig.suptitle("Alt-grup eşitlik denetimi — NHANES çok-döngü (binary L3, yetişkin test seti)",
                 fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    out_png = FIGURES / "subgroup_equity_mc.png"
    plt.savefig(out_png, dpi=120); plt.close()
    print(f"\nyazıldı: {out_csv.name}, figures/{out_png.name}")


if __name__ == "__main__":
    main()
