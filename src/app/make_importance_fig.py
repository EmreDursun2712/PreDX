"""NHANES çok-döngü yaşam tarzı (L3, klinik HARİÇ) Random Forest özellik önemi grafiği.
İki dilde üretir: feature_importance_rf.png (TR) ve feature_importance_rf_en.png (EN).
One-hot sütunları orijinal özelliğe toplanır, % olarak normalize edilir.
"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import FIGURES, NHANES_CATEGORICAL, NHANES_PROC, SEED

# App L3 = yaşam tarzı, KLİNİK YOK (uygulamanın gerçekte kullandığı tarama katmanı)
FEATS = ["age", "sex", "race", "BMI", "waist", "education", "income_poverty_ratio",
         "smoker", "drinks_per_day", "phys_active_vigorous", "phys_active_moderate",
         "sleep_hours", "family_hx_diabetes", "had_chf", "had_chd", "had_stroke",
         "possibly_pregnant"]

LABELS = {
    "age": ("Yaş", "Age"), "sex": ("Cinsiyet", "Sex"), "race": ("Etnik köken", "Ethnicity"),
    "BMI": ("BMI", "BMI"), "waist": ("Bel çevresi", "Waist"),
    "education": ("Eğitim", "Education"), "income_poverty_ratio": ("Gelir", "Income"),
    "smoker": ("Sigara", "Smoking"), "drinks_per_day": ("Alkol", "Alcohol"),
    "phys_active_vigorous": ("Yoğun aktivite", "Vigorous activity"),
    "phys_active_moderate": ("Orta aktivite", "Moderate activity"),
    "sleep_hours": ("Uyku", "Sleep"), "family_hx_diabetes": ("Aile öyküsü", "Family history"),
    "had_chf": ("Kalp yetmezliği", "Heart failure"), "had_chd": ("Kalp hastalığı", "Heart disease"),
    "had_stroke": ("Felç", "Stroke"), "possibly_pregnant": ("Gebelik", "Pregnancy"),
}
TITLE = ("NHANES çok-döngü yaşam tarzı modeli — özellik önemi (Random Forest)",
         "NHANES multi-cycle lifestyle model — feature importance (Random Forest)")
XLAB = ("Göreli önem (%)", "Relative importance (%)")

df = pd.read_csv(NHANES_PROC / "nhanes_all_cycles_main_imputed.csv")
feats = [c for c in FEATS if c in df.columns]
X, y = df[feats].copy(), df["target_binary"].astype(int)
cat = [c for c in feats if c in NHANES_CATEGORICAL]
num = [c for c in feats if c not in NHANES_CATEGORICAL]
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat),
])
Xt = pre.fit_transform(X)
rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                            class_weight="balanced", random_state=SEED)
rf.fit(Xt, y)

# one-hot sütun adlarını orijinal özelliğe eşle
names = list(num) + list(pre.named_transformers_["cat"].named_steps["ohe"].get_feature_names_out(cat))
imp = rf.feature_importances_
agg: dict[str, float] = {}
for n, v in zip(names, imp):
    base = n
    if n not in num:                       # "race_2" -> "race"
        base = n.rsplit("_", 1)[0]
        if base not in feats:
            base = next((c for c in cat if n.startswith(c + "_")), n)
    agg[base] = agg.get(base, 0.0) + v
total = sum(agg.values())
agg = {k: 100 * v / total for k, v in agg.items()}
order = sorted(agg, key=lambda k: agg[k])  # küçükten büyüğe (barh alttan üste)

for li, (suffix) in enumerate(["", "_en"]):
    labels = [LABELS.get(k, (k, k))[li] for k in order]
    vals = [agg[k] for k in order]
    fig, ax = plt.subplots(figsize=(9, 6.2), dpi=130)
    fig.patch.set_facecolor("#0e1117"); ax.set_facecolor("#0e1117")
    colors = ["#22c55e" if v >= max(vals) * 0.55 else "#3b82f6" if v >= max(vals) * 0.25
              else "#64748b" for v in vals]
    ax.barh(labels, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * 0.01, i, f"{v:.0f}%", va="center", color="#cdd4e0", fontsize=9)
    ax.set_title(TITLE[li], color="#e6e9ef", fontsize=12, pad=12)
    ax.set_xlabel(XLAB[li], color="#9aa3b2", fontsize=10)
    ax.tick_params(colors="#cdd4e0", labelsize=10)
    for s in ax.spines.values():
        s.set_color("#232a38")
    ax.set_xlim(0, max(vals) * 1.15)
    plt.tight_layout()
    out = FIGURES / f"feature_importance_rf{suffix}.png"
    fig.savefig(out, facecolor=fig.get_facecolor()); plt.close(fig)
    print("saved", out.name, "| top:", labels[-1], f"{vals[-1]:.0f}%", "|", labels[-2], f"{vals[-2]:.0f}%")
