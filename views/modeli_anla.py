"""Modeli Anla / Understand the Model — iki dilli sayfa (TR/EN).
Modeller ne kullanır, hangi faktörler etkili, katman mantığı ve sınırlamalar."""
import sys
from pathlib import Path

import warnings
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.app import i18n

FIG_TR = ROOT / "outputs" / "figures" / "feature_importance_rf.png"
FIG_EN = ROOT / "outputs" / "figures" / "feature_importance_rf_en.png"

i18n.language_selector()
EN = i18n.lang() == "en"

st.markdown("""
<style>
.block-container {max-width: 860px; padding-top: 2.2rem;}
.app-title {font-size: 1.7rem; font-weight: 700; margin-bottom: .2rem;}
.app-sub {color: #9aa3b2; font-size: .95rem; margin-bottom: 1.2rem;}
.section-h {font-size: 1.05rem; font-weight: 700; color:#e6e9ef; margin: 24px 0 6px 0;}
.note {color:#9aa3b2; font-size:.85rem; margin-top:4px;}
table.feat {border-collapse:collapse; width:100%; font-size:.9rem;}
table.feat th, table.feat td {border:1px solid #232a38; padding:7px 10px; text-align:center;}
table.feat th {background:#161b26; color:#cdd4e0; font-weight:600;}
table.feat td.f {text-align:left; color:#c2c9d6;}
.yes {color:#22c55e; font-weight:700;}
.no {color:#5b6472; font-weight:700;}
.warn {color:#f59e0b;}
.layer-tag {display:inline-block; min-width:34px; font-weight:700; color:#3b82f6;}
hr {border-color:#222a38;}
.lim {color:#c2c9d6; font-size:.95rem; line-height:1.7;}
.perf-box {border-radius:14px; padding:16px 18px; margin:6px 0 18px 0; background:#0f1a16;
  border:1px solid #1f3a30; border-left:5px solid #22c55e;}
.perf-top {font-size:.95rem; font-weight:700; color:#e6e9ef;}
.perf-auroc {font-size:1.6rem; font-weight:800; color:#22c55e; margin:2px 0;}
.perf-line {color:#c2c9d6; font-size:.9rem; margin-top:4px;}
.notbox {border-radius:14px; padding:16px 18px; margin:20px 0 8px 0; background:#1d1113;
  border:1px solid #4a2230; border-left:5px solid #ef4444;}
.notbox .x {color:#ef4444; font-weight:700;}
.notbox .ok {color:#22c55e; font-weight:700;}
.eqbox {border-radius:12px; padding:12px 14px; margin:8px 0; background:#10151f;
  border:1px solid #232a38; border-left:4px solid #f59e0b; font-size:.86rem; color:#c2c9d6; line-height:1.6;}
.refs {font-size:.78rem; color:#7f8a9c; line-height:1.8;}
</style>
""", unsafe_allow_html=True)

st.markdown(f'<div class="app-title">📘 {"Understand the Model" if EN else "Modeli Anla"}</div>',
            unsafe_allow_html=True)
st.markdown('<div class="app-sub">' +
            ("Which inputs does this tool use, which factors affect risk the most, "
             "and what are its limits?" if EN else
             "Bu araç hangi bilgileri kullanır, hangi faktörler riski en çok etkiler "
             "ve sınırları nelerdir?") + '</div>', unsafe_allow_html=True)

# ---- performans kutusu (NHANES-MC + BRFSS) ----
st.markdown(
    '<div class="perf-box">'
    f'<div class="perf-top">{"How good is this model?" if EN else "Bu model ne kadar iyi?"}</div>'
    '<div class="perf-auroc">AUROC 0.835</div>'
    f'<div class="perf-line"><b>NHANES-MC</b> binary L3 · {"Bootstrap 95% CI" if EN else "Bootstrap %95 güven aralığı"}: '
    '<b>[0.826 – 0.843]</b></div>'
    f'<div class="perf-line"><b>BRFSS</b> binary L3 ({"1.7M people" if EN else "1.7M kişi"}) · '
    f'AUROC <b>0.805</b> · {"95% CI" if EN else "%95 GA"} <b>[0.804 – 0.807]</b></div>'
    f'<div class="perf-line">{"Comparison" if EN else "Karşılaştırma"}: <b>FINDRISC</b> '
    f'({"clinical-standard screening tool" if EN else "klinik standart tarama aracı"}) ~0.74–0.78</div>'
    f'<div class="perf-line">{"Random guess = 0.50 · perfect = 1.0. Both models perform <b>at or above clinical screening tools</b>." if EN else "Rastgele tahmin = 0.50 · kusursuz = 1.0. Her iki model de <b>klinik tarama araçlarının düzeyinde veya üzerinde</b> performans gösteriyor."}</div>'
    '</div>', unsafe_allow_html=True)

# ---------------- 1. Her model ne kullanır? ----------------
st.markdown(f'<div class="section-h">{"1. Which inputs does each model use?" if EN else "1. Her model hangi bilgileri kullanır?"}</div>',
            unsafe_allow_html=True)

FEATURES = [
    ("Yaş", "Age", 1, 1, 1, None),
    ("Cinsiyet", "Sex", 1, 1, 1, None),
    ("BMI", "BMI", 1, 1, 1, None),
    ("Bel çevresi", "Waist", 0, 1, 1, None),
    ("Eğitim", "Education", 1, 1, 1, None),
    ("Gelir", "Income", 1, 1, 1, None),
    ("Sigara", "Smoking", 1, 1, 1, None),
    ("Alkol", "Alcohol", 1, 1, 1, None),
    ("Fiziksel aktivite", "Physical activity", 1, 1, 1, None),
    ("Uyku", "Sleep", 0, 1, 1, None),
    ("Genel sağlık", "General health", 1, 0, 0, None),
    ("Ailede diyabet öyküsü", "Family history of diabetes", 0, 1, 1, "fam"),
    ("Kalp hastalığı", "Heart disease", 1, 1, 1, None),
    ("Felç", "Stroke", 1, 1, 1, None),
    ("Tansiyon", "Blood pressure", 0, 1, 1, "clin"),
    ("Kolesterol", "Cholesterol", 0, 1, 1, "clin"),
    ("HbA1c", "HbA1c", 0, 0, 0, "target"),
]


def cell(v, warn=False):
    if v:
        return '<span class="yes">✓</span>'
    mark = ' <span class="warn">⚠</span>' if warn else ''
    return f'<span class="no">✗</span>{mark}'


rows = ""
for name_tr, name_en, b, j, mc, tag in FEATURES:
    name = name_en if EN else name_tr
    sup = ' <sup>*</sup>' if tag == "target" else (' <sup>¹</sup>' if tag == "clin" else "")
    rows += (f'<tr><td class="f">{name}{sup}</td>'
             f'<td>{cell(b, tag == "fam")}</td><td>{cell(j)}</td><td>{cell(mc)}</td></tr>')

st.markdown(
    f'<table class="feat"><tr><th style="text-align:left">{"Feature" if EN else "Özellik"}</th>'
    '<th>BRFSS</th><th>NHANES-J</th><th>NHANES-MC</th></tr>' + rows + '</table>',
    unsafe_allow_html=True)

if EN:
    note1 = ('<div class="note">'
             '<sup>*</sup> <b>HbA1c</b>: the target — it defines the diagnosis and is <b>never a model input</b> '
             '(✗ in all three models). This is what makes the tool a real prediction, not a "cheat sheet".<br>'
             '<sup>¹</sup> <b>Blood pressure / Cholesterol</b>: used in NHANES models only at the clinical layer (L4), '
             'if you enter those values.<br>'
             '<span class="warn">⚠</span> <b>Family history of diabetes (BRFSS)</b>: BRFSS does not include this factor. '
             'If you have a family history, your <b>true risk may be higher than shown</b>; this factor is handled in the '
             'NHANES section.<br>'
             '<span class="note">Note: heart disease and stroke are present in <b>all three models, BRFSS included</b>.</span>'
             '</div>')
else:
    note1 = ('<div class="note">'
             '<sup>*</sup> <b>HbA1c</b>: Hedef değişken — tanıyı tanımlar, <b>asla model girdisi değildir</b> '
             '(üç modelde de ✗). Bu, aracın bir "kopya" değil gerçek bir tahmin olmasını sağlar.<br>'
             '<sup>¹</sup> <b>Tansiyon / Kolesterol</b>: NHANES modellerinde yalnızca klinik katmanda (L4), '
             'sen bu değerleri girersen kullanılır.<br>'
             '<span class="warn">⚠</span> <b>Ailede diyabet öyküsü (BRFSS)</b>: BRFSS bu faktörü içermez. '
             'Ailende diyabet varsa <b>gerçek riskin gösterilenden yüksek olabilir</b>; bu faktörün '
             'işlendiği yer NHANES bölümüdür.<br>'
             '<span class="note">Not: Kalp hastalığı ve felç <b>BRFSS dahil üç modelde de</b> vardır.</span>'
             '</div>')
st.markdown(note1, unsafe_allow_html=True)

# ---------------- 2. En etkili faktörler ----------------
st.markdown(f'<div class="section-h">{"2. Which factors affect risk the most?" if EN else "2. Hangi faktörler riski en çok etkiliyor?"}</div>',
            unsafe_allow_html=True)
fig = FIG_EN if (EN and FIG_EN.exists()) else FIG_TR
if fig.exists():
    st.image(str(fig), width=720)
else:
    st.info("Importance chart not found." if EN else "Önem grafiği bulunamadı.")
st.markdown('<div class="note">' +
            ("These values show statistical association, <b>not medical causation</b>. "
             "(Random Forest, NHANES multi-cycle lifestyle model — clinical labs excluded.)" if EN else
             "Bu değerler istatistiksel ilişkiyi gösterir, <b>tıbbi nedensellik değildir</b>. "
             "(Random Forest, NHANES çok-döngü yaşam tarzı modeli — klinik lab hariç.)") + '</div>',
            unsafe_allow_html=True)

# ---------------- 3. Katman mantığı (NHANES-MC + BRFSS) ----------------
st.markdown(f'<div class="section-h">{"3. Layer logic — what happens as information is added?" if EN else "3. Katman mantığı — bilgi eklendikçe ne oluyor?"}</div>',
            unsafe_allow_html=True)
if EN:
    LAYERS = [
        ("L1", "Demographics (age, sex, ethnicity)", "0.793", "0.700"),
        ("L2", "+ Body measures (BMI, waist)", "0.821", "0.760"),
        ("L3", "+ Lifestyle (smoking, alcohol, activity, sleep, family history, heart disease/stroke)", "0.835", "0.805"),
        ("L4", "+ Clinical (blood pressure, cholesterol, triglycerides)", "when clinical data entered", "— (no clinical)"),
    ]
    cols = ("Layer", "Added information", "AUROC (NHANES-MC)", "AUROC (BRFSS)")
    cap = ("Each layer adds information. AUROC gains — <b>NHANES-MC</b>: L1→L2 +0.028, L2→L3 +0.014; "
           "<b>BRFSS</b>: L1→L2 +0.060, L2→L3 +0.045. BRFSS has no clinical layer (L4). "
           "AUROC: 0.5 = coin flip, 1.0 = perfect separation.")
else:
    LAYERS = [
        ("L1", "Demografik (yaş, cinsiyet, etnik köken)", "0.793", "0.700"),
        ("L2", "+ Vücut ölçüleri (BMI, bel çevresi)", "0.821", "0.760"),
        ("L3", "+ Yaşam tarzı (sigara, alkol, aktivite, uyku, aile öyküsü, kalp hastalığı/felç)", "0.835", "0.805"),
        ("L4", "+ Klinik (tansiyon, kolesterol, trigliserid)", "klinik veri girilince", "— (klinik yok)"),
    ]
    cols = ("Katman", "Eklenen bilgi", "AUROC (NHANES-MC)", "AUROC (BRFSS)")
    cap = ("Her katman bilgi ekler. AUROC kazanımları — <b>NHANES-MC</b>: L1→L2 +0.028, L2→L3 +0.014; "
           "<b>BRFSS</b>: L1→L2 +0.060, L2→L3 +0.045. BRFSS'te klinik katman (L4) yoktur. "
           "AUROC: 0.5 = yazı-tura, 1.0 = kusursuz ayrıştırma.")
lrows = ""
for lay, grp, mc, br in LAYERS:
    lrows += (f'<tr><td><span class="layer-tag">{lay}</span></td>'
              f'<td class="f">{grp}</td><td>{mc}</td>'
              f'<td style="color:#9aa3b2">{br}</td></tr>')
st.markdown(
    f'<table class="feat"><tr><th>{cols[0]}</th><th style="text-align:left">{cols[1]}</th>'
    f'<th>{cols[2]}</th><th>{cols[3]}</th></tr>' + lrows + '</table>', unsafe_allow_html=True)
st.markdown(f'<div class="note">{cap}</div>', unsafe_allow_html=True)

st.markdown('<div class="eqbox">' +
            ("⚖️ <b>Subgroup equity:</b> Model performance was tested by race, sex and age group. "
             "In the <b>Black (NH)</b> group AUROC is 0.792 [0.771–0.811] vs. overall 0.820 [0.812–0.829] — "
             "the intervals do not overlap, an <b>equity signal worth monitoring</b>. For the 60+ group, "
             "group-specific threshold optimization is advised due to a base-rate effect." if EN else
             "⚖️ <b>Alt-grup eşitliği:</b> Model performansı ırk, cinsiyet ve yaş grubu bazında test edildi. "
             "<b>Siyahi (NH)</b> grubunda AUROC 0.792 [0.771–0.811], genel AUROC 0.820 [0.812–0.829] — "
             "aralıklar örtüşmüyor, <b>izlenmesi gereken bir eşitlik sinyali</b>. 60+ yaş grubunda taban-oran "
             "etkisi nedeniyle grup-özel eşik optimizasyonu önerilir.") + '</div>', unsafe_allow_html=True)

# ---------------- 4. Sınırlamalar ----------------
if EN:
    notbox = ('<div class="notbox">'
              '<div style="font-weight:700;color:#e6e9ef;margin-bottom:6px">What this tool is NOT</div>'
              '<div><span class="x">❌</span> Not a medical diagnosis</div>'
              '<div><span class="x">❌</span> Not a replacement for an HbA1c test</div>'
              '<div><span class="x">❌</span> Not a replacement for medical advice</div>'
              '<div style="margin-top:4px"><span class="ok">✅</span> If your risk is High or Moderate, '
              'we recommend seeing a clinician for an HbA1c test.</div></div>')
    lim = ('<ul class="lim">'
           '<li>Models are trained on <b>US data</b>; no external validation for Türkiye.</li>'
           '<li>Survey weights were not used; estimates are <b>not population-representative</b>.</li>'
           '<li>The BRFSS model lacks <b>family history</b> and some inputs (waist, clinical labs).</li>'
           '<li>This is a <b>screening estimate, not a medical diagnosis</b>.</li></ul>')
    refs = ('<div class="refs">'
            '• BRFSS: CDC Behavioral Risk Factor Surveillance System, 2020–2023<br>'
            '• NHANES: CDC/NCHS National Health and Nutrition Examination Survey, 2005–2023<br>'
            '• ADA HbA1c thresholds: American Diabetes Association, Standards of Care, 2023<br>'
            '• FINDRISC comparison: Lindström &amp; Tuomilehto, Diabetes Care 2003</div>')
else:
    notbox = ('<div class="notbox">'
              '<div style="font-weight:700;color:#e6e9ef;margin-bottom:6px">Bu araç ne DEĞİLDİR?</div>'
              '<div><span class="x">❌</span> Tıbbi teşhis değildir</div>'
              '<div><span class="x">❌</span> HbA1c testinin yerini tutmaz</div>'
              '<div><span class="x">❌</span> Doktor önerisinin yerini tutmaz</div>'
              '<div style="margin-top:4px"><span class="ok">✅</span> Yüksek veya Orta risk çıkarsa, '
              'HbA1c testi için bir hekime başvurmanızı öneririz.</div></div>')
    lim = ('<ul class="lim">'
           '<li>Modeller <b>ABD verisiyle</b> eğitilmiştir; Türkiye için dış doğrulama yapılmamıştır.</li>'
           '<li>Anket (survey) ağırlıkları kullanılmamıştır; tahminler <b>nüfus-temsili değildir</b>.</li>'
           '<li>BRFSS modeli <b>aile öyküsü</b> ve bazı bilgileri (bel çevresi, klinik lab) içermez.</li>'
           '<li>Bu araç bir <b>tarama tahminidir, tıbbi teşhis değildir</b>.</li></ul>')
    refs = ('<div class="refs">'
            '• BRFSS: CDC Behavioral Risk Factor Surveillance System, 2020–2023<br>'
            '• NHANES: CDC/NCHS National Health and Nutrition Examination Survey, 2005–2023<br>'
            '• ADA HbA1c eşikleri: American Diabetes Association, Standards of Care, 2023<br>'
            '• FINDRISC karşılaştırması: Lindström &amp; Tuomilehto, Diabetes Care 2003</div>')

st.markdown(notbox, unsafe_allow_html=True)
st.markdown(f'<div class="section-h">{"4. Limitations" if EN else "4. Sınırlamalar"}</div>', unsafe_allow_html=True)
st.markdown(lim, unsafe_allow_html=True)
st.markdown(f'<div class="section-h">{"References" if EN else "Referanslar"}</div>', unsafe_allow_html=True)
st.markdown(refs, unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)
try:
    st.page_link("views/risk.py", label=("← Back to risk estimate" if EN else "← Risk tahminine dön"), icon="🩺")
except Exception:
    st.caption("← Use the left menu to go back." if EN else "← Risk tahminine dönmek için soldaki menüyü kullan.")
