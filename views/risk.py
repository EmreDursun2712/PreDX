"""Diyabet Risk Tahmin Aracı — Streamlit (TR/EN). Çekirdek mantık predict_core'da."""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.app import i18n
from src.app.predict_core import (
    ACTIVITY,
    EDU,
    GENHEALTH,
    INCOME,
    LAYER_TR,
    RACE,
    SMOKE,
    has_clinical,
    predict_all,
    waist_expected_range,
)

t = i18n.t

i18n.language_selector()
EN = lambda: i18n.lang() == "en"

CLASS_TR = {"Normal": "Normal", "Prediabetes": "Prediyabet", "Diabetes": "Diyabet"}
CLASS_COLOR = {"Normal": "#22c55e", "Prediabetes": "#f59e0b", "Diabetes": "#ef4444"}

BRFSS_PREVALENCE = 0.159
LOW_CUT = round(1.25 * BRFSS_PREVALENCE, 2)
HIGH_CUT = round(2.50 * BRFSS_PREVALENCE, 2)


def headline_binary(at_risk, calibrated=True):
    """BRFSS L3 binary olasılıktan risk bandı (dile duyarlı)."""
    p = i18n.pct(at_risk); pv = i18n.pct(BRFSS_PREVALENCE); en = EN()
    if calibrated:
        if at_risk < LOW_CUT:
            note = (f"Low risk ({p}) — at or below the population average (~{pv})."
                    if en else f"Risk düşük ({p}) — nüfus ortalamasının (~{pv}) altında/yakınında.")
            return t("Düşük risk"), "#22c55e", note
        if at_risk < HIGH_CUT:
            note = (f"Above the average (~{pv}) ({p}). Follow-up and testing advised."
                    if en else f"Risk ortalamanın (~{pv}) üzerinde ({p}). Takip ve test önerilir.")
            return t("Orta risk"), "#f59e0b", note
        note = (f"High risk ({p}, ~2.5× the average). See a clinician and get an HbA1c/glucose test."
                if en else f"Risk yüksek ({p}, ortalamanın ~2.5 katı üzeri). "
                           f"Bir hekime danışıp HbA1c/glikoz testi yaptır.")
        return t("Yüksek risk"), "#ef4444", note
    # kalibresiz (şişkin skor) — eski sabit eşikler
    if at_risk >= 0.70:
        return t("Yüksek risk"), "#ef4444", (f"High at-risk probability ({p})." if en
                                             else f"Riskli olma olasılığı yüksek ({p}).")
    if at_risk >= 0.50:
        return t("Orta risk"), "#f97316", (f"Notable at-risk probability ({p})." if en
                                           else f"Riskli olma olasılığı belirgin ({p}).")
    if at_risk >= 0.40:
        return t("Sınırda"), "#f59e0b", (f"Borderline risk ({p})." if en else f"Risk sınırda ({p}).")
    return t("Normal"), "#22c55e", (f"Risk looks low ({p})." if en else f"Risk düşük görünüyor ({p}).")


def bmi_label(height_cm, weight_kg):
    if not height_cm or not weight_kg:
        return None, None
    b = weight_kg / (height_cm / 100.0) ** 2
    if b < 18.5:   cat, col = "Zayıf", "#f59e0b"
    elif b < 25:   cat, col = "Normal kilolu", "#22c55e"
    elif b < 30:   cat, col = "Fazla kilolu", "#f59e0b"
    elif b < 35:   cat, col = "Obez (1. derece)", "#ef4444"
    elif b < 40:   cat, col = "Obez (2. derece)", "#ef4444"
    else:          cat, col = "Aşırı obez", "#ef4444"
    return round(b, 1), (cat, col)


def ada_reference(glucose, hba1c):
    if hba1c is not None:
        cat = "Diabetes" if hba1c >= 6.5 else "Prediabetes" if hba1c >= 5.7 else "Normal"
        return cat, ("HbA1c " + (f"{hba1c:g}%" if EN() else f"%{hba1c:g}"))
    if glucose is not None:
        cat = "Diabetes" if glucose >= 126 else "Prediabetes" if glucose >= 100 else "Normal"
        return cat, (f"fasting glucose {glucose:g} mg/dL" if EN()
                      else f"açlık glukoz {glucose:g} mg/dL")
    return None


st.markdown("""
<style>
.block-container {max-width: 820px; padding-top: 1.2rem;}
.app-title {font-size: 1.7rem; font-weight: 700; margin-bottom: .2rem;}
.app-sub {color: #9aa3b2; font-size: .95rem; margin-bottom: 1.2rem;}
.result-card {border-radius: 18px; padding: 30px 26px; margin: 6px 0 10px 0;
  background: #131822; border: 1px solid #232a38; border-left: 6px solid var(--accent); text-align: center;}
.result-label {color:#9aa3b2; font-size:.85rem; letter-spacing:.14em; text-transform:uppercase; margin-bottom:10px;}
.result-class {font-size:3.0rem; font-weight:800; line-height:1.05; color:var(--accent);}
.result-sub {color:#c2c9d6; font-size:1rem; margin-top:10px;}
.ref-box {border-radius:12px; padding:14px 16px; margin:4px 0 6px 0; background:#10151f;
  border:1px solid #232a38; border-left:4px solid var(--accent);}
.ref-top {font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; color:#7f8a9c;}
.ref-main {font-size:1.05rem; font-weight:600; color:var(--accent); margin-top:2px;}
.ref-sub {font-size:.82rem; color:#8a93a3; margin-top:3px;}
.bmi-chip {display:inline-block; padding:6px 12px; border-radius:10px; margin-top:4px;
  background:#131822; border:1px solid #232a38; font-size:.9rem;}
.dist-name {font-size:.92rem; color:#c2c9d6;}
.dist-pct {font-size:.92rem; color:#e6e9ef; font-weight:600; text-align:right;}
.bar-track {background:#202736; border-radius:999px; height:9px; width:100%;}
.bar-fill {height:9px; border-radius:999px;}
.section-h {font-size:.8rem; letter-spacing:.12em; text-transform:uppercase; color:#7f8a9c; margin:22px 0 8px 0;}
.grp-h {font-size:.92rem; font-weight:600; color:#cdd4e0; margin:10px 0 2px 0;}
hr {border-color:#222a38;}
</style>
""", unsafe_allow_html=True)

st.markdown(f'<div class="app-title">{t("🩺 Diyabet Risk Tahmini")}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="app-sub">{t("Birkaç bilgini gir, modelin tahminini gör. Bu bir tarama aracıdır, tıbbi teşhis değildir.")}</div>',
            unsafe_allow_html=True)

# ============================ GİRİŞ ============================
c1, c2 = st.columns(2)
with c1:
    if "age_s" not in st.session_state:
        st.session_state.age_s = 45; st.session_state.age_n = 45
    def _age_s2n(): st.session_state.age_n = st.session_state.age_s
    def _age_n2s(): st.session_state.age_s = st.session_state.age_n
    ac1, ac2 = st.columns([2, 1])
    ac1.slider(t("Yaş"), 18, 80, key="age_s", on_change=_age_s2n)
    ac2.number_input(t("Yaş (manuel)"), 18, 80, key="age_n", on_change=_age_n2s, label_visibility="hidden")
    age = st.session_state.age_s
    sex = st.radio(t("Cinsiyet"), ["Erkek", "Kadın"], horizontal=True, format_func=t)
    race = st.selectbox(t("Etnik köken"), list(RACE.keys()), format_func=t)
    height = st.number_input(t("Boy (cm)"), 120, 220, 170)
    weight = st.number_input(t("Kilo (kg)"), 35, 250, 75)
    bval, binfo = bmi_label(height, weight)
    if binfo:
        st.markdown(f'<div class="bmi-chip">BMI: <b>{bval}</b> — '
                    f'<span style="color:{binfo[1]}">{t(binfo[0])}</span></div>', unsafe_allow_html=True)
with c2:
    education = st.selectbox(t("Eğitim"), list(EDU.keys()), index=1, format_func=t)
    income = st.selectbox(t("Gelir düzeyi (asgari ücrete göre)"), list(INCOME.keys()), index=1, format_func=t)
    smoke = st.selectbox(t("Sigara"), list(SMOKE.keys()), format_func=t)
    activity = st.select_slider(t("Fiziksel aktivite"), ACTIVITY, value="Orta düzey", format_func=t)
    gen = st.selectbox(t("Genel sağlığın"), list(GENHEALTH.keys()), index=2, format_func=t)

c3, c4 = st.columns(2)
with c3:
    sleep = st.slider(t("Günlük uyku (saat)"), 3, 12, 7)
    st.markdown(f'<div class="grp-h">{t("Alkol")}</div>', unsafe_allow_html=True)
    drinks_yn = st.radio(t("Alkol kullanıyor musun?"), ["Hayır", "Evet"], horizontal=True, format_func=t)
    if drinks_yn == "Evet":
        alc_days = st.number_input(t("Haftada kaç gün içiyorsun?"), 0, 7, 1)
        alc_per = st.number_input(t("İçtiğin günlerde kaç kadeh?"), 1, 10, 2)
    else:
        alc_days, alc_per = 0, 0
with c4:
    st.markdown(f'<div class="grp-h">{t("Tıbbi geçmiş")}</div>', unsafe_allow_html=True)
    family = st.checkbox(t("Ailede diyabet öyküsü"))
    heart = st.checkbox(t("Kalp hastalığı"))
    hf = st.checkbox(t("Kalp yetmezliği"))
    stroke = st.checkbox(t("Felç öyküsü"))
    pregnant = st.checkbox(t("Gebelik ihtimali (kadın, 20–44)"))

waist = st.number_input(t("Bel çevresi (cm) — opsiyonel"), min_value=0, max_value=200,
                        value=None, placeholder=t("örn. 90"))
if not waist:
    st.warning(t("Bel çevresini doldurursan tahmin daha isabetli olur."))
else:
    _wr = waist_expected_range(bval, sex)
    if _wr and not (_wr[0] <= waist <= _wr[1]):
        st.warning(
            (f"⚠️ The entered waist looks inconsistent with your BMI (for BMI {bval} the expected "
             f"range is {_wr[0]}–{_wr[1]} cm). Please check the measurement — inconsistent values can "
             f"mislead the result.") if EN() else
            (f"⚠️ Girilen bel çevresi BMI değerinizle tutarsız görünüyor (BMI {bval} için beklenen "
             f"aralık: {_wr[0]}–{_wr[1]} cm). Ölçümü kontrol edin — tutarsız değerler sonucu yanıltabilir."))

with st.expander(t("🧪 Klinik bilgiler (opsiyonel) — tansiyon, şeker, lipid")):
    st.caption(t("Bu alanlar opsiyoneldir. Son ölçüm sonuçlarını biliyorsan gir, "
                 "bilmiyorsan boş bırak. Özellikle NHANES tabanlı tahmini daha isabetli yapar."))
    st.markdown(f'<div class="grp-h">{t("A) Tansiyon")}</div>', unsafe_allow_html=True)
    st.caption(t("Örnek: **120 / 80 mmHg**. Tansiyon gün içinde değişebilir; yalnızca "
                 "yakın zamanda ölçülmüş güvenilir bir değer varsa gir."))
    bp1, bp2 = st.columns(2)
    sbp = bp1.number_input(t("Sistolik tansiyon (son ölçüm) — mmHg"), 70, 260, value=None,
                           placeholder=t("örn. 120"), help=t("Büyük tansiyon. Tipik 90–140."))
    dbp = bp2.number_input(t("Diyastolik tansiyon (son ölçüm) — mmHg"), 40, 160, value=None,
                           placeholder=t("örn. 80"), help=t("Küçük tansiyon. Tipik 60–90."))
    st.markdown(f'<div class="grp-h">{t("B) Şeker ölçümleri")}</div>', unsafe_allow_html=True)
    st.caption(t("Bu değerler tanıyı doğrudan tanımladığı için **modele girmez**; "
                 "girersen ADA klinik eşiklerine göre ayrı bir referans gösterilir."))
    sg1, sg2 = st.columns(2)
    glucose = sg1.number_input(t("Açlık glukoz — mg/dL"), 40, 500, value=None, placeholder=t("örn. 95"),
                               help=t("Normal <100, Prediyabet 100–125, Diyabet ≥126."))
    hba1c = sg2.number_input(t("HbA1c — %"), 3.0, 18.0, value=None, step=0.1, placeholder=t("örn. 5.4"),
                             help=t("Normal <5.7, Prediyabet 5.7–6.4, Diyabet ≥6.5."))
    st.markdown(f'<div class="grp-h">{t("C) Lipid paneli")}</div>', unsafe_allow_html=True)
    lp1, lp2, lp3 = st.columns(3)
    tchol = lp1.number_input(t("Total kolesterol — mg/dL"), 80, 450, value=None, placeholder=t("örn. 180"))
    hdl = lp2.number_input(t("HDL — mg/dL"), 10, 190, value=None, placeholder=t("örn. 55"))
    trig = lp3.number_input(t("Trigliserid — mg/dL"), 20, 2000, value=None, placeholder="120")

if st.button(t("Riskimi hesapla"), type="primary"):
    h = dict(age=age, sex=sex, race=race, height_cm=height, weight_kg=weight,
             waist_cm=waist, education=education, income=income, smoke=smoke,
             drinks_per_day=alc_per, alc_days_per_week=alc_days, activity=activity,
             sleep_hours=sleep, general_health=gen, family_hx=family, heart=heart,
             heart_failure=hf, stroke=stroke, pregnant=pregnant,
             sbp=sbp, dbp=dbp, total_chol=tchol, hdl=hdl, triglycerides=trig)
    st.session_state["res"] = predict_all(h)
    st.session_state["clin"] = has_clinical(h)
    st.session_state["ada"] = ada_reference(glucose, hba1c)

# ============================ SONUÇ ============================
if "res" in st.session_state:
    res = st.session_state["res"]; clin = st.session_state["clin"]; en = EN()

    def pick(ds, kind, layer):
        for r in res:
            if (r["kind"] == kind and r["dataset"] == ds and r["layer"] == layer and not r.get("skipped")):
                return r
        return None
    primary = (pick("NHANES-MC", "3class", "L4" if clin else "L3")
               or pick("NHANES-MC", "3class", "L3") or pick("NHANES-J", "3class", "L3")
               or pick("BRFSS", "3class", "L3"))
    if any(r.get("load_error") for r in res):
        st.warning("Some NHANES models failed to load (scikit-learn version mismatch). Run "
                   "**python -m src.app.rebuild_models** then restart." if en else
                   "Bazı NHANES modelleri yüklenemedi (scikit-learn sürüm uyumsuzluğu). Terminalde "
                   "**python -m src.app.rebuild_models** çalıştırıp uygulamayı yeniden başlat.")
    if primary is None:
        st.error("No model could be loaded. Run **python -m src.app.rebuild_models**." if en else
                 "Hiçbir model yüklenemedi. **python -m src.app.rebuild_models** çalıştır.")
        st.stop()

    probs = {c: primary[c] for c in ["Normal", "Prediabetes", "Diabetes"]}
    final = max(probs, key=probs.get)

    brfss_l3 = pick("BRFSS", "binary", "L3")
    if brfss_l3 is not None:
        ar_b = brfss_l3["at_risk"]
        cal_tag = (" · calibrated" if en else " · kalibre") if brfss_l3.get("calibrated") else ""
        src_line = (f"BRFSS L3{cal_tag} — lifestyle screening model (1.7M people)" if en
                    else f"BRFSS L3{cal_tag} — yaşam tarzı tarama modeli (1.7M kişi)")
    else:
        ar_b = probs["Prediabetes"] + probs["Diabetes"]
        src_line = "NHANES (BRFSS model not loaded)" if en else "NHANES (BRFSS modeli yüklenemedi)"
    label, accent, note = headline_binary(ar_b, brfss_l3.get("calibrated") if brfss_l3 else True)

    st.markdown(
        f'<div class="result-card" style="--accent:{accent}">'
        f'<div class="result-label">{t("Tahmini Sonuç · Ana Tarama (BRFSS L3)")}</div>'
        f'<div class="result-class">{label}</div>'
        f'<div class="result-sub">{note}</div></div>', unsafe_allow_html=True)

    bn = (f"Bands anchored to BRFSS prevalence (~16%): Low <{int(LOW_CUT*100)}% · "
          f"Moderate {int(LOW_CUT*100)}–{int(HIGH_CUT*100)}% · High >{int(HIGH_CUT*100)}%."
          if en else
          f"Bantlar BRFSS prevalansına (~%16) çapalı: Düşük <%{int(LOW_CUT*100)} · "
          f"Orta %{int(LOW_CUT*100)}–{int(HIGH_CUT*100)} · Yüksek >%{int(HIGH_CUT*100)}.") \
        if (brfss_l3 and brfss_l3.get("calibrated")) else ""
    st.caption(f"Source: {src_line}. The percentage is a calibrated real probability. {bn} "
                f"See the NHANES section below for the detailed 3-class breakdown." if en else
                f"Kaynak: {src_line}. Yüzde kalibre gerçek olasılıktır. {bn} "
                f"Ayrıntılı 3 sınıflı dağılım için aşağıdaki NHANES bölümüne bak.")

    ref = st.session_state.get("ada")
    if ref:
        rc, basis = ref
        sub = (f"Direct clinical class from {basis}. This is a measurement; the model does not use it."
               if en else f"{basis} değerine göre doğrudan klinik sınıf. Bu bir ölçümdür; model bu değeri kullanmaz.")
        st.markdown(f'<div class="ref-box" style="--accent:{CLASS_COLOR[rc]}">'
                    f'<div class="ref-top">{t("Klinik referans · ADA eşiği")}</div>'
                    f'<div class="ref-main">{t(CLASS_TR[rc])}</div>'
                    f'<div class="ref-sub">{sub}</div></div>', unsafe_allow_html=True)

    st.markdown(f'<div class="section-h">{t("Ayrıntılı tahmin — NHANES 3 sınıf (kalibre · ikincil)")}</div>',
                unsafe_allow_html=True)
    for c in ["Normal", "Prediabetes", "Diabetes"]:
        p = probs[c]; col = CLASS_COLOR[c]; emph = 1.0 if c == final else 0.5
        n, bar, pc = st.columns([2, 6, 1])
        n.markdown(f'<div class="dist-name" style="opacity:{emph}">{t(CLASS_TR[c])}</div>', unsafe_allow_html=True)
        bar.markdown(f'<div class="bar-track" style="margin-top:6px"><div class="bar-fill" '
                     f'style="width:{p*100:.0f}%;background:{col};opacity:{emph}"></div></div>', unsafe_allow_html=True)
        pc.markdown(f'<div class="dist-pct" style="opacity:{emph}">{i18n.pct(p)}</div>', unsafe_allow_html=True)
    used = (("L4 · clinical incl." if clin else "L3 · lifestyle (no clinical entered)") if en
            else ("L4 · klinik dahil" if clin else "L3 · yaşam tarzı (klinik veri girilmedi)"))
    st.caption(f"Source: NHANES multi-cycle, 3-class calibrated model · layer: {used}. "
                f"Percentages are calibrated real probabilities (not relative scores)." if en else
                f"Kaynak: NHANES çok-döngü, 3 sınıflı kalibre model · katman: {used}. "
                f"Gösterilen yüzdeler kalibre edilmiş gerçek olasılıktır (göreli skor değil).")

    st.markdown(f'<div class="section-h">{t("Katman katman risk (NHANES çok-döngü)")}</div>', unsafe_allow_html=True)
    for layer in ["L1", "L2", "L3", "L4"]:
        r = pick("NHANES-MC", "binary", layer)
        skipped = any(x["dataset"] == "NHANES-MC" and x["kind"] == "binary" and x["layer"] == layer
                      and x.get("skipped") for x in res)
        name, bar, val = st.columns([3, 5, 2])
        name.markdown(f'<div class="dist-name">{t(LAYER_TR[layer])}</div>', unsafe_allow_html=True)
        if r and not skipped:
            col = CLASS_COLOR["Diabetes"] if r["at_risk"] >= .5 else (
                  CLASS_COLOR["Prediabetes"] if r["at_risk"] >= .2 else CLASS_COLOR["Normal"])
            bar.markdown(f'<div class="bar-track" style="margin-top:6px"><div class="bar-fill" '
                         f'style="width:{r["at_risk"]*100:.0f}%;background:{col}"></div></div>', unsafe_allow_html=True)
            val.markdown(f'<div class="dist-pct">{i18n.pct(r["at_risk"])} · {i18n.band_tr(r["band"])}</div>',
                         unsafe_allow_html=True)
        else:
            bar.markdown('<div class="bar-track" style="margin-top:6px;opacity:.4"></div>', unsafe_allow_html=True)
            val.markdown(f'<div class="dist-pct" style="opacity:.55;font-weight:400">{t("Klinik veri yok")}</div>',
                         unsafe_allow_html=True)
    st.caption(t("Her katman bir öncekine yeni bilgi ekler. L4 yalnızca klinik değer girince hesaplanır."))

    binary = [r for r in res if r["kind"] == "binary"]
    with st.expander(t("Diğer veri setleri — model görüşleri")):
        st.caption(t("BRFSS yalnızca yaşam tarzı bilgisiyle çalışır (L1–L3, klinik yok). "
                     "NHANES klinik değer girilince L4'e kadar hesaplar."))
        for ds in ["BRFSS", "NHANES-J", "NHANES-MC"]:
            top = max([r for r in binary if r["dataset"] == ds and not r.get("skipped")],
                      key=lambda r: ["L1", "L2", "L3", "L4"].index(r["layer"]), default=None)
            if top:
                st.write(f"{ds} · {'top layer' if en else 'en üst katman'} {top['layer']}")
                st.progress(min(1.0, top["at_risk"]),
                            text=f"{i18n.pct(top['at_risk'])} · {i18n.band_tr(top['band'])} {'risk' if en else 'risk'}")

    with st.expander(t("Tüm modeller — katman katman (teknik)")):
        rows = [{t("Veri seti"): r["dataset"], t("Katman"): r["layer"],
                 t("Risk altında %"): (t("Klinik veri yok") if r.get("skipped") else i18n.pct(r["at_risk"])),
                 t("Bant"): ("—" if r.get("skipped") else i18n.band_tr(r["band"]))} for r in binary]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption(t("L1 = demografik · L2 = +vücut · L3 = +yaşam tarzı · L4 = +klinik. "
                     "Yüzdeler kalibre edilmiş gerçek olasılıktır (kalibre modeller "
                     "src.app.rebuild_models ile üretilir). BRFSS'te klinik veri yoktur."))

    st.markdown("<hr>", unsafe_allow_html=True)
    st.caption(t("⚠️ Bu sonuç bir tahmindir, teşhis değildir. Prediyabet veya Diyabet çıktıysa "
                 "ya da endişen varsa bir hekime danış ve HbA1c / açlık glikozu testi yaptır."))
    try:
        st.page_link("views/modeli_anla.py",
                     label=t("Modeli Anla — hangi bilgiler kullanılıyor, neden bu sonuç?"), icon="📘")
    except Exception:
        pass
