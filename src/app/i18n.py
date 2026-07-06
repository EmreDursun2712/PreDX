"""Basit iki dilli (TR/EN) çeviri katmanı — Streamlit sayfaları için.

Kullanım:
    from src.app import i18n
    i18n.language_selector()      # sağ üstte TR/EN seçici
    i18n.t("Yaş")                 # seçili dile göre metin
    i18n.pct(0.48)               # %48 (TR) / 48% (EN)

Çeviri sözlüğü TR -> EN. Bilinmeyen anahtar Türkçe kalır (güvenli geri dönüş).
Dil st.session_state['lang'] içinde tutulur (sayfalar arası paylaşılır).
"""
import streamlit as st

EN = {
    # --- başlık / alt başlık ---
    "🩺 Diyabet Risk Tahmini": "🩺 Diabetes Risk Estimation",
    "Birkaç bilgini gir, modelin tahminini gör. Bu bir tarama aracıdır, tıbbi teşhis değildir.":
        "Enter a few details to see the model's estimate. This is a screening tool, not a medical diagnosis.",
    # --- alan etiketleri ---
    "Yaş": "Age", "Yaş (manuel)": "Age (manual)", "Cinsiyet": "Sex",
    "Etnik köken": "Ethnicity", "Boy (cm)": "Height (cm)", "Kilo (kg)": "Weight (kg)",
    "Eğitim": "Education", "Gelir düzeyi (asgari ücrete göre)": "Income (vs. minimum wage)",
    "Sigara": "Smoking", "Fiziksel aktivite": "Physical activity",
    "Genel sağlığın": "General health", "Günlük uyku (saat)": "Daily sleep (hours)",
    "Alkol": "Alcohol", "Alkol kullanıyor musun?": "Do you drink alcohol?",
    "Haftada kaç gün içiyorsun?": "How many days per week?",
    "İçtiğin günlerde kaç kadeh?": "Drinks per drinking day?",
    "Tıbbi geçmiş": "Medical history", "Ailede diyabet öyküsü": "Family history of diabetes",
    "Kalp hastalığı": "Heart disease", "Kalp yetmezliği": "Heart failure",
    "Felç öyküsü": "Stroke history",
    "Gebelik ihtimali (kadın, 20–44)": "Possible pregnancy (women, 20–44)",
    "Bel çevresi (cm) — opsiyonel": "Waist (cm) — optional",
    # --- seçenekler ---
    "Erkek": "Male", "Kadın": "Female", "Hayır": "No", "Evet": "Yes",
    "Beyaz": "White", "Siyahi": "Black", "Hispanik/Latino": "Hispanic/Latino",
    "Asyalı": "Asian", "Diğer/Karışık": "Other/Mixed",
    "İlk/Ortaokul": "Primary/Middle", "Lise": "High school", "Üniversite+": "University+",
    "Asgari ücretin altı": "Below minimum wage", "Asgari ücretin 1–2 katı": "1–2× minimum wage",
    "Asgari ücretin 2–4 katı": "2–4× minimum wage",
    "Asgari ücretin 4 katından fazla": "More than 4× minimum wage",
    "Hiç içmedim": "Never smoked", "Bıraktım": "Former smoker", "Halen içiyorum": "Current smoker",
    "Hareketsiz": "Sedentary", "Orta düzey": "Moderate", "Yoğun": "Vigorous",
    "Mükemmel": "Excellent", "Çok iyi": "Very good", "İyi": "Good", "Orta": "Fair", "Kötü": "Poor",
    # --- BMI kategorileri ---
    "Zayıf": "Underweight", "Normal kilolu": "Normal weight", "Fazla kilolu": "Overweight",
    "Obez (1. derece)": "Obese (class 1)", "Obez (2. derece)": "Obese (class 2)",
    "Aşırı obez": "Severely obese",
    # --- bel uyarıları ---
    "Bel çevresini doldurursan tahmin daha isabetli olur.":
        "Filling in waist makes the estimate more accurate.",
    # --- klinik panel ---
    "🧪 Klinik bilgiler (opsiyonel) — tansiyon, şeker, lipid":
        "🧪 Clinical info (optional) — blood pressure, sugar, lipids",
    "Bu alanlar opsiyoneldir. Son ölçüm sonuçlarını biliyorsan gir, "
    "bilmiyorsan boş bırak. Özellikle NHANES tabanlı tahmini daha isabetli yapar.":
        "These fields are optional. Enter your latest results if you know them, "
        "otherwise leave blank. They make the NHANES-based estimate more accurate.",
    "A) Tansiyon": "A) Blood pressure",
    "Örnek: **120 / 80 mmHg**. Tansiyon gün içinde değişebilir; yalnızca "
    "yakın zamanda ölçülmüş güvenilir bir değer varsa gir.":
        "Example: **120 / 80 mmHg**. Blood pressure varies during the day; enter only "
        "a recent, reliable measurement.",
    "Sistolik tansiyon (son ölçüm) — mmHg": "Systolic BP (latest) — mmHg",
    "Diyastolik tansiyon (son ölçüm) — mmHg": "Diastolic BP (latest) — mmHg",
    "Büyük tansiyon. Tipik 90–140.": "Systolic. Typical 90–140.",
    "Küçük tansiyon. Tipik 60–90.": "Diastolic. Typical 60–90.",
    "B) Şeker ölçümleri": "B) Glucose tests",
    "Bu değerler tanıyı doğrudan tanımladığı için **modele girmez**; "
    "girersen ADA klinik eşiklerine göre ayrı bir referans gösterilir.":
        "These define the diagnosis directly, so they are **not model inputs**; "
        "if entered, a separate ADA clinical reference is shown.",
    "Açlık glukoz — mg/dL": "Fasting glucose — mg/dL",
    "Normal <100, Prediyabet 100–125, Diyabet ≥126.":
        "Normal <100, Prediabetes 100–125, Diabetes ≥126.",
    "HbA1c — %": "HbA1c — %",
    "Normal <5.7, Prediyabet 5.7–6.4, Diyabet ≥6.5.":
        "Normal <5.7, Prediabetes 5.7–6.4, Diabetes ≥6.5.",
    "C) Lipid paneli": "C) Lipid panel",
    "Total kolesterol — mg/dL": "Total cholesterol — mg/dL",
    "HDL — mg/dL": "HDL — mg/dL", "Trigliserid — mg/dL": "Triglycerides — mg/dL",
    "örn. 90": "e.g. 90", "örn. 120": "e.g. 120", "örn. 80": "e.g. 80",
    "örn. 95": "e.g. 95", "örn. 5.4": "e.g. 5.4", "örn. 180": "e.g. 180",
    "örn. 55": "e.g. 55",
    # --- buton ---
    "Riskimi hesapla": "Estimate my risk",
    # --- sonuç ---
    "Tahmini Sonuç · Ana Tarama (BRFSS L3)": "Estimated Result · Main Screening (BRFSS L3)",
    "Düşük risk": "Low risk", "Orta risk": "Moderate risk", "Yüksek risk": "High risk",
    "Sınırda": "Borderline", "Normal": "Normal",
    "Prediyabet": "Prediabetes", "Diyabet": "Diabetes",
    "Ayrıntılı tahmin — NHANES 3 sınıf (kalibre · ikincil)":
        "Detailed estimate — NHANES 3-class (calibrated · secondary)",
    "Katman katman risk (NHANES çok-döngü)": "Layer-by-layer risk (NHANES multi-cycle)",
    "L1 · Demografik": "L1 · Demographics", "L2 · + Vücut": "L2 · + Body",
    "L3 · + Yaşam tarzı": "L3 · + Lifestyle", "L4 · + Klinik": "L4 · + Clinical",
    "Klinik veri yok": "No clinical data",
    "Her katman bir öncekine yeni bilgi ekler. L4 yalnızca klinik değer girince hesaplanır.":
        "Each layer adds information to the previous one. L4 is computed only when clinical values are entered.",
    "Diğer veri setleri — model görüşleri": "Other datasets — model views",
    "BRFSS yalnızca yaşam tarzı bilgisiyle çalışır (L1–L3, klinik yok). "
    "NHANES klinik değer girilince L4'e kadar hesaplar.":
        "BRFSS uses only lifestyle info (L1–L3, no clinical). "
        "NHANES goes up to L4 when clinical values are entered.",
    "Tüm modeller — katman katman (teknik)": "All models — layer by layer (technical)",
    "Veri seti": "Dataset", "Katman": "Layer", "Risk altında %": "At-risk %", "Bant": "Band",
    "Düşük": "Low", "Yüksek": "High",   # ("Orta" zaten yukarıda "Fair"; tablo için ayrı ele alınır)
    "L1 = demografik · L2 = +vücut · L3 = +yaşam tarzı · L4 = +klinik. "
    "Yüzdeler kalibre edilmiş gerçek olasılıktır (kalibre modeller "
    "src.app.rebuild_models ile üretilir). BRFSS'te klinik veri yoktur.":
        "L1 = demographics · L2 = +body · L3 = +lifestyle · L4 = +clinical. "
        "Percentages are calibrated real probabilities (calibrated models are built via "
        "src.app.rebuild_models). BRFSS has no clinical data.",
    "Klinik referans · ADA eşiği": "Clinical reference · ADA threshold",
    "Modeli Anla — hangi bilgiler kullanılıyor, neden bu sonuç?":
        "Understand the Model — which inputs are used, why this result?",
    "⚠️ Bu sonuç bir tahmindir, teşhis değildir. Prediyabet veya Diyabet çıktıysa "
    "ya da endişen varsa bir hekime danış ve HbA1c / açlık glikozu testi yaptır.":
        "⚠️ This is an estimate, not a diagnosis. If it shows Prediabetes/Diabetes or you "
        "are concerned, see a clinician and get an HbA1c / fasting glucose test.",
}


def lang():
    return st.session_state.get("lang", "tr")


def t(s):
    """Seçili dile göre çevir; bilinmeyen anahtar Türkçe kalır."""
    return s if lang() == "tr" else EN.get(s, s)


def pct(x):
    return f"%{x * 100:.0f}" if lang() == "tr" else f"{x * 100:.0f}%"


def band_tr(short):
    """risk_band çıktısını (Düşük/Orta/Yüksek) tabloda dile çevirir."""
    if lang() == "tr":
        return short
    return {"Düşük": "Low", "Orta": "Moderate", "Yüksek": "High"}.get(short, short)


def language_selector():
    """Sağ üstte TR/EN seçici."""
    if "lang" not in st.session_state:
        st.session_state["lang"] = "tr"
    c = st.columns([6, 1.4])
    with c[1]:
        choice = st.radio("Dil / Language", ["Türkçe", "English"],
                          index=0 if st.session_state["lang"] == "tr" else 1,
                          horizontal=True, label_visibility="collapsed",
                          key="_lang_radio")
        st.session_state["lang"] = "tr" if choice == "Türkçe" else "en"
