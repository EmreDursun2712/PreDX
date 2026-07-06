# Diyabet Risk Tahmin Aracı — Çalıştırma Kılavuzu

Kendi bilgilerini girip eğitilmiş tüm modellerin risk tahminini gördüğün web arayüzü.

## 1. Streamlit'i kur (tek seferlik)

VS Code'da terminal aç (Terminal → New Terminal) ve projenin klasöründeyken:

```powershell
pip install streamlit
```

(Diğer paketler — scikit-learn, lightgbm, pandas — zaten kuruluydu. Hepsini birden kurmak istersen: `pip install -r requirements.txt`)

## 1b. NHANES modellerini kendi makinende üret (tek seferlik — ÖNEMLİ)

Uygulamaya özel NHANES modelleri farklı bir scikit-learn sürümüyle hazırlanmış olabilir. Bu durumda risk hesaplarken şuna benzer bir hata alırsın:

```
AttributeError: 'SimpleImputer' object has no attribute '_fill_dtype'
```

Düzeltmek için **bir kez** şu komutu çalıştır (eski modelleri silip senin sürümünle yeniden eğitir):

```powershell
python -m src.app.rebuild_models
```

Bu komut 16 kalibresiz + 16 kalibre NHANES modeli üretir (birkaç dakika sürer). Bittiğinde `model_app_*: 16, model_appcal_*: 16` yazmalı. BRFSS ve tez modellerine dokunmaz. Bu hatayı almıyorsan bu adımı atlayabilirsin.

## 2. Uygulamayı başlat

```powershell
streamlit run app.py
```

Tarayıcıda otomatik olarak `http://localhost:8501` açılır. Açılmazsa terminaldeki linke tıkla.

## 3. Kullan

Formu doldur (yaş, boy/kilo, sigara, genel sağlık vb.) → **"Riskimi hesapla"** butonuna bas. Görürsün:

- **Tahmini risk** — üç ana modelin (BRFSS + NHANES-J + NHANES çok-döngü, L3) ortalaması, Düşük/Orta/Yüksek bandıyla.
- **Ayrıntılı tahmin** — Normal / Prediabetes / Diyabet olasılıkları.
- **Tüm modeller** — her veri seti ve katman (L1→L3) için ayrı tahmin.

Klinik değerlerin (tansiyon, kolesterol, trigliserid) varsa "Klinik değerler" bölümüne gir — NHANES modelleri o zaman daha isabetli çalışır. Bilmiyorsan boş bırak; model eksik değerleri eğitimden öğrendiği ortalamayla doldurur.

## Durdurma

Terminalde `Ctrl + C`.

## Önemli not

Bu araç bir **tarama tahminidir, tıbbi teşhis değildir.** Modeller `class_weight=balanced` ile eğitildiği için gösterilen yüzde mutlak olasılık değil **göreli risk skorudur** — kişiyle konuşurken yüzdeden çok Düşük/Orta/Yüksek bandını kullan. Orta/Yüksek çıkan biri HbA1c veya açlık glikozu testi için hekime yönlendirilmeli.

## Teknik

- `app.py` — Streamlit arayüzü
- `src/app/predict_core.py` — kullanıcı girdilerini BRFSS ve NHANES kodlamalarına çevirir, kayıtlı 30 LightGBM modelini (`outputs/model_*.joblib`) çalıştırır
- L4 "tanı-farkında" modeller arayüzde gösterilmez (zaten teşhis bilgisi içerir, tarama için döngüseldir)
