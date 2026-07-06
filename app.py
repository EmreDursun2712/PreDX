"""Giriş noktası / router — TR/EN dile göre kenar çubuğu sayfa adları.
Çalıştırma:  streamlit run app.py
Sayfa içerikleri views/ altında (risk.py, modeli_anla.py)."""
import sys
from pathlib import Path

import warnings
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.app import i18n

st.set_page_config(page_title="Diyabet Risk Tahmini", page_icon="🩺", layout="centered")

EN = st.session_state.get("lang", "tr") == "en"
risk = st.Page("views/risk.py", default=True, icon="🩺",
               title="Risk Estimate" if EN else "Risk Tahmini")
about = st.Page("views/modeli_anla.py", icon="📘",
                title="Understand the Model" if EN else "Modeli Anla")
st.navigation([risk, about]).run()
