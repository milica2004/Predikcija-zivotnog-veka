"""
app.py  —  Streamlit interfejs za predikciju životnog veka
----------------------------------------------------------
Pokretanje:
    uv run streamlit run app/app.py
"""
 
import sys
from pathlib import Path
 
import joblib
import numpy as np
import pandas as pd
import streamlit as st
 
# ── Putanje ───────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
PROC_DIR  = BASE_DIR / "data" / "processed"
 
# ── Konfiguracija stranice ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="Predikcija životnog veka",
    page_icon="🫀",
    layout="centered"
)
 
# ── Učitaj model i feature-e ──────────────────────────────────────────────────
@st.cache_resource
def load_model():
    path = MODEL_DIR / "best_model.joblib"
    if not path.exists():
        return None
    return joblib.load(path)
 
@st.cache_data
def load_feature_info():
    raw_path = PROC_DIR / "X_train_raw.csv"
    x_path = PROC_DIR / "X_train.csv"
    if not raw_path.exists() or not x_path.exists():
        return None, None
    df_raw = pd.read_csv(raw_path)
    return df_raw.columns.tolist(), df_raw.describe()
 
@st.cache_resource
def load_scaler():
    path = MODEL_DIR / "scaler.joblib"
    if not path.exists():
        return None
    return joblib.load(path)
 
# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("🫀 Predikcija životnog veka")
st.markdown("Unesi podatke o zemlji / osobi i klikni **Predvidi** da dobiješ procenu životnog veka.")
 
model = load_model()
features, stats = load_feature_info()
scaler = load_scaler()
 
if model is None or features is None:
    st.error(
        "Model ili podaci nisu pronađeni.\n\n"
        "Pokreni sledeće skripte redom:\n"
        "1. `uv run python src/data_preparation.py`\n"
        "2. `uv run python src/train.py`"
    )
    st.stop()
 
# ── Sidebar: info ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ O projektu")
    st.markdown(
        "Ovaj alat koristi Machine Learning model treniran na "
        "WHO podacima o faktorima koji utiču na životni vek."
    )
    st.markdown("**Redosled pokretanja:**")
    st.code(
        "uv run python src/data_preparation.py\n"
        "uv run python src/eda.py\n"
        "uv run python src/train.py\n"
        "uv run python src/evaluate.py\n"
        "uv run python src/feature_selection.py\n"
        "uv run streamlit run app/app.py"
    )
 
# ── Forma za unos ─────────────────────────────────────────────────────────────
st.subheader("Unos podataka")
 
input_values = {}
 
# Korisnik unosi Da/Ne (0/1), ali pre slanja modelu sve podatke 
# propuštamo kroz StandardScaler radi Linearne regresije (koja to zahteva).
# Random Forest i Gradient Boosting modelima ovo skaliranje ne smeta,
# a kod ostaje jednostavan i isti za sve modele.
BINARY_FEATURES = [f for f in features if stats is not None and f in stats.columns
                    and float(stats[f]["min"]) == 0.0 and float(stats[f]["max"]) == 1.0]
 
NUMERIC_FEATURES = [f for f in features
                     if stats is not None and f in stats.columns and f not in BINARY_FEATURES]
OTHER_FEATURES = [f for f in features if f not in NUMERIC_FEATURES and f not in BINARY_FEATURES]
 
INTEGER_FEATURES = {"Year", "infant deaths", "under-five deaths",
                    "Measles", "Population", "Hepatitis B", "Polio", "Diphtheria"}
 
# Lepši naziv za prikaz binarnih kolona (Status_Developing -> "Status: Developing")
def pretty_binary_label(name: str) -> str:
    if "_" in name:
        base, value = name.split("_", 1)
        return f"{base}: {value}"
    return name
 
if BINARY_FEATURES:
    st.markdown("**Status zemlje**")
    bcols = st.columns(len(BINARY_FEATURES))
    for col, feat in zip(bcols, BINARY_FEATURES):
        with col:
            choice = st.selectbox(
                pretty_binary_label(feat),
                options=["Ne", "Da"],
                index=0,
                key=feat
            )
            input_values[feat] = 1 if choice == "Da" else 0
 
cols_per_row = 3
groups = [NUMERIC_FEATURES[i:i+cols_per_row] for i in range(0, len(NUMERIC_FEATURES), cols_per_row)]
 
for group in groups:
    cols = st.columns(len(group))
    for col, feat in zip(cols, group):
        with col:
            if stats is not None and feat in stats.columns:
                mn  = float(stats[feat]["min"])
                mx  = float(stats[feat]["max"])
                med = float(stats[feat]["50%"])
            else:
                mn, mx, med = 0.0, 1000.0, 0.0
 
            if feat in INTEGER_FEATURES:
                input_values[feat] = st.number_input(
                    label=feat,
                    min_value=int(mn),
                    max_value=int(mx),
                    value=int(med),
                    step=1,
                    format="%d",
                    key=feat
                )
            else:
                input_values[feat] = st.number_input(
                    label=feat,
                    min_value=mn,
                    max_value=mx,
                    value=med,
                    format="%.2f",
                    key=feat
                )
 
# Binary/one-hot kolone
for feat in OTHER_FEATURES:
    input_values[feat] = st.number_input(feat, value=0.0, key=feat)
 
# ── Predikcija ─────────────────────────────────────────────────────────────────
st.divider()
 
if st.button("🔮 Predvidi životni vek", use_container_width=True, type="primary"):
    row = pd.DataFrame([input_values])[features]
 
    if scaler is not None:
        row = pd.DataFrame(scaler.transform(row), columns=row.columns)
 
    pred = model.predict(row)[0]
 
    st.success(f"### Predviđeni životni vek: **{pred:.1f} godina**")
 
    import plotly.graph_objects as go
 
    fig = go.Figure(go.Indicator(
        mode  = "gauge+number",
        value = pred,
        title = {"text": "Životni vek (godine)"},
        gauge = {
            "axis": {"range": [40, 90]},
            "bar":  {"color": "#2ecc71"},
            "steps": [
                {"range": [40, 60], "color": "#e74c3c"},
                {"range": [60, 72], "color": "#f39c12"},
                {"range": [72, 90], "color": "#2ecc71"},
            ],
            "threshold": {
                "line":  {"color": "black", "width": 3},
                "thickness": 0.75,
                "value": pred
            }
        }
    ))
    fig.update_layout(height=320)
    st.plotly_chart(fig, use_container_width=True)
 
    st.caption("Napomena: ovo je statistička procena na osnovu unesenih parametara, ne medicinski savet.")