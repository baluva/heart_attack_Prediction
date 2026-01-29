"""
Application Streamlit - Prédiction Attaque Cardiaque
"""

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="🫀 Prédiction Cardiaque", page_icon="🫀")

@st.cache_resource
def load_model():
    if not Path('heart_disease_model.joblib').exists():
        return None, None
    return joblib.load('heart_disease_model.joblib'), joblib.load('model_metadata.joblib')

model, metadata = load_model()

st.title("🫀 Prédiction d'Attaque Cardiaque")

if model is None:
    st.error("Exécutez: `python train_model.py`")
    st.stop()

if metadata:
    st.caption(f"Précision: {metadata['accuracy']:.1%} | ROC-AUC: {metadata['roc_auc']:.1%}")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Âge", 18, 100, 50)
    sex = st.selectbox("Sexe", ["Female", "Male"])
    cholesterol = st.number_input("Cholestérol", 100, 500, 220)
    heart_rate = st.number_input("Fréquence cardiaque", 40, 150, 75)
    systolic = st.number_input("Pression systolique", 80, 200, 120)
    diastolic = st.number_input("Pression diastolique", 50, 120, 80)
    bmi = st.number_input("IMC", 15.0, 50.0, 25.0)
    triglycerides = st.number_input("Triglycérides", 50, 800, 150)

with col2:
    diabetes = st.selectbox("Diabète", [0, 1], format_func=lambda x: "Oui" if x else "Non")
    family = st.selectbox("Antécédents familiaux", [0, 1], format_func=lambda x: "Oui" if x else "Non")
    smoking = st.selectbox("Fumeur", [0, 1], format_func=lambda x: "Oui" if x else "Non")
    obesity = st.selectbox("Obésité", [0, 1], format_func=lambda x: "Oui" if x else "Non")
    previous = st.selectbox("Problèmes cardiaques", [0, 1], format_func=lambda x: "Oui" if x else "Non")
    stress = st.slider("Stress (1-10)", 1, 10, 5)
    exercise = st.number_input("Exercice (h/sem)", 0.0, 20.0, 3.0)
    sleep = st.number_input("Sommeil (h/jour)", 4, 12, 7)
    diet = st.selectbox("Alimentation", ["Healthy", "Average", "Unhealthy"])

if st.button("🔮 Prédire", type="primary"):
    # Encoder
    sex_enc = 1 if sex == "Male" else 0
    diet_enc = {"Average": 0, "Healthy": 1, "Unhealthy": 2}[diet]
    
    features = ['Age', 'Sex', 'Cholesterol', 'Heart Rate', 'Diabetes', 'Family History',
                'Smoking', 'Obesity', 'Previous Heart Problems', 'Stress Level',
                'BMI', 'Triglycerides', 'Systolic_BP', 'Diastolic_BP', 
                'Exercise Hours Per Week', 'Sleep Hours Per Day', 'Diet']
    
    data = pd.DataFrame([[age, sex_enc, cholesterol, heart_rate, diabetes, family,
                          smoking, obesity, previous, stress, bmi, triglycerides,
                          systolic, diastolic, exercise, sleep, diet_enc]],
                        columns=features)
    
    pred = model.predict(data)[0]
    proba = model.predict_proba(data)[0]
    
    st.markdown("---")
    if pred == 1:
        st.error(f"⚠️ **RISQUE ÉLEVÉ** - {proba[1]*100:.0f}%")
    else:
        st.success(f"✅ **FAIBLE RISQUE** - Probabilité: {proba[1]*100:.0f}%")

st.caption("⚠️ Outil éducatif uniquement")
