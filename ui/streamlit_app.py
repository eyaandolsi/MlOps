import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Prédiction diabète", page_icon="🩺", layout="wide")
st.title("🩺 Prédiction : traitement antidiabétique")
st.caption(f"API utilisée : {API_URL}")

with st.form("formulaire"):
    st.subheader("Informations numériques")
    c1, c2, c3 = st.columns(3)
    age = c1.number_input("Âge", 0, 120, 65)
    time_in_hospital = c2.number_input("Jours à l'hôpital", 1, 30, 5)
    num_lab_procedures = c3.number_input("Procédures de laboratoire", 0, 150, 45)
    num_procedures = c1.number_input("Procédures", 0, 10, 1)
    num_medications = c2.number_input("Médicaments", 0, 100, 15)
    number_diagnoses = c3.number_input("Diagnostics", 1, 20, 8)
    number_outpatient = c1.number_input("Visites ambulatoires", 0, 50, 0)
    number_emergency = c2.number_input("Visites urgences", 0, 50, 0)
    number_inpatient = c3.number_input("Hospitalisations", 0, 50, 1)

    st.subheader("Informations catégorielles")
    d1, d2, d3 = st.columns(3)
    race = d1.selectbox("Origine", ["Caucasian", "AfricanAmerican", "Asian", "Hispanic", "Other", "Inconnu"])
    gender = d2.selectbox("Sexe", ["Male", "Female"])
    admission_type_id = d3.selectbox("Type d'admission", [1, 2, 3, 4, 5, 6, 7, 8])
    discharge_disposition_id = d1.selectbox(
        "Type de sortie", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 17, 18, 22, 23, 24, 25, 27, 28]
    )
    admission_source_id = d2.selectbox("Source d'admission", [7, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 13, 14, 17, 20, 22, 25])
    max_glu_serum = d3.selectbox("Glucose sérique max", ["Non mesure", "Norm", ">200", ">300"])
    A1Cresult = d1.selectbox("Résultat A1C", ["Norm", "Non mesure", ">7", ">8"])

    envoyer = st.form_submit_button("Prédire", type="primary")

if envoyer:
    payload = {
        "age": age,
        "time_in_hospital": time_in_hospital,
        "num_lab_procedures": num_lab_procedures,
        "num_procedures": num_procedures,
        "num_medications": num_medications,
        "number_outpatient": number_outpatient,
        "number_emergency": number_emergency,
        "number_inpatient": number_inpatient,
        "number_diagnoses": number_diagnoses,
        "race": race,
        "gender": gender,
        "admission_type_id": admission_type_id,
        "discharge_disposition_id": discharge_disposition_id,
        "admission_source_id": admission_source_id,
        "max_glu_serum": max_glu_serum,
        "A1Cresult": A1Cresult,
    }
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=30)
        if r.ok:
            res = r.json()
            proba = float(res.get("probability_yes", 0))
            st.subheader("Résultat")
            m1, m2 = st.columns(2)
            m1.metric("Prédiction", "Oui" if res.get("prediction") == 1 else "Non")
            m2.metric("Probabilité (oui)", f"{proba:.1%}")
            st.progress(min(max(proba, 0.0), 1.0))
            st.info(res.get("message", ""))
            with st.expander("Données envoyées à l'API"):
                st.json(payload)
        else:
            st.error(f"Erreur {r.status_code} : {r.json().get('detail', r.text)}")
    except requests.exceptions.RequestException as e:
        st.error(f"Impossible de joindre l'API : {e}")
