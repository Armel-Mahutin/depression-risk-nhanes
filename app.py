"""Streamlit web app for the depression-risk screening model.

Run locally: streamlit run app.py
If the environment variable API_URL is set (e.g. https://<space>.hf.space),
the app calls the deployed API; otherwise it uses the local model.
"""
from __future__ import annotations

import json
import os

import pandas as pd
import requests
import streamlit as st

from features import CHOICES
from predict import load, predict

API_URL = os.environ.get("API_URL", "").rstrip("/")

SHOW = {
    "fr": {"female": "Femme", "male": "Homme", "8th Grade": "Primaire", "9 - 11th Grade": "Collège / lycée non terminé",
           "High School": "Bac", "Some College": "Études supérieures en cours ou non terminées", "College Grad": "Diplôme du supérieur",
           "Married": "Marié(e)", "LivePartner": "En couple", "NeverMarried": "Célibataire", "Divorced": "Divorcé(e)",
           "Separated": "Séparé(e)", "Widowed": "Veuf / veuve", "Own": "Propriétaire", "Rent": "Locataire", "Other": "Autre",
           "Working": "En emploi", "NotWorking": "Sans emploi", "Looking": "En recherche d'emploi", "Yes": "Oui", "No": "Non",
           "Never": "Jamais fumé", "Former": "Ancien fumeur", "Current": "Fumeur actuel", "Excellent": "Excellente",
           "Vgood": "Très bonne", "Good": "Bonne", "Fair": "Moyenne", "Poor": "Mauvaise"},
    "en": {"female": "Female", "male": "Male", "8th Grade": "8th grade or less", "9 - 11th Grade": "9th-11th grade",
           "High School": "High school", "Some College": "Some college", "College Grad": "College graduate",
           "Married": "Married", "LivePartner": "Living with partner", "NeverMarried": "Never married", "Divorced": "Divorced",
           "Separated": "Separated", "Widowed": "Widowed", "Own": "Owner", "Rent": "Renter", "Other": "Other",
           "Working": "Working", "NotWorking": "Not working", "Looking": "Looking for work", "Yes": "Yes", "No": "No",
           "Never": "Never smoked", "Former": "Former smoker", "Current": "Current smoker", "Excellent": "Excellent",
           "Vgood": "Very good", "Good": "Good", "Fair": "Fair", "Poor": "Poor"},
}

T = {
    "fr": {
        "title": "Dépistage du risque de symptômes dépressifs",
        "intro": "Estimation de la probabilité d'un dépistage PHQ-2 positif (score ≥ 3) à partir de questions sociodémographiques, de mode de vie et de santé, sans aucune question sur l'humeur. Modèle développé sur l'enquête américaine NHANES 2009-2010 (pondérée) et validé sur le cycle suivant, 2011-2012. Usage visé : repérer un risque dans des données où l'humeur n'est pas mesurée. Si vous pouvez répondre vous-même, les deux questions du PHQ-2 restent le premier dépistage recommandé.",
        "disclaimer": "Projet pédagogique. Cette estimation n'est pas un diagnostic et ne remplace pas un professionnel de santé. Si vous vous sentez déprimé(e), sans espoir, ou si vous pensez à vous faire du mal, contactez un médecin ou une ligne d'écoute (en France : 3114, numéro national de prévention du suicide).",
        "form": "Votre profil", "submit": "Estimer le risque", "result": "Résultat",
        "prob": "Risque estimé", "prev": "Moyenne dans la population",
        "levels": {"low": "Faible", "moderate": "Modéré", "high": "Élevé"},
        "factors": "Ce qui pèse le plus dans cette estimation",
        "up": "augmente le risque", "down": "diminue le risque",
        "about": "À propos du modèle", "source": "Source : API" , "local": "Source : modèle local",
        "labels": {"Age": "Âge", "Gender": "Sexe", "Education": "Niveau d'études", "MaritalStatus": "Situation familiale",
                   "Poverty": "Revenu du foyer / seuil de pauvreté (0 à 5)", "HomeOwn": "Logement", "Work": "Emploi",
                   "BMI": "IMC", "PhysActive": "Activité physique régulière", "SleepHrsNight": "Heures de sommeil par nuit",
                   "SleepTrouble": "Troubles du sommeil signalés à un médecin", "SmokingStatus": "Tabac",
                   "AlcoholYear": "Jours avec alcool sur l'année", "HealthGen": "Santé perçue",
                   "DaysPhysHlthBad": "Jours en mauvaise santé physique (30 derniers jours)", "Diabetes": "Diabète"},
    },
    "en": {
        "title": "Depressive symptoms risk screening",
        "intro": "Estimates the probability of a positive PHQ-2 screen (score ≥ 3) from socio-demographic, lifestyle and health questions, without any question on mood. Developed on the US NHANES 2009-2010 survey (weighted) and validated on the next cycle, 2011-2012. Intended use: flag risk in data where mood is not measured. If you can answer yourself, the two PHQ-2 questions remain the recommended first screen.",
        "disclaimer": "Educational project. This estimate is not a diagnosis and does not replace a health professional. If you feel low, hopeless or think about harming yourself, please contact a doctor or a local helpline.",
        "form": "Your profile", "submit": "Estimate risk", "result": "Result",
        "prob": "Estimated risk", "prev": "Population average",
        "levels": {"low": "Low", "moderate": "Moderate", "high": "High"},
        "factors": "What weighs most in this estimate",
        "up": "raises the risk", "down": "lowers the risk",
        "about": "About the model", "source": "Source: API", "local": "Source: local model",
        "labels": {"Age": "Age", "Gender": "Sex", "Education": "Education", "MaritalStatus": "Marital status",
                   "Poverty": "Household income / poverty line (0 to 5)", "HomeOwn": "Housing", "Work": "Employment",
                   "BMI": "BMI", "PhysActive": "Regular physical activity", "SleepHrsNight": "Hours of sleep per night",
                   "SleepTrouble": "Sleep trouble reported to a doctor", "SmokingStatus": "Smoking",
                   "AlcoholYear": "Drinking days in the past year", "HealthGen": "Self-rated health",
                   "DaysPhysHlthBad": "Days of poor physical health (past 30 days)", "Diabetes": "Diabetes"},
    },
}

st.set_page_config(page_title="Depression risk screening", page_icon="🧭", layout="wide")
lang = st.sidebar.radio("Langue / Language", ["fr", "en"], format_func=lambda x: {"fr": "Français", "en": "English"}[x])
t = T[lang]
L = t["labels"]
fmt = lambda v: SHOW[lang].get(v, v)

st.title(t["title"])
st.write(t["intro"])
st.warning(t["disclaimer"])

col_form, col_res = st.columns([1, 1])
with col_form:
    st.subheader(t["form"])
    with st.form("profile"):
        rec = {
            "Age": st.slider(L["Age"], 18, 80, 35),
            "Gender": st.selectbox(L["Gender"], CHOICES["Gender"], format_func=fmt),
            "Education": st.selectbox(L["Education"], CHOICES["Education"], index=3, format_func=fmt),
            "MaritalStatus": st.selectbox(L["MaritalStatus"], CHOICES["MaritalStatus"], format_func=fmt),
            "Poverty": st.slider(L["Poverty"], 0.0, 5.0, 2.5, 0.1),
            "HomeOwn": st.selectbox(L["HomeOwn"], CHOICES["HomeOwn"], format_func=fmt),
            "Work": st.selectbox(L["Work"], CHOICES["Work"], format_func=fmt),
            "BMI": st.number_input(L["BMI"], 13.0, 80.0, 26.0, 0.5),
            "PhysActive": st.selectbox(L["PhysActive"], CHOICES["PhysActive"], format_func=fmt),
            "SleepHrsNight": st.slider(L["SleepHrsNight"], 2, 12, 7),
            "SleepTrouble": st.selectbox(L["SleepTrouble"], CHOICES["SleepTrouble"], format_func=fmt),
            "SmokingStatus": st.selectbox(L["SmokingStatus"], CHOICES["SmokingStatus"], format_func=fmt),
            "AlcoholYear": st.slider(L["AlcoholYear"], 0, 364, 24),
            "HealthGen": st.selectbox(L["HealthGen"], CHOICES["HealthGen"], index=2, format_func=fmt),
            "DaysPhysHlthBad": st.slider(L["DaysPhysHlthBad"], 0, 30, 0),
            "Diabetes": st.selectbox(L["Diabetes"], CHOICES["Diabetes"], format_func=fmt),
        }
        go = st.form_submit_button(t["submit"], type="primary")


def run(record: dict) -> tuple[dict, str]:
    if API_URL:
        try:
            r = requests.post(f"{API_URL}/predict", json=record, timeout=20)
            r.raise_for_status()
            return r.json(), t["source"]
        except requests.RequestException:
            pass
    return predict(record), t["local"]


with col_res:
    st.subheader(t["result"])
    if go:
        res, src = run(rec)
        c1, c2 = st.columns(2)
        c1.metric(t["prob"], f"{res['probability']:.0%}", t["levels"][res["risk_level"]])
        c2.metric(t["prev"], f"{res['population_prevalence']:.0%}")
        st.markdown(f"**{t['factors']}**")
        for f in res["top_factors"]:
            arrow = "🔺" if f["effect"] > 0 else "🔻"
            word = t["up"] if f["effect"] > 0 else t["down"]
            st.write(f"{arrow} **{L[f['feature']]}** ({fmt(f['value'])}) : {word}")
        st.caption(src)

_, meta = load()
with st.expander(t["about"]):
    st.write(f"**Model**: {meta['model']} · v{meta['version']} · {meta['data']}")
    st.write(f"**Target**: {meta['target']}")
    st.write("**Temporal validation 2011-12 (survey-weighted)**:", meta["test"])
    for img in ["performance.png", "importance.png"]:
        if os.path.exists(img):
            st.image(img)
    st.write("**Most important features**:", ", ".join(d["feature"] for d in meta["importance"][:6]))
    st.write("**Fairness audit (temporal validation 2011-12, survey-weighted)**")
    rows = [{"group": f"{k}: {g}", **v} for k, d in meta["fairness"].items() for g, v in d.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
