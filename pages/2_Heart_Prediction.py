"""Heart Disease Risk Prediction Module."""

from __future__ import annotations

import streamlit as st

from database.db import save_prediction
from utils.prediction import load_model_and_report, run_disease_prediction
from utils.ui import (
    patient_selector_block,
    render_disclaimer,
    render_hero,
    render_prediction_output,
    setup_page,
)
from utils.validation import validate_clinical_inputs, validate_patient_id_input

setup_page(page_title="Heart Disease Prediction", page_icon="❤️")

render_hero(
    title="Heart Disease Risk Prediction Module",
    subtitle="Evaluate cardiovascular risk patterns using the trained Heart Failure / UCI Heart Disease pipeline.",
)

pipeline, report, load_error = load_model_and_report("heart")
if load_error or pipeline is None:
    st.error(load_error or "Heart disease model is currently unavailable.")
    render_disclaimer()
    st.stop()

selected_model = (report or {}).get("selected_model", {}).get("name", "Trained Pipeline")
st.info(f"Active Model Pipeline: **{selected_model}** (numerical + one-hot categorical preprocessing via Joblib)")

patient_id, registered_age = patient_selector_block("heart")

CHEST_PAIN_LABELS = {
    "ATA": "ATA — Atypical Angina",
    "NAP": "NAP — Non-Anginal Pain",
    "ASY": "ASY — Asymptomatic",
    "TA": "TA — Typical Angina",
}

RESTING_ECG_LABELS = {
    "Normal": "Normal",
    "ST": "ST — ST-T Wave Abnormality",
    "LVH": "LVH — Left Ventricular Hypertrophy",
}

ST_SLOPE_LABELS = {
    "Up": "Up — Upsloping",
    "Flat": "Flat — Flat",
    "Down": "Down — Downsloping",
}

with st.form("heart_prediction_form"):
    st.markdown("#### Patient & Cardiovascular Measurements")
    c1, c2 = st.columns(2, gap="medium")

    with c1:
        age = st.number_input(
            "Patient Age (years) *",
            min_value=1,
            max_value=120,
            value=registered_age if registered_age else 50,
            step=1,
        )
        sex = st.selectbox("Biological Sex *", options=["M", "F"], format_func=lambda v: "Male (M)" if v == "M" else "Female (F)")
        chest_pain = st.selectbox(
            "Chest Pain Type *",
            options=list(CHEST_PAIN_LABELS.keys()),
            format_func=lambda k: CHEST_PAIN_LABELS[k],
        )
        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg) *",
            min_value=0.0,
            max_value=250.0,
            value=125.0,
            step=1.0,
            help="Valid range: 50 - 250 mm Hg.",
        )
        cholesterol = st.number_input(
            "Serum Cholesterol (mg/dL) — Optional",
            min_value=50.0,
            max_value=700.0,
            value=210.0,
            step=1.0,
            help="Valid range: 50 - 700 mg/dL. Clear if unavailable to impute median.",
        )
        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL *",
            options=[0, 1],
            format_func=lambda v: "Yes (1)" if v == 1 else "No (0)",
        )

    with c2:
        resting_ecg = st.selectbox(
            "Resting ECG Result *",
            options=list(RESTING_ECG_LABELS.keys()),
            format_func=lambda k: RESTING_ECG_LABELS[k],
        )
        max_hr = st.number_input(
            "Maximum Heart Rate Achieved (bpm) *",
            min_value=50.0,
            max_value=230.0,
            value=145.0,
            step=1.0,
        )
        exercise_angina = st.selectbox(
            "Exercise-Induced Angina *",
            options=["N", "Y"],
            format_func=lambda v: "No (N)" if v == "N" else "Yes (Y)",
        )
        oldpeak = st.number_input(
            "ST Depression Induced by Exercise (Oldpeak) *",
            min_value=-3.0,
            max_value=10.0,
            value=1.0,
            step=0.1,
        )
        st_slope = st.selectbox(
            "Peak Exercise ST Slope *",
            options=list(ST_SLOPE_LABELS.keys()),
            format_func=lambda k: ST_SLOPE_LABELS[k],
        )

    submitted = st.form_submit_button("Run Heart Disease Risk Assessment", type="primary")

if submitted:
    inputs = {
        "Age": age,
        "Sex": sex,
        "ChestPainType": chest_pain,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "RestingECG": resting_ecg,
        "MaxHR": max_hr,
        "ExerciseAngina": exercise_angina,
        "Oldpeak": oldpeak,
        "ST_Slope": st_slope,
    }

    errors = []
    pid_err = validate_patient_id_input(patient_id)
    if pid_err:
        errors.append(pid_err)
    errors.extend(validate_clinical_inputs("heart", inputs))

    if errors:
        for err in errors:
            st.error(err)
    else:
        try:
            result = run_disease_prediction("heart", inputs)
            saved_ok, save_msg = save_prediction(
                patient_id=patient_id,
                patient_age=int(age),
                disease_type="Heart Disease",
                predicted_label=result["predicted_label"],
                risk_category=result["risk_category"],
                probability=result["probability"],
                model_name=result["model_name"],
                explanation=result["explanation"],
                input_features=inputs,
                created_at=result["timestamp"],
            )
            st.session_state["latest_heart_pred"] = (result, saved_ok, save_msg, inputs)
        except Exception as exc:
            st.error(f"Prediction failed unexpectedly: {exc}")

if "latest_heart_pred" in st.session_state:
    res, s_ok, s_msg, inp = st.session_state["latest_heart_pred"]
    render_prediction_output(res, s_ok, s_msg, inputs=inp)
else:
    render_disclaimer()
