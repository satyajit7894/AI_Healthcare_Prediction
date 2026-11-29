"""Diabetes Risk Prediction Module (PIMA Indians Diabetes Dataset)."""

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

setup_page(page_title="Diabetes Prediction", page_icon="🩸")

render_hero(
    title="Diabetes Risk Prediction Module",
    subtitle="Evaluate statistical risk patterns using the trained PIMA Indians Diabetes ML pipeline.",
)

pipeline, report, load_error = load_model_and_report("diabetes")
if load_error or pipeline is None:
    st.error(load_error or "Diabetes model is currently unavailable.")
    render_disclaimer()
    st.stop()

selected_model = (report or {}).get("selected_model", {}).get("name", "Trained Pipeline")
st.info(f"Active Model Pipeline: **{selected_model}** (preprocessing + classification via Joblib)")

patient_id, registered_age = patient_selector_block("diabetes")

with st.form("diabetes_prediction_form"):
    st.markdown("#### Patient & Clinical Measurements")
    c1, c2 = st.columns(2, gap="medium")

    with c1:
        age = st.number_input(
            "Patient Age (years) *",
            min_value=1,
            max_value=120,
            value=registered_age if registered_age else 35,
            step=1,
        )
        pregnancies = st.number_input(
            "Pregnancies (count) *",
            min_value=0,
            max_value=20,
            value=1,
            step=1,
            help="Number of pregnancies (0 if not applicable).",
        )
        glucose = st.number_input(
            "Plasma Glucose Concentration (mg/dL) *",
            min_value=0.0,
            max_value=600.0,
            value=115.0,
            step=1.0,
            help="2-hour oral glucose tolerance test plasma glucose (valid range: 20 - 600 mg/dL).",
        )
        blood_pressure = st.number_input(
            "Diastolic Blood Pressure (mm Hg) *",
            min_value=0.0,
            max_value=200.0,
            value=72.0,
            step=1.0,
            help="Valid range: 30 - 200 mm Hg.",
        )

    with c2:
        bmi = st.number_input(
            "Body Mass Index — BMI (kg/m²) *",
            min_value=0.0,
            max_value=80.0,
            value=26.5,
            step=0.1,
            help="Valid range: 10.0 - 80.0 kg/m².",
        )
        dpf = st.number_input(
            "Diabetes Pedigree Function *",
            min_value=0.05,
            max_value=3.0,
            value=0.45,
            step=0.01,
            help="Genetic/family diabetes likelihood score (0.05 - 3.00).",
        )
        skin_thickness = st.number_input(
            "Triceps Skin Fold Thickness (mm) — Optional",
            min_value=5.0,
            max_value=100.0,
            value=None,
            step=1.0,
            placeholder="Leave blank to impute median",
        )
        insulin = st.number_input(
            "2-Hour Serum Insulin (mu U/mL) — Optional",
            min_value=10.0,
            max_value=900.0,
            value=None,
            step=1.0,
            placeholder="Leave blank to impute median",
        )

    submitted = st.form_submit_button("Run Diabetes Risk Assessment", type="primary")

if submitted:
    inputs = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age,
    }

    errors = []
    pid_err = validate_patient_id_input(patient_id)
    if pid_err:
        errors.append(pid_err)
    errors.extend(validate_clinical_inputs("diabetes", inputs))

    if errors:
        for err in errors:
            st.error(err)
    else:
        try:
            result = run_disease_prediction("diabetes", inputs)
            saved_ok, save_msg = save_prediction(
                patient_id=patient_id,
                patient_age=int(age),
                disease_type="Diabetes",
                predicted_label=result["predicted_label"],
                risk_category=result["risk_category"],
                probability=result["probability"],
                model_name=result["model_name"],
                explanation=result["explanation"],
                input_features=inputs,
                created_at=result["timestamp"],
            )
            st.session_state["latest_diabetes_pred"] = (result, saved_ok, save_msg, inputs)
        except Exception as exc:
            st.error(f"Prediction failed unexpectedly: {exc}")

if "latest_diabetes_pred" in st.session_state:
    res, s_ok, s_msg, inp = st.session_state["latest_diabetes_pred"]
    render_prediction_output(res, s_ok, s_msg, inputs=inp)
else:
    render_disclaimer()
