"""Chronic Kidney Disease (CKD) Risk Prediction Module."""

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

setup_page(page_title="Kidney Disease Prediction", page_icon="🫘")

render_hero(
    title="Chronic Kidney Disease (CKD) Risk Prediction Module",
    subtitle="Evaluate renal risk patterns using the trained UCI Chronic Kidney Disease ML pipeline.",
)

pipeline, report, load_error = load_model_and_report("kidney")
if load_error or pipeline is None:
    st.error(load_error or "Kidney disease model is currently unavailable.")
    render_disclaimer()
    st.stop()

selected_model = (report or {}).get("selected_model", {}).get("name", "Trained Pipeline")
st.info(f"Active Model Pipeline: **{selected_model}** (handles numeric + categorical clinical indicators via Joblib)")

patient_id, registered_age = patient_selector_block("kidney")

with st.form("kidney_prediction_form"):
    st.markdown("#### Primary Renal & Blood Chemistry Labs")
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        age = st.number_input(
            "Patient Age (years) *",
            min_value=1,
            max_value=120,
            value=registered_age if registered_age else 48,
            step=1,
        )
        bp = st.number_input(
            "Blood Pressure (mm Hg) *",
            min_value=0.0,
            max_value=220.0,
            value=80.0,
            step=1.0,
        )
        sg = st.selectbox(
            "Specific Gravity (sg)",
            options=[1.005, 1.010, 1.015, 1.020, 1.025],
            index=3,
        )
        al = st.selectbox("Albumin (al, 0-5)", options=[0, 1, 2, 3, 4, 5], index=0)
        su = st.selectbox("Sugar (su, 0-5)", options=[0, 1, 2, 3, 4, 5], index=0)

    with c2:
        bgr = st.number_input(
            "Blood Glucose Random (mg/dL)",
            min_value=40.0,
            max_value=600.0,
            value=115.0,
            step=1.0,
        )
        bu = st.number_input(
            "Blood Urea (mg/dL)",
            min_value=5.0,
            max_value=400.0,
            value=36.0,
            step=1.0,
        )
        sc = st.number_input(
            "Serum Creatinine (mg/dL)",
            min_value=0.2,
            max_value=80.0,
            value=1.1,
            step=0.1,
        )
        sod = st.number_input(
            "Sodium (mEq/L)",
            min_value=100.0,
            max_value=170.0,
            value=138.0,
            step=1.0,
        )
        pot = st.number_input(
            "Potassium (mEq/L)",
            min_value=2.0,
            max_value=10.0,
            value=4.3,
            step=0.1,
        )

    with c3:
        hemo = st.number_input(
            "Haemoglobin (g/dL)",
            min_value=3.0,
            max_value=22.0,
            value=14.2,
            step=0.1,
        )
        pcv = st.number_input(
            "Packed Cell Volume (%)",
            min_value=10.0,
            max_value=65.0,
            value=43.0,
            step=1.0,
        )
        wc = st.number_input(
            "White Blood Cell Count (cells/cumm)",
            min_value=1500.0,
            max_value=35000.0,
            value=7500.0,
            step=100.0,
        )
        rc = st.number_input(
            "Red Blood Cell Count (millions/cmm)",
            min_value=1.5,
            max_value=9.0,
            value=4.9,
            step=0.1,
        )

    with st.expander("Urinalysis & Clinical History Indicators (Optional / Categorical)", expanded=True):
        u1, u2, u3, u4, u5 = st.columns(5)
        with u1:
            rbc = st.selectbox("RBC (Urine)", options=["normal", "abnormal"])
            pc = st.selectbox("Pus Cell (pc)", options=["normal", "abnormal"])
        with u2:
            pcc = st.selectbox("Pus Cell Clumps", options=["notpresent", "present"])
            ba = st.selectbox("Bacteria", options=["notpresent", "present"])
        with u3:
            htn = st.selectbox("Hypertension", options=["no", "yes"])
            dm = st.selectbox("Diabetes Mellitus", options=["no", "yes"])
        with u4:
            cad = st.selectbox("Coronary Artery Dis.", options=["no", "yes"])
            appet = st.selectbox("Appetite", options=["good", "poor"])
        with u5:
            pe = st.selectbox("Pedal Edema", options=["no", "yes"])
            ane = st.selectbox("Anemia", options=["no", "yes"])

    submitted = st.form_submit_button("Run Kidney Disease Risk Assessment", type="primary")

if submitted:
    inputs = {
        "age": float(age),
        "bp": float(bp),
        "sg": float(sg),
        "al": float(al),
        "su": float(su),
        "bgr": float(bgr),
        "bu": float(bu),
        "sc": float(sc),
        "sod": float(sod),
        "pot": float(pot),
        "hemo": float(hemo),
        "pcv": float(pcv),
        "wc": float(wc),
        "rc": float(rc),
        "rbc": rbc,
        "pc": pc,
        "pcc": pcc,
        "ba": ba,
        "htn": htn,
        "dm": dm,
        "cad": cad,
        "appet": appet,
        "pe": pe,
        "ane": ane,
    }

    errors = []
    pid_err = validate_patient_id_input(patient_id)
    if pid_err:
        errors.append(pid_err)
    errors.extend(validate_clinical_inputs("kidney", inputs))

    if errors:
        for err in errors:
            st.error(err)
    else:
        try:
            result = run_disease_prediction("kidney", inputs)
            saved_ok, save_msg = save_prediction(
                patient_id=patient_id,
                patient_age=int(age),
                disease_type="Kidney Disease",
                predicted_label=result["predicted_label"],
                risk_category=result["risk_category"],
                probability=result["probability"],
                model_name=result["model_name"],
                explanation=result["explanation"],
                input_features=inputs,
                created_at=result["timestamp"],
            )
            st.session_state["latest_kidney_pred"] = (result, saved_ok, save_msg, inputs)
        except Exception as exc:
            st.error(f"Prediction failed unexpectedly: {exc}")

if "latest_kidney_pred" in st.session_state:
    res, s_ok, s_msg, inp = st.session_state["latest_kidney_pred"]
    render_prediction_output(res, s_ok, s_msg, inputs=inp)
else:
    render_disclaimer()
