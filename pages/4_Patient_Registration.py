"""Patient Registration & Directory Management Page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.db import delete_patient, list_patients, register_patient
from utils.ui import render_disclaimer, render_hero, setup_page
from utils.validation import mask_contact, validate_patient_registration

setup_page(page_title="Patient Registration", page_icon="📝")

render_hero(
    title="Patient Registration & Directory",
    subtitle="Register patients safely in SQLite, search active records, and manage demographic entries.",
)

col_form, col_list = st.columns([1.0, 1.35], gap="large")

with col_form:
    st.markdown("### Register New Patient")
    with st.form("patient_registration_form", clear_on_submit=True):
        patient_id = st.text_input(
            "Patient ID *",
            placeholder="e.g., PAT-1001",
            help="Unique identifier (2-32 alphanumeric characters, '-' or '_').",
        )
        name = st.text_input("Full Name *", placeholder="e.g., Asha Verma")
        age = st.number_input("Age (years) *", min_value=1, max_value=120, value=35, step=1)
        gender = st.selectbox("Gender *", options=["Female", "Male", "Other"])
        contact = st.text_input(
            "Contact (Phone or Email) *",
            placeholder="e.g., +91-9876543210 or name@example.com",
            help="Stored minimally for follow-up identification; masked in directory table.",
        )
        submit_reg = st.form_submit_button("Register Patient", type="primary")

    if submit_reg:
        errors = validate_patient_registration(patient_id, name, int(age), gender, contact)
        if errors:
            for err in errors:
                st.error(err)
        else:
            ok, msg = register_patient(patient_id, name, int(age), gender, contact)
            if ok:
                st.success(msg)
            else:
                st.error(msg)

with col_list:
    st.markdown("### Registered Patients Directory")
    search_q = st.text_input(
        "Search Patients by ID or Name",
        placeholder="Type Patient ID or Name...",
    )
    patients = list_patients(search_query=search_q)

    if not patients:
        st.info("No matching patient records found in the database.")
    else:
        df_p = pd.DataFrame(patients)
        df_p["masked_contact"] = df_p["contact"].apply(mask_contact)
        df_view = df_p[["patient_id", "name", "age", "gender", "masked_contact", "created_at"]].copy()
        df_view.columns = ["Patient ID", "Name", "Age", "Gender", "Contact (Masked)", "Registered At"]
        st.dataframe(df_view, width="stretch", hide_index=True)

        st.markdown("#### Remove Patient Record")
        del_id = st.selectbox(
            "Select Patient ID to Delete",
            options=[p["patient_id"] for p in patients],
            key="delete_patient_select",
        )
        also_del_preds = st.checkbox(
            "Also delete all prediction history linked to this Patient ID",
            value=True,
        )
        confirm_del = st.checkbox(
            f"Confirm permanent deletion of patient '{del_id}'",
            value=False,
            key="confirm_delete_patient",
        )
        if st.button("Delete Selected Patient", disabled=not confirm_del):
            ok, msg = delete_patient(del_id, delete_predictions=also_del_preds)
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

render_disclaimer()
