"""Patient Prediction History & Record Management Page."""

from __future__ import annotations

import json
import pandas as pd
import streamlit as st

from database.db import delete_prediction, list_predictions
from utils.ui import render_disclaimer, render_hero, setup_page

setup_page(page_title="Patient History", page_icon="📋")

render_hero(
    title="Patient Prediction History",
    subtitle="Search, inspect, and manage historical model-estimated risk assessments stored in SQLite.",
)

f1, f2 = st.columns([1.4, 1.0])
with f1:
    search_pid = st.text_input(
        "Filter by Patient ID",
        placeholder="Enter full or partial Patient ID (e.g., PAT-1001)...",
    )
with f2:
    disease_filter = st.selectbox(
        "Filter by Disease Module",
        options=["All", "Diabetes", "Heart Disease", "Kidney Disease"],
    )

records = list_predictions(patient_id=search_pid, disease_type=disease_filter)

if not records:
    st.info("No prediction history records match your current filter.")
else:
    df_hist = pd.DataFrame(records)
    df_table = df_hist[
        [
            "id",
            "patient_id",
            "patient_name",
            "patient_age",
            "disease_type",
            "risk_category",
            "probability",
            "model_name",
            "created_at",
        ]
    ].copy()
    df_table["probability"] = df_table["probability"].apply(
        lambda v: f"{v * 100:.1f}%" if pd.notna(v) else "N/A"
    )
    df_table.columns = [
        "Record #",
        "Patient ID",
        "Patient Name",
        "Age",
        "Disease Module",
        "Risk Category",
        "Model Probability",
        "Model Used",
        "Timestamp",
    ]
    st.dataframe(df_table, width="stretch", hide_index=True)

    st.markdown("### Inspect or Delete a Prediction Record")
    record_map = {
        f"#{r['id']} — {r['patient_id']} | {r['disease_type']} | {r['risk_category']} ({r['created_at']})": r
        for r in records
    }
    chosen_label = st.selectbox("Select Prediction Record", options=list(record_map.keys()))
    chosen = record_map[chosen_label]

    c_detail, c_del = st.columns([1.5, 1.0], gap="large")
    with c_detail:
        st.markdown(f"**Explanation:** {chosen['explanation']}")
        try:
            parsed_inputs = json.loads(chosen["input_features"])
            with st.expander("View Recorded Clinical Inputs"):
                st.json(parsed_inputs)
        except Exception:
            pass

    with c_del:
        confirm_rec_del = st.checkbox(
            f"Confirm permanent deletion of Record #{chosen['id']}",
            value=False,
            key=f"confirm_del_pred_{chosen['id']}",
        )
        if st.button("Delete Prediction Record", disabled=not confirm_rec_del):
            ok, msg = delete_prediction(int(chosen["id"]))
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

render_disclaimer()
