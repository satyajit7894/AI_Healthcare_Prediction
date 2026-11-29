"""Home Dashboard entry point for the AI Healthcare Prediction & Risk Analysis System."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.db import get_dashboard_stats, list_predictions
from utils.ui import render_disclaimer, render_hero, render_kpi_card, setup_page
from utils.visualization import plot_disease_distribution, plot_risk_category_distribution

setup_page(page_title="Home Dashboard", page_icon="🏥")

render_hero(
    title="AI Healthcare Prediction & Risk Analysis System",
    subtitle=(
        "Multi-disease statistical risk screening across Diabetes, Heart Disease, and Chronic Kidney Disease "
        "powered by Scikit-learn pipelines, SQLite record management, and interactive Plotly analytics."
    ),
)

stats = get_dashboard_stats()
by_disease = stats["by_disease"]
recent_preds = list_predictions(limit=10)

# Top-level KPI Summary Row
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    render_kpi_card(
        "Registered Patients",
        str(stats["total_patients"]),
        "Stored in SQLite",
        variant="navy",
    )
with col2:
    render_kpi_card(
        "Total Predictions",
        str(stats["total_predictions"]),
        "Across all 3 modules",
        variant="",
    )
with col3:
    d_stat = by_disease["Diabetes"]
    render_kpi_card(
        "Diabetes Screenings",
        str(d_stat["total"]),
        f"High risk: {d_stat['high_risk']} | Low: {d_stat['low_risk']}",
        variant="teal",
    )
with col4:
    h_stat = by_disease["Heart Disease"]
    render_kpi_card(
        "Heart Screenings",
        str(h_stat["total"]),
        f"High risk: {h_stat['high_risk']} | Low: {h_stat['low_risk']}",
        variant="amber",
    )
with col5:
    k_stat = by_disease["Kidney Disease"]
    render_kpi_card(
        "Kidney Screenings",
        str(k_stat["total"]),
        f"High risk: {k_stat['high_risk']} | Low: {k_stat['low_risk']}",
        variant="navy",
    )

st.markdown("### Quick Launch Modules")
q1, q2, q3, q4, q5 = st.columns(5)
with q1:
    st.page_link("pages/1_Diabetes_Prediction.py", label="🩸 Diabetes Prediction", width="stretch")
with q2:
    st.page_link("pages/2_Heart_Prediction.py", label="❤️ Heart Disease Prediction", width="stretch")
with q3:
    st.page_link("pages/3_Kidney_Prediction.py", label="🫘 Kidney Disease Prediction", width="stretch")
with q4:
    st.page_link("pages/4_Patient_Registration.py", label="📝 Register Patient", width="stretch")
with q5:
    st.page_link("pages/9_AI_Health_Assistant.py", label="🤖 AI Health Assistant", width="stretch")

st.markdown("---")

if stats["total_predictions"] == 0:
    st.info(
        "No prediction records exist in the database yet. Register a patient or run a prediction in the "
        "Diabetes, Heart Disease, or Kidney Disease module to populate live dashboard analytics."
    )
else:
    df_all = pd.DataFrame(list_predictions())
    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        st.plotly_chart(plot_disease_distribution(df_all), width="stretch")
    with c_right:
        st.plotly_chart(plot_risk_category_distribution(df_all), width="stretch")

    st.markdown("### Recent Prediction History")
    df_recent = pd.DataFrame(recent_preds)
    display_cols = [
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
    df_display = df_recent[display_cols].copy()
    df_display["probability"] = df_display["probability"].apply(
        lambda v: f"{v * 100:.1f}%" if pd.notna(v) else "N/A"
    )
    df_display.columns = [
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
    st.dataframe(df_display, width="stretch", hide_index=True)

render_disclaimer()
