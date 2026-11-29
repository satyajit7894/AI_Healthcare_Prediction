"""Interactive Health Analytics & Evaluation Dashboard."""

from __future__ import annotations

from datetime import date, timedelta
import pandas as pd
import streamlit as st

from database.db import list_predictions
from utils.prediction import load_model_and_report
from utils.ui import render_disclaimer, render_hero, render_kpi_card, setup_page
from utils.visualization import (
    plot_age_distribution,
    plot_confusion_matrix,
    plot_disease_distribution,
    plot_model_comparison,
    plot_monthly_trends,
    plot_risk_category_distribution,
)

setup_page(page_title="Health Analytics", page_icon="📊")

render_hero(
    title="Health Analytics & Screening Trends",
    subtitle="Explore recorded prediction distributions, age brackets, monthly trends, and model benchmarks.",
)

st.warning(
    "Important Interpretation Note: Charts below summarize recorded software screening runs in SQLite. "
    "They reflect model-estimated risk outputs for submitted inputs—NOT actual population disease prevalence."
)

all_records = list_predictions()

# Filters
col_f1, col_f2, col_f3 = st.columns(3)
with col_f1:
    disease_filter = st.selectbox(
        "Filter by Disease Module",
        options=["All", "Diabetes", "Heart Disease", "Kidney Disease"],
    )
with col_f2:
    default_start = date.today() - timedelta(days=365)
    start_date = st.date_input("Start Date", value=default_start)
with col_f3:
    end_date = st.date_input("End Date", value=date.today())

filtered_records = list_predictions(
    disease_type=disease_filter,
    start_date=start_date.isoformat(),
    end_date=end_date.isoformat(),
)

if not all_records:
    st.info(
        "No prediction records exist in the database yet. Run assessments in Diabetes, Heart Disease, "
        "or Kidney Disease modules to view live patient analytics below."
    )
elif not filtered_records:
    st.info("No predictions match the selected date range and disease filter.")
else:
    df_preds = pd.DataFrame(filtered_records)
    high_count = int((df_preds["risk_category"].str.startswith("High")).sum())
    mod_count = int((df_preds["risk_category"].str.startswith("Moderate")).sum())
    low_count = int((df_preds["risk_category"].str.startswith("Low")).sum())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Filtered Records", str(len(df_preds)), "Matching current filters", variant="navy")
    with k2:
        render_kpi_card("High Risk Tier", str(high_count), "Model-estimated high risk", variant="amber")
    with k3:
        render_kpi_card("Moderate Risk Tier", str(mod_count), "Model-estimated moderate risk", variant="")
    with k4:
        render_kpi_card("Low Risk Tier", str(low_count), "Model-estimated low risk", variant="teal")

    r1_c1, r1_c2 = st.columns(2, gap="large")
    with r1_c1:
        st.plotly_chart(plot_disease_distribution(df_preds), width="stretch")
    with r1_c2:
        st.plotly_chart(plot_risk_category_distribution(df_preds), width="stretch")

    r2_c1, r2_c2 = st.columns(2, gap="large")
    with r2_c1:
        st.plotly_chart(plot_age_distribution(df_preds), width="stretch")
    with r2_c2:
        st.plotly_chart(plot_monthly_trends(df_preds), width="stretch")

st.markdown("---")
st.markdown("### Model Benchmark Comparison & Confusion Matrices")

disease_map = {
    "Diabetes": "diabetes",
    "Heart Disease": "heart",
    "Kidney Disease": "kidney",
}
selected_benchmark = st.selectbox(
    "Select Disease Benchmark to Inspect",
    options=list(disease_map.keys()),
)
_, report, err = load_model_and_report(disease_map[selected_benchmark])

if err or not report:
    st.warning("Evaluation report not found for this module. Re-run the training script to generate it.")
else:
    b_col1, b_col2 = st.columns([1.35, 1.0], gap="large")
    with b_col1:
        st.plotly_chart(plot_model_comparison(report, metric_split="test_metrics"), width="stretch")
    with b_col2:
        selected_algo = report["selected_model"]["name"]
        cm = report["models"][selected_algo]["test_metrics"]["confusion_matrix"]
        st.plotly_chart(plot_confusion_matrix(cm, f"{selected_algo} (Selected)"), width="stretch")

render_disclaimer()
