"""Model Performance, Validation Metrics, Confusion Matrices & Dataset Limitations Page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.prediction import load_model_and_report
from utils.preprocessing import FEATURE_DISPLAY_NAMES
from utils.ui import render_disclaimer, render_hero, render_kpi_card, setup_page
from utils.visualization import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    plot_roc_curves,
)

setup_page(page_title="Model Performance", page_icon="📈")

render_hero(
    title="Model Performance & Validation Reports",
    subtitle=(
        "Detailed comparison of Logistic Regression, Random Forest, Decision Tree, and Support Vector Machine "
        "using 5-fold stratified cross-validation and held-out 20% test evaluation."
    ),
)

DISEASE_OPTIONS = {
    "Diabetes (PIMA Indians Dataset)": "diabetes",
    "Heart Disease (Combined UCI/Kaggle Dataset)": "heart",
    "Chronic Kidney Disease (UCI CKD Dataset)": "kidney",
}

chosen_label = st.selectbox("Choose Disease Module", options=list(DISEASE_OPTIONS.keys()))
disease_key = DISEASE_OPTIONS[chosen_label]

_, report, err = load_model_and_report(disease_key)
if err or not report:
    st.error(err or "Model evaluation report is unavailable.")
    render_disclaimer()
    st.stop()

exp = report["exploration"]
selected = report["selected_model"]
best_name = selected["name"]
best_test = report["models"][best_name]["test_metrics"]

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    render_kpi_card("Selected Model", best_name, "Chosen via CV composite", variant="navy")
with k2:
    render_kpi_card("Test ROC-AUC", f"{best_test['roc_auc']:.3f}", "Held-out 20% split", variant="teal")
with k3:
    render_kpi_card("Test Recall", f"{best_test['recall'] * 100:.1f}%", "Sensitivity (positive class)", variant="")
with k4:
    render_kpi_card("Test F1-Score", f"{best_test['f1_score'] * 100:.1f}%", "Precision-Recall balance", variant="amber")
with k5:
    render_kpi_card("Test Accuracy", f"{best_test['accuracy'] * 100:.1f}%", f"N={exp['test_rows']} test samples", variant="navy")

st.info(f"**Selection Rationale:** {selected['selection_rationale']}")

# Comparison Table
st.markdown("### Candidate Model Evaluation Table")
metric_view = st.radio(
    "Evaluation Split",
    options=["Held-Out Test Set (20%)", "5-Fold Stratified Cross-Validation (Train 80%)"],
    horizontal=True,
)
split_key = "test_metrics" if metric_view.startswith("Held-Out") else "cv_metrics"

rows = []
for algo, info in report["models"].items():
    m = info[split_key]
    rows.append(
        {
            "Algorithm": f"⭐ {algo}" if algo == best_name else algo,
            "CV Composite Score": f"{info['selection_score']:.4f}",
            "Accuracy": f"{m['accuracy'] * 100:.2f}%",
            "Precision": f"{m['precision'] * 100:.2f}%",
            "Recall": f"{m['recall'] * 100:.2f}%",
            "F1-Score": f"{m['f1_score'] * 100:.2f}%",
            "ROC-AUC": f"{m['roc_auc']:.4f}",
        }
    )
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

c1, c2 = st.columns(2, gap="large")
with c1:
    st.plotly_chart(plot_model_comparison(report, metric_split=split_key), width="stretch")
with c2:
    st.plotly_chart(plot_roc_curves(report), width="stretch")

st.markdown("### Confusion Matrices (Held-Out Test Set)")
cm_cols = st.columns(2, gap="large")
for idx, (algo, info) in enumerate(report["models"].items()):
    with cm_cols[idx % 2]:
        cm = info["test_metrics"]["confusion_matrix"]
        title = f"{algo} (Selected)" if algo == best_name else algo
        st.plotly_chart(plot_confusion_matrix(cm, title), width="stretch")

st.markdown("### Global Feature Importance & Dataset Exploration")
fi_col, exp_col = st.columns([1.25, 1.0], gap="large")
with fi_col:
    st.plotly_chart(
        plot_feature_importance(selected["feature_importances"], FEATURE_DISPLAY_NAMES),
        width="stretch",
    )

with exp_col:
    st.markdown("#### Dataset Exploration Summary")
    st.markdown(f"- **Source:** {report['dataset_source']}")
    st.markdown(f"- **Description:** {report['dataset_description']}")
    st.markdown(
        f"- **Rows / Features:** {exp['cleaned_rows']} samples | {exp['feature_count']} features "
        f"(Train: {exp['train_rows']}, Test: {exp['test_rows']})"
    )
    st.markdown(f"- **Class Balance (0 vs 1):** {exp['class_distribution']}")
    missing_nonzero = {k: v for k, v in exp["cleaned_missing_counts"].items() if v > 0}
    if missing_nonzero:
        st.markdown(f"- **Missing Values Imputed Inside Pipeline:** {missing_nonzero}")
    else:
        st.markdown("- **Missing Values:** None after cleaning.")

st.markdown("### Dataset & Model Limitations")
for lim in report.get("limitations", []):
    st.warning(lim)

render_disclaimer()
