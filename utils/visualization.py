"""Reusable Plotly visualizations with a consistent medical light-blue & navy theme."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

NAVY = "#0B2545"
PRIMARY_BLUE = "#1D6FA5"
SKY_BLUE = "#5AB2FF"
TEAL = "#0D9488"
AMBER = "#D97706"
CORAL = "#DC2626"
SLATE = "#475569"

RISK_COLOR_MAP = {
    "Low Risk (Model-Estimated)": TEAL,
    "Moderate Risk (Model-Estimated)": AMBER,
    "High Risk (Model-Estimated)": CORAL,
}

DISEASE_COLOR_MAP = {
    "Diabetes": "#1D6FA5",
    "Heart Disease": "#0B2545",
    "Kidney Disease": "#0D9488",
    "Cold & Fever": "#6366F1",
}


def _apply_medical_layout(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    """Apply clean medical dashboard styling to any Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=NAVY, family="Inter, Segoe UI, sans-serif")),
        template="plotly_white",
        height=height,
        margin=dict(l=24, r=24, t=52, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,252,0.65)",
        font=dict(color="#1E293B", family="Inter, Segoe UI, sans-serif", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def plot_risk_gauge(probability: float, risk_category: str) -> go.Figure:
    """Render a model-estimated probability gauge chart."""
    pct = round(probability * 100.0, 1)
    bar_color = RISK_COLOR_MAP.get(risk_category, PRIMARY_BLUE)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 34, "color": NAVY}},
            title={"text": "Model-Estimated Risk Probability", "font": {"size": 14, "color": SLATE}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": SLATE},
                "bar": {"color": bar_color, "thickness": 0.30},
                "bgcolor": "#FFFFFF",
                "borderwidth": 1,
                "bordercolor": "#CBD5E1",
                "steps": [
                    {"range": [0, 35], "color": "#CCFBF1"},
                    {"range": [35, 65], "color": "#FEF3C7"},
                    {"range": [65, 100], "color": "#FEE2E2"},
                ],
                "threshold": {
                    "line": {"color": NAVY, "width": 3},
                    "thickness": 0.75,
                    "value": pct,
                },
            },
        )
    )
    fig.update_layout(
        height=270,
        margin=dict(l=24, r=24, t=42, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif"),
    )
    return fig


def plot_local_contributions(contributions: List[Dict[str, Any]], top_n: int = 8) -> go.Figure:
    """Plot per-feature sensitivity shifts relative to training baselines."""
    subset = contributions[:top_n][::-1]
    labels = [item["label"] for item in subset]
    deltas = [round(item["delta_prob"] * 100.0, 2) for item in subset]
    colors = [CORAL if d >= 0 else TEAL for d in deltas]

    fig = go.Figure(
        go.Bar(
            x=deltas,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{'+' if d >= 0 else ''}{d:.1f} pp" for d in deltas],
            textposition="outside",
        )
    )
    fig.update_xaxes(title_text="Estimated Risk Shift vs. Training Baseline (percentage points)", zeroline=True, zerolinecolor="#94A3B8")
    return _apply_medical_layout(fig, "Top Feature Contributions for This Prediction", height=340)


def plot_disease_distribution(df_preds: pd.DataFrame) -> go.Figure:
    """Bar/donut distribution of recorded predictions by disease module."""
    counts = df_preds["disease_type"].value_counts().reset_index()
    counts.columns = ["Disease", "Count"]
    fig = px.pie(
        counts,
        names="Disease",
        values="Count",
        hole=0.52,
        color="Disease",
        color_discrete_map=DISEASE_COLOR_MAP,
    )
    fig.update_traces(textposition="inside", textinfo="percent+value")
    return _apply_medical_layout(fig, "Recorded Predictions by Disease Module", height=340)


def plot_risk_category_distribution(df_preds: pd.DataFrame) -> go.Figure:
    """Stacked bar of risk categories grouped by disease module."""
    grouped = (
        df_preds.groupby(["disease_type", "risk_category"])
        .size()
        .reset_index(name="Count")
    )
    fig = px.bar(
        grouped,
        x="disease_type",
        y="Count",
        color="risk_category",
        barmode="stack",
        color_discrete_map=RISK_COLOR_MAP,
        labels={"disease_type": "Disease Module", "risk_category": "Risk Tier"},
    )
    return _apply_medical_layout(fig, "Model-Estimated Risk Tier Breakdown", height=340)


def plot_age_distribution(df_preds: pd.DataFrame) -> go.Figure:
    """Age-group distribution of recorded predictions."""
    df_copy = df_preds.copy()
    bins = [0, 29, 44, 59, 74, 120]
    labels = ["<30", "30-44", "45-59", "60-74", "75+"]
    df_copy["Age Group"] = pd.cut(df_copy["patient_age"], bins=bins, labels=labels, right=True)
    grouped = (
        df_copy.groupby(["Age Group", "risk_category"], observed=False)
        .size()
        .reset_index(name="Count")
    )
    fig = px.bar(
        grouped,
        x="Age Group",
        y="Count",
        color="risk_category",
        barmode="group",
        color_discrete_map=RISK_COLOR_MAP,
        labels={"risk_category": "Risk Tier"},
    )
    return _apply_medical_layout(fig, "Prediction Distribution by Patient Age Bracket", height=350)


def plot_monthly_trends(df_preds: pd.DataFrame) -> go.Figure:
    """Monthly trend line of recorded predictions over time."""
    df_copy = df_preds.copy()
    df_copy["Month"] = pd.to_datetime(df_copy["created_at"], errors="coerce").dt.to_period("M").astype(str)
    df_copy = df_copy.dropna(subset=["Month"])
    grouped = (
        df_copy.groupby(["Month", "disease_type"])
        .size()
        .reset_index(name="Predictions")
        .sort_values("Month")
    )
    fig = px.line(
        grouped,
        x="Month",
        y="Predictions",
        color="disease_type",
        markers=True,
        color_discrete_map=DISEASE_COLOR_MAP,
        labels={"disease_type": "Disease Module"},
    )
    fig.update_yaxes(rangemode="tozero", dtick=1)
    return _apply_medical_layout(fig, "Monthly Prediction Volume Trend", height=350)


def plot_model_comparison(report: Dict[str, Any], metric_split: str = "test_metrics") -> go.Figure:
    """Grouped bar chart comparing all 4 candidate models across 5 evaluation metrics."""
    rows = []
    metric_labels = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1_score": "F1-Score",
        "roc_auc": "ROC-AUC",
    }
    for model_name, info in report.get("models", {}).items():
        metrics = info.get(metric_split, {})
        for key, label in metric_labels.items():
            rows.append(
                {
                    "Algorithm": model_name,
                    "Metric": label,
                    "Score": round(float(metrics.get(key, 0.0)) * 100.0, 2),
                }
            )
    df_plot = pd.DataFrame(rows)
    fig = px.bar(
        df_plot,
        x="Metric",
        y="Score",
        color="Algorithm",
        barmode="group",
        text_auto=".1f",
        color_discrete_sequence=[NAVY, PRIMARY_BLUE, TEAL, SKY_BLUE],
    )
    fig.update_yaxes(range=[0, 108], title_text="Score (%)")
    split_title = "Held-Out Test Set" if metric_split == "test_metrics" else "5-Fold Stratified CV"
    return _apply_medical_layout(
        fig,
        f"{report.get('disease_label', '')} — Algorithm Comparison ({split_title})",
        height=390,
    )


def plot_roc_curves(report: Dict[str, Any]) -> go.Figure:
    """Overlay ROC curves for all 4 candidate algorithms on the held-out test split."""
    fig = go.Figure()
    palette = [NAVY, PRIMARY_BLUE, TEAL, AMBER]
    for idx, (model_name, info) in enumerate(report.get("models", {}).items()):
        test_m = info.get("test_metrics", {})
        roc = test_m.get("roc_curve", {})
        auc_val = test_m.get("roc_auc", 0.0)
        fig.add_trace(
            go.Scatter(
                x=roc.get("fpr", [0, 1]),
                y=roc.get("tpr", [0, 1]),
                mode="lines",
                name=f"{model_name} (AUC = {auc_val:.3f})",
                line=dict(width=2.5, color=palette[idx % len(palette)]),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(dash="dash", color="#94A3B8", width=1.5),
        )
    )
    fig.update_xaxes(title_text="False Positive Rate")
    fig.update_yaxes(title_text="True Positive Rate")
    return _apply_medical_layout(fig, "Test-Set ROC Curves Across Candidate Models", height=380)


def plot_confusion_matrix(cm: List[List[int]], model_name: str) -> go.Figure:
    """Annotated Plotly confusion matrix heatmap."""
    z = cm if cm else [[0, 0], [0, 0]]
    labels = ["Negative (0)", "Positive (1)"]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            colorscale=[[0, "#EFF6FF"], [1, "#0B2545"]],
            showscale=False,
            text=[[str(val) for val in row] for row in z],
            texttemplate="%{text}",
            textfont={"size": 16},
        )
    )
    fig.update_xaxes(title_text="Predicted Class")
    fig.update_yaxes(title_text="Actual Class", autorange="reversed")
    return _apply_medical_layout(fig, f"Confusion Matrix — {model_name}", height=320)


def plot_feature_importance(
    feature_importances: List[Dict[str, Any]],
    feature_labels: Dict[str, str],
    top_n: int = 12,
) -> go.Figure:
    """Horizontal bar chart of test-set permutation feature importances (ROC-AUC drop)."""
    subset = feature_importances[:top_n][::-1]
    labels = [feature_labels.get(item["feature"], item["feature"]) for item in subset]
    scores = [item["importance_mean"] for item in subset]
    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker_color=PRIMARY_BLUE,
            text=[f"{s:.4f}" for s in scores],
            textposition="outside",
        )
    )
    fig.update_xaxes(title_text="Mean ROC-AUC Permutation Importance")
    return _apply_medical_layout(fig, "Top Predictive Features (Permutation Importance)", height=380)
