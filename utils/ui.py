"""Shared Streamlit UI helpers, CSS loader, and reusable prediction result components."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import streamlit as st

from database.db import init_db, list_patients
from utils.ai_assistant import resolve_gemini_api_key, summarize_prediction_with_ai
from utils.prediction import MEDICAL_DISCLAIMER
from utils.visualization import plot_local_contributions, plot_risk_gauge

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSS_PATH = PROJECT_ROOT / "assets" / "style.css"


def load_custom_css() -> None:
    """Inject custom CSS theme from assets/style.css."""
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def setup_page(page_title: str, page_icon: str = "🩺") -> None:
    """Configure Streamlit page, initialize database, apply CSS, and render sidebar info."""
    st.set_page_config(
        page_title=f"{page_title} | AI Healthcare Risk System",
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_db()
    load_custom_css()

    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.4rem 0 0.8rem 0; border-bottom: 1px solid rgba(255,255,255,0.14); margin-bottom: 0.8rem;">
                <div style="font-size: 1.05rem; font-weight: 700; color: #FFFFFF;">
                    🩺 MedRisk AI
                </div>
                <div style="font-size: 0.78rem; color: #BAE6FD; margin-top: 0.15rem;">
                    Clinical Risk Screening & Analytics
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "Educational screening prototype powered by Scikit-learn pipelines. "
            "Not a clinical diagnostic device."
        )


def render_hero(title: str, subtitle: str) -> None:
    """Render top navy-to-blue gradient banner."""
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>{safe_title}</h1>
            <p>{safe_sub}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "", variant: str = "") -> None:
    """Render a rounded white KPI metric card with soft shadow."""
    cls = f"kpi-card {variant}".strip()
    safe_label = html.escape(label)
    safe_value = html.escape(str(value))
    safe_sub = html.escape(subtext)
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{safe_label}</div>
            <div class="kpi-value">{safe_value}</div>
            <div class="kpi-sub">{safe_sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def safe_page_link(page: str, label: str, **kwargs: Any) -> None:
    """Render st.page_link when multipage entrypoint is active, falling back gracefully."""
    try:
        st.page_link(page, label=label, **kwargs)
    except Exception:
        st.caption(f"Navigate to **{label}** using the left sidebar.")


def render_disclaimer() -> None:
    """Render prominent educational-use medical disclaimer."""
    st.markdown(
        f'<div class="disclaimer-box"><strong>Medical & Educational Disclaimer:</strong> {html.escape(MEDICAL_DISCLAIMER)}</div>',
        unsafe_allow_html=True,
    )


def patient_selector_block(key_prefix: str) -> Tuple[str, Optional[int]]:
    """Allow selecting a registered patient or entering a Patient ID."""
    patients = list_patients()
    mode_options = ["Select Registered Patient", "Enter Patient ID Manually"] if patients else ["Enter Patient ID Manually"]
    mode = st.radio(
        "Patient Identification Mode",
        options=mode_options,
        horizontal=True,
        key=f"{key_prefix}_id_mode",
    )

    if mode == "Select Registered Patient" and patients:
        label_map = {
            f"{p['patient_id']} — {p['name']} (Age {p['age']}, {p['gender']})": p
            for p in patients
        }
        chosen_label = st.selectbox(
            "Registered Patient",
            options=list(label_map.keys()),
            key=f"{key_prefix}_patient_select",
        )
        chosen = label_map[chosen_label]
        return chosen["patient_id"], int(chosen["age"])

    patient_id = st.text_input(
        "Patient ID",
        placeholder="e.g., PAT-1001",
        help="Use 2-32 alphanumeric characters, '-' or '_'. Register patients in Patient Registration for full profile tracking.",
        key=f"{key_prefix}_manual_pid",
    )
    return patient_id.strip(), None


def render_prediction_output(
    result: Dict[str, Any],
    saved_ok: bool,
    save_msg: str,
    inputs: Optional[Dict[str, Any]] = None,
) -> None:
    """Render prediction risk card, probability gauge, feature drivers, optional AI summary, and disclaimer."""
    risk = result["risk_category"]
    if risk.startswith("High"):
        badge_cls = "risk-high"
    elif risk.startswith("Moderate"):
        badge_cls = "risk-moderate"
    else:
        badge_cls = "risk-low"

    prob = result.get("probability")
    prob_str = f"{prob * 100:.1f}%" if prob is not None else "Not available"

    st.markdown("### Assessment Summary")
    col_left, col_right = st.columns([1.25, 1.0], gap="large")

    with col_left:
        st.markdown(
            f"""
            <div class="medical-card">
                <div class="risk-badge {badge_cls}">{html.escape(risk)}</div>
                <p style="margin: 0.35rem 0; color: #334155;">
                    <strong>Disease Module:</strong> {html.escape(result['disease_label'])}<br>
                    <strong>Model Probability:</strong> {html.escape(prob_str)}<br>
                    <strong>Selected Model:</strong> {html.escape(result['model_name'])}<br>
                    <strong>Assessment Timestamp:</strong> {html.escape(result['timestamp'])}
                </p>
                <hr style="border: none; border-top: 1px solid #E2E8F0; margin: 0.8rem 0;">
                <p style="margin: 0; color: #1E293B; line-height: 1.55;">
                    <strong>Model Explanation:</strong><br>
                    {html.escape(result['explanation'])}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if saved_ok:
            st.success(save_msg)
        else:
            st.warning(f"Prediction computed, but could not save to database: {save_msg}")

    with col_right:
        if prob is not None:
            st.plotly_chart(plot_risk_gauge(prob, risk), width="stretch")
        else:
            st.info("Probability calibration is not supported by this model configuration.")

    if result.get("contributions"):
        st.plotly_chart(
            plot_local_contributions(result["contributions"]),
            width="stretch",
        )

    st.markdown("### AI Plain-Language Insights (Optional)")
    api_key = resolve_gemini_api_key()
    cache_key = f"ai_summary_{result['disease_key']}_{result['timestamp']}"

    if api_key:
        c_ai1, c_ai2 = st.columns([1.4, 1.0])
        with c_ai1:
            if st.button("✨ Generate Gemini Plain-Language Explanation", key=f"btn_{cache_key}", type="primary"):
                with st.spinner("Generating plain-language educational summary..."):
                    ok, ai_text, model_used = summarize_prediction_with_ai(result, inputs or {}, api_key)
                st.session_state[cache_key] = (ok, ai_text, model_used)
        with c_ai2:
            safe_page_link("pages/9_AI_Health_Assistant.py", label="💬 Ask Follow-up Questions in AI Chat", width="stretch")

        if cache_key in st.session_state:
            ok, ai_text, model_used = st.session_state[cache_key]
            if ok:
                st.markdown(
                    f'<div class="medical-card"><strong>Gemini Educational Insights (<code>{html.escape(model_used)}</code>):</strong></div>',
                    unsafe_allow_html=True,
                )
                st.markdown(ai_text)
            else:
                st.error(ai_text)
    else:
        st.info(
            "Configure `GEMINI_API_KEY` in Streamlit Secrets (or enter it in the **AI Health Assistant** page) "
            "to unlock optional plain-language AI explanations and clinician discussion questions."
        )
        safe_page_link("pages/9_AI_Health_Assistant.py", label="💬 Open AI Health Assistant")

    render_disclaimer()
