"""Shared Streamlit UI helpers, production sidebar menu, corner AI chatbot, and prediction cards."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import streamlit as st

from database.db import init_db, list_patients
from utils.ai_assistant import generate_ai_response, resolve_gemini_api_key, summarize_prediction_with_ai
from utils.prediction import MEDICAL_DISCLAIMER
from utils.visualization import plot_local_contributions, plot_risk_gauge

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSS_PATH = PROJECT_ROOT / "assets" / "style.css"


def load_custom_css() -> None:
    """Inject custom CSS theme from assets/style.css."""
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def safe_page_link(page: str, label: str, **kwargs: Any) -> None:
    """Render st.page_link when multipage entrypoint is active, falling back gracefully."""
    try:
        st.page_link(page, label=label, **kwargs)
    except Exception:
        st.caption(f"• {label}")


def _render_sidebar_nav() -> None:
    """Render stylish, grouped production-style navigation inside the sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">🩺 MedRisk AI</div>
                <div class="sidebar-brand-sub">Clinical Risk &amp; Analytics Suite</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="nav-section-label">Overview</div>', unsafe_allow_html=True)
        safe_page_link("app.py", label="🏠 Dashboard", width="stretch")

        st.markdown('<div class="nav-section-label">AI Support</div>', unsafe_allow_html=True)
        safe_page_link("pages/9_AI_Health_Assistant.py", label="🤖 AI Assistant", width="stretch")

        st.markdown('<div class="nav-section-label">Patient Care</div>', unsafe_allow_html=True)
        safe_page_link("pages/4_Patient_Registration.py", label="📝 Patient Registration", width="stretch")
        safe_page_link("pages/5_Patient_History.py", label="📋 Patient History", width="stretch")

        st.markdown('<div class="nav-section-label">Diseases</div>', unsafe_allow_html=True)
        safe_page_link("pages/1_Diabetes_Prediction.py", label="🩸 Diabetes Prediction", width="stretch")
        safe_page_link("pages/2_Heart_Prediction.py", label="❤️ Heart Disease", width="stretch")
        safe_page_link("pages/3_Kidney_Prediction.py", label="🫘 Kidney Disease", width="stretch")
        safe_page_link("pages/10_Cold_Fever_Prediction.py", label="🤒 Cold & Fever", width="stretch")

        st.markdown('<div class="nav-section-label">Analytics &amp; System</div>', unsafe_allow_html=True)
        safe_page_link("pages/6_Health_Analytics.py", label="📊 Health Analytics", width="stretch")
        safe_page_link("pages/7_Model_Performance.py", label="📈 Model Performance", width="stretch")
        safe_page_link("pages/8_About.py", label="ℹ️ About Project", width="stretch")

        st.markdown("---")
        st.caption(
            "Educational risk screening only. Not a medical diagnostic device."
        )


def render_floating_ai_chatbot() -> None:
    """Render a floating bottom-right corner AI chatbot widget powered by Gemini."""
    if "ai_chat_messages" not in st.session_state:
        st.session_state["ai_chat_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Hi! I'm **MedRisk AI**. Ask me about symptoms, risk predictions, "
                    "or clinical biomarkers in plain language."
                ),
            }
        ]

    with st.container(key="floating_ai_corner"):
        with st.popover("💬 AI Chatbot"):
            st.markdown("#### 🤖 MedRisk AI Assistant")
            st.caption("Educational guidance only — not a medical diagnosis.")

            chat_box = st.container(height=270, border=True)
            with chat_box:
                for msg in st.session_state["ai_chat_messages"][-12:]:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])

            with st.form("corner_ai_chat_form", clear_on_submit=True):
                user_msg = st.text_input(
                    "Message",
                    placeholder="Ask about cold, fever, diabetes, heart, or labs...",
                    label_visibility="collapsed",
                )
                c_send, c_clear = st.columns([2, 1])
                with c_send:
                    send_clicked = st.form_submit_button("Send", type="primary", width="stretch")
                with c_clear:
                    clear_clicked = st.form_submit_button("Clear", width="stretch")

            if clear_clicked:
                st.session_state["ai_chat_messages"] = st.session_state["ai_chat_messages"][:1]
                st.rerun()

            if send_clicked and user_msg.strip():
                question = user_msg.strip()
                st.session_state["ai_chat_messages"].append({"role": "user", "content": question})
                api_key = resolve_gemini_api_key()
                if not api_key:
                    reply = "Gemini AI is unavailable because `GEMINI_API_KEY` is not configured in server secrets."
                else:
                    ok, reply_text, _ = generate_ai_response(
                        user_message=question,
                        api_key=api_key,
                        chat_history=st.session_state["ai_chat_messages"][:-1],
                    )
                    reply = reply_text if ok else f"AI response error: {reply_text}"
                st.session_state["ai_chat_messages"].append({"role": "assistant", "content": reply})
                st.rerun()


def setup_page(page_title: str, page_icon: str = "🩺", show_corner_chat: bool = True) -> None:
    """Configure Streamlit page, initialize database, apply CSS, sidebar nav, and corner chat."""
    st.set_page_config(
        page_title=f"{page_title} | MedRisk AI",
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_db()
    load_custom_css()
    _render_sidebar_nav()
    if show_corner_chat:
        render_floating_ai_chatbot()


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


def render_disclaimer() -> None:
    """Render prominent educational-use medical disclaimer."""
    st.markdown(
        f'<div class="disclaimer-box"><strong>Medical &amp; Educational Disclaimer:</strong> {html.escape(MEDICAL_DISCLAIMER)}</div>',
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

    st.markdown("### AI Plain-Language Insights")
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
            safe_page_link("pages/9_AI_Health_Assistant.py", label="💬 Open Full AI Assistant", width="stretch")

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
            "AI insights are inactive because `GEMINI_API_KEY` is not set in server secrets."
        )

    render_disclaimer()
