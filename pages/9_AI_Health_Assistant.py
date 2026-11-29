"""AI Health Education & Risk Assistant Chat Page (Optional Gemini Integration)."""

from __future__ import annotations

import streamlit as st

from database.db import list_predictions
from utils.ai_assistant import (
    build_anonymized_record_context,
    generate_ai_response,
    resolve_gemini_api_key,
)
from utils.ui import render_disclaimer, render_hero, setup_page

setup_page(page_title="AI Health Assistant", page_icon="🤖")

render_hero(
    title="AI Health Education & Risk Assistant",
    subtitle=(
        "Ask questions about clinical biomarkers, preventive wellness, or your recorded ML risk assessments "
        "in plain, easy-to-understand language."
    ),
)

# API Key resolution (Secrets / Env / Session-only input — never hardcoded or saved to disk)
active_key = resolve_gemini_api_key()

with st.sidebar:
    st.markdown("### Gemini AI Settings")
    if active_key and not st.session_state.get("gemini_api_key"):
        st.success("Gemini API key detected via Secrets / Environment.")
    else:
        entered_key = st.text_input(
            "Session Gemini API Key",
            type="password",
            value=st.session_state.get("gemini_api_key", ""),
            placeholder="Paste key for this session only...",
            help="Stored in browser session state only. For permanent cloud setup, add GEMINI_API_KEY in Streamlit App Settings -> Secrets.",
        )
        if entered_key.strip():
            st.session_state["gemini_api_key"] = entered_key.strip()
            active_key = entered_key.strip()
        elif "gemini_api_key" in st.session_state and not entered_key.strip():
            del st.session_state["gemini_api_key"]
            active_key = resolve_gemini_api_key()

    if st.button("Clear Chat History", width="stretch"):
        st.session_state["ai_chat_messages"] = []
        st.rerun()

if not active_key:
    st.warning(
        "No Gemini API key is configured yet. Enter a key in the left sidebar for this browser session, "
        "or add `GEMINI_API_KEY = \"your-key\"` in **Streamlit Community Cloud -> App Settings -> Secrets** "
        "(and never commit API keys to GitHub)."
    )

# Optional de-identified prediction context selector
records = list_predictions(limit=25)
context_summary = ""

with st.expander("Attach a De-Identified Screening Record as Chat Context (Optional)", expanded=bool(records)):
    if not records:
        st.info("No prediction records exist yet. You can still ask general health & biomarker questions below.")
    else:
        record_options = {"None — General Health Education": None}
        for rec in records:
            prob_txt = f"{rec['probability'] * 100:.1f}%" if rec.get("probability") is not None else "N/A"
            label = (
                f"Record #{rec['id']} — {rec['disease_type']} | {rec['risk_category']} "
                f"({prob_txt}) | {rec['created_at']}"
            )
            record_options[label] = rec

        chosen_label = st.selectbox(
            "Screening Record Context (patient name, ID, and contact are stripped before sending to AI)",
            options=list(record_options.keys()),
        )
        chosen_record = record_options[chosen_label]
        if chosen_record is not None:
            context_summary = build_anonymized_record_context(chosen_record)
            st.caption(
                f"Attached de-identified {chosen_record['disease_type']} context "
                f"(Age {chosen_record['patient_age']}, {chosen_record['risk_category']})."
            )

# Suggested quick prompts
st.markdown("**Quick Prompts:**")
qp1, qp2, qp3, qp4 = st.columns(4)
quick_prompt = None
with qp1:
    if st.button("Explain my risk score", width="stretch"):
        quick_prompt = "Explain what this model-estimated risk score and its key contributing measurements mean in plain language."
with qp2:
    if st.button("Questions for my doctor", width="stretch"):
        quick_prompt = "What practical questions should I ask a doctor during a follow-up visit based on these biomarkers?"
with qp3:
    if st.button("Glucose & BP basics", width="stretch"):
        quick_prompt = "Explain plasma glucose, blood pressure, and BMI ranges in everyday terms and why they matter for screening."
with qp4:
    if st.button("Kidney lab markers", width="stretch"):
        quick_prompt = "What do serum creatinine, blood urea, haemoglobin, and urine albumin indicate in kidney health screening?"

if "ai_chat_messages" not in st.session_state:
    st.session_state["ai_chat_messages"] = [
        {
            "role": "assistant",
            "content": (
                "Hello! I am **MedRisk AI Assistant**. I can help explain your ML screening results, "
                "laboratory biomarkers, and general preventive health topics in plain language.\n\n"
                "*Reminder: I provide educational information only and cannot diagnose conditions or prescribe treatments.*"
            ),
        }
    ]

for msg in st.session_state["ai_chat_messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

typed_prompt = st.chat_input("Ask a question about health risk metrics, lab terms, or a screening report...")
active_prompt = quick_prompt or typed_prompt

if active_prompt:
    st.session_state["ai_chat_messages"].append({"role": "user", "content": active_prompt})
    with st.chat_message("user"):
        st.markdown(active_prompt)

    with st.chat_message("assistant"):
        if not active_key:
            reply = (
                "Please add a Gemini API key in the sidebar (or configure `GEMINI_API_KEY` in Streamlit Secrets) "
                "to enable live AI responses. Core ML predictions work without an API key."
            )
            st.warning(reply)
            st.session_state["ai_chat_messages"].append({"role": "assistant", "content": reply})
        else:
            with st.spinner("Generating educational response..."):
                ok, reply, model_used = generate_ai_response(
                    user_message=active_prompt,
                    api_key=active_key,
                    chat_history=st.session_state["ai_chat_messages"][:-1],
                    context_summary=context_summary,
                )
            if ok:
                formatted_reply = f"{reply}\n\n---\n*Model: `{model_used}` • Educational support only, not medical advice.*"
                st.markdown(formatted_reply)
                st.session_state["ai_chat_messages"].append({"role": "assistant", "content": formatted_reply})
            else:
                st.error(reply)
                st.session_state["ai_chat_messages"].append({"role": "assistant", "content": reply})

render_disclaimer()
