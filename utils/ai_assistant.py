"""Optional Gemini AI assistant integration with strict privacy & non-diagnostic guardrails."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

SYSTEM_INSTRUCTION = """You are MedRisk AI Assistant, an educational healthcare risk-analytics assistant.

Core rules you MUST follow at all times:
1. Educational support only: Explain machine learning risk scores, clinical lab terms, and general wellness concepts in clear, empathetic, plain language.
2. Never diagnose: Always refer to system outputs as "model-estimated statistical risk" derived from historical public datasets, never as a medical diagnosis.
3. Never prescribe or recommend specific treatments, drug names, or dosages.
4. Encourage professional care: Recommend consulting a qualified clinician for interpretation, follow-up lab work, or medical decisions. If the user describes acute/emergency symptoms (e.g., severe chest pain, fainting, trouble breathing), advise seeking immediate emergency medical care.
5. Be transparent about dataset & model limitations when relevant."""

CANDIDATE_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]


def resolve_gemini_api_key(explicit_key: Optional[str] = None) -> Optional[str]:
    """Resolve Gemini API key safely from session, Streamlit secrets, or environment."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()

    try:
        import streamlit as st

        session_key = st.session_state.get("gemini_api_key", "")
        if isinstance(session_key, str) and session_key.strip():
            return session_key.strip()

        if "GEMINI_API_KEY" in st.secrets:
            secret_val = str(st.secrets["GEMINI_API_KEY"]).strip()
            if secret_val:
                return secret_val
        if "gemini" in st.secrets and "api_key" in st.secrets["gemini"]:
            secret_val = str(st.secrets["gemini"]["api_key"]).strip()
            if secret_val:
                return secret_val
    except Exception:
        pass

    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    return env_key or None


def build_anonymized_record_context(record: Dict[str, Any]) -> str:
    """Build de-identified context from a prediction record (strips patient name, ID, and contact)."""
    prob = record.get("probability")
    prob_str = f"{float(prob) * 100:.1f}%" if prob is not None else "N/A"
    return (
        f"Disease Module: {record.get('disease_type', 'Unknown')}\n"
        f"Patient Age: {record.get('patient_age', 'Unknown')}\n"
        f"Model Used: {record.get('model_name', 'Unknown')}\n"
        f"Model-Estimated Risk Tier: {record.get('risk_category', 'Unknown')}\n"
        f"Model Probability: {prob_str}\n"
        f"Model Driver Summary: {record.get('explanation', '')}\n"
        f"Clinical Measurements (JSON): {record.get('input_features', '{}')}"
    )


def generate_ai_response(
    user_message: str,
    api_key: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    context_summary: str = "",
) -> Tuple[bool, str, str]:
    """Call Gemini API using google-genai with graceful model fallback and error handling."""
    if not api_key or not api_key.strip():
        return False, "Gemini API key is not configured.", ""

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return (
            False,
            "The `google-genai` package is not installed. Run `pip install google-genai`.",
            "",
        )

    contents: List[str] = []
    if context_summary.strip():
        contents.append(
            "De-identified Screening Context (for educational explanation only, no PII):\n"
            + context_summary.strip()
        )

    if chat_history:
        recent_turns = chat_history[-8:]
        transcript_lines = []
        for turn in recent_turns:
            role_label = "User" if turn.get("role") == "user" else "Assistant"
            transcript_lines.append(f"{role_label}: {turn.get('content', '')}")
        contents.append("Recent Conversation:\n" + "\n".join(transcript_lines))

    contents.append(f"Current User Question:\n{user_message.strip()}")
    full_prompt = "\n\n".join(contents)

    client = genai.Client(api_key=api_key.strip())
    errors: List[str] = []

    for model_id in CANDIDATE_MODELS:
        try:
            response = client.models.generate_content(
                model=model_id,
                contents=full_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.35,
                    max_output_tokens=900,
                ),
            )
            text = (getattr(response, "text", None) or "").strip()
            if text:
                return True, text, model_id
            errors.append(f"{model_id}: empty response")
        except Exception as exc:
            errors.append(f"{model_id}: {exc}")

    return False, f"Could not generate AI response ({'; '.join(errors)}).", ""


def summarize_prediction_with_ai(
    result: Dict[str, Any],
    inputs: Dict[str, Any],
    api_key: str,
) -> Tuple[bool, str, str]:
    """Generate an educational plain-language explanation of a single ML prediction."""
    prob = result.get("probability")
    prob_str = f"{prob * 100:.1f}%" if prob is not None else "N/A"
    top_drivers = result.get("contributions", [])[:5]
    driver_lines = [
        f"- {d['label']}: input={d['value']}, training baseline={d['baseline']}, "
        f"probability shift={d['delta_prob'] * 100:+.1f} percentage points"
        for d in top_drivers
    ]

    sanitized_inputs = {k: v for k, v in inputs.items() if v is not None}
    context = (
        f"Disease Module: {result.get('disease_label')}\n"
        f"Selected ML Model: {result.get('model_name')}\n"
        f"Risk Category: {result.get('risk_category')}\n"
        f"Model Probability: {prob_str}\n"
        f"Submitted Clinical Values: {sanitized_inputs}\n"
        f"Top Model Sensitivity Drivers:\n" + ("\n".join(driver_lines) if driver_lines else "None available")
    )

    prompt = (
        "Please provide a concise, structured educational breakdown of this screening result:\n"
        "1) Plain-Language Summary (2-3 sentences explaining what this statistical risk estimate means without diagnosing).\n"
        "2) Key Measurements Explained (briefly explain what the top contributing lab/clinical values measure).\n"
        "3) Questions to Discuss with a Clinician (3 practical, non-prescriptive questions for a doctor visit)."
    )
    return generate_ai_response(prompt, api_key=api_key, context_summary=context)
