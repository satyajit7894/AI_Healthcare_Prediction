"""About Project, Datasets, Architecture, Security & Deployment Notes Page."""

from __future__ import annotations

import streamlit as st

from utils.ui import render_disclaimer, render_hero, setup_page

setup_page(page_title="About Project", page_icon="ℹ️")

render_hero(
    title="About the AI Healthcare Risk Analysis System",
    subtitle="Open-source architecture, public dataset documentation, privacy safeguards, and deployment guide.",
)

c1, c2 = st.columns(2, gap="large")

with c1:
    st.markdown(
        """
        <div class="medical-card">
            <h3>System Architecture</h3>
            <ul>
                <li><strong>Frontend & Visualization:</strong> Streamlit multipage app with custom medical CSS and interactive Plotly charts.</li>
                <li><strong>Machine Learning:</strong> Scikit-learn Pipelines combining <code>SimpleImputer</code>, <code>StandardScaler</code>, and <code>OneHotEncoder</code> inside <code>ColumnTransformer</code> to prevent data leakage.</li>
                <li><strong>Algorithms Evaluated:</strong> Logistic Regression, Random Forest, Decision Tree, and Calibrated RBF Support Vector Machine.</li>
                <li><strong>Model Persistence:</strong> Complete fitted preprocessing + classifier pipelines stored via <code>joblib</code>.</li>
                <li><strong>Database:</strong> Local SQLite (<code>database/healthcare.db</code>) using parameterized queries for patient registration and prediction history.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        """
        <div class="medical-card">
            <h3>Public Dataset Sources</h3>
            <ul>
                <li><strong>Diabetes:</strong> NIDDK PIMA Indians Diabetes Dataset (768 rows, 8 clinical features). Zero values in Glucose, BP, SkinThickness, Insulin, and BMI are treated as missing and imputed on the training fold.</li>
                <li><strong>Heart Disease:</strong> Combined UCI / Heart Failure Prediction Dataset (918 rows, 11 numeric & categorical features across 5 clinical cohorts). Zero values in RestingBP and Cholesterol are treated as missing.</li>
                <li><strong>Chronic Kidney Disease:</strong> UCI Chronic Kidney Disease Dataset (400 rows, 24 numeric & categorical lab/clinical features). Whitespace/tab artifacts are cleaned prior to stratified splitting.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="medical-card">
        <h3>Security, Privacy & Free Cloud Hosting Limitations</h3>
        <ul>
            <li><strong>Core ML Runs 100% Free & Offline:</strong> All three ML disease prediction pipelines run locally or on free Streamlit Community Cloud without any paid APIs.</li>
            <li><strong>Optional Gemini AI Assistant:</strong> Educational chat and plain-language result explanations use <code>GEMINI_API_KEY</code> configured via Streamlit Secrets or session input. Only de-identified clinical values are sent—patient names, IDs, and contact info are stripped.</li>
            <li><strong>Safe Input & Query Handling:</strong> All clinical inputs and Patient IDs are validated before inference; all SQLite operations use parameterized queries.</li>
            <li><strong>Minimal Personal Data:</strong> Avoid entering sensitive national IDs, addresses, or unnecessary protected health information (PHI). Contact fields are masked in directory table views.</li>
            <li><strong>Streamlit Community Cloud Storage Notice:</strong> On free Streamlit Community Cloud hosting, the container filesystem is ephemeral—SQLite records written at runtime may be reset across app restarts, sleep cycles, or redeployments. Never rely on free cloud container storage for permanent patient medical records.</li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)

render_disclaimer()
