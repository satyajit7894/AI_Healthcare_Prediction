"""Model loading, inference, local sensitivity explanations, and safe risk messaging."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from utils.preprocessing import FEATURE_DISPLAY_NAMES, get_disease_schema

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

MEDICAL_DISCLAIMER = (
    "Educational & Decision-Support Disclaimer: This output represents a statistical "
    "model-estimated risk score derived from historical public datasets. It is NOT a "
    "medical diagnosis, does not replace laboratory or clinical evaluation, and must not "
    "be used to make medical treatment decisions. Always consult a qualified healthcare "
    "professional for clinical assessment."
)


def load_model_and_report(
    disease_key: str,
) -> Tuple[Optional[Any], Optional[Dict[str, Any]], Optional[str]]:
    """Load trained Joblib pipeline and evaluation report with graceful error handling."""
    key = disease_key.lower().strip()
    model_path = MODELS_DIR / f"{key}_model.pkl"
    report_path = MODELS_DIR / f"{key}_report.json"

    if not model_path.exists():
        return (
            None,
            None,
            f"Trained model file not found ({model_path.name}). "
            f"Run `python training/train_{key}.py` to generate it.",
        )

    try:
        pipeline = joblib.load(model_path)
    except Exception as exc:
        return None, None, f"Unable to load model '{model_path.name}': {exc}"

    report: Optional[Dict[str, Any]] = None
    if report_path.exists():
        try:
            with open(report_path, "r", encoding="utf-8") as fp:
                report = json.load(fp)
        except Exception:
            report = None

    return pipeline, report, None


def classify_risk(probability: Optional[float], predicted_label: int) -> str:
    """Map model probability into a cautious, non-diagnostic risk tier."""
    if probability is None:
        return "High Risk (Model-Estimated)" if predicted_label == 1 else "Low Risk (Model-Estimated)"
    if probability >= 0.65:
        return "High Risk (Model-Estimated)"
    if probability >= 0.35:
        return "Moderate Risk (Model-Estimated)"
    return "Low Risk (Model-Estimated)"


def compute_local_contributions(
    pipeline: Any,
    report: Optional[Dict[str, Any]],
    input_df: pd.DataFrame,
    base_prob: Optional[float],
) -> List[Dict[str, Any]]:
    """Estimate per-feature probability shifts relative to training-set median/mode baselines."""
    if base_prob is None or not hasattr(pipeline, "predict_proba") or not report:
        return []

    exploration = report.get("exploration", {})
    medians = exploration.get("train_medians", {})
    modes = exploration.get("train_modes", {})
    contributions: List[Dict[str, Any]] = []

    for col in input_df.columns:
        val = input_df.iloc[0][col]
        if pd.isna(val):
            continue

        baseline = medians.get(col) if col in medians else modes.get(col)
        if baseline is None or baseline == "":
            continue

        perturbed = input_df.copy()
        perturbed.loc[perturbed.index[0], col] = baseline
        try:
            perturbed_prob = float(pipeline.predict_proba(perturbed)[0][1])
            delta = base_prob - perturbed_prob
        except Exception:
            continue

        contributions.append(
            {
                "feature": col,
                "label": FEATURE_DISPLAY_NAMES.get(col, col),
                "value": val,
                "baseline": baseline,
                "delta_prob": round(delta, 4),
            }
        )

    contributions.sort(key=lambda item: abs(item["delta_prob"]), reverse=True)
    return contributions


def _format_explanation(
    disease_label: str,
    risk_category: str,
    probability: Optional[float],
    model_name: str,
    contributions: List[Dict[str, Any]],
) -> str:
    """Generate a clear, non-diagnostic explanation summarizing top model drivers."""
    prob_text = f"{probability * 100:.1f}%" if probability is not None else "N/A"
    intro = (
        f"The {model_name} pipeline estimated a {risk_category.lower()} profile for {disease_label} "
        f"(model probability: {prob_text})."
    )

    if not contributions:
        return (
            f"{intro} Predictions reflect statistical patterns learned from the training dataset "
            "and should be interpreted alongside a clinician."
        )

    top_factors = contributions[:4]
    driver_parts: List[str] = []
    for item in top_factors:
        delta_pct = item["delta_prob"] * 100.0
        direction = "increased" if delta_pct >= 0 else "reduced"
        sign = "+" if delta_pct >= 0 else ""
        driver_parts.append(
            f"{item['label']} (input: {item['value']}, training baseline: {item['baseline']}) "
            f"{direction} estimated risk by {sign}{delta_pct:.1f} percentage points"
        )

    return f"{intro} Key contributing inputs relative to training baselines: " + "; ".join(driver_parts) + "."


def run_disease_prediction(
    disease_key: str,
    inputs: Dict[str, Any],
) -> Dict[str, Any]:
    """Run validated inference for a single patient record and return structured results."""
    pipeline, report, error = load_model_and_report(disease_key)
    if error or pipeline is None:
        raise RuntimeError(error or "Model pipeline is unavailable.")

    numeric_cols, categorical_cols, _ = get_disease_schema(disease_key)
    ordered_cols = numeric_cols + categorical_cols

    row_data: Dict[str, Any] = {}
    for col in numeric_cols:
        val = inputs.get(col)
        row_data[col] = np.nan if (val is None or str(val).strip() == "") else float(val)
    for col in categorical_cols:
        val = inputs.get(col)
        row_data[col] = np.nan if (val is None or str(val).strip() == "") else str(val).strip()

    input_df = pd.DataFrame([row_data], columns=ordered_cols)
    predicted_label = int(pipeline.predict(input_df)[0])

    probability: Optional[float] = None
    if hasattr(pipeline, "predict_proba"):
        probability = float(pipeline.predict_proba(input_df)[0][1])

    selected_info = (report or {}).get("selected_model", {})
    model_name = selected_info.get("name", type(pipeline.named_steps["classifier"]).__name__)
    disease_label = (report or {}).get("disease_label", disease_key.title())

    risk_category = classify_risk(probability, predicted_label)
    contributions = compute_local_contributions(pipeline, report, input_df, probability)
    explanation = _format_explanation(
        disease_label=disease_label,
        risk_category=risk_category,
        probability=probability,
        model_name=model_name,
        contributions=contributions,
    )

    return {
        "disease_key": disease_key,
        "disease_label": disease_label,
        "predicted_label": predicted_label,
        "probability": probability,
        "risk_category": risk_category,
        "model_name": model_name,
        "explanation": explanation,
        "contributions": contributions,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "disclaimer": MEDICAL_DISCLAIMER,
    }
