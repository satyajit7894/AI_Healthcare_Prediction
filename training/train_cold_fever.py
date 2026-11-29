"""Training script for the Cold & Fever Risk Prediction pipeline (Symptom-Prognosis Dataset)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.common import train_and_evaluate_disease
from utils.preprocessing import (
    COLD_FEVER_CATEGORICAL_FEATURES,
    COLD_FEVER_NUMERIC_FEATURES,
    COLD_FEVER_TARGET,
    clean_cold_fever_df,
)


def main() -> None:
    report = train_and_evaluate_disease(
        disease_key="cold_fever",
        disease_label="Cold & Fever",
        csv_path=PROJECT_ROOT / "data" / "cold_fever.csv",
        clean_fn=clean_cold_fever_df,
        numeric_features=COLD_FEVER_NUMERIC_FEATURES,
        categorical_features=COLD_FEVER_CATEGORICAL_FEATURES,
        target_col=COLD_FEVER_TARGET,
        model_output_path=PROJECT_ROOT / "models" / "cold_fever_model.pkl",
        report_output_path=PROJECT_ROOT / "models" / "cold_fever_report.json",
        dataset_source=(
            "Disease Prediction from Symptoms Dataset (4,920 records, 16 respiratory/febrile symptom indicators). "
            "Source mirror: https://raw.githubusercontent.com/anujdutt9/Disease-Prediction-from-Symptoms/master/dataset/training_data.csv"
        ),
        dataset_description=(
            "Binary symptom indicators (sneezing, chills, fatigue, cough, high/mild fever, headache, malaise, phlegm, "
            "throat irritation, sinus pressure, runny nose, congestion, muscle pain, loss of smell, breathlessness) "
            "mapped to Cold & Febrile Respiratory/Infectious illness risk (Common Cold, Pneumonia, Bronchial Asthma, "
            "Allergy, Dengue, Malaria, Typhoid, Tuberculosis vs. non-cold/non-febrile conditions)."
        ),
        limitations=[
            "Binary symptom representation: Symptoms are recorded as present (1) or absent (0) without fever temperature (°C/°F) or symptom duration.",
            "Template repetition: The benchmark Disease-Symptom dataset contains repeated symptom-profile rows across 41 conditions, which can yield high CV/test scores that exceed noisy real-world clinical intake.",
            "Broad febrile grouping: High fever overlaps across viral respiratory infections and non-respiratory febrile illnesses; clinical exam and lab testing are essential.",
            "Educational screening only: Model-estimated risk cannot diagnose infections or prescribe antipyretics/antibiotics.",
        ],
    )
    print(f"[Cold & Fever] Selected model: {report['selected_model']['name']}")
    for name, info in report["models"].items():
        print(f"  {name:24s} | CV={info['cv_metrics']} | Test={info['test_metrics']}")


if __name__ == "__main__":
    main()
