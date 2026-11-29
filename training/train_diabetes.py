"""Training script for the Diabetes Risk Prediction pipeline (PIMA Indians Diabetes Dataset)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.common import train_and_evaluate_disease
from utils.preprocessing import (
    DIABETES_CATEGORICAL_FEATURES,
    DIABETES_NUMERIC_FEATURES,
    DIABETES_TARGET,
    clean_diabetes_df,
)


def main() -> None:
    report = train_and_evaluate_disease(
        disease_key="diabetes",
        disease_label="Diabetes",
        csv_path=PROJECT_ROOT / "data" / "diabetes.csv",
        clean_fn=clean_diabetes_df,
        numeric_features=DIABETES_NUMERIC_FEATURES,
        categorical_features=DIABETES_CATEGORICAL_FEATURES,
        target_col=DIABETES_TARGET,
        model_output_path=PROJECT_ROOT / "models" / "diabetes_model.pkl",
        report_output_path=PROJECT_ROOT / "models" / "diabetes_report.json",
        dataset_source=(
            "National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK) — "
            "PIMA Indians Diabetes Dataset (768 records, 8 diagnostic features). "
            "Source mirror: https://raw.githubusercontent.com/npradaschnor/Pima-Indians-Diabetes-Dataset/master/diabetes.csv"
        ),
        dataset_description=(
            "Diagnostic measurements for 768 female patients aged 21+ of Pima Indian heritage, "
            "recording diabetes status (Outcome: 1 = diabetes recorded, 0 = no diabetes recorded)."
        ),
        limitations=[
            "Cohort bias: All 768 samples come from female patients of Pima Indian heritage aged 21 and older; generalization to other demographics, sexes, and age groups is limited.",
            "Missing clinical measurements: Zero values in Glucose, BloodPressure, SkinThickness, Insulin (374 missing), and BMI represent missing data imputed via training-set medians.",
            "Historical dataset size: 768 records is relatively small and lacks longitudinal lab measurements such as HbA1c.",
            "Educational screening only: Model probabilities reflect statistical similarity to this cohort, not a medical diagnosis.",
        ],
    )
    print(f"[Diabetes] Selected model: {report['selected_model']['name']}")
    for name, info in report["models"].items():
        print(f"  {name:24s} | CV={info['cv_metrics']} | Test={info['test_metrics']}")


if __name__ == "__main__":
    main()
