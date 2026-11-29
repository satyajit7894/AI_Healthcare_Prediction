"""Training script for the Heart Disease Risk Prediction pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.common import train_and_evaluate_disease
from utils.preprocessing import (
    HEART_CATEGORICAL_FEATURES,
    HEART_NUMERIC_FEATURES,
    HEART_TARGET,
    clean_heart_df,
)


def main() -> None:
    report = train_and_evaluate_disease(
        disease_key="heart",
        disease_label="Heart Disease",
        csv_path=PROJECT_ROOT / "data" / "heart.csv",
        clean_fn=clean_heart_df,
        numeric_features=HEART_NUMERIC_FEATURES,
        categorical_features=HEART_CATEGORICAL_FEATURES,
        target_col=HEART_TARGET,
        model_output_path=PROJECT_ROOT / "models" / "heart_model.pkl",
        report_output_path=PROJECT_ROOT / "models" / "heart_report.json",
        dataset_source=(
            "Combined UCI Heart Disease / Heart Failure Prediction Dataset (918 records across Cleveland, "
            "Hungarian, Switzerland, Long Beach VA, and Statlog cohorts). "
            "Source mirror: https://raw.githubusercontent.com/benbobyabraham/heart_failure_prediction_dataset_kaggle/main/heart.csv"
        ),
        dataset_description=(
            "11 clinical and exercise-ECG attributes (Age, Sex, ChestPainType, RestingBP, Cholesterol, "
            "FastingBS, RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope) predicting HeartDisease (0/1)."
        ),
        limitations=[
            "Missing cholesterol records: 172 records in the source dataset have Cholesterol=0 (mostly from the Switzerland cohort), converted to NaN and imputed with training medians.",
            "Cohort heterogeneity: Combining five hospital cohorts introduces site-specific measurement and referral biases.",
            "Static snapshot: Does not include lifestyle factors (smoking, diet, medication adherence) or longitudinal ECG trends.",
            "Educational screening only: Model-estimated risk is not a substitute for cardiology evaluation or diagnostic testing.",
        ],
    )
    print(f"[Heart Disease] Selected model: {report['selected_model']['name']}")
    for name, info in report["models"].items():
        print(f"  {name:24s} | CV={info['cv_metrics']} | Test={info['test_metrics']}")


if __name__ == "__main__":
    main()
