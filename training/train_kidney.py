"""Training script for the Chronic Kidney Disease (CKD) Risk Prediction pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.common import train_and_evaluate_disease
from utils.preprocessing import (
    KIDNEY_CATEGORICAL_FEATURES,
    KIDNEY_NUMERIC_FEATURES,
    KIDNEY_TARGET,
    clean_kidney_df,
)


def main() -> None:
    report = train_and_evaluate_disease(
        disease_key="kidney",
        disease_label="Kidney Disease",
        csv_path=PROJECT_ROOT / "data" / "kidney.csv",
        clean_fn=clean_kidney_df,
        numeric_features=KIDNEY_NUMERIC_FEATURES,
        categorical_features=KIDNEY_CATEGORICAL_FEATURES,
        target_col=KIDNEY_TARGET,
        model_output_path=PROJECT_ROOT / "models" / "kidney_model.pkl",
        report_output_path=PROJECT_ROOT / "models" / "kidney_report.json",
        dataset_source=(
            "UCI Machine Learning Repository — Chronic Kidney Disease Dataset (400 records, 24 clinical features). "
            "Source mirror: https://raw.githubusercontent.com/Mohamed2821/Chronic-Kidney-Disease-project/main/kidney_disease.csv"
        ),
        dataset_description=(
            "Blood chemistry, urinalysis, blood cell counts, and comorbidity indicators for 400 patients "
            "(250 CKD, 150 non-CKD) collected over roughly 2 months in India."
        ),
        limitations=[
            "Small sample size and class separation: With 400 rows (250 CKD / 150 non-CKD), near-perfect test scores can overstate real-world clinical generalization.",
            "Substantial missingness: Attributes such as rbc, rc, and wc have 25%-38% missing values handled via training-split imputation.",
            "Regional & referral bias: Collected from a single clinical setting; eGFR and longitudinal creatinine trajectories are not modeled.",
            "Educational screening only: Cannot replace nephrology evaluation or standardized staging (KDIGO criteria).",
        ],
    )
    print(f"[Kidney Disease] Selected model: {report['selected_model']['name']}")
    for name, info in report["models"].items():
        print(f"  {name:24s} | CV={info['cv_metrics']} | Test={info['test_metrics']}")


if __name__ == "__main__":
    main()
