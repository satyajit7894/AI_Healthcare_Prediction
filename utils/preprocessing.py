"""Dataset cleaning, feature schemas, and Scikit-learn preprocessing pipelines."""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Feature schemas & clinical metadata
# ---------------------------------------------------------------------------

DIABETES_NUMERIC_FEATURES: List[str] = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
DIABETES_CATEGORICAL_FEATURES: List[str] = []
DIABETES_TARGET: str = "Outcome"

HEART_NUMERIC_FEATURES: List[str] = [
    "Age",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "MaxHR",
    "Oldpeak",
]
HEART_CATEGORICAL_FEATURES: List[str] = [
    "Sex",
    "ChestPainType",
    "RestingECG",
    "ExerciseAngina",
    "ST_Slope",
]
HEART_TARGET: str = "HeartDisease"

KIDNEY_NUMERIC_FEATURES: List[str] = [
    "age",
    "bp",
    "sg",
    "al",
    "su",
    "bgr",
    "bu",
    "sc",
    "sod",
    "pot",
    "hemo",
    "pcv",
    "wc",
    "rc",
]
KIDNEY_CATEGORICAL_FEATURES: List[str] = [
    "rbc",
    "pc",
    "pcc",
    "ba",
    "htn",
    "dm",
    "cad",
    "appet",
    "pe",
    "ane",
]
KIDNEY_TARGET: str = "classification"

COLD_FEVER_NUMERIC_FEATURES: List[str] = [
    "continuous_sneezing",
    "chills",
    "fatigue",
    "cough",
    "high_fever",
    "mild_fever",
    "headache",
    "malaise",
    "phlegm",
    "throat_irritation",
    "sinus_pressure",
    "runny_nose",
    "congestion",
    "muscle_pain",
    "loss_of_smell",
    "breathlessness",
]
COLD_FEVER_CATEGORICAL_FEATURES: List[str] = []
COLD_FEVER_TARGET: str = "ColdFeverRisk"

FEATURE_DISPLAY_NAMES = {
    # Diabetes
    "Pregnancies": "Pregnancies (count)",
    "Glucose": "Plasma Glucose (mg/dL)",
    "BloodPressure": "Diastolic Blood Pressure (mm Hg)",
    "SkinThickness": "Triceps Skin Fold Thickness (mm)",
    "Insulin": "2-Hour Serum Insulin (mu U/mL)",
    "BMI": "Body Mass Index (kg/m^2)",
    "DiabetesPedigreeFunction": "Diabetes Pedigree Function",
    "Age": "Age (years)",
    # Heart
    "Sex": "Biological Sex",
    "ChestPainType": "Chest Pain Type",
    "RestingBP": "Resting Blood Pressure (mm Hg)",
    "Cholesterol": "Serum Cholesterol (mg/dL)",
    "FastingBS": "Fasting Blood Sugar > 120 mg/dL",
    "RestingECG": "Resting ECG Result",
    "MaxHR": "Maximum Heart Rate Achieved (bpm)",
    "ExerciseAngina": "Exercise-Induced Angina",
    "Oldpeak": "ST Depression (Oldpeak)",
    "ST_Slope": "Peak Exercise ST Slope",
    # Kidney
    "age": "Age (years)",
    "bp": "Blood Pressure (mm Hg)",
    "sg": "Specific Gravity",
    "al": "Albumin (0-5 scale)",
    "su": "Sugar (0-5 scale)",
    "bgr": "Blood Glucose Random (mg/dL)",
    "bu": "Blood Urea (mg/dL)",
    "sc": "Serum Creatinine (mg/dL)",
    "sod": "Sodium (mEq/L)",
    "pot": "Potassium (mEq/L)",
    "hemo": "Haemoglobin (g/dL)",
    "pcv": "Packed Cell Volume (%)",
    "wc": "White Blood Cell Count (cells/cumm)",
    "rc": "Red Blood Cell Count (millions/cmm)",
    "rbc": "Red Blood Cells (urine)",
    "pc": "Pus Cells (urine)",
    "pcc": "Pus Cell Clumps",
    "ba": "Bacteria",
    "htn": "Hypertension",
    "dm": "Diabetes Mellitus",
    "cad": "Coronary Artery Disease",
    "appet": "Appetite",
    "pe": "Pedal Edema",
    "ane": "Anemia",
    # Cold & Fever
    "continuous_sneezing": "Continuous Sneezing",
    "chills": "Chills",
    "fatigue": "Fatigue / Weakness",
    "cough": "Cough",
    "high_fever": "High Fever",
    "mild_fever": "Mild Fever",
    "headache": "Headache",
    "malaise": "General Malaise",
    "phlegm": "Phlegm / Sputum",
    "throat_irritation": "Throat Irritation / Sore Throat",
    "sinus_pressure": "Sinus Pressure",
    "runny_nose": "Runny Nose",
    "congestion": "Nasal / Chest Congestion",
    "muscle_pain": "Muscle / Body Pain",
    "loss_of_smell": "Loss of Smell",
    "breathlessness": "Shortness of Breath",
}


# ---------------------------------------------------------------------------
# Stateless dataset cleaning helpers (safe before train/test split)
# ---------------------------------------------------------------------------

def clean_diabetes_df(df: pd.DataFrame) -> pd.DataFrame:
    """Clean PIMA diabetes dataset by marking physiologically invalid zeros as NaN."""
    cleaned = df.copy()
    zero_invalid_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in zero_invalid_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            cleaned.loc[cleaned[col] == 0, col] = np.nan
    for col in ["Pregnancies", "Age", DIABETES_TARGET]:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
    if "DiabetesPedigreeFunction" in cleaned.columns:
        cleaned["DiabetesPedigreeFunction"] = pd.to_numeric(
            cleaned["DiabetesPedigreeFunction"], errors="coerce"
        )
    return cleaned


def clean_heart_df(df: pd.DataFrame) -> pd.DataFrame:
    """Clean Heart Disease dataset: strip categorical strings and mark invalid zeros as NaN."""
    cleaned = df.copy()
    for col in HEART_CATEGORICAL_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = (
                cleaned[col]
                .astype(str)
                .str.strip()
                .replace({"nan": np.nan, "None": np.nan, "": np.nan, "?": np.nan})
            )
    for col in HEART_NUMERIC_FEATURES + [HEART_TARGET]:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
    for col in ["RestingBP", "Cholesterol"]:
        if col in cleaned.columns:
            cleaned.loc[cleaned[col] == 0, col] = np.nan
    return cleaned


def clean_kidney_df(df: pd.DataFrame) -> pd.DataFrame:
    """Clean UCI Chronic Kidney Disease dataset: normalize whitespace/tabs, numeric types, and target."""
    cleaned = df.copy()
    if "id" in cleaned.columns:
        cleaned = cleaned.drop(columns=["id"])

    for col in cleaned.columns:
        if cleaned[col].dtype == object or str(cleaned[col].dtype) == "str":
            cleaned[col] = (
                cleaned[col]
                .astype(str)
                .str.strip()
                .replace({"nan": np.nan, "None": np.nan, "": np.nan, "?": np.nan, "\t?": np.nan})
            )

    for col in KIDNEY_NUMERIC_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    for col in KIDNEY_CATEGORICAL_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].where(cleaned[col].isna(), cleaned[col].astype(str).str.lower())

    if KIDNEY_TARGET in cleaned.columns:
        target_series = cleaned[KIDNEY_TARGET].astype(str).str.strip().str.lower()
        cleaned[KIDNEY_TARGET] = target_series.map({"ckd": 1, "notckd": 0})
        cleaned = cleaned.dropna(subset=[KIDNEY_TARGET])
        cleaned[KIDNEY_TARGET] = cleaned[KIDNEY_TARGET].astype(int)

    return cleaned


def clean_cold_fever_df(df: pd.DataFrame) -> pd.DataFrame:
    """Clean Cold & Fever symptom dataset and enforce binary numeric symptom indicators."""
    cleaned = df.copy()
    if "prognosis" in cleaned.columns:
        cleaned["prognosis"] = cleaned["prognosis"].astype(str).str.strip()
    for col in COLD_FEVER_NUMERIC_FEATURES + [COLD_FEVER_TARGET]:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
    return cleaned


# ---------------------------------------------------------------------------
# Scikit-learn preprocessing pipeline builder
# ---------------------------------------------------------------------------

def build_preprocessor(
    numeric_features: List[str],
    categorical_features: Optional[List[str]] = None,
) -> ColumnTransformer:
    """Build a leak-free ColumnTransformer for numeric and optional categorical features."""
    categorical_features = categorical_features or []

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    transformers = [("num", numeric_transformer, numeric_features)]

    if categorical_features:
        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", categorical_transformer, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_disease_schema(disease_key: str) -> Tuple[List[str], List[str], str]:
    """Return (numeric_features, categorical_features, target_col) for a disease key."""
    key = disease_key.lower().strip()
    if key == "diabetes":
        return DIABETES_NUMERIC_FEATURES, DIABETES_CATEGORICAL_FEATURES, DIABETES_TARGET
    if key == "heart":
        return HEART_NUMERIC_FEATURES, HEART_CATEGORICAL_FEATURES, HEART_TARGET
    if key == "kidney":
        return KIDNEY_NUMERIC_FEATURES, KIDNEY_CATEGORICAL_FEATURES, KIDNEY_TARGET
    if key == "cold_fever":
        return COLD_FEVER_NUMERIC_FEATURES, COLD_FEVER_CATEGORICAL_FEATURES, COLD_FEVER_TARGET
    raise ValueError(f"Unsupported disease key: {disease_key}")
