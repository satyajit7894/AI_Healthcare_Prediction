"""Input validation helpers for patient demographics and clinical measurements."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

PATIENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{2,32}$")
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PHONE_PATTERN = re.compile(r"^[+\d\s().-]{7,20}$")

# Format: field -> (label, min_val, max_val, allow_none)
CLINICAL_RANGES: Dict[str, Dict[str, Tuple[str, float, float, bool]]] = {
    "diabetes": {
        "Pregnancies": ("Pregnancies", 0, 20, False),
        "Glucose": ("Plasma Glucose (mg/dL)", 20.0, 600.0, False),
        "BloodPressure": ("Diastolic Blood Pressure (mm Hg)", 30.0, 200.0, False),
        "SkinThickness": ("Triceps Skin Fold Thickness (mm)", 5.0, 100.0, True),
        "Insulin": ("2-Hour Serum Insulin (mu U/mL)", 10.0, 900.0, True),
        "BMI": ("BMI (kg/m^2)", 10.0, 80.0, False),
        "DiabetesPedigreeFunction": ("Diabetes Pedigree Function", 0.05, 3.0, False),
        "Age": ("Age (years)", 1, 120, False),
    },
    "heart": {
        "Age": ("Age (years)", 1, 120, False),
        "RestingBP": ("Resting Blood Pressure (mm Hg)", 50.0, 250.0, False),
        "Cholesterol": ("Serum Cholesterol (mg/dL)", 50.0, 700.0, True),
        "FastingBS": ("Fasting Blood Sugar Flag", 0, 1, False),
        "MaxHR": ("Maximum Heart Rate (bpm)", 50.0, 230.0, False),
        "Oldpeak": ("ST Depression (Oldpeak)", -3.0, 10.0, False),
    },
    "kidney": {
        "age": ("Age (years)", 1.0, 120.0, False),
        "bp": ("Blood Pressure (mm Hg)", 40.0, 220.0, False),
        "sg": ("Specific Gravity", 1.000, 1.035, True),
        "al": ("Albumin (0-5)", 0.0, 5.0, True),
        "su": ("Sugar (0-5)", 0.0, 5.0, True),
        "bgr": ("Blood Glucose Random (mg/dL)", 40.0, 600.0, True),
        "bu": ("Blood Urea (mg/dL)", 5.0, 400.0, True),
        "sc": ("Serum Creatinine (mg/dL)", 0.2, 80.0, True),
        "sod": ("Sodium (mEq/L)", 100.0, 170.0, True),
        "pot": ("Potassium (mEq/L)", 2.0, 10.0, True),
        "hemo": ("Haemoglobin (g/dL)", 3.0, 22.0, True),
        "pcv": ("Packed Cell Volume (%)", 10.0, 65.0, True),
        "wc": ("White Blood Cell Count (cells/cumm)", 1500.0, 35000.0, True),
        "rc": ("Red Blood Cell Count (millions/cmm)", 1.5, 9.0, True),
    },
    "cold_fever": {
        "continuous_sneezing": ("Continuous Sneezing", 0, 1, False),
        "chills": ("Chills", 0, 1, False),
        "fatigue": ("Fatigue", 0, 1, False),
        "cough": ("Cough", 0, 1, False),
        "high_fever": ("High Fever", 0, 1, False),
        "mild_fever": ("Mild Fever", 0, 1, False),
        "headache": ("Headache", 0, 1, False),
        "malaise": ("Malaise", 0, 1, False),
        "phlegm": ("Phlegm", 0, 1, False),
        "throat_irritation": ("Throat Irritation", 0, 1, False),
        "sinus_pressure": ("Sinus Pressure", 0, 1, False),
        "runny_nose": ("Runny Nose", 0, 1, False),
        "congestion": ("Congestion", 0, 1, False),
        "muscle_pain": ("Muscle Pain", 0, 1, False),
        "loss_of_smell": ("Loss of Smell", 0, 1, False),
        "breathlessness": ("Breathlessness", 0, 1, False),
    },
}

CATEGORICAL_ALLOWED: Dict[str, Dict[str, List[str]]] = {
    "heart": {
        "Sex": ["M", "F"],
        "ChestPainType": ["TA", "ATA", "NAP", "ASY"],
        "RestingECG": ["Normal", "ST", "LVH"],
        "ExerciseAngina": ["N", "Y"],
        "ST_Slope": ["Up", "Flat", "Down"],
    },
    "kidney": {
        "rbc": ["normal", "abnormal"],
        "pc": ["normal", "abnormal"],
        "pcc": ["notpresent", "present"],
        "ba": ["notpresent", "present"],
        "htn": ["yes", "no"],
        "dm": ["yes", "no"],
        "cad": ["yes", "no"],
        "appet": ["good", "poor"],
        "pe": ["yes", "no"],
        "ane": ["yes", "no"],
    },
}


def validate_patient_registration(
    patient_id: str,
    name: str,
    age: int,
    gender: str,
    contact: str,
) -> List[str]:
    """Validate patient registration inputs and return a list of error messages."""
    errors: List[str] = []
    pid = (patient_id or "").strip()
    pname = (name or "").strip()
    pcontact = (contact or "").strip()

    if not pid:
        errors.append("Patient ID is required.")
    elif not PATIENT_ID_PATTERN.match(pid):
        errors.append(
            "Patient ID must be 2-32 characters using only letters, numbers, '-' or '_'."
        )

    if not pname or len(pname) < 2:
        errors.append("Patient name must be at least 2 characters.")
    elif len(pname) > 100:
        errors.append("Patient name must be 100 characters or fewer.")

    if age is None or not (1 <= int(age) <= 120):
        errors.append("Age must be between 1 and 120 years.")

    if gender not in {"Male", "Female", "Other"}:
        errors.append("Gender must be Male, Female, or Other.")

    if not pcontact:
        errors.append("Contact information (phone number or email) is required.")
    elif not (EMAIL_PATTERN.match(pcontact) or PHONE_PATTERN.match(pcontact)):
        errors.append("Contact must be a valid phone number (7-20 chars) or email address.")

    return errors


def validate_patient_id_input(patient_id: str) -> Optional[str]:
    """Validate a Patient ID entered on a prediction form."""
    pid = (patient_id or "").strip()
    if not pid:
        return "Patient ID is required to record the prediction."
    if not PATIENT_ID_PATTERN.match(pid):
        return "Patient ID must be 2-32 characters (letters, numbers, '-' or '_')."
    return None


def validate_clinical_inputs(
    disease_key: str,
    inputs: Dict[str, Any],
) -> List[str]:
    """Validate numerical and categorical clinical measurements for a disease module."""
    errors: List[str] = []
    key = disease_key.lower().strip()

    ranges = CLINICAL_RANGES.get(key, {})
    for field, (label, min_val, max_val, allow_none) in ranges.items():
        val = inputs.get(field)
        if val is None or (isinstance(val, str) and val.strip() == ""):
            if not allow_none:
                errors.append(f"{label} is required.")
            continue
        try:
            num_val = float(val)
        except (TypeError, ValueError):
            errors.append(f"{label} must be a valid number.")
            continue
        if num_val < min_val or num_val > max_val:
            errors.append(f"{label} must be between {min_val} and {max_val}.")

    allowed_cats = CATEGORICAL_ALLOWED.get(key, {})
    for field, options in allowed_cats.items():
        val = inputs.get(field)
        if val is None or val == "":
            continue
        if str(val) not in options:
            errors.append(f"Invalid selection '{val}' for {field}.")

    return errors


def mask_contact(contact: str) -> str:
    """Mask contact string to reduce exposure of personal data in list views."""
    text = (contact or "").strip()
    if "@" in text:
        local, domain = text.split("@", 1)
        prefix = local[:2] if len(local) > 2 else local[:1]
        return f"{prefix}***@{domain}"
    if len(text) >= 4:
        return "*" * max(0, len(text) - 4) + text[-4:]
    return "***"
