# AI-Powered Healthcare Prediction & Risk Analysis System

An end-to-end, open-source Machine Learning healthcare risk screening and analytics platform built with **Python**, **Scikit-learn**, **Streamlit**, **Plotly**, and **SQLite**.

> **Medical & Educational Disclaimer:** This software is strictly for educational, research, and statistical decision-support demonstration purposes. All outputs represent **model-estimated risk** derived from public historical datasets. It is **not** clinically validated, does **not** diagnose any disease, and must **not** be used for medical treatment decisions.

---

## Key Features

- **Three Multi-Disease ML Prediction Modules:**
  - **Diabetes Risk Prediction** (PIMA Indians Diabetes Dataset — 768 records, 8 features)
  - **Heart Disease Risk Prediction** (Combined UCI / Heart Failure Prediction Dataset — 918 records, 11 numeric & categorical features)
  - **Chronic Kidney Disease (CKD) Risk Prediction** (UCI CKD Dataset — 400 records, 24 numeric & categorical features)
- **Leak-Free ML Pipelines:** Missing/invalid values cleaned deterministically before stratified 80/20 train-test splitting; imputation (`SimpleImputer`), scaling (`StandardScaler`), and encoding (`OneHotEncoder`) live inside Scikit-learn `Pipeline` + `ColumnTransformer` objects saved with `joblib`.
- **Multi-Algorithm Benchmarking & Selection:** Trains and evaluates **Logistic Regression**, **Random Forest**, **Decision Tree**, and **Calibrated RBF Support Vector Machine** using 5-fold Stratified Cross-Validation and held-out test metrics (Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix). Model selection uses a composite CV score (`0.40 * ROC-AUC + 0.35 * F1 + 0.25 * Recall`) rather than accuracy alone.
- **SQLite Patient & Prediction Management:** Patient registration, search, masked contact display, prediction history filtering, and record deletion with confirmation.
- **Interactive Plotly Analytics & Explainability:** Risk probability gauges, local per-patient feature sensitivity charts, age-bracket & monthly trend analytics, ROC curves, and confusion matrices.

---

## Project Structure

```text
AI_Healthcare_Prediction/
├── app.py                          # Home Dashboard (Streamlit entry point)
├── requirements.txt                # Open-source Python dependencies
├── README.md
├── .gitignore
├── .streamlit/config.toml          # Light medical UI theme settings
├── assets/style.css                # Custom CSS (white, light-blue & navy theme)
├── data/
│   ├── diabetes.csv
│   ├── heart.csv
│   └── kidney.csv
├── models/
│   ├── diabetes_model.pkl
│   ├── diabetes_report.json
│   ├── heart_model.pkl
│   ├── heart_report.json
│   ├── kidney_model.pkl
│   └── kidney_report.json
├── training/
│   ├── common.py
│   ├── train_diabetes.py
│   ├── train_heart.py
│   └── train_kidney.py
├── database/
│   └── db.py                       # Safe parameterized SQLite persistence
├── utils/
│   ├── preprocessing.py            # Cleaning & ColumnTransformer builders
│   ├── validation.py               # Patient & clinical input validation
│   ├── prediction.py               # Model inference & local sensitivity explanations
│   ├── visualization.py            # Plotly charts
│   └── ui.py                       # Shared Streamlit UI components
└── pages/
    ├── 1_Diabetes_Prediction.py
    ├── 2_Heart_Prediction.py
    ├── 3_Kidney_Prediction.py
    ├── 4_Patient_Registration.py
    ├── 5_Patient_History.py
    ├── 6_Health_Analytics.py
    ├── 7_Model_Performance.py
    └── 8_About.py
```

---

## Dataset Sources & Limitations

1. **Diabetes (`data/diabetes.csv`)**
   - **Source:** NIDDK PIMA Indians Diabetes Dataset ([Mirror](https://raw.githubusercontent.com/npradaschnor/Pima-Indians-Diabetes-Dataset/master/diabetes.csv))
   - **Limitations:** 768 female patients aged 21+ of Pima Indian heritage; physiologically invalid zeros (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) require imputation (`374` missing in `Insulin`).

2. **Heart Disease (`data/heart.csv`)**
   - **Source:** Combined UCI Heart Disease / Heart Failure Prediction Dataset ([Mirror](https://raw.githubusercontent.com/benbobyabraham/heart_failure_prediction_dataset_kaggle/main/heart.csv))
   - **Limitations:** Combines 5 cohorts (918 rows); `172` records have missing/zero `Cholesterol` imputed on the training fold.

3. **Chronic Kidney Disease (`data/kidney.csv`)**
   - **Source:** UCI Machine Learning Repository CKD Dataset ([Mirror](https://raw.githubusercontent.com/Mohamed2821/Chronic-Kidney-Disease-project/main/kidney_disease.csv))
   - **Limitations:** Small sample size (`400` rows: 250 CKD / 150 non-CKD) with notable missingness in lab counts; high test separation can overstate generalization to broader populations.

---

## Model Performance Summary (Held-Out 20% Stratified Test Split)

| Disease Module | Selected Model | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| **Diabetes** | Random Forest | 73.38% | 59.42% | 75.93% | 66.67% | 0.8243 |
| **Heart Disease** | Random Forest | 88.04% | 89.22% | 89.22% | 89.22% | 0.9307 |
| **Kidney Disease** | Support Vector Machine | 100.00% | 100.00% | 100.00% | 100.00% | 1.0000 |

Full metrics across all four algorithms (Logistic Regression, Random Forest, Decision Tree, SVM) and 5-fold Stratified CV are viewable interactively on the **Model Performance** page.

---

## Local Setup & Execution

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Re-train all ML pipelines:**
   ```bash
   python training/train_diabetes.py
   python training/train_heart.py
   python training/train_kidney.py
   ```

3. **Run the Streamlit application:**
   ```bash
   python -m streamlit run app.py
   ```

---

## Free Online Deployment (GitHub + Streamlit Community Cloud)

### 1. Upload to GitHub
```bash
git init
git add .
git commit -m "Initial commit: AI Healthcare Prediction System"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```
Ensure `models/*.pkl`, `models/*.json`, `data/*.csv`, `requirements.txt`, and `app.py` are committed (`.gitignore` excludes runtime `*.db` files and secrets).

### 2. Deploy on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub (free tier, no paid APIs required).
2. Click **Create app** -> **Yup, I have an app**.
3. Select your repository, branch (`main`), and set **Main file path** to `app.py`.
4. **(Optional — Enable Gemini AI Chat & Insights):** In **App Settings -> Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key-here"
   ```
   *(Never commit API keys to GitHub. Core ML predictions work without an API key.)*
5. Click **Deploy**.

### Important Cloud Storage Limitation
Streamlit Community Cloud runs inside an **ephemeral container filesystem**. Runtime SQLite writes (`database/healthcare.db`) are **not permanently persisted** across container restarts, app sleep cycles, or redeployments. Do not rely on free Streamlit Cloud hosting for permanent clinical or patient record storage.
