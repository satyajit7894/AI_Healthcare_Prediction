"""Shared ML training, cross-validation, evaluation, and artifact export pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.preprocessing import build_preprocessor


def get_candidate_estimators(random_state: int = 42) -> Dict[str, Any]:
    """Return the four required classification algorithms with balanced class weighting."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Support Vector Machine": CalibratedClassifierCV(
            estimator=SVC(
                kernel="rbf",
                C=1.0,
                class_weight="balanced",
                random_state=random_state,
            ),
            cv=3,
            ensemble=False,
        ),
    }


def _compute_selection_score(metrics: Dict[str, float]) -> float:
    """Composite validation score prioritizing ROC-AUC, F1, and Recall over raw accuracy."""
    return (
        0.40 * metrics["roc_auc"]
        + 0.35 * metrics["f1_score"]
        + 0.25 * metrics["recall"]
    )


def _evaluate_on_split(
    pipeline: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Any]:
    """Compute classification metrics, confusion matrix, and ROC curve on test split."""
    y_pred = pipeline.predict(x_test)
    if hasattr(pipeline, "predict_proba"):
        y_prob = pipeline.predict_proba(x_test)[:, 1]
    else:
        y_prob = pipeline.decision_function(x_test)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
        "roc_curve": {
            "fpr": [round(float(v), 4) for v in fpr],
            "tpr": [round(float(v), 4) for v in tpr],
        },
    }


def train_and_evaluate_disease(
    disease_key: str,
    disease_label: str,
    csv_path: Path,
    clean_fn: Callable[[pd.DataFrame], pd.DataFrame],
    numeric_features: List[str],
    categorical_features: List[str],
    target_col: str,
    model_output_path: Path,
    report_output_path: Path,
    dataset_source: str,
    dataset_description: str,
    limitations: List[str],
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run leak-free data exploration, cleaning, stratified split, 4-model training, selection, and saving."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    raw_df = pd.read_csv(csv_path)
    raw_missing = {col: int(raw_df[col].isna().sum()) for col in raw_df.columns}

    cleaned_df = clean_fn(raw_df)
    feature_cols = numeric_features + categorical_features
    cleaned_df = cleaned_df.dropna(subset=[target_col]).copy()

    x = cleaned_df[feature_cols].copy()
    y = cleaned_df[target_col].astype(int).copy()

    cleaned_missing = {col: int(x[col].isna().sum()) for col in feature_cols}
    class_counts = {str(k): int(v) for k, v in y.value_counts().sort_index().items()}

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=random_state,
        stratify=y,
    )

    # Reference baselines strictly from X_train (never full dataset) for local explanation support
    train_medians: Dict[str, float] = {}
    for col in numeric_features:
        med = pd.to_numeric(x_train[col], errors="coerce").median()
        train_medians[col] = round(float(med), 4) if pd.notna(med) else 0.0

    train_modes: Dict[str, str] = {}
    for col in categorical_features:
        mode_series = x_train[col].dropna().mode()
        train_modes[col] = str(mode_series.iloc[0]) if not mode_series.empty else ""

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    estimators = get_candidate_estimators(random_state=random_state)

    model_results: Dict[str, Any] = {}
    fitted_pipelines: Dict[str, Pipeline] = {}

    for model_name, estimator in estimators.items():
        preprocessor = build_preprocessor(numeric_features, categorical_features)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", estimator),
            ]
        )

        cv_scores = cross_validate(
            pipeline,
            x_train,
            y_train,
            cv=cv,
            scoring={
                "accuracy": "accuracy",
                "precision": "precision",
                "recall": "recall",
                "f1": "f1",
                "roc_auc": "roc_auc",
            },
            n_jobs=1,
        )
        cv_metrics = {
            "accuracy": round(float(np.mean(cv_scores["test_accuracy"])), 4),
            "precision": round(float(np.mean(cv_scores["test_precision"])), 4),
            "recall": round(float(np.mean(cv_scores["test_recall"])), 4),
            "f1_score": round(float(np.mean(cv_scores["test_f1"])), 4),
            "roc_auc": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
        }
        selection_score = round(_compute_selection_score(cv_metrics), 4)

        pipeline.fit(x_train, y_train)
        test_metrics = _evaluate_on_split(pipeline, x_test, y_test)

        fitted_pipelines[model_name] = pipeline
        model_results[model_name] = {
            "cv_metrics": cv_metrics,
            "test_metrics": test_metrics,
            "selection_score": selection_score,
        }

    # Select winning model strictly using 5-fold CV composite score (not test accuracy)
    best_model_name = max(
        model_results.keys(),
        key=lambda name: (
            model_results[name]["selection_score"],
            model_results[name]["cv_metrics"]["recall"],
            model_results[name]["cv_metrics"]["roc_auc"],
        ),
    )
    best_pipeline = fitted_pipelines[best_model_name]

    # Global permutation importance on test split for model-agnostic explainability
    perm = permutation_importance(
        best_pipeline,
        x_test,
        y_test,
        n_repeats=15,
        random_state=random_state,
        scoring="roc_auc",
    )
    feature_importances = []
    for idx, feat in enumerate(feature_cols):
        feature_importances.append(
            {
                "feature": feat,
                "importance_mean": round(float(perm.importances_mean[idx]), 4),
                "importance_std": round(float(perm.importances_std[idx]), 4),
            }
        )
    feature_importances.sort(key=lambda item: item["importance_mean"], reverse=True)

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_output_path)

    best_cv = model_results[best_model_name]["cv_metrics"]
    best_test = model_results[best_model_name]["test_metrics"]
    selection_rationale = (
        f"{best_model_name} achieved the highest 5-fold stratified cross-validation composite score "
        f"({model_results[best_model_name]['selection_score']:.4f}, weighted 40% ROC-AUC + 35% F1 + 25% Recall) "
        f"with CV ROC-AUC={best_cv['roc_auc']:.4f}, CV Recall={best_cv['recall']:.4f}, and CV F1={best_cv['f1_score']:.4f}. "
        f"On the held-out 20% stratified test split, it achieved ROC-AUC={best_test['roc_auc']:.4f}, "
        f"Recall={best_test['recall']:.4f}, Precision={best_test['precision']:.4f}, "
        f"F1={best_test['f1_score']:.4f}, and Accuracy={best_test['accuracy']:.4f}. "
        "Model selection avoids relying solely on accuracy because missing positive clinical cases (false negatives) "
        "carries higher screening risk than false positives."
    )

    report = {
        "disease_key": disease_key,
        "disease_label": disease_label,
        "dataset_source": dataset_source,
        "dataset_description": dataset_description,
        "limitations": limitations,
        "features": {
            "numeric": numeric_features,
            "categorical": categorical_features,
            "target": target_col,
        },
        "exploration": {
            "raw_shape": [int(raw_df.shape[0]), int(raw_df.shape[1])],
            "cleaned_rows": int(len(cleaned_df)),
            "feature_count": int(len(feature_cols)),
            "class_distribution": class_counts,
            "raw_missing_counts": raw_missing,
            "cleaned_missing_counts": cleaned_missing,
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "train_medians": train_medians,
            "train_modes": train_modes,
        },
        "models": model_results,
        "selected_model": {
            "name": best_model_name,
            "selection_criterion": "5-fold Stratified CV composite (0.40*ROC-AUC + 0.35*F1 + 0.25*Recall)",
            "selection_rationale": selection_rationale,
            "model_file": model_output_path.name,
            "feature_importances": feature_importances,
        },
    }

    report_output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_output_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)

    return report
