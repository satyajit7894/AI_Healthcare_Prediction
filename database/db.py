"""SQLite database management for patient records and prediction history."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "database" / "healthcare.db"


class DatabaseError(Exception):
    """Raised when a safe database operation fails."""


def get_db_path(db_path: Optional[Path] = None) -> Path:
    """Return the active SQLite database path."""
    return Path(db_path) if db_path is not None else DEFAULT_DB_PATH


@contextmanager
def get_connection(db_path: Optional[Path] = None):
    """Yield a configured SQLite connection with foreign keys enabled."""
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        conn.rollback()
        raise DatabaseError(f"Database operation failed: {exc}") from exc
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    """Initialize SQLite tables if they do not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS patients (
                patient_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                age INTEGER NOT NULL CHECK(age >= 1 AND age <= 120),
                gender TEXT NOT NULL,
                contact TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                patient_age INTEGER NOT NULL,
                disease_type TEXT NOT NULL,
                predicted_label INTEGER NOT NULL,
                risk_category TEXT NOT NULL,
                probability REAL,
                model_name TEXT NOT NULL,
                explanation TEXT NOT NULL,
                input_features TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_predictions_patient_id
            ON predictions(patient_id);
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_predictions_disease_created
            ON predictions(disease_type, created_at);
            """
        )


def register_patient(
    patient_id: str,
    name: str,
    age: int,
    gender: str,
    contact: str,
    db_path: Optional[Path] = None,
) -> Tuple[bool, str]:
    """Insert a new patient record safely using parameterized queries."""
    init_db(db_path)
    pid = patient_id.strip()
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with get_connection(db_path) as conn:
            existing = conn.execute(
                "SELECT patient_id FROM patients WHERE patient_id = ?;",
                (pid,),
            ).fetchone()
            if existing is not None:
                return False, f"Patient ID '{pid}' is already registered."

            conn.execute(
                """
                INSERT INTO patients (patient_id, name, age, gender, contact, created_at)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (pid, name.strip(), int(age), gender.strip(), contact.strip(), now_iso),
            )
        return True, f"Patient '{pid}' registered successfully."
    except DatabaseError as exc:
        return False, str(exc)


def get_patient(
    patient_id: str,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Fetch a single patient record by ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT patient_id, name, age, gender, contact, created_at FROM patients WHERE patient_id = ?;",
            (patient_id.strip(),),
        ).fetchone()
    return dict(row) if row is not None else None


def list_patients(
    search_query: str = "",
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Return registered patients optionally filtered by ID or name."""
    init_db(db_path)
    query = search_query.strip()
    with get_connection(db_path) as conn:
        if query:
            like = f"%{query}%"
            rows = conn.execute(
                """
                SELECT patient_id, name, age, gender, contact, created_at
                FROM patients
                WHERE patient_id LIKE ? OR name LIKE ?
                ORDER BY created_at DESC;
                """,
                (like, like),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT patient_id, name, age, gender, contact, created_at
                FROM patients
                ORDER BY created_at DESC;
                """
            ).fetchall()
    return [dict(r) for r in rows]


def delete_patient(
    patient_id: str,
    delete_predictions: bool = True,
    db_path: Optional[Path] = None,
) -> Tuple[bool, str]:
    """Delete a patient record and optionally their prediction history."""
    init_db(db_path)
    pid = patient_id.strip()
    try:
        with get_connection(db_path) as conn:
            cur = conn.execute(
                "DELETE FROM patients WHERE patient_id = ?;",
                (pid,),
            )
            if cur.rowcount == 0:
                return False, f"Patient ID '{pid}' was not found."
            if delete_predictions:
                conn.execute(
                    "DELETE FROM predictions WHERE patient_id = ?;",
                    (pid,),
                )
        return True, f"Deleted patient '{pid}' successfully."
    except DatabaseError as exc:
        return False, str(exc)


def save_prediction(
    patient_id: str,
    patient_age: int,
    disease_type: str,
    predicted_label: int,
    risk_category: str,
    probability: Optional[float],
    model_name: str,
    explanation: str,
    input_features: Dict[str, Any],
    created_at: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> Tuple[bool, str]:
    """Persist a model prediction record into SQLite."""
    init_db(db_path)
    timestamp = created_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO predictions (
                    patient_id, patient_age, disease_type, predicted_label,
                    risk_category, probability, model_name, explanation,
                    input_features, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    patient_id.strip(),
                    int(patient_age),
                    disease_type.strip(),
                    int(predicted_label),
                    risk_category.strip(),
                    float(probability) if probability is not None else None,
                    model_name.strip(),
                    explanation.strip(),
                    json.dumps(input_features, default=str),
                    timestamp,
                ),
            )
        return True, "Prediction saved to patient history."
    except DatabaseError as exc:
        return False, str(exc)


def list_predictions(
    patient_id: str = "",
    disease_type: str = "",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    limit: Optional[int] = None,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Query prediction history with optional patient, disease, and date filters."""
    init_db(db_path)
    clauses: List[str] = []
    params: List[Any] = []

    if patient_id.strip():
        clauses.append("p.patient_id LIKE ?")
        params.append(f"%{patient_id.strip()}%")

    if disease_type.strip() and disease_type.strip().lower() != "all":
        clauses.append("p.disease_type = ?")
        params.append(disease_type.strip())

    if start_date:
        clauses.append("date(p.created_at) >= date(?)")
        params.append(start_date)

    if end_date:
        clauses.append("date(p.created_at) <= date(?)")
        params.append(end_date)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""

    sql = f"""
        SELECT
            p.id,
            p.patient_id,
            COALESCE(pt.name, 'Unregistered / Ad-hoc') AS patient_name,
            p.patient_age,
            p.disease_type,
            p.predicted_label,
            p.risk_category,
            p.probability,
            p.model_name,
            p.explanation,
            p.input_features,
            p.created_at
        FROM predictions p
        LEFT JOIN patients pt ON p.patient_id = pt.patient_id
        {where_sql}
        ORDER BY p.created_at DESC, p.id DESC
        {limit_sql};
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()
    return [dict(r) for r in rows]


def delete_prediction(
    prediction_id: int,
    db_path: Optional[Path] = None,
) -> Tuple[bool, str]:
    """Delete a single prediction record by primary key."""
    init_db(db_path)
    try:
        with get_connection(db_path) as conn:
            cur = conn.execute(
                "DELETE FROM predictions WHERE id = ?;",
                (int(prediction_id),),
            )
            if cur.rowcount == 0:
                return False, f"Prediction record #{prediction_id} not found."
        return True, f"Deleted prediction record #{prediction_id}."
    except DatabaseError as exc:
        return False, str(exc)


def get_dashboard_stats(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Compute real summary statistics from SQLite (returns zeros when empty)."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        total_patients = conn.execute("SELECT COUNT(*) FROM patients;").fetchone()[0]
        total_predictions = conn.execute("SELECT COUNT(*) FROM predictions;").fetchone()[0]

        disease_rows = conn.execute(
            """
            SELECT
                disease_type,
                COUNT(*) AS total,
                SUM(CASE WHEN risk_category LIKE 'High%' THEN 1 ELSE 0 END) AS high_risk,
                SUM(CASE WHEN risk_category LIKE 'Moderate%' THEN 1 ELSE 0 END) AS moderate_risk,
                SUM(CASE WHEN risk_category LIKE 'Low%' THEN 1 ELSE 0 END) AS low_risk,
                AVG(probability) AS avg_probability
            FROM predictions
            GROUP BY disease_type;
            """
        ).fetchall()

    by_disease: Dict[str, Dict[str, Any]] = {}
    for disease in ("Diabetes", "Heart Disease", "Kidney Disease", "Cold & Fever"):
        by_disease[disease] = {
            "total": 0,
            "high_risk": 0,
            "moderate_risk": 0,
            "low_risk": 0,
            "avg_probability": 0.0,
        }

    for row in disease_rows:
        d_name = row["disease_type"]
        by_disease[d_name] = {
            "total": int(row["total"] or 0),
            "high_risk": int(row["high_risk"] or 0),
            "moderate_risk": int(row["moderate_risk"] or 0),
            "low_risk": int(row["low_risk"] or 0),
            "avg_probability": float(row["avg_probability"] or 0.0),
        }

    return {
        "total_patients": int(total_patients),
        "total_predictions": int(total_predictions),
        "by_disease": by_disease,
    }
