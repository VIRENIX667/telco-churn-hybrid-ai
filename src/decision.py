import os
import json
import sqlite3
from datetime import datetime
from typing import Dict, Any, List
import joblib
import pandas as pd
import numpy as np

from src.rules import validate_input, apply_pre_rules, apply_post_rules

MODEL_PATH = "models/model.joblib"
DB_PATH = "logs/decisions.db"

_artifact = None


def get_model_artifact() -> Dict[str, Any]:
    global _artifact
    if _artifact is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Файл модели не найден: {MODEL_PATH}")
        _artifact = joblib.load(MODEL_PATH)
    return _artifact


def init_db() -> None:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS decision_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            input_data TEXT NOT NULL,
            decision TEXT NOT NULL,
            source TEXT NOT NULL,
            probability REAL
        )
    """)
    conn.commit()
    conn.close()


def log_decision(input_data: Dict[str, Any], result: Dict[str, Any]) -> None:
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO decision_logs (timestamp, input_data, decision, source, probability) VALUES (?, ?, ?, ?, ?)",
        (
            datetime.now().isoformat(timespec="seconds"),
            json.dumps(input_data, ensure_ascii=False),
            result.get("decision", ""),
            result.get("source", ""),
            result.get("probability", None),
        )
    )
    conn.commit()
    conn.close()


def get_top_features_for_customer(df_row: pd.DataFrame, artifact: Dict[str, Any], top_n: int = 3) -> List[Dict[str, Any]]:
    """Вычисляет наиболее влиятельные признаки для конкретного абонента (для /explain)."""
    pipeline = artifact["pipeline"]
    preprocessor = pipeline.named_steps["preprocessor"]
    importances = artifact["feature_importances"]
    all_names = artifact["all_feature_names"]

    X_transformed = preprocessor.transform(df_row)[0]
    imp_array = np.array([importances.get(name, 0.0) for name in all_names])

    # Для числовых признаков учитываем модуль отклонения от среднего (после StandardScaler),
    # для бинарных (OHE) — активность признака (1 или 0)
    contributions = np.abs(X_transformed) * imp_array
    top_indices = np.argsort(contributions)[::-1][:top_n]

    top_features = []
    for idx in top_indices:
        if contributions[idx] > 0:
            top_features.append({
                "feature": all_names[idx],
                "impact": round(float(contributions[idx]), 4)
            })
    return top_features


def decide(customer: Dict[str, Any], threshold_override: float = None) -> Dict[str, Any]:
    """Главный пайплайн гибридной системы: Валидация -> Пре-правила -> ML -> Пост-правила -> Журнал."""
    # Шаг 1. Валидация (Группа А)
    is_valid, errors = validate_input(customer)
    if not is_valid:
        raise ValueError("; ".join(errors))

    # Шаг 2. Жесткие бизнес-ограничения (Группа Б)
    triggered, pre_result = apply_pre_rules(customer)
    if triggered:
        pre_result["top_features"] = []
        log_decision(customer, pre_result)
        return pre_result

    # Шаг 3. ML-модель
    artifact = get_model_artifact()
    pipeline = artifact["pipeline"]
    feature_cols = artifact["feature_cols"]
    threshold = threshold_override if threshold_override is not None else artifact["threshold"]

    row_dict = {col: customer.get(col) for col in feature_cols}
    df_row = pd.DataFrame([row_dict])
    prob = float(pipeline.predict_proba(df_row)[0][1])

    # Шаг 4. Пост-правила и рекомендации (Группа В)
    result = apply_post_rules(customer, prob, threshold=threshold)
    result["top_features"] = get_top_features_for_customer(df_row, artifact, top_n=3)

    # Шаг 5. Запись в журнал SQLite
    log_decision(customer, result)
    return result
