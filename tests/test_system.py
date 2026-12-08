import os
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.rules import validate_input, apply_pre_rules, apply_post_rules
from src.decision import decide, DB_PATH

client = TestClient(app)


def get_base_customer():
    return {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 80.0,
        "TotalCharges": 960.0
    }


# --- Блок 1: Тесты экспертных правил (5 тестов) ---

def test_rule_r6_new_customer():
    cust = get_base_customer()
    cust["tenure"] = 0
    cust["TotalCharges"] = 0.0
    triggered, res = apply_pre_rules(cust)
    assert triggered is True
    assert "R6" in res["source"]


def test_rule_r7_vip_loyal_customer():
    cust = get_base_customer()
    cust["Contract"] = "Two year"
    cust["tenure"] = 48
    cust["TechSupport"] = "Yes"
    triggered, res = apply_pre_rules(cust)
    assert triggered is True
    assert "R7" in res["source"]


def test_rule_r8_critical_early_churn():
    cust = get_base_customer()
    cust["tenure"] = 1
    cust["MonthlyCharges"] = 115.0
    cust["TotalCharges"] = 115.0
    cust["TechSupport"] = "No"
    cust["OnlineSecurity"] = "No"
    triggered, res = apply_pre_rules(cust)
    assert triggered is True
    assert "R8" in res["source"]


def test_rule_r9_uncertainty_zone():
    cust = get_base_customer()
    res = apply_post_rules(cust, prob=0.20, threshold=0.20)
    assert res["decision"] == "Требуется проверка специалиста"
    assert "R9" in res["source"]


def test_post_rules_retention_recommendations():
    cust = get_base_customer()
    cust["MonthlyCharges"] = 95.0
    res = apply_post_rules(cust, prob=0.75, threshold=0.20)
    assert "R10" in res["source"]
    assert "R11" in res["source"]
    assert "R12" in res["source"]
    assert "R13" in res["source"]


# --- Блок 2: Интеграционные тесты API и логирования (4 теста) ---

def test_api_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_api_predict_valid():
    cust = get_base_customer()
    response = client.post("/predict", json=cust)
    assert response.status_code == 200
    data = response.json()
    assert "decision" in data
    assert "probability" in data
    assert 0.0 <= data["probability"] <= 1.0


def test_api_explain_valid():
    cust = get_base_customer()
    response = client.post("/explain", json=cust)
    assert response.status_code == 200
    data = response.json()
    assert "fired_rules" in data
    assert "top_features" in data
    assert len(data["top_features"]) > 0


def test_decision_logging_created():
    cust = get_base_customer()
    decide(cust)
    assert os.path.exists(DB_PATH)


# --- Блок 3: Негативные тесты (5 тестов) ---

def test_negative_negative_tenure():
    cust = get_base_customer()
    cust["tenure"] = -5
    response = client.post("/predict", json=cust)
    assert response.status_code == 422


def test_negative_impossible_monthly_charges():
    cust = get_base_customer()
    cust["MonthlyCharges"] = 9999.0
    response = client.post("/predict", json=cust)
    assert response.status_code == 422


def test_negative_wrong_data_type():
    cust = get_base_customer()
    cust["MonthlyCharges"] = "очень много"
    response = client.post("/predict", json=cust)
    assert response.status_code == 422


def test_negative_missing_required_field():
    cust = get_base_customer()
    del cust["tenure"]
    response = client.post("/predict", json=cust)
    assert response.status_code == 422


def test_negative_inconsistent_total_charges():
    cust = get_base_customer()
    cust["tenure"] = 10
    cust["MonthlyCharges"] = 80.0
    cust["TotalCharges"] = 5.0  # Нарушение правила R4
    response = client.post("/predict", json=cust)
    assert response.status_code == 422
