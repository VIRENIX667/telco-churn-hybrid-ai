from typing import Literal, List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.decision import decide, get_model_artifact

app = FastAPI(
    title="Telco Customer Churn Hybrid AI System",
    description="Гибридная интеллектуальная система прогнозирования оттока и удержания абонентов (Вариант 5)",
    version="1.0.0"
)


class CustomerInput(BaseModel):
    gender: Literal["Male", "Female"] = "Male"
    SeniorCitizen: Literal[0, 1] = 0
    Partner: Literal["Yes", "No"] = "No"
    Dependents: Literal["Yes", "No"] = "No"
    tenure: int = Field(..., ge=0, le=120, description="Стаж абонента в месяцах (0–120)")
    PhoneService: Literal["Yes", "No"] = "Yes"
    MultipleLines: Literal["Yes", "No", "No phone service"] = "No"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = "No"
    OnlineBackup: Literal["Yes", "No", "No internet service"] = "No"
    DeviceProtection: Literal["Yes", "No", "No internet service"] = "No"
    TechSupport: Literal["Yes", "No", "No internet service"] = "No"
    StreamingTV: Literal["Yes", "No", "No internet service"] = "No"
    StreamingMovies: Literal["Yes", "No", "No internet service"] = "No"
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    PaperlessBilling: Literal["Yes", "No"] = "Yes"
    PaymentMethod: Literal[
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ] = "Electronic check"
    MonthlyCharges: float = Field(..., gt=0, le=500, description="Ежемесячный платеж ($)")
    TotalCharges: float = Field(..., ge=0, description="Общая сумма начислений ($)")


class PredictResponse(BaseModel):
    decision: str
    source: str
    probability: float
    recommendation: str
    reason: str


class ExplainResponse(BaseModel):
    decision: str
    probability: float
    fired_rules: List[str]
    top_features: List[Dict[str, Any]]
    recommendation: str
    reason: str


@app.get("/health")
def health_check():
    try:
        artifact = get_model_artifact()
        return {
            "status": "ok",
            "model_loaded": True,
            "model_name": artifact.get("model_name"),
            "business_threshold": artifact.get("threshold")
        }
    except Exception as e:
        return {"status": "error", "model_loaded": False, "detail": str(e)}


@app.post("/predict", response_model=PredictResponse)
def predict_churn(customer: CustomerInput):
    try:
        res = decide(customer.model_dump())
        return PredictResponse(
            decision=res["decision"],
            source=res["source"],
            probability=res["probability"],
            recommendation=res["recommendation"],
            reason=res["reason"]
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Внутренняя ошибка сервера: {str(e)}")


@app.post("/explain", response_model=ExplainResponse)
def explain_churn(customer: CustomerInput):
    try:
        res = decide(customer.model_dump())
        return ExplainResponse(
            decision=res["decision"],
            probability=res["probability"],
            fired_rules=res.get("fired_rules", []),
            top_features=res.get("top_features", []),
            recommendation=res["recommendation"],
            reason=res["reason"]
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Внутренняя ошибка сервера: {str(e)}")
