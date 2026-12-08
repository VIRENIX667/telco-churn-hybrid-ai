import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Telco Churn Hybrid AI", page_icon="📡", layout="wide")

st.title("📡 Гибридная система прогнозирования оттока абонентов")
st.caption("Экспертная база знаний (16 правил) + GradientBoosting ML + FastAPI")

# Проверка статуса API
with st.sidebar:
    st.header("Состояние системы")
    try:
        health = requests.get(f"{API_URL}/health", timeout=2).json()
        if health.get("status") == "ok":
            st.success(f"API онлайн | Модель: {health.get('model_name')}")
            st.info(f"Бизнес-порог риска: {health.get('business_threshold')}")
        else:
            st.error("Ошибка загрузки модели в API")
    except Exception:
        st.error("FastAPI сервер недоступен! Запустите uvicorn api.main:app")

st.subheader("Профиль абонента")

col1, col2, col3 = st.columns(3)

with col1:
    tenure = st.slider("Стаж абонента (месяцев)", min_value=0, max_value=100, value=4)
    contract = st.selectbox("Тип контракта", ["Month-to-month", "One year", "Two year"])
    monthly_charges = st.number_input("Ежемесячный платеж ($)", min_value=5.0, max_value=300.0, value=92.5, step=1.0)
    default_total = round(tenure * monthly_charges, 2)
    total_charges = st.number_input("Всего начислено ($)", min_value=0.0, max_value=50000.0, value=default_total, step=10.0)

with col2:
    internet_service = st.selectbox("Интернет-услуга", ["Fiber optic", "DSL", "No"])
    tech_support = st.selectbox("Техподдержка (TechSupport)", ["No", "Yes", "No internet service"])
    online_security = st.selectbox("Киберзащита (OnlineSecurity)", ["No", "Yes", "No internet service"])
    payment_method = st.selectbox(
        "Способ оплаты",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    )

with col3:
    gender = st.selectbox("Пол", ["Male", "Female"])
    senior = st.selectbox("Пенсионер (SeniorCitizen)", [0, 1])
    partner = st.selectbox("Наличие партнера", ["No", "Yes"])
    dependents = st.selectbox("Иждивенцы", ["No", "Yes"])
    paperless = st.selectbox("Безбумажный счет", ["Yes", "No"])

payload = {
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": tech_support,
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges
}

if st.button("🔍 Оценить риск оттока и подобрать стратегию", type="primary"):
    try:
        resp_pred = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
        resp_exp = requests.post(f"{API_URL}/explain", json=payload, timeout=5)

        if resp_pred.status_code == 200 and resp_exp.status_code == 200:
            pred = resp_pred.json()
            exp = resp_exp.json()

            prob = pred["probability"]
            decision = pred["decision"]

            st.divider()
            res_col1, res_col2 = st.columns([1, 1])

            with res_col1:
                st.markdown("### Итоговое решение")
                if "Уйдет" in decision:
                    st.error(f"**{decision}**")
                elif "проверка" in decision:
                    st.warning(f"**{decision}**")
                else:
                    st.success(f"**{decision}**")

                st.metric("Вероятность оттока", f"{prob * 100:.1f}%")
                st.progress(min(max(prob, 0.0), 1.0))
                st.caption(f"Источник решения: **{pred['source']}**")

            with res_col2:
                st.markdown("### Рекомендация по удержанию")
                st.info(pred["recommendation"])
                st.write(f"**Обоснование:** {pred['reason']}")

            st.markdown("### Объяснение решения (Explainable AI)")
            exp_col1, exp_col2 = st.columns(2)
            with exp_col1:
                st.write("**Сработавшие экспертные правила:**")
                if exp["fired_rules"]:
                    for rule in exp["fired_rules"]:
                        st.write(f"- {rule}")
                else:
                    st.write("- Специфические пост-правила не активированы")

            with exp_col2:
                st.write("**Наиболее влиятельные признаки (ML):**")
                if exp["top_features"]:
                    for feat in exp["top_features"]:
                        st.write(f"- `{feat['feature']}` (вклад: {feat['impact']})")
                else:
                    st.write("- Решение принято жестким правилом без вызова ML")
        else:
            st.error(f"Ошибка валидации данных: {resp_pred.text}")
    except Exception as e:
        st.error(f"Не удалось связаться с API: {e}")
