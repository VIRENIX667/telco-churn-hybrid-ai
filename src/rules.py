from typing import Dict, Any, Tuple, List

# Метаданные правил для отчета и /explain
RULES_CATALOG = {
    "R1": {"group": "Валидация", "source": "Биллинговый стандарт", "desc": "Стаж (tenure) должен быть от 0 до 120 мес."},
    "R2": {"group": "Валидация", "source": "Тарифная сетка", "desc": "Ежемесячный платеж (MonthlyCharges) от 5 до 500$"},
    "R3": {"group": "Валидация", "source": "Финансовый аудит", "desc": "Общие начисления (TotalCharges) не могут быть < 0"},
    "R4": {"group": "Валидация", "source": "Финансовый аудит", "desc": "При tenure > 0 общие начисления не могут быть меньше 50% от месячного платежа"},
    "R5": {"group": "Валидация", "source": "CRM-справочник", "desc": "Тип контракта должен быть Month-to-month, One year или Two year"},
    "R6": {"group": "Жесткие ограничения", "source": "Регламент онбординга", "desc": "Новый абонент (tenure == 0) -> низкий риск, приветственный онбординг"},
    "R7": {"group": "Жесткие ограничения", "source": "Программа VIP-лояльности", "desc": "Двухгодичный контракт + стаж >= 36 мес. + TechSupport -> лояльный VIP"},
    "R8": {"group": "Жесткие ограничения", "source": "Антифрод / Претензии", "desc": "Стаж <= 1 мес., чек > 100$ без техподдержки и безопасности -> критический риск"},
    "R9": {"group": "Пост-правила", "source": "Регламент ЭС (п. 3.1)", "desc": "Пограничная вероятность (зона неуверенности) -> требуется проверка специалиста"},
    "R10": {"group": "Пост-правила", "source": "Стратегия удержания №1", "desc": "Высокий риск + помесячный контракт -> скидка 15% при переходе на 1 год"},
    "R11": {"group": "Пост-правила", "source": "Технический департамент", "desc": "Высокий риск + Fiber optic без TechSupport -> бесплатная техподдержка на 2 мес."},
    "R12": {"group": "Пост-правила", "source": "Тарифный комитет", "desc": "Высокий риск + чек > 85$ -> персональная оптимизация тарифа или пакет ГБ"},
    "R13": {"group": "Пост-правила", "source": "Платежный шлюз", "desc": "Высокий риск + Electronic check -> 500 бонусов за подключение автоплатежа"},
    "R14": {"group": "Пост-правила", "source": "Служба адаптации", "desc": "Высокий риск + стаж < 6 мес. -> звонок персонального куратора"},
    "R15": {"group": "Пост-правила", "source": "Маркетинг лояльности", "desc": "Низкий риск + стаж > 36 мес. -> благодарность и реферальный бонус"},
    "R16": {"group": "Пост-правила", "source": "Кросс-продажи", "desc": "Низкий риск + интернет без OnlineSecurity -> скидка 50% на киберзащиту"},
}


def validate_input(data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Группа А: Проверка корректности и физического смысла данных до ML."""
    errors = []
    tenure = data.get("tenure", 0)
    monthly = data.get("MonthlyCharges", 0)
    total = data.get("TotalCharges", 0)
    contract = data.get("Contract", "")

    if tenure < 0 or tenure > 120:
        errors.append(f"R1: Некорректный стаж абонента ({tenure} мес.). Допустимо: 0–120.")
    if monthly < 5 or monthly > 500:
        errors.append(f"R2: Некорректный ежемесячный платеж ({monthly}$). Допустимо: 5–500$.")
    if total < 0:
        errors.append(f"R3: Общие начисления не могут быть отрицательными ({total}$).")
    if tenure > 0 and total < monthly * 0.5:
        errors.append(f"R4: Несоответствие TotalCharges ({total}$) при стаже {tenure} мес. и платеже {monthly}$.")
    if contract not in ["Month-to-month", "One year", "Two year"]:
        errors.append(f"R5: Недопустимый тип контракта '{contract}'.")

    return (len(errors) == 0), errors


def apply_pre_rules(data: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Группа Б: Жесткие бизнес-правила, принимающие решение без вызова ML."""
    tenure = data.get("tenure", 0)
    contract = data.get("Contract", "")
    tech_support = data.get("TechSupport", "No")
    online_sec = data.get("OnlineSecurity", "No")
    monthly = data.get("MonthlyCharges", 0)

    # R6: Только что подключившийся клиент
    if tenure == 0:
        return True, {
            "decision": "Не уйдет (Новый клиент)",
            "source": "Экспертное правило R6",
            "probability": 0.05,
            "fired_rules": ["R6: Новый абонент (tenure == 0) — отток маловероятен"],
            "recommendation": "Включить абонента в программу приветственного онбординга и подарить 5 ГБ трафика.",
            "reason": "Клиент только подключился, статистика оттока еще не сформирована; применен регламент адаптации."
        }

    # R7: Максимально лояльный сегмент
    if contract == "Two year" and tenure >= 36 and tech_support == "Yes":
        return True, {
            "decision": "Не уйдет (VIP-лояльность)",
            "source": "Экспертное правило R7",
            "probability": 0.03,
            "fired_rules": ["R7: Контракт 2 года + стаж >= 36 мес. + активный TechSupport"],
            "recommendation": "Специальные меры удержания не требуются. Поддерживать стандартный VIP-сервис.",
            "reason": "Долгосрочный контракт, высокий стаж и наличие техподдержки гарантируют минимальный риск оттока."
        }

    # R8: Критический профиль раннего оттока
    if tenure <= 1 and monthly > 100 and tech_support == "No" and online_sec == "No":
        return True, {
            "decision": "Уйдет (Критический риск)",
            "source": "Экспертное правило R8",
            "probability": 0.92,
            "fired_rules": ["R8: Стаж <= 1 мес., высокий чек (>100$), нет TechSupport и OnlineSecurity"],
            "recommendation": "СРОЧНО: Звонок старшего специалиста удержания в течение 2 часов + скидка 20% на первый квартал.",
            "reason": "Критическое сочетание высокой стартовой цены и отсутствия сервисной поддержки у новичка."
        }

    return False, {}


def apply_post_rules(data: Dict[str, Any], prob: float, threshold: float = 0.38) -> Dict[str, Any]:
    """Группа В: Корректировка ML-вероятности и генерация рекомендаций по удержанию."""
    fired_rules = []
    recommendations = []

    contract = data.get("Contract", "")
    internet = data.get("InternetService", "")
    tech_support = data.get("TechSupport", "")
    online_sec = data.get("OnlineSecurity", "")
    monthly = data.get("MonthlyCharges", 0)
    payment = data.get("PaymentMethod", "")
    tenure = data.get("tenure", 0)

    # Зона неуверенности вокруг оптимального бизнес-порога (±0.07)
    low_bound = max(0.0, threshold - 0.07)
    high_bound = min(1.0, threshold + 0.07)

    if low_bound <= prob <= high_bound:
        fired_rules.append(f"R9: Вероятность {prob:.2f} попала в пограничную зону [{low_bound:.2f}; {high_bound:.2f}]")
        return {
            "decision": "Требуется проверка специалиста",
            "source": "ML + правило R9 (Зона неуверенности)",
            "probability": round(float(prob), 4),
            "fired_rules": fired_rules,
            "recommendation": "Передать карточку абонента аналитику удержания для ручной оценки истории обращений.",
            "reason": f"Модель не уверена (вероятность {prob:.1%} близка к порогу {threshold:.1%})."
        }

    # Сценарий высокого риска оттока (prob > high_bound)
    if prob > high_bound:
        decision = "Уйдет (Высокий риск оттока)"
        if contract == "Month-to-month":
            fired_rules.append("R10: Помесячный контракт при высоком риске оттока")
            recommendations.append("Предложить переход на годовой контракт (One year) со скидкой 15% на первые 3 месяца.")
        if internet == "Fiber optic" and tech_support == "No":
            fired_rules.append("R11: Оптоволокно (Fiber optic) без подключенной техподдержки")
            recommendations.append("Бесплатно подключить пакет TechSupport на 2 месяца и провести удаленную диагностику линии.")
        if monthly > 85:
            fired_rules.append(f"R12: Высокий ежемесячный платеж ({monthly}$ > 85$)")
            recommendations.append("Предложить персональную оптимизацию тарифа или бесплатный пакет минут/интернета.")
        if payment == "Electronic check":
            fired_rules.append("R13: Оплата через Electronic check (высокий исторический отток)")
            recommendations.append("Начислить 500 бонусных баллов за привязку банковской карты и включение автоплатежа.")
        if tenure < 6:
            fired_rules.append(f"R14: Малый стаж абонента ({tenure} мес. < 6 мес.)")
            recommendations.append("Назначить персонального куратора адаптации и провести опрос удовлетворенности.")

        if not recommendations:
            recommendations.append("Предоставить персональный бонус лояльности (скидка 10% на следующий расчетный период).")

        source_str = "ML + правила (" + ", ".join(r.split(":")[0] for r in fired_rules) + ")" if fired_rules else "ML модель"
        return {
            "decision": decision,
            "source": source_str,
            "probability": round(float(prob), 4),
            "fired_rules": fired_rules,
            "recommendation": " ".join(recommendations),
            "reason": f"Вероятность оттока {prob:.1%} превышает бизнес-порог {threshold:.1%}."
        }

    # Сценарий низкого риска оттока (prob < low_bound)
    decision = "Не уйдет (Клиент лоялен)"
    if tenure > 36:
        fired_rules.append(f"R15: Высокий стаж абонента ({tenure} мес. > 36 мес.) при низком риске")
        recommendations.append("Отправить благодарность за длительное сотрудничество и пригласить в реферальную программу.")
    if internet != "No" and online_sec == "No":
        fired_rules.append("R16: Есть интернет, но не подключена услуга OnlineSecurity")
        recommendations.append("Кросс-продажа: предложить услугу OnlineSecurity со скидкой 50% на первый месяц.")

    if not recommendations:
        recommendations.append("Стандартное обслуживание; дополнительные скидки не требуются (экономия бюджета удержания).")

    source_str = "ML + правила (" + ", ".join(r.split(":")[0] for r in fired_rules) + ")" if fired_rules else "ML модель"
    return {
        "decision": decision,
        "source": source_str,
        "probability": round(float(prob), 4),
        "fired_rules": fired_rules,
        "recommendation": " ".join(recommendations),
        "reason": f"Вероятность оттока составляет всего {prob:.1%} (ниже порога {threshold:.1%})."
    }
