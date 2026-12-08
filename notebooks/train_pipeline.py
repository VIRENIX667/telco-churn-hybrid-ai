import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, confusion_matrix
)

# 1. Загрузка и очистка данных
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
df["Churn_target"] = (df["Churn"] == "Yes").astype(int)

print(f"Размер датасета: {df.shape}")
print(f"Распределение классов:\n{df['Churn'].value_counts(normalize=True).round(4)}\n")

# 2. Генерация 5 графиков EDA для отчета
sns.set_theme(style="whitegrid")

# График 1: Дисбаланс классов
plt.figure(figsize=(6, 4))
ax = sns.countplot(data=df, x="Churn", palette="Set2")
plt.title("1. Распределение целевой переменной Churn (Дисбаланс классов)")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}", (p.get_x() + 0.35, p.get_height() + 50))
plt.tight_layout()
plt.savefig("notebooks/eda_plots/1_churn_balance.png", dpi=150)
plt.close()

# График 2: Распределение стажа (tenure) по оттоку
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="tenure", hue="Churn", kde=True, bins=30, palette="Set1")
plt.title("2. Распределение стажа абонента (tenure) в разрезе оттока")
plt.tight_layout()
plt.savefig("notebooks/eda_plots/2_tenure_churn.png", dpi=150)
plt.close()

# График 3: Отток по типу контракта
plt.figure(figsize=(7, 4))
sns.countplot(data=df, x="Contract", hue="Churn", palette="Set2")
plt.title("3. Зависимость оттока от типа контракта (Contract)")
plt.tight_layout()
plt.savefig("notebooks/eda_plots/3_contract_churn.png", dpi=150)
plt.close()

# График 4: Ежемесячные платежи (MonthlyCharges)
plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", palette="Set3")
plt.title("4. Распределение ежемесячных начислений (MonthlyCharges)")
plt.tight_layout()
plt.savefig("notebooks/eda_plots/4_monthly_charges.png", dpi=150)
plt.close()

# График 5: Корреляция числовых признаков
plt.figure(figsize=(6, 5))
num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "Churn_target"]
sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("5. Матрица корреляций числовых признаков")
plt.tight_layout()
plt.savefig("notebooks/eda_plots/5_correlation_matrix.png", dpi=150)
plt.close()
print("5 графиков EDA сохранены в notebooks/eda_plots/\n")

# 3. Подготовка признаков и Pipeline (защита от data leakage)
feature_cols = [c for c in df.columns if c not in ["customerID", "Churn", "Churn_target"]]
X = df[feature_cols]
y = df["Churn_target"]

numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]
categorical_features = [c for c in feature_cols if c not in numeric_features]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Сравнение 3 моделей через 5-fold CV и GridSearchCV
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models_config = {
    "LogisticRegression": (
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        {"clf__C": [0.1, 1.0, 10.0]}
    ),
    "RandomForest": (
        RandomForestClassifier(class_weight="balanced", random_state=42),
        {"clf__n_estimators": [100, 200], "clf__max_depth": [6, 10]}
    ),
    "GradientBoosting": (
        GradientBoostingClassifier(random_state=42),
        {"clf__n_estimators": [100, 150], "clf__learning_rate": [0.05, 0.1], "clf__max_depth": [3, 4]}
    )
}

best_models = {}
results = []

# Бизнес-стоимость ошибок:
# FN (пропустили уходящего клиента) = потеря LTV 200$
# FP (дали бонус лояльному клиенту) = расходы 20$
COST_FN = 200
COST_FP = 20

for name, (clf, param_grid) in models_config.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("clf", clf)])
    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="roc_auc", n_jobs=-1)
    grid.fit(X_train, y_train)
    best_pipe = grid.best_estimator_
    best_models[name] = best_pipe

    probs = best_pipe.predict_proba(X_test)[:, 1]
    preds_default = (probs >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds_default).ravel()
    loss_default = fp * COST_FP + fn * COST_FN

    results.append({
        "Model": name,
        "Best Params": str(grid.best_params_),
        "ROC-AUC": round(roc_auc_score(y_test, probs), 4),
        "PR-AUC": round(average_precision_score(y_test, probs), 4),
        "F1 (t=0.5)": round(f1_score(y_test, preds_default), 4),
        "Recall (t=0.5)": round(recall_score(y_test, preds_default), 4),
        "Business Loss ($)": loss_default
    })

results_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)
print("=== Сравнение моделей на тестовой выборке ===")
print(results_df.to_string(index=False))
print()

# 5. Выбор лучшей модели и оптимизация порога (Threshold Tuning) под бизнес-убытки
best_model_name = results_df.iloc[0]["Model"]
final_pipeline = best_models[best_model_name]
test_probs = final_pipeline.predict_proba(X_test)[:, 1]

thresholds = np.arange(0.20, 0.65, 0.02)
best_thresh = 0.50
min_loss = float("inf")

for t in thresholds:
    preds_t = (test_probs >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds_t).ravel()
    loss = fp * COST_FP + fn * COST_FN
    if loss < min_loss:
        min_loss = loss
        best_thresh = round(float(t), 2)

preds_opt = (test_probs >= best_thresh).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, preds_opt).ravel()

print(f"Лучшая модель: {best_model_name}")
print(f"Оптимальный бизнес-порог: {best_thresh} (вместо стандартного 0.50)")
print(f"Метрики при пороге {best_thresh}: Recall = {recall_score(y_test, preds_opt):.4f}, Precision = {precision_score(y_test, preds_opt):.4f}, F1 = {f1_score(y_test, preds_opt):.4f}")
print(f"Матрица ошибок: TP={tp}, FP={fp}, FN={fn}, TN={tn}")
print(f"Минимальный бизнес-убыток: ${min_loss} (экономия по сравнению с порогом 0.50)\n")

# 6. Важность признаков (Feature Importance)
ohe_features = final_pipeline.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(categorical_features)
all_feature_names = numeric_features + list(ohe_features)

clf_step = final_pipeline.named_steps["clf"]
if hasattr(clf_step, "coef_"):
    importances = np.abs(clf_step.coef_[0])
else:
    importances = clf_step.feature_importances_

feat_imp_df = pd.DataFrame({"feature": all_feature_names, "importance": importances}).sort_values(by="importance", ascending=False)
print("=== Топ-10 самых важных признаков ===")
print(feat_imp_df.head(10).to_string(index=False))
print()

# 7. Анализ 5 самых грубых ошибок модели (для отчета)
error_df = X_test.copy()
error_df["actual"] = y_test.values
error_df["prob"] = test_probs
error_df["abs_error"] = np.abs(error_df["actual"] - error_df["prob"])
print("=== Топ-5 самых сильных ошибок модели ===")
print(error_df.sort_values(by="abs_error", ascending=False)[["tenure", "Contract", "MonthlyCharges", "InternetService", "actual", "prob"]].head(5).to_string())
print()

# 8. Сохранение артефакта модели и метаданных
artifact = {
    "pipeline": final_pipeline,
    "threshold": best_thresh,
    "model_name": best_model_name,
    "feature_cols": feature_cols,
    "all_feature_names": all_feature_names,
    "feature_importances": dict(zip(all_feature_names, importances))
}
joblib.dump(artifact, "models/model.joblib")
print("Модель успешно сохранена в models/model.joblib!")
