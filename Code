
# ============================================================
# PROJETO: DETECÇÃO DE FRAUDES EM CARTÕES DE CRÉDITO
# ============================================================


# 1. INSTALAÇÃO E IMPORTAÇÃO DAS BIBLIOTECAS

!pip install xgboost shap imbalanced-learn -q

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from xgboost import XGBClassifier

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler


# ============================================================
# 2. CARREGAMENTO E EXPLORAÇÃO DOS DADOS
# ============================================================

url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"

df = pd.read_csv(url)

# Visualizar as primeiras linhas
display(df.head())

# Verificar informações da base
df.info()

# Verificar valores ausentes
print("Valores ausentes:", df.isnull().sum().sum())

# Verificar a proporção das classes
print("\nProporção das classes:")
print(df["Class"].value_counts(normalize=True))

# Verificar a quantidade de transações por classe
print("\nQuantidade de transações:")
print(df["Class"].value_counts())


# ============================================================
# 3. PREPARAÇÃO DOS DADOS
# ============================================================

# Feature Engineering: transformar o valor das transações
df["Amount_log"] = np.log1p(df["Amount"])

# Remover a coluna original Amount
df = df.drop("Amount", axis=1)

# Separar variáveis preditoras e variável alvo
X = df.drop("Class", axis=1)
y = df["Class"]

# Dividir os dados em treino, validação e teste
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    stratify=y_temp,
    random_state=42
)

print("\nDimensões dos conjuntos:")
print("Treino:", X_train.shape)
print("Validação:", X_val.shape)
print("Teste:", X_test.shape)


# ============================================================
# 4. REGRESSÃO LOGÍSTICA (BASELINE)
# ============================================================

model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

# Treinar o modelo
model.fit(X_train, y_train)

# Fazer previsões na validação
y_pred_lr = model.predict(X_val)

print("\nREGRESSÃO LOGÍSTICA")
print(classification_report(y_val, y_pred_lr))


# ============================================================
# 5. RANDOM FOREST
# ============================================================

rf = RandomForestClassifier(
    n_estimators=50,
    max_depth=10,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_val)

print("\nRANDOM FOREST")
print(classification_report(y_val, y_pred_rf))


# ============================================================
# 6. XGBOOST
# ============================================================

# Calcular o peso da classe minoritária
fraudes = (y_train == 1).sum()
nao_fraudes = (y_train == 0).sum()

peso_fraude = nao_fraudes / fraudes

print("\nPeso da classe fraude:", peso_fraude)

xgb = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    scale_pos_weight=peso_fraude,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

xgb.fit(X_train, y_train)

y_pred_xgb = xgb.predict(X_val)

print("\nXGBOOST")
print(classification_report(y_val, y_pred_xgb))


# ============================================================
# 7. COMPARAÇÃO DOS MODELOS
# ============================================================

resultados = []

modelos = {
    "Regressão Logística": model,
    "Random Forest": rf,
    "XGBoost": xgb
}

for nome, modelo in modelos.items():

    previsoes = modelo.predict(X_val)

    resultados.append({
        "Modelo": nome,
        "Precision": precision_score(y_val, previsoes),
        "Recall": recall_score(y_val, previsoes),
        "F1-Score": f1_score(y_val, previsoes)
    })

df_resultados = pd.DataFrame(resultados)

print("\nCOMPARAÇÃO DOS MODELOS")
display(df_resultados.sort_values("Recall", ascending=False))


# ============================================================
# 8. CURVA ROC E PRECISION-RECALL
# ============================================================

# Utilizar as probabilidades do XGBoost
y_probs_xgb = xgb.predict_proba(X_val)[:, 1]

# Curva ROC
fpr, tpr, _ = roc_curve(y_val, y_probs_xgb)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label="XGBoost")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.title("Curva ROC")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

print("AUC:", roc_auc_score(y_val, y_probs_xgb))


# Curva Precision-Recall
precision, recall, _ = precision_recall_curve(y_val, y_probs_xgb)

plt.figure(figsize=(7, 5))
plt.plot(recall, precision)

plt.title("Curva Precision-Recall")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.show()


# ============================================================
# 9. BALANCEAMENTO DOS DADOS
# ============================================================

# UNDERSAMPLING

under_pipeline = ImbPipeline([
    ("sampler", RandomUnderSampler(random_state=42)),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

under_pipeline.fit(X_train, y_train)

y_pred_under = under_pipeline.predict(X_val)

print("\nUNDERSAMPLING")
print(classification_report(y_val, y_pred_under))


# OVERSAMPLING COM SMOTE

smote_pipeline = ImbPipeline([
    ("scaler", StandardScaler()),
    ("sampler", SMOTE(random_state=42)),
    ("model", LogisticRegression(max_iter=1000))
])

smote_pipeline.fit(X_train, y_train)

y_pred_smote = smote_pipeline.predict(X_val)

print("\nOVERSAMPLING - SMOTE")
print(classification_report(y_val, y_pred_smote))


# Comparar as estratégias de balanceamento
resultados_balanceamento = []

for nome, previsoes in {
    "Undersampling": y_pred_under,
    "SMOTE": y_pred_smote
}.items():

    resultados_balanceamento.append({
        "Estratégia": nome,
        "Precision": precision_score(y_val, previsoes),
        "Recall": recall_score(y_val, previsoes),
        "F1-Score": f1_score(y_val, previsoes)
    })

df_balanceamento = pd.DataFrame(resultados_balanceamento)

print("\nCOMPARAÇÃO DO BALANCEAMENTO")
display(df_balanceamento)


# ============================================================
# 10. AJUSTE DE HIPERPARÂMETROS - GRIDSEARCHCV
# ============================================================

param_grid = {
    "max_depth": [3, 5],
    "n_estimators": [50, 100],
    "learning_rate": [0.05, 0.1]
}

grid = GridSearchCV(
    XGBClassifier(
        scale_pos_weight=peso_fraude,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    ),
    param_grid,
    scoring="recall",
    cv=3,
    n_jobs=-1
)

grid.fit(X_train, y_train)

print("\nGRIDSEARCHCV")
print("Melhor Recall na validação cruzada:", grid.best_score_)
print("Melhores parâmetros:", grid.best_params_)


# ============================================================
# 11. AJUSTE DO LIMIAR DE DECISÃO
# ============================================================

# Utilizar o melhor modelo encontrado pelo GridSearchCV
y_probs_val = grid.best_estimator_.predict_proba(X_val)[:, 1]

# Testar limiar de 0.3
threshold = 0.3

y_pred_threshold = (y_probs_val >= threshold).astype(int)

print("\nRESULTADO COM LIMIAR DE 0.3")
print(classification_report(y_val, y_pred_threshold))


# ============================================================
# 12. TREINAMENTO FINAL E AVALIAÇÃO NO TESTE
# ============================================================

# Juntar treino e validação para o treinamento final
X_train_final = pd.concat([X_train, X_val])
y_train_final = pd.concat([y_train, y_val])

# Treinar o melhor modelo com todos os dados de desenvolvimento
best_xgb = XGBClassifier(
    **grid.best_params_,
    scale_pos_weight=peso_fraude,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

best_xgb.fit(X_train_final, y_train_final)

# Fazer previsões no teste
y_probs_final = best_xgb.predict_proba(X_test)[:, 1]

y_pred_final = (y_probs_final >= threshold).astype(int)

print("\nRESULTADO FINAL - XGBOOST OTIMIZADO")
print(classification_report(y_test, y_pred_final))

print("AUC:", roc_auc_score(y_test, y_probs_final))


# ============================================================
# 13. MATRIZ DE CONFUSÃO
# ============================================================

cm = confusion_matrix(y_test, y_pred_final)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Fraude"]
)

disp.plot(cmap="Blues")
plt.title("Matriz de Confusão - XGBoost Otimizado")
plt.show()


# ============================================================
# 14. CURVAS ROC E PRECISION-RECALL DO MODELO FINAL
# ============================================================

fpr, tpr, _ = roc_curve(y_test, y_probs_final)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label="XGBoost Otimizado")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.title("Curva ROC - Modelo Final")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()


precision_final, recall_final, _ = precision_recall_curve(
    y_test,
    y_probs_final
)

plt.figure(figsize=(7, 5))
plt.plot(recall_final, precision_final)

plt.title("Curva Precision-Recall - Modelo Final")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.show()


# ============================================================
# 15. IMPORTÂNCIA DAS VARIÁVEIS
# ============================================================

importancias = best_xgb.feature_importances_

df_importancias = pd.DataFrame({
    "Variavel": X_train_final.columns,
    "Importancia": importancias
})

df_importancias = df_importancias.sort_values(
    "Importancia",
    ascending=False
)

plt.figure(figsize=(10, 6))

plt.barh(
    df_importancias["Variavel"].head(15),
    df_importancias["Importancia"].head(15)
)

plt.gca().invert_yaxis()

plt.title("15 Variáveis Mais Importantes")
plt.xlabel("Importância")
plt.show()


# ============================================================
# 16. EXPLICABILIDADE - SHAP
# ============================================================

explainer = shap.TreeExplainer(best_xgb)

# Selecionar uma amostra de transações
X_sample = X_test.sample(100, random_state=42)

shap_values = explainer(X_sample)

# Importância global
shap.plots.bar(shap_values)

# Resumo das influências
shap.plots.beeswarm(shap_values)

# Explicação individual de uma transação
shap.plots.waterfall(shap_values[0])


# ============================================================
# 17. RESULTADO FINAL
# ============================================================

resultado_final = pd.DataFrame([{
    "Modelo": "XGBoost Otimizado",
    "Threshold": threshold,
    "Precision": precision_score(y_test, y_pred_final),
    "Recall": recall_score(y_test, y_pred_final),
    "F1-Score": f1_score(y_test, y_pred_final),
    "AUC": roc_auc_score(y_test, y_probs_final)
}])

print("\nRESULTADOS FINAIS")
display(resultado_final)
