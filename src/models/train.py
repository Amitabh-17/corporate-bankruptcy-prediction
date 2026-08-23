"""
Stage 3: Imbalance Handling + Model Training + Comparison

Compares:
  - Classical baseline: Logistic Regression on 5 Altman-inspired ratios only
  - Logistic Regression (all 94 features, class-weighted)
  - Random Forest
  - XGBoost
  - LightGBM
  - MLP (simple neural net)
across imbalance-handling strategies: class-weighting, SMOTE, ADASYN, RandomUnderSampler
Selection metric: PR-AUC (appropriate for ~3% positive class), also reports
ROC-AUC, F1, Recall, Precision, MCC.
"""
import pandas as pd
import numpy as np
import json
import joblib
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    average_precision_score, roc_auc_score, f1_score,
    recall_score, precision_score, matthews_corrcoef,
    confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import lightgbm as lgb

import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
MODELS_DIR = os.path.join(ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

X_train = pd.read_csv(f"{PROCESSED_DIR}/X_train.csv")
X_test = pd.read_csv(f"{PROCESSED_DIR}/X_test.csv")
y_train = pd.read_csv(f"{PROCESSED_DIR}/y_train.csv").values.ravel()
y_test = pd.read_csv(f"{PROCESSED_DIR}/y_test.csv").values.ravel()

with open(f"{PROCESSED_DIR}/altman_5_features.json") as f:
    ALTMAN_5 = json.load(f)

feature_names = X_train.columns.tolist()

# Scale (needed for LR / MLP; tree models are scale-invariant but harmless)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, f"{MODELS_DIR}/scaler.pkl")

def evaluate(y_true, y_pred, y_proba):
    return {
        "pr_auc": round(average_precision_score(y_true, y_proba), 4),
        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
        "f1": round(f1_score(y_true, y_pred), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred), 4),
        "mcc": round(matthews_corrcoef(y_true, y_pred), 4),
    }

results = {}

# -------------------------------------------------------------
# 0. CLASSICAL BASELINE: Logistic Regression on 5 Altman ratios only
# -------------------------------------------------------------
X_train_altman = X_train[ALTMAN_5].values
X_test_altman = X_test[ALTMAN_5].values
scaler_altman = StandardScaler()
X_train_altman_s = scaler_altman.fit_transform(X_train_altman)
X_test_altman_s = scaler_altman.transform(X_test_altman)

altman_clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
altman_clf.fit(X_train_altman_s, y_train)
proba = altman_clf.predict_proba(X_test_altman_s)[:, 1]
pred = altman_clf.predict(X_test_altman_s)
results["Altman_5_LogReg (classical baseline)"] = evaluate(y_test, pred, proba)

# -------------------------------------------------------------
# 1. Logistic Regression (all features, class-weighted) - full ML baseline
# -------------------------------------------------------------
lr = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)
lr.fit(X_train_scaled, y_train)
proba = lr.predict_proba(X_test_scaled)[:, 1]
pred = lr.predict(X_test_scaled)
results["Logistic Regression (all features, class-weighted)"] = evaluate(y_test, pred, proba)
joblib.dump(lr, f"{MODELS_DIR}/logreg.pkl")

# -------------------------------------------------------------
# 2. Random Forest (class-weighted, no resampling)
# -------------------------------------------------------------
rf = RandomForestClassifier(
    n_estimators=400, max_depth=None, class_weight="balanced_subsample",
    random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)  # tree models don't need scaling
proba = rf.predict_proba(X_test)[:, 1]
pred = rf.predict(X_test)
results["Random Forest (class-weighted)"] = evaluate(y_test, pred, proba)

# -------------------------------------------------------------
# 3. XGBoost (scale_pos_weight for imbalance)
# -------------------------------------------------------------
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb_clf = xgb.XGBClassifier(
    n_estimators=400, max_depth=5, learning_rate=0.05,
    scale_pos_weight=scale_pos_weight, eval_metric="aucpr",
    random_state=42, n_jobs=-1
)
xgb_clf.fit(X_train, y_train)
proba = xgb_clf.predict_proba(X_test)[:, 1]
pred = xgb_clf.predict(X_test)
results["XGBoost (scale_pos_weight)"] = evaluate(y_test, pred, proba)

# -------------------------------------------------------------
# 4. LightGBM (class-weighted)
# -------------------------------------------------------------
lgb_clf = lgb.LGBMClassifier(
    n_estimators=400, max_depth=-1, learning_rate=0.05,
    class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1
)
lgb_clf.fit(X_train, y_train)
proba = lgb_clf.predict_proba(X_test)[:, 1]
pred = lgb_clf.predict(X_test)
results["LightGBM (class-weighted)"] = evaluate(y_test, pred, proba)

# -------------------------------------------------------------
# 5. XGBoost + SMOTE  (oversampling comparison, best tree model + resampling)
# -------------------------------------------------------------
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
xgb_smote = xgb.XGBClassifier(
    n_estimators=400, max_depth=5, learning_rate=0.05,
    eval_metric="aucpr", random_state=42, n_jobs=-1
)
xgb_smote.fit(X_train_sm, y_train_sm)
proba = xgb_smote.predict_proba(X_test)[:, 1]
pred = xgb_smote.predict(X_test)
results["XGBoost + SMOTE"] = evaluate(y_test, pred, proba)

# -------------------------------------------------------------
# 6. XGBoost + ADASYN
# -------------------------------------------------------------
adasyn = ADASYN(random_state=42)
X_train_ada, y_train_ada = adasyn.fit_resample(X_train, y_train)
xgb_ada = xgb.XGBClassifier(
    n_estimators=400, max_depth=5, learning_rate=0.05,
    eval_metric="aucpr", random_state=42, n_jobs=-1
)
xgb_ada.fit(X_train_ada, y_train_ada)
proba = xgb_ada.predict_proba(X_test)[:, 1]
pred = xgb_ada.predict(X_test)
results["XGBoost + ADASYN"] = evaluate(y_test, pred, proba)

# -------------------------------------------------------------
# 7. XGBoost + RandomUnderSampler (for comparison completeness)
# -------------------------------------------------------------
rus = RandomUnderSampler(random_state=42)
X_train_rus, y_train_rus = rus.fit_resample(X_train, y_train)
xgb_rus = xgb.XGBClassifier(
    n_estimators=400, max_depth=5, learning_rate=0.05,
    eval_metric="aucpr", random_state=42, n_jobs=-1
)
xgb_rus.fit(X_train_rus, y_train_rus)
proba = xgb_rus.predict_proba(X_test)[:, 1]
pred = xgb_rus.predict(X_test)
results["XGBoost + RandomUnderSampler"] = evaluate(y_test, pred, proba)

# -------------------------------------------------------------
# 8. Simple MLP (Neural Network) on SMOTE-balanced data
# -------------------------------------------------------------
X_train_sm_scaled = scaler.transform(X_train_sm)
mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32), max_iter=500, random_state=42,
    early_stopping=True
)
mlp.fit(X_train_sm_scaled, y_train_sm)
proba = mlp.predict_proba(X_test_scaled)[:, 1]
pred = mlp.predict(X_test_scaled)
results["MLP Neural Net (+ SMOTE)"] = evaluate(y_test, pred, proba)

# -------------------------------------------------------------
# Rank models by PR-AUC (the correct metric for ~3% positive class)
# -------------------------------------------------------------
results_df = pd.DataFrame(results).T.sort_values("pr_auc", ascending=False)
print(results_df)

results_df.to_csv(f"{PROCESSED_DIR}/model_comparison_results.csv")

best_model_name = results_df.index[0]
print(f"\nBest model by PR-AUC: {best_model_name}")

# -------------------------------------------------------------
# Chart: PR-AUC comparison across all models (classical baseline highlighted)
# -------------------------------------------------------------
FIG_DIR = os.path.join(ROOT, "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
plot_df = results_df.sort_values("pr_auc")
colors = ["#E63946" if "Altman" in i else "#2E86AB" for i in plot_df.index]
plt.figure(figsize=(9, 6))
plt.barh(plot_df.index, plot_df["pr_auc"], color=colors)
plt.xlabel("PR-AUC (Precision-Recall Area Under Curve)")
plt.title("Model Comparison — PR-AUC (best metric for ~3% positive class)\n"
          "Red = classical finance baseline, Blue = ML models")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/06_model_comparison_prauc.png")
plt.close()

# Save all trained models needed for the app / SHAP stage
joblib.dump(rf, f"{MODELS_DIR}/random_forest.pkl")
joblib.dump(xgb_clf, f"{MODELS_DIR}/xgboost_baseline.pkl")
joblib.dump(lgb_clf, f"{MODELS_DIR}/lightgbm.pkl")
joblib.dump(xgb_smote, f"{MODELS_DIR}/xgboost_smote.pkl")
joblib.dump(xgb_ada, f"{MODELS_DIR}/xgboost_adasyn.pkl")
joblib.dump(xgb_rus, f"{MODELS_DIR}/xgboost_rus.pkl")
joblib.dump(mlp, f"{MODELS_DIR}/mlp_smote.pkl")
joblib.dump(altman_clf, f"{MODELS_DIR}/altman5_logreg.pkl")
joblib.dump(scaler_altman, f"{MODELS_DIR}/scaler_altman5.pkl")

with open(f"{MODELS_DIR}/feature_names.json", "w") as f:
    json.dump(feature_names, f)

with open(f"{PROCESSED_DIR}/best_model_name.json", "w") as f:
    json.dump({"best_model": best_model_name}, f)

print("\nAll models saved to /models")
