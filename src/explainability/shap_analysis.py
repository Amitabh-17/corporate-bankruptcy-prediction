"""
Stage 4: Model Explainability with SHAP
Explains the best-performing model (LightGBM) and ties feature importance
back to classical financial-distress theory (Altman/Ohlson variables).
"""
import pandas as pd
import numpy as np
import joblib
import json
import shap
import matplotlib.pyplot as plt

import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
MODELS_DIR = os.path.join(ROOT, "models")
FIG_DIR = os.path.join(ROOT, "reports", "figures")

X_train = pd.read_csv(f"{PROCESSED_DIR}/X_train.csv")
X_test = pd.read_csv(f"{PROCESSED_DIR}/X_test.csv")
y_test = pd.read_csv(f"{PROCESSED_DIR}/y_test.csv").values.ravel()

model = joblib.load(f"{MODELS_DIR}/lightgbm.pkl")

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# shap_values can be a list (per class) for some sklearn-wrapper versions
if isinstance(shap_values, list):
    shap_values_pos = shap_values[1]
else:
    shap_values_pos = shap_values

# ---------------------------------------------------------
# 1. Global summary plot (beeswarm)
# ---------------------------------------------------------
plt.figure()
shap.summary_plot(shap_values_pos, X_test, show=False, max_display=15)
plt.title("SHAP Summary — Top 15 Features Driving Bankruptcy Predictions (LightGBM)")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/07_shap_summary_beeswarm.png", bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# 2. Mean |SHAP value| bar chart (global importance)
# ---------------------------------------------------------
mean_abs_shap = np.abs(shap_values_pos).mean(axis=0)
importance_df = pd.DataFrame({
    "feature": X_test.columns,
    "mean_abs_shap": mean_abs_shap
}).sort_values("mean_abs_shap", ascending=False)

plt.figure(figsize=(9, 7))
top15 = importance_df.head(15)
plt.barh(top15["feature"][::-1], top15["mean_abs_shap"][::-1], color="#2E86AB")
plt.xlabel("Mean |SHAP value| (impact on predicted bankruptcy risk)")
plt.title("Global Feature Importance (SHAP) — Top 15")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/08_shap_feature_importance_bar.png")
plt.close()

importance_df.to_csv(f"{PROCESSED_DIR}/shap_feature_importance.csv", index=False)

# ---------------------------------------------------------
# 3. Local explanation examples — one correctly-flagged bankrupt company,
#    one correctly-flagged safe company (for the dashboard / report)
# ---------------------------------------------------------
proba = model.predict_proba(X_test)[:, 1]
pred = (proba > 0.5).astype(int)

bankrupt_idx = np.where((y_test == 1) & (pred == 1))[0]
safe_idx = np.where((y_test == 0) & (pred == 0))[0]

examples = {}
if len(bankrupt_idx) > 0:
    i = bankrupt_idx[0]
    examples["true_positive_example_row"] = int(i)
    examples["true_positive_proba"] = float(proba[i])

    plt.figure()
    shap.force_plot(
        explainer.expected_value if not isinstance(explainer.expected_value, list)
        else explainer.expected_value[1],
        shap_values_pos[i], X_test.iloc[i], matplotlib=True, show=False
    )
    plt.title("SHAP Local Explanation — Correctly Flagged Bankrupt Company")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/09_shap_local_bankrupt_example.png", bbox_inches="tight")
    plt.close()

if len(safe_idx) > 0:
    i = safe_idx[0]
    examples["true_negative_example_row"] = int(i)
    examples["true_negative_proba"] = float(proba[i])

# ---------------------------------------------------------
# 4. Cross-check: do top SHAP features match Altman/Ohlson theory?
# ---------------------------------------------------------
classical_terms = ["Retained Earnings", "Working Capital", "ROA", "Net worth",
                    "Debt ratio", "Liability", "Net Income", "Equity", "Borrowing"]
top15_names = importance_df.head(15)["feature"].tolist()
matches = [f for f in top15_names if any(term.lower() in f.lower() for term in classical_terms)]

summary = {
    "top_15_shap_features": top15_names,
    "n_matching_classical_theory": len(matches),
    "matching_features": matches,
    "examples": examples,
}
with open(f"{PROCESSED_DIR}/shap_summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)

print(json.dumps(summary, indent=2, default=str))
