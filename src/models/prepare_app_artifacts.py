"""
Precompute lightweight artifacts the Streamlit app needs at runtime:
- median feature vector (used as the 'background' company)
- percentile ranges for the top-20 SHAP features (used as slider bounds)
- a small sample of real test-set companies (for the "load example" dropdown)
"""
import pandas as pd
import numpy as np
import json
import joblib

import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
MODELS_DIR = os.path.join(ROOT, "models")
# App reads directly from data/processed — no separate copy needed
APP_DATA_DIR = PROCESSED_DIR

X_train = pd.read_csv(f"{PROCESSED_DIR}/X_train.csv")
X_test = pd.read_csv(f"{PROCESSED_DIR}/X_test.csv")
y_test = pd.read_csv(f"{PROCESSED_DIR}/y_test.csv").values.ravel()

importance_df = pd.read_csv(f"{PROCESSED_DIR}/shap_feature_importance.csv")
top_features = importance_df.head(15)["feature"].tolist()

model = joblib.load(f"{MODELS_DIR}/lightgbm.pkl")
proba_test = model.predict_proba(X_test)[:, 1]

# 1. Median vector (background/default company = "typical" firm)
median_vector = X_train.median().to_dict()
with open(f"{APP_DATA_DIR}/median_vector.json", "w") as f:
    json.dump(median_vector, f)

# 2. Slider bounds for top features (1st-99th percentile of TRAIN data)
slider_bounds = {}
for feat in top_features:
    p1, p50, p99 = X_train[feat].quantile([0.01, 0.5, 0.99])
    slider_bounds[feat] = {"min": float(p1), "default": float(p50), "max": float(p99)}
with open(f"{APP_DATA_DIR}/slider_bounds.json", "w") as f:
    json.dump(slider_bounds, f, indent=2)

with open(f"{APP_DATA_DIR}/top_features.json", "w") as f:
    json.dump(top_features, f)

# 3. Sample companies for "load a real example" dropdown
# Pick a spread: a few high-confidence bankrupt, a few high-confidence safe,
# and a couple of "borderline" ones for a richer demo
df_demo = X_test.copy()
df_demo["true_label"] = y_test
df_demo["predicted_proba"] = proba_test

bankrupt_high = df_demo[df_demo["true_label"] == 1].nlargest(4, "predicted_proba")
safe_high = df_demo[df_demo["true_label"] == 0].nsmallest(4, "predicted_proba")
borderline = df_demo.iloc[(df_demo["predicted_proba"] - 0.5).abs().argsort()[:4]]

sample_companies = pd.concat([bankrupt_high, safe_high, borderline]).drop_duplicates()
sample_companies = sample_companies.reset_index().rename(columns={"index": "original_row_id"})
sample_companies.to_csv(f"{APP_DATA_DIR}/sample_companies.csv", index=False)

print("Top features for sliders:", top_features)
print(f"\nSaved {len(sample_companies)} sample companies for dashboard demo")
print(sample_companies[["original_row_id", "true_label", "predicted_proba"]])
