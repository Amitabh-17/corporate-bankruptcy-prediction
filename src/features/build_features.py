"""
Stage 2: Feature Engineering
- Constructs an Altman Z-score proxy from available ratios (classical finance baseline)
- Creates train/test split (stratified, since no per-row year exists in this dataset)
"""
import pandas as pd
import numpy as np
import json
import os
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
df = pd.read_csv(f"{PROCESSED_DIR}/taiwan_bankruptcy_clean.csv")
target_col = "Bankrupt?"

# -----------------------------------------------------------------
# Altman Z-score (1968) — CLASSICAL BASELINE, WITH AN IMPORTANT CAVEAT.
#
# The five ratios that make up the original Z-score are present in this
# dataset in spirit (Working Capital/TA, Retained Earnings/TA, EBIT/TA,
# Equity/Liabilities, Sales/TA) — but the data providers pre-normalized
# every column (values cluster ~0.3-0.66 instead of real-world ratios),
# so the literal 1968 thresholds (Z<1.81 = distress, Z>2.99 = safe) do
# NOT transfer to this rescaled data. Applying them naively would
# misclassify every company as "safe" (verified empirically below).
#
# Instead we build a fair classical-vs-ML comparison: fit a plain
# Logistic Regression using ONLY these 5 Altman-inspired ratios
# (no free parameters chosen by us, model just learns the 5 weights).
# This plays the role of "the best a 1968-style linear formula could
# do on this data" and is compared later against full ML models using
# all 95 features. This is the "ALTMAN_5" baseline used in modeling.py.
# -----------------------------------------------------------------
ALTMAN_5_FEATURES = [
    "Working Capital to Total Assets",
    "Retained Earnings to Total Assets",
    "ROA(C) before interest and depreciation before interest",
    "Equity to Liability",
    "Total Asset Turnover",
]

# Raw linear combination kept only for illustration/EDA (not used as a
# hard classifier since literature thresholds don't apply post-normalization)
X1 = df["Working Capital to Total Assets"]
X2 = df["Retained Earnings to Total Assets"]
X3 = df["ROA(C) before interest and depreciation before interest"]
X4 = df["Equity to Liability"]
X5 = df["Total Asset Turnover"]
df["Altman_Z_Score_raw"] = 1.2 * X1 + 1.4 * X2 + 3.3 * X3 + 0.6 * X4 + 1.0 * X5

# -----------------------------------------------------------------
# Train/test split — stratified because of severe class imbalance.
# (No year/time column exists per-row in this dataset, so a temporal
# split isn't possible here; stratified random split is the correct
# and standard approach used in the literature for this dataset.)
# -----------------------------------------------------------------
feature_cols = [c for c in df.columns if c not in [target_col, "Altman_Z_Score_raw"]]

X = df[feature_cols]
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train.to_csv(f"{PROCESSED_DIR}/X_train.csv", index=False)
X_test.to_csv(f"{PROCESSED_DIR}/X_test.csv", index=False)
y_train.to_csv(f"{PROCESSED_DIR}/y_train.csv", index=False)
y_test.to_csv(f"{PROCESSED_DIR}/y_test.csv", index=False)
df.to_csv(f"{PROCESSED_DIR}/taiwan_bankruptcy_features.csv", index=False)

with open(f"{PROCESSED_DIR}/altman_5_features.json", "w") as f:
    json.dump(ALTMAN_5_FEATURES, f)

# Empirical check: does the literal 1968 threshold misfire on this rescaled data?
naive_literal_flag = (df["Altman_Z_Score_raw"] < 1.81).sum()

summary = {
    "train_shape": X_train.shape,
    "test_shape": X_test.shape,
    "train_class_balance": y_train.value_counts(normalize=True).round(4).to_dict(),
    "test_class_balance": y_test.value_counts(normalize=True).round(4).to_dict(),
    "altman_zscore_raw_stats": df["Altman_Z_Score_raw"].describe().round(3).to_dict(),
    "note": "Features are pre-normalized by dataset provider; literal 1968 Altman "
            "thresholds do not apply (see comments in script). Using ALTMAN_5 "
            "logistic-regression baseline instead.",
    "literal_threshold_flagged_as_distress": int(naive_literal_flag),
}
with open(f"{PROCESSED_DIR}/feature_engineering_summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)

print(json.dumps(summary, indent=2, default=str))
