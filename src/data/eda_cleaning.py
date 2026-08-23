"""
Stage 1: Exploratory Data Analysis & Data Cleaning
Corporate Bankruptcy Prediction Project

Dataset: Taiwan Economic Journal Bankruptcy Dataset (1999-2009)
Source: UCI ML Repository (via GitHub mirror)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os

# Paths resolved relative to the project root (works regardless of where
# the repo is cloned or which directory the script is run from)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_PATH = os.path.join(ROOT, "data", "raw", "taiwan_bankruptcy.csv")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
FIG_DIR = os.path.join(ROOT, "reports", "figures")

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

# ---------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------
df = pd.read_csv(RAW_PATH)
df.columns = [c.strip() for c in df.columns]  # strip leading spaces in column names
target_col = "Bankrupt?"

report = {}
report["shape"] = df.shape
report["n_features"] = df.shape[1] - 1

# ---------------------------------------------------------
# 2. Class balance
# ---------------------------------------------------------
class_counts = df[target_col].value_counts()
class_pct = df[target_col].value_counts(normalize=True) * 100
report["class_counts"] = class_counts.to_dict()
report["class_pct"] = class_pct.round(3).to_dict()

plt.figure(figsize=(5, 4))
ax = sns.countplot(x=target_col, data=df, hue=target_col, palette=["#2E86AB", "#E63946"], legend=False)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Non-Bankrupt (0)", "Bankrupt (1)"])
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom", fontsize=10)
plt.title("Class Distribution — Severe Imbalance")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/01_class_distribution.png")
plt.close()

# ---------------------------------------------------------
# 3. Missing values & duplicate check
# ---------------------------------------------------------
report["missing_values_total"] = int(df.isnull().sum().sum())
report["duplicate_rows"] = int(df.duplicated().sum())

# ---------------------------------------------------------
# 4. Constant / near-constant / redundant columns
# (Common issue in this dataset: some columns have ~0 variance)
# ---------------------------------------------------------
numeric_df = df.drop(columns=[target_col])
variances = numeric_df.var()
near_constant_cols = variances[variances < 1e-8].index.tolist()
report["near_constant_columns"] = near_constant_cols

# ---------------------------------------------------------
# 5. Outlier scan (using IQR method) — financial ratios are outlier-heavy
# ---------------------------------------------------------
outlier_summary = {}
for col in numeric_df.columns:
    q1, q3 = numeric_df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 3 * iqr, q3 + 3 * iqr
    n_outliers = ((numeric_df[col] < lower) | (numeric_df[col] > upper)).sum()
    outlier_summary[col] = int(n_outliers)

outlier_series = pd.Series(outlier_summary).sort_values(ascending=False)
report["top_10_outlier_columns"] = outlier_series.head(10).to_dict()
report["total_columns_with_outliers"] = int((outlier_series > 0).sum())

plt.figure(figsize=(8, 5))
outlier_series.head(15).plot(kind="barh", color="#E76F51")
plt.gca().invert_yaxis()
plt.title("Top 15 Features by Extreme-Value (3xIQR) Outlier Count")
plt.xlabel("Number of outlier rows")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/02_outlier_columns.png")
plt.close()

# ---------------------------------------------------------
# 6. Correlation with target (top drivers) — sanity check vs finance theory
# ---------------------------------------------------------
corr_with_target = df.corr(numeric_only=True)[target_col].drop(target_col).sort_values()
top_neg = corr_with_target.head(10)
top_pos = corr_with_target.tail(10)
top_corr = pd.concat([top_neg, top_pos])
report["top_negative_corr_with_bankruptcy"] = top_neg.round(4).to_dict()
report["top_positive_corr_with_bankruptcy"] = top_pos.round(4).to_dict()

plt.figure(figsize=(9, 7))
colors = ["#E63946" if v > 0 else "#2E86AB" for v in top_corr.values]
plt.barh(top_corr.index, top_corr.values, color=colors)
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Features Most Correlated with Bankruptcy\n(Top 10 positive + Top 10 negative)")
plt.xlabel("Correlation with Bankrupt?")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/03_top_correlations.png")
plt.close()

# ---------------------------------------------------------
# 7. Multicollinearity check (heatmap of a sample of high-signal features)
# ---------------------------------------------------------
top_feature_names = corr_with_target.abs().sort_values(ascending=False).head(15).index.tolist()
plt.figure(figsize=(10, 8))
sns.heatmap(df[top_feature_names].corr(), cmap="coolwarm", center=0, annot=False)
plt.title("Correlation Heatmap — Top 15 Features Most Related to Bankruptcy")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/04_multicollinearity_heatmap.png")
plt.close()

# ---------------------------------------------------------
# 8. Distribution comparison: bankrupt vs non-bankrupt for top features
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
top6 = corr_with_target.abs().sort_values(ascending=False).head(6).index.tolist()
for ax, col in zip(axes.flatten(), top6):
    sns.kdeplot(data=df, x=col, hue=target_col, fill=True, common_norm=False,
                palette=["#2E86AB", "#E63946"], ax=ax, legend=False)
    ax.set_title(col[:40], fontsize=9)
plt.suptitle("Distribution of Top 6 Discriminative Features by Class", y=1.02)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/05_top_feature_distributions.png", bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# 9. Cleaning decisions applied
# ---------------------------------------------------------
df_clean = df.copy()

# Drop near-constant columns (they add noise, no predictive value)
if near_constant_cols:
    df_clean = df_clean.drop(columns=near_constant_cols)

# Drop exact duplicate rows if any
df_clean = df_clean.drop_duplicates()

# Winsorize extreme outliers at 1st/99th percentile (cap, don't delete —
# preserves sample size which matters given how few bankrupt cases exist)
numeric_cols_clean = df_clean.drop(columns=[target_col]).columns
for col in numeric_cols_clean:
    lower = df_clean[col].quantile(0.01)
    upper = df_clean[col].quantile(0.99)
    df_clean[col] = df_clean[col].clip(lower, upper)

report["shape_after_cleaning"] = df_clean.shape
report["columns_dropped"] = near_constant_cols

# Save cleaned dataset
df_clean.to_csv(f"{PROCESSED_DIR}/taiwan_bankruptcy_clean.csv", index=False)

# ---------------------------------------------------------
# 10. Save EDA report as JSON for reference
# ---------------------------------------------------------
with open(f"{PROCESSED_DIR}/eda_report.json", "w") as f:
    json.dump(report, f, indent=2, default=str)

print(json.dumps(report, indent=2, default=str))
