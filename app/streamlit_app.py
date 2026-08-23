"""
Corporate Bankruptcy Prediction — Interactive Dashboard
Run locally with:  streamlit run streamlit_app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import json
import joblib
import shap
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
import os

# -----------------------------------------------------------------
# Page config
# -----------------------------------------------------------------
st.set_page_config(
    page_title="Corporate Bankruptcy Prediction",
    page_icon="📉",
    layout="wide",
)

# app/ sits directly under the project root, so read straight from the
# single set of pipeline outputs (models/, data/processed/, reports/figures/)
# rather than keeping a duplicate copy inside app/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
DATA_DIR = os.path.join(ROOT, "data", "processed")
FIG_DIR = os.path.join(ROOT, "reports", "figures")

# -----------------------------------------------------------------
# Cached loaders
# -----------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(f"{MODELS_DIR}/lightgbm.pkl")

@st.cache_resource
def load_shap_explainer(_model):
    return shap.TreeExplainer(_model)

@st.cache_data
def load_json(path):
    with open(path) as f:
        return json.load(f)

@st.cache_data
def load_csv(path):
    return pd.read_csv(path)

model = load_model()
explainer = load_shap_explainer(model)

feature_names = load_json(f"{MODELS_DIR}/feature_names.json")
median_vector = load_json(f"{DATA_DIR}/median_vector.json")
slider_bounds = load_json(f"{DATA_DIR}/slider_bounds.json")
top_features = load_json(f"{DATA_DIR}/top_features.json")
sample_companies = load_csv(f"{DATA_DIR}/sample_companies.csv")
results_df = load_csv(f"{DATA_DIR}/model_comparison_results.csv").rename(columns={"Unnamed: 0": "Model"})
shap_importance_df = load_csv(f"{DATA_DIR}/shap_feature_importance.csv")
eda_report = load_json(f"{DATA_DIR}/eda_report.json")

# -----------------------------------------------------------------
# Sidebar navigation
# -----------------------------------------------------------------
st.sidebar.title("📉 Bankruptcy Predictor")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Overview", "🔍 Data Exploration", "🏆 Model Comparison",
     "🧠 Explainability (SHAP)", "🎯 Live Risk Predictor"]
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
**About this project**

End-to-end corporate bankruptcy prediction system built on the
Taiwan Economic Journal dataset (6,819 companies, 95 financial
ratios, 1999–2009).

- Severe class imbalance handled (SMOTE/ADASYN/class-weighting)
- Benchmarked against classical Altman Z-score baseline
- Best model: **LightGBM** (PR-AUC 0.534, ROC-AUC 0.959)
- Explained with SHAP

[GitHub Repo](github.com/Amitabh-17/corporate-bankruptcy-prediction) • Built by [Amitabh Bhandari]
    """
)

# ===================================================================
# PAGE 1: OVERVIEW
# ===================================================================
if page == "🏠 Overview":
    st.title("Corporate Bankruptcy Prediction")
    st.markdown(
        "An end-to-end machine learning system that predicts corporate "
        "bankruptcy risk from financial statement ratios, benchmarked "
        "against classical finance theory (Altman Z-score) and made "
        "interpretable with SHAP."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Companies", f"{eda_report['shape'][0]:,}")
    col2.metric("Financial Ratios", eda_report["n_features"])
    col3.metric("Bankrupt Cases", f"{eda_report['class_counts']['1']} (3.2%)")
    col4.metric("Best Model PR-AUC", f"{results_df['pr_auc'].max():.3f}")

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("The Core Challenge: Severe Class Imbalance")
        st.image(f"{FIG_DIR}/01_class_distribution.png", use_container_width=True)
        st.caption(
            "Only 3.2% of companies in the dataset went bankrupt — standard "
            "accuracy is meaningless here (predicting 'never bankrupt' gets "
            "96.8% accuracy). PR-AUC, F1, and MCC are used instead."
        )
    with c2:
        st.subheader("Does ML Beat 1968 Finance Theory?")
        st.image(f"{FIG_DIR}/06_model_comparison_prauc.png", use_container_width=True)
        st.caption(
            "LightGBM improves PR-AUC by ~54% over a Logistic Regression "
            "restricted to the 5 classical Altman ratios — full-feature ML "
            "captures distress signal that the 1968 formula misses."
        )

    st.markdown("---")
    st.subheader("Project Pipeline")
    st.markdown(
        """
        1. **EDA & Cleaning** — outlier winsorization, near-constant column removal, correlation sanity-checks against finance theory
        2. **Feature Engineering** — Altman Z-score components isolated as a classical baseline
        3. **Imbalance Handling** — compared class-weighting, SMOTE, ADASYN, random undersampling across 5 model families
        4. **Modeling** — Logistic Regression, Random Forest, XGBoost, LightGBM, MLP
        5. **Explainability** — SHAP global + local explanations, cross-checked against Altman/Ohlson theory
        6. **Deployment** — this interactive dashboard
        """
    )

# ===================================================================
# PAGE 2: DATA EXPLORATION
# ===================================================================
elif page == "🔍 Data Exploration":
    st.title("Exploratory Data Analysis")

    tab1, tab2, tab3 = st.tabs(["Outliers", "Correlations", "Feature Distributions"])

    with tab1:
        st.subheader("Outlier Prevalence Across Financial Ratios")
        st.image(f"{FIG_DIR}/02_outlier_columns.png", use_container_width=True)
        st.markdown(
            f"- **{eda_report['total_columns_with_outliers']} of {eda_report['n_features']}** "
            "columns contain extreme-value outliers (3×IQR rule)\n"
            "- Handled via **winsorization at the 1st/99th percentile** "
            "(capped, not deleted — preserves every rare bankrupt case)"
        )

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Top Correlates of Bankruptcy")
            st.image(f"{FIG_DIR}/03_top_correlations.png", use_container_width=True)
        with c2:
            st.subheader("Multicollinearity Among Top Predictors")
            st.image(f"{FIG_DIR}/04_multicollinearity_heatmap.png", use_container_width=True)
        st.info(
            "💡 The strongest correlates — profitability (ROA, Net Income/Assets) "
            "and leverage (Debt Ratio, Borrowing Dependency) — are exactly the "
            "variables the 1968 Altman Z-score is built from. The data independently "
            "confirms 50-year-old financial distress theory."
        )

    with tab3:
        st.subheader("Distribution Shift: Bankrupt vs. Non-Bankrupt Companies")
        st.image(f"{FIG_DIR}/05_top_feature_distributions.png", use_container_width=True)

# ===================================================================
# PAGE 3: MODEL COMPARISON
# ===================================================================
elif page == "🏆 Model Comparison":
    st.title("Model Comparison")
    st.markdown(
        "All models trained on an identical stratified 80/20 split. "
        "**PR-AUC** is the primary metric (appropriate for ~3% positive class); "
        "ROC-AUC looks artificially high for all models due to the imbalance."
    )

    display_df = results_df.set_index(results_df.columns[0]).sort_values("pr_auc", ascending=False)
    st.dataframe(
        display_df.style.background_gradient(subset=["pr_auc"], cmap="Blues")
        .format("{:.4f}"),
        use_container_width=True
    )

    fig = px.bar(
        display_df.reset_index(), x="pr_auc", y=display_df.index.name or "index",
        orientation="h", color="pr_auc", color_continuous_scale="Blues",
        labels={"pr_auc": "PR-AUC", "index": "Model"},
        title="PR-AUC by Model (higher = better at catching bankruptcies without excess false alarms)"
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=450)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Key Takeaways")
    col1, col2 = st.columns(2)
    with col1:
        st.success(
            "**LightGBM (class-weighted)** wins on PR-AUC (0.534) and MCC (0.482) "
            "— best overall balance of precision and recall without any synthetic "
            "resampling, just class weighting."
        )
    with col2:
        st.warning(
            "**Random Undersampling** recalls well but destroys precision "
            "(0.18) — throwing away 97% of majority-class data hurts more than "
            "it helps here, a common pitfall worth knowing."
        )

# ===================================================================
# PAGE 4: EXPLAINABILITY
# ===================================================================
elif page == "🧠 Explainability (SHAP)":
    st.title("Model Explainability — SHAP")
    st.markdown(
        "Black-box tree ensembles are hard to trust in finance. SHAP "
        "decomposes each prediction into per-feature contributions, "
        "letting us verify the model has learned *real* financial signal, "
        "not spurious patterns."
    )

    tab1, tab2 = st.tabs(["Global Importance", "Local Example"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            st.image(f"{FIG_DIR}/07_shap_summary_beeswarm.png", use_container_width=True)
        with c2:
            st.image(f"{FIG_DIR}/08_shap_feature_importance_bar.png", use_container_width=True)
        st.info(
            "💡 Quick Ratio, Total Debt/Net Worth, Borrowing Dependency, and "
            "Retained Earnings/Total Assets dominate — liquidity and leverage "
            "ratios, precisely the categories Altman (1968) and Ohlson (1980) "
            "identified decades before gradient boosting existed."
        )

    with tab2:
        st.image(f"{FIG_DIR}/09_shap_local_bankrupt_example.png", use_container_width=True)
        st.caption(
            "A single correctly-flagged bankrupt company: red bars push the "
            "prediction toward 'bankrupt', blue bars push toward 'safe'. "
            "This is the same explanation style shown per-prediction in the "
            "Live Risk Predictor tab."
        )

# ===================================================================
# PAGE 5: LIVE PREDICTOR
# ===================================================================
elif page == "🎯 Live Risk Predictor":
    st.title("Live Bankruptcy Risk Predictor")
    st.markdown(
        "Adjust the **15 most influential financial ratios** (identified via SHAP) "
        "below. All other ratios are held at the dataset median. Load a real "
        "company from the test set to see the model in action, or build your own "
        "hypothetical scenario."
    )

    # --- Load example selector ---
    st.subheader("1. Load a real example (optional)")
    label_map = {
        i: f"Row {row.original_row_id} — {'🔴 Bankrupt' if row.true_label==1 else '🟢 Non-Bankrupt'} "
           f"(model score: {row.predicted_proba:.3f})"
        for i, row in sample_companies.iterrows()
    }
    choice = st.selectbox(
        "Sample companies from held-out test set:",
        options=[None] + list(label_map.keys()),
        format_func=lambda x: "— Manual input (no example loaded) —" if x is None else label_map[x]
    )

    if choice is not None:
        loaded_row = sample_companies.iloc[choice]
        st.caption(f"Loaded true label: {'Bankrupt' if loaded_row.true_label==1 else 'Non-Bankrupt'} "
                    f"| Original model score on full 94-feature vector: {loaded_row.predicted_proba:.4f}")

    st.subheader("2. Adjust key financial ratios")
    input_vector = dict(median_vector)  # start from typical company
    cols = st.columns(3)
    user_values = {}
    for i, feat in enumerate(top_features):
        bounds = slider_bounds[feat]
        default_val = float(loaded_row[feat]) if choice is not None else bounds["default"]
        default_val = min(max(default_val, bounds["min"]), bounds["max"])
        with cols[i % 3]:
            user_values[feat] = st.slider(
                feat, min_value=round(bounds["min"], 5), max_value=round(bounds["max"], 5),
                value=round(default_val, 5), format="%.5f", key=f"slider_{feat}"
            )
    input_vector.update(user_values)

    # --- Predict ---
    st.subheader("3. Prediction")
    X_input = pd.DataFrame([input_vector])[feature_names]
    proba = model.predict_proba(X_input)[0, 1]
    pred_label = "🔴 HIGH BANKRUPTCY RISK" if proba > 0.5 else "🟢 LOW BANKRUPTCY RISK"

    c1, c2 = st.columns([1, 2])
    with c1:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=proba * 100,
            title={"text": "Bankruptcy Risk Score (%)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#E63946" if proba > 0.5 else "#2E86AB"},
                "steps": [
                    {"range": [0, 30], "color": "#d4edda"},
                    {"range": [30, 70], "color": "#fff3cd"},
                    {"range": [70, 100], "color": "#f8d7da"},
                ],
                "threshold": {"line": {"color": "black", "width": 3}, "value": 50},
            }
        ))
        fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(f"### {pred_label}")

    with c2:
        st.markdown("**Why this prediction? (SHAP local explanation)**")
        shap_vals = explainer.shap_values(X_input)
        shap_vals_pos = shap_vals[1] if isinstance(shap_vals, list) else shap_vals
        contrib = pd.Series(shap_vals_pos[0], index=feature_names).sort_values(key=abs, ascending=False).head(10)
        contrib_df = contrib.reset_index()
        contrib_df.columns = ["Feature", "SHAP Contribution"]
        fig2 = px.bar(
            contrib_df.sort_values("SHAP Contribution"), x="SHAP Contribution", y="Feature",
            orientation="h", color="SHAP Contribution", color_continuous_scale="RdBu_r",
            title="Top 10 Features Pushing This Prediction"
        )
        fig2.update_layout(height=380)
        st.plotly_chart(fig2, use_container_width=True)

    st.caption(
        "⚠️ Educational/portfolio project using public historical data (Taiwan, 1999–2009). "
        "Not financial advice, not validated for real-world investment or credit decisions."
    )
