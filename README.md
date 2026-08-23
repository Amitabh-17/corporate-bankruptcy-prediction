# Corporate Bankruptcy Prediction

An end-to-end machine learning system that predicts corporate bankruptcy risk from
financial statement ratios — built on real-world imbalanced data, benchmarked
against classical finance theory, made interpretable with SHAP, and deployed as
an interactive Streamlit dashboard.

**[Live Demo](https://corporate-bankruptcy-prediction.streamlit.app/)** • **[Dataset Source](https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction)**

---

## Problem

Given a company's financial ratios, predict whether it will go bankrupt.
Bankrupt companies are rare (~3% of firms), the classes are non-linearly
separable, and a wrong prediction has asymmetric real-world cost (missing a
bankruptcy is far worse than a false alarm) — this makes it a genuinely hard
and realistic classification problem, not a toy dataset.

**Research question this project answers:** *Do modern ML models meaningfully
outperform 50-year-old financial distress models (Altman Z-score, 1968), and
can that improvement be explained in terms finance practitioners already trust?*

## Dataset

- **Source:** Taiwan Economic Journal, 1999–2009 (via UCI ML Repository)
- **Size:** 6,819 companies × 95 financial ratios
- **Target:** `Bankrupt?` (binary) — only **220 companies (3.2%) went bankrupt**
- **Note:** Features are pre-normalized by the original data providers (values
  cluster in narrow ranges rather than raw accounting ratios). This is
  discovered and explicitly handled in this project — see [Key Finding #1](#key-findings) below.

## Pipeline

```
Raw Data → EDA & Cleaning → Feature Engineering → Imbalance Handling
→ Model Training (5 families × 4 imbalance strategies) → SHAP Explainability
→ Streamlit Dashboard
```

| Stage | What was done |
|---|---|
| **EDA & Cleaning** | Outlier detection (84/95 columns affected) → winsorized at 1st/99th percentile (capped, not deleted, to preserve rare bankrupt cases). Dropped 1 zero-variance column. Verified correlation structure against finance theory. |
| **Feature Engineering** | Isolated the 5 ratios behind the classical Altman (1968) Z-score as a fair "what could 1968 finance theory do on this data" baseline. |
| **Imbalance Handling** | Compared class-weighting, SMOTE, ADASYN, and random undersampling across model families. |
| **Modeling** | Logistic Regression, Random Forest, XGBoost, LightGBM, MLP — 9 total configurations. |
| **Explainability** | SHAP (TreeExplainer) — global feature importance + per-prediction local explanations. |
| **Deployment** | Multi-page Streamlit dashboard: EDA gallery, model leaderboard, SHAP explorer, live interactive risk predictor. |

## Key Findings

1. **The literal 1968 Altman Z-score thresholds don't apply to this data.**
   Because the dataset provider pre-normalized every ratio, applying the
   textbook Z<1.81 = "distress" cutoff flags **zero** companies as distressed
   (verified empirically, see `src/features/build_features.py`). Rather than
   hide this, the project builds a fair classical baseline instead: a plain
   Logistic Regression restricted to the 5 Altman-inspired ratios, with
   weights learned from data rather than hard-coded from 1968 thresholds.

2. **Modern ML beats the classical baseline by a wide margin.** LightGBM
   achieves **0.534 PR-AUC** vs **0.348 PR-AUC** for the Altman-5 baseline —
   a ~54% relative improvement — by exploiting the other 89 ratios the
   classical formula ignores.

3. **Class-weighting beat synthetic resampling here.** Plain class-weighted
   LightGBM outperformed every SMOTE/ADASYN variant on PR-AUC, and random
   undersampling was worst overall (high recall, precision collapsed to
   0.18) — a useful, literature-consistent finding about when resampling
   helps vs. hurts on already-large majority classes.

4. **SHAP-identified top drivers match 50-year-old finance theory.**
   Quick Ratio, Total Debt/Net Worth, Borrowing Dependency, and Retained
   Earnings/Total Assets dominate feature importance — precisely the
   liquidity/leverage/retained-earnings categories Altman (1968) and
   Ohlson (1980) identified by hand, independently rediscovered by a
   gradient-boosted tree.

## Results

| Model | PR-AUC | ROC-AUC | F1 | Recall | Precision | MCC |
|---|---|---|---|---|---|---|
| **LightGBM (class-weighted)** | **0.534** | 0.959 | 0.487 | 0.409 | 0.600 | 0.482 |
| Random Forest (class-weighted) | 0.516 | 0.951 | 0.321 | 0.205 | 0.750 | 0.383 |
| XGBoost + SMOTE | 0.514 | 0.953 | 0.516 | 0.545 | 0.490 | 0.500 |
| XGBoost + ADASYN | 0.512 | 0.952 | 0.532 | 0.568 | 0.500 | 0.516 |
| XGBoost (scale_pos_weight) | 0.509 | 0.953 | 0.500 | 0.477 | 0.525 | 0.485 |
| XGBoost + RandomUnderSampler | 0.453 | 0.949 | 0.296 | 0.864 | 0.178 | 0.356 |
| Logistic Regression (class-weighted) | 0.428 | 0.949 | 0.335 | 0.886 | 0.206 | 0.395 |
| MLP Neural Net (+SMOTE) | 0.348 | 0.939 | 0.447 | 0.477 | 0.420 | 0.428 |
| **Altman-5 LogReg (classical baseline)** | **0.348** | 0.930 | 0.289 | 0.909 | 0.172 | 0.358 |

*PR-AUC (Precision-Recall Area Under Curve) is the primary metric — appropriate
for ~3% positive class, where ROC-AUC is misleadingly high for all models.*

## Dashboard

The Streamlit app (`app/streamlit_app.py`) has 5 pages:
1. **Overview** — headline metrics and pipeline summary
2. **Data Exploration** — outlier, correlation, and distribution visuals
3. **Model Comparison** — full leaderboard with interactive sorting
4. **Explainability** — global SHAP importance + a worked local example
5. **Live Risk Predictor** — adjust the 15 most influential ratios via sliders
   (or load a real held-out company), get an instant risk score + SHAP-based
   explanation of *why*

## Project Structure

Single source of truth for every artifact — no duplicated folders. The
Streamlit app reads directly from `models/`, `data/processed/`, and
`reports/figures/` at the project root (paths are resolved relative to the
repo, so it works regardless of where it's cloned or run from).

```
bankruptcy_project/
├── main.py                          # runs the full pipeline end-to-end (start here)
├── data/
│   ├── raw/                         # original Taiwan dataset (downloaded)
│   └── processed/                   # cleaned data, train/test splits, results, SHAP output
├── src/
│   ├── data/eda_cleaning.py         # Stage 1: EDA + outlier handling
│   ├── features/build_features.py   # Stage 2: Altman-5 baseline features + split
│   ├── models/train.py              # Stage 3: trains + compares 9 model configs
│   ├── models/prepare_app_artifacts.py  # Stage 4: lightweight artifacts for the dashboard
│   └── explainability/shap_analysis.py  # Stage 5: SHAP global + local explanations
├── models/                          # trained model .pkl files (LightGBM, XGBoost, RF, etc.)
├── reports/figures/                 # all 9 analysis charts (EDA, model comparison, SHAP)
├── app/
│   └── streamlit_app.py             # dashboard — reads from ../models, ../data/processed, ../reports/figures
├── requirements.txt
└── README.md
```

**Running the pipeline regenerates everything in `data/processed/`, `models/`,
and `reports/figures/` from just `data/raw/` — nothing else is checked in
that isn't either raw input or reproducible output.**

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline (EDA → features → models → SHAP → app artifacts)
python main.py

# Or run specific stages only, e.g. after tweaking modeling code:
python main.py --stages 3 4 5

# List all pipeline stages:
python main.py --list

# 3. Launch the dashboard
cd app
streamlit run streamlit_app.py
```

`main.py` runs each stage in order, prints per-stage timing, and stops with a
clear error message (telling you exactly which stage to re-run) if a stage
fails — it does not silently continue on error.

Individual stage scripts can still be run directly if preferred:
```bash
python src/data/eda_cleaning.py
python src/features/build_features.py
python src/models/train.py
python src/explainability/shap_analysis.py
python src/models/prepare_app_artifacts.py
```

## Honest Limitations & Future Work

- **Single-country, historical data** (Taiwan, 1999–2009) — generalization to
  other markets/eras is untested here. Adding the Polish (5-year horizon) and
  American bankruptcy datasets for cross-dataset validation is the natural
  next step.
- **No temporal split possible** — this dataset has no per-row year, so
  validation uses a stratified random split rather than a true out-of-time
  test. This is standard practice for this specific dataset in the
  literature but is a real constraint worth stating plainly.
- **Pre-normalized features** limit direct interpretability of raw
  coefficients/thresholds (see Key Finding #1) — SHAP values are relative,
  not absolute financial quantities.
- Not validated for real-world credit/investment decisions — portfolio/
  educational project only.

## Author

[Amitabh Bhandari] — B.Tech Final Year, Data Science & Analytics
