<h1 align="center">Customer Churn Predictor</h1>

<p align="center">
  An end-to-end machine learning project that predicts which telecom customers are
  likely to churn — and explains <strong>why</strong> — so a retention team can act on
  individual at-risk customers before they leave.
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white" alt="Python" /></a>
  <a href="https://pandas.pydata.org/"><img src="https://img.shields.io/badge/pandas-2.x-150458?style=flat&logo=pandas&logoColor=white" alt="pandas" /></a>
  <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=flat&logo=scikitlearn&logoColor=white" alt="scikit-learn" /></a>
  <a href="https://xgboost.readthedocs.io/"><img src="https://img.shields.io/badge/XGBoost-2.x-006600?style=flat&logo=xgboost&logoColor=white" alt="XGBoost" /></a>
  <a href="https://shap.readthedocs.io/"><img src="https://img.shields.io/badge/SHAP-explainability-1E88E5?style=flat" alt="SHAP" /></a>
  <a href="https://jupyter.org/"><img src="https://img.shields.io/badge/Jupyter-notebook-F37626?style=flat&logo=jupyter&logoColor=white" alt="Jupyter" /></a>
</p>

---

## Overview

Customer churn is one of the costliest problems in subscription businesses — losing an
existing customer is far more expensive than retaining one. This project builds a
**leak-proof, explainable** classification model on the IBM Telco Customer Churn dataset
that estimates each customer's probability of leaving, identifies the key drivers of
churn, and turns those insights into concrete retention actions.

## Problem

Given a customer's account attributes (contract type, tenure, monthly charges, services,
etc.), predict the probability that they will churn, and explain which factors drive that
prediction so the business can intervene effectively.

## Dataset

IBM Telco Customer Churn dataset — ~7,000 customers, 20 features.
Download from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
and place the CSV at `data/raw/telco_churn.csv`.

## Approach

- **EDA & leakage audit** — class balance, distributions, churn-rate-by-category, correlation
- **Feature engineering** — row-wise safe features (service count, tenure buckets)
- **Leak-proof pipeline** — `ColumnTransformer` (scaling + one-hot) wrapped so preprocessing
  re-fits inside every cross-validation fold
- **Model comparison** — Logistic Regression vs Random Forest vs XGBoost, scored with
  **stratified 5-fold cross-validation on ROC-AUC** (not accuracy, due to class imbalance)
- **Evaluation** — confusion matrix, precision/recall, ROC & PR curves, and **threshold tuning**
- **Explainability** — SHAP for global drivers and per-customer explanations

## Results

| Model | CV ROC-AUC |
|---|---|
| **Logistic Regression** (selected) | **0.847** |
| Random Forest | 0.828 |
| XGBoost | 0.827 |

On the held-out test set, the final model achieved **0.835 ROC-AUC** (PR-AUC 0.626) and, at the
default 0.5 threshold, **0.53 recall** / 0.63 precision on the churn class. The simplest model
won — the churn signal is largely linear and additive — which also gives the cleanest
probabilities and explanations.

> Threshold was tuned to **0.4** to prioritise **recall**: missing a customer who churns
> costs far more than a wasted retention offer. This lifts recall to **0.67** (precision 0.57),
> catching noticeably more at-risk customers than the default 0.5 cutoff.

## Key findings

- **Contract type is the strongest driver** — month-to-month customers churn far more than
  those on one- or two-year contracts; the SHAP beeswarm confirms this is also the model's
  top global driver.
- **Churn is an early-lifecycle problem** — risk is heavily concentrated in the first 12
  months of tenure, and longer-tenured customers are strongly protected against churn.
- **Higher monthly charges push risk up** — customers paying more per month are more likely
  to churn, even after accounting for the services they receive.

<p align="center">
  <img src="reports/figures/shap-beeswarm.png" alt="SHAP feature impact" width="600" />
</p>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="reports/figures/churn-by-contract.png" alt="Churn rate by contract type" width="100%" /><br/>
      <sub>Churn rate by contract type</sub>
    </td>
    <td align="center" width="50%">
      <img src="reports/figures/tenure-distribution.png" alt="Tenure distribution by churn status" width="100%" /><br/>
      <sub>Tenure distribution, churned vs retained</sub>
    </td>
  </tr>
</table>

<details>
<summary><strong>More plots</strong> — correlation heatmap & confusion matrix</summary>

<p align="center">
  <img src="reports/figures/correlation-heatmap.png" alt="Correlation heatmap of numeric features" width="500" />
  <img src="reports/figures/confusion-matrix.png" alt="Confusion matrix on the held-out test set" width="380" />
</p>

</details>

## Recommendations

1. Incentivise month-to-month customers to move onto annual contracts (e.g. a discount for
   committing to a one- or two-year term).
2. Invest in onboarding and early-engagement outreach for customers in their first 12
   months, since that's where churn risk is highest.
3. Review pricing and perceived value for customers on high monthly charges — consider
   bundling or loyalty discounts before they reach a churn-risk threshold.

## Project structure

```
churn-predictor/
├── data/raw/              # original dataset (untouched)
├── notebooks/
│   └── 01_churn_analysis.ipynb
├── models/
│   └── churn_pipeline.joblib   # saved end-to-end pipeline
├── reports/figures/       # exported plots
├── requirements.txt
└── README.md
```

## Run it

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter lab                   # or open the notebook in VS Code
```

## Next steps

This trained pipeline is deployed as a live prediction API in a follow-up project
(FastAPI + Docker), turning the model into a service a retention dashboard can call.

---

<p align="center"><sub>Built as part of a hands-on data science portfolio.</sub></p>