# Telecom Customer Churn Prediction & Uplift Retention Engine

An end-to-end machine learning pipeline predicting customer churn on the Telco Customer Churn dataset (7,043 records), combining behavioral feature engineering, SMOTE class balancing, XGBoost/LightGBM modeling, and SHAP explainability.

## Highlights
- **Feature Engineering:** Created 14 domain features including `ChargesPerMonth`, `TenureRatio`, and `TotalActiveServices`.
- **Class Imbalance Handling:** Applied SMOTE inside Stratified 5-Fold Cross-Validation to prevent validation leakage.
- **Explainability & Retention Simulation:** Used SHAP values to identify key churn drivers (month-to-month contracts, fiber optic without tech support) and estimate retention ROI.

## Tech Stack
- Python, Pandas, NumPy, Scikit-Learn, XGBoost, LightGBM, Imbalanced-Learn (SMOTE), SHAP

## Quickstart
```bash
pip install -r requirements.txt
python src/train.py
