# Customer Churn Prediction

## Problem
Doanh nghiệp mất khách hàng (churn) = mất doanh thu.  
Mục tiêu: dự đoán khách nào dễ rời đi → có kế hoạch giữ lại.

## Dataset
- Nguồn: [Telco Customer Churn – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- ~7,000 mẫu, 21 cột (numeric + categorical).
- Target: `Churn` (Yes/No).

## Baseline Plan (Week 8)
- EDA cơ bản (check imbalance, missing, encode cat features).
- Train baseline (Logistic Regression).
- Log metric ROC-AUC + F1 vào `reports/`.

## Repo Structure
data/       # raw dataset (không commit nặng)
notebooks/  # EDA, baseline notebooks
src/        # reusable code
reports/    # metrics, charts

## How to Run
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
