# FinRiskAI – Explainable Financial Risk Modeling with XGBoost & SHAP

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1.1-orange)
![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-green)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

**A production-ready, fully explainable credit risk system** that predicts loan approval decisions and continuous risk scores using state-of-the-art machine learning — with **interactive SHAP visualizations** for every single prediction.

Built from a real-world dataset of 20,000 loan applications.

## Key Features

- **Two high-performance models** in scikit-learn Pipelines:
  - Binary Loan Approval Classifier → **AUC 0.973**, **94% precision on rejected applications**
  - Continuous RiskScore Regressor → **R² = 0.764**, **RMSE = 3.81**
- **Domain-driven financial feature engineering** (DTI, LTV, Liquidity Runway, Disposable Income, etc.)
- **Full model explainability** using SHAP:
  - Global feature importance (beeswarm + bar plots)
  - Interactive HTML force plots for individual predictions
- Clean, modular, production-style code with saved models (`.pkl`)

## Results Highlights

| Metric                        | Value     | Meaning |
|------------------------------|-----------|--------|
| AUC-ROC (Approval Model)     | **0.973** | Outstanding risk separation |
| Precision (Denied Class)     | **94%**   | Only 3.1% of high-risk loans wrongly approved |
| Overall Accuracy             | **93%**   | Highly reliable automation |
| RiskScore R²                 | **0.764** | Strong predictive power for pricing |

Only **122 risky loans** were incorrectly approved out of 4,000 test cases (3.1%).

## Project Structure

```bash
FinRiskAI/
├── loan_risk_modeling.ipynb        # Full analysis + models
├── models/
│   ├── loan_approval_model.pkl
│   └── risk_score_model.pkl
├── outputs/
│   ├── confusion_matrix_final.png
│   ├── shap_beeswarm.png
│   ├── shap_global_importance.png
│   ├── SHAP_ForcePlot_APPROVED.html    ← open in browser!
│   └── SHAP_ForcePlot_REJECTED.html
├── dataset/
│   ├── loan_dataset.csv            # Raw data (20,000 rows)
├── requirements.txt
└── README.md                       # ← you are here
```

## How to Run

```bash
# 1. Clone repo
git clone https://github.com/yourusername/FinRiskAI.git
cd FinRiskAI

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate    # Linux/Mac
# or
venv\Scripts\activate       # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Open notebook
jupyter notebook loan_risk_modeling.ipynb