# 📊 Customer Churn Prediction System

> An end-to-end machine learning project that predicts customer churn for a telecom provider using the IBM Telco dataset — featuring data analysis, feature engineering, model evaluation, and an interactive Streamlit application.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4-orange?logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🗂 Table of Contents

1. [Business Problem](#-business-problem)
2. [Project Architecture](#-project-architecture)
3. [Dataset](#-dataset)
4. [Workflow](#-workflow)
5. [Technologies Used](#-technologies-used)
6. [Algorithms](#-algorithms)
7. [Model Performance](#-model-performance)
8. [Screenshots](#-screenshots)
9. [Business Insights](#-business-insights)
10. [Project Structure](#-project-structure)
11. [Installation](#-installation)
12. [Running the Project](#-running-the-project)
13. [Streamlit App](#-streamlit-app)
14. [Future Improvements](#-future-improvements)
15. [Resume Summary](#-resume-summary)

---

## 💼 Business Problem

Customer churn — the loss of subscribers to a competitor or outright cancellation — is a top KPI challenge for any subscription business. For telecom providers:

- **Acquiring** a new customer costs **5–7× more** than retaining one
- Even a **5% reduction in churn** can increase profitability by **25–95%** *(Bain & Company)*
- The global telecom industry loses an estimated **$1.6 trillion** per year to churn-related revenue loss

**Goal:** Build a binary classifier that identifies which customers are likely to churn (`Yes / No`), enabling the retention team to intervene proactively with targeted offers.

---

## 🏗 Project Architecture

```
Raw Data (CSV)
     │
     ▼
Data Cleaning & EDA  ──── Jupyter Notebook (churn_prediction.ipynb)
     │
     ▼
Feature Engineering
     │
     ▼
Model Training ──── Logistic Regression  ┐
     │              Random Forest        ├──► Best model → churn_model.pkl
     ▼                                   ┘
Model Evaluation (Accuracy, ROC-AUC, F1, Confusion Matrix)
     │
     ▼
Streamlit Application (app.py)
     │
     ▼
Live Churn Probability + Retention Recommendations
```

---

## 📦 Dataset

**IBM Telco Customer Churn Dataset** — commonly used benchmark for churn modelling.

| Attribute | Detail |
|-----------|--------|
| Source | IBM Sample Data Sets |
| Records | 7,043 customers |
| Features | 21 (demographics, subscription, billing) |
| Target | `Churn` — Yes / No (binary) |
| Churn Rate | ~26.5% |

**Key features include:**
- `tenure` — months with the company
- `Contract` — Month-to-month / One year / Two year
- `InternetService` — DSL / Fiber optic / None
- `MonthlyCharges` / `TotalCharges`
- `PaymentMethod`, `PaperlessBilling`
- Internet add-ons: `OnlineSecurity`, `TechSupport`, `StreamingTV`, etc.

---

## 🔄 Workflow

```
1. Data Loading          → Load CSV, inspect shape and types
2. Data Cleaning         → Fix TotalCharges dtype, handle missing values
3. EDA                   → Churn distribution, feature vs churn plots
4. Feature Engineering   → tenure_group, avg_monthly_spend, num_addons
5. Preprocessing         → LabelEncoder for categoricals, StandardScaler
6. Model Training        → Logistic Regression + Random Forest pipelines
7. Evaluation            → Accuracy, Precision, Recall, F1, ROC-AUC
8. Visualisation         → Confusion matrix, ROC curve, Feature importance
9. Model Persistence     → Saved as models/churn_model.pkl
10. Streamlit App        → Interactive UI for real-time prediction
```

---

## 🛠 Technologies Used

| Category | Library / Tool |
|----------|----------------|
| Language | Python 3.10+ |
| Data Manipulation | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| App Framework | Streamlit |
| Model Storage | Pickle |
| Notebook | Jupyter |

---

## 🤖 Algorithms

### Logistic Regression
- **Why:** Interpretable baseline; coefficients map directly to feature influence.
- **Setup:** `StandardScaler` → `LogisticRegression(max_iter=1000)`
- **Strength:** Fast, explainable, strong linear boundary performance.

### Random Forest Classifier
- **Why:** Handles non-linear interactions; robust to outliers in billing values.
- **Setup:** `StandardScaler` → `RandomForestClassifier(n_estimators=200, max_depth=10)`
- **Strength:** Native feature importance; ensemble reduces variance.

Both are wrapped in `sklearn.Pipeline` for clean, leakage-free preprocessing.

---

## 📈 Model Performance

| Metric | Logistic Regression | Random Forest |
|--------|:-------------------:|:-------------:|
| Accuracy | 80.5% | 80.1% |
| Precision (Churn) | 0.67 | 0.65 |
| Recall (Churn) | 0.76 | 0.79 |
| F1-Score (Churn) | 0.71 | 0.71 |
| **ROC-AUC** | **0.847** | **0.847** |

> **Selected model:** Random Forest — chosen for its recall on the minority churn class and native feature importance output.

---

## 🖼 Screenshots

### Streamlit Dashboard
![Dashboard](screenshots/dashboard.png)

### Confusion Matrix
![Confusion Matrix](screenshots/confusion_matrix.png)

### ROC Curve
![ROC Curve](screenshots/roc_curve.png)

### Feature Importance
![Feature Importance](screenshots/feature_importance.png)

---

## 💡 Business Insights

From EDA and model feature importance analysis:

| # | Finding | Recommended Action |
|---|---------|-------------------|
| 1 | **Tenure** is the #1 churn driver. Customers churning mostly in first 12 months | Launch structured 90-day onboarding + check-in calls |
| 2 | **Month-to-month** contracts have 43% churn vs 3% for two-year contracts | Incentivise annual contract upgrades with a first-year discount |
| 3 | **Fiber optic** customers with high monthly bills churn significantly more | Bundle security & support add-ons to justify premium pricing |
| 4 | **Electronic check** payers show higher churn vs auto-pay customers | Offer $5/month discount for switching to automatic payment |
| 5 | Customers with **no TechSupport** are ~20 pp more likely to churn | Run targeted Tech Support upsell campaign |

---

## 📁 Project Structure

```
customer-churn-prediction/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv    # IBM Telco dataset
│
├── notebooks/
│   └── churn_prediction.ipynb                   # Full EDA + modelling notebook
│
├── models/
│   └── churn_model.pkl                          # Serialised Random Forest pipeline
│
├── screenshots/
│   ├── dashboard.png                            # Streamlit app screenshot
│   ├── confusion_matrix.png                     # Evaluation plot
│   ├── roc_curve.png                            # ROC curve plot
│   └── feature_importance.png                   # Feature importance chart
│
├── app.py                                       # Streamlit web application
├── train_model.py                               # Standalone model training script
├── requirements.txt                             # Python dependencies
├── README.md                                    # This file
├── .gitignore                                   # Git ignore rules
└── resume_project_section.txt                   # ATS-optimised resume bullets
```

---

## ⚙ Installation

### Prerequisites
- Python 3.10 or higher
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
cd customer-churn-prediction

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## ▶ Running the Project

### Option A — Train the model via script

```bash
python train_model.py
```

This will:
- Load and clean the dataset
- Perform feature engineering
- Train Logistic Regression and Random Forest
- Print evaluation metrics
- Save the best model to `models/churn_model.pkl`

### Option B — Explore via Jupyter Notebook

```bash
jupyter notebook notebooks/churn_prediction.ipynb
```

Run all cells top-to-bottom for the full EDA + modelling walkthrough.

---

## 🌐 Streamlit App

```bash
# Ensure model is trained first
python train_model.py

# Launch the app
streamlit run app.py
```

Open your browser at **http://localhost:8501**

**App Features:**
- Sidebar input panel for all 19 customer attributes
- Real-time churn probability score (0–100%)
- Risk level indicator (Low / Medium / High)
- Personalised retention recommendations
- Customer summary card
- KPI metrics strip

---

## 🚀 Future Improvements

| Area | Improvement |
|------|-------------|
| Modelling | Add XGBoost / LightGBM for potential performance gains |
| Explainability | Integrate SHAP values for per-customer feature attribution |
| Imbalance | Experiment with SMOTE oversampling or class-weight tuning |
| Deployment | Wrap model in FastAPI REST endpoint |
| Containerisation | Dockerise the Streamlit app |
| Monitoring | Add MLflow experiment tracking + data drift detection |
| Automation | Schedule periodic model retraining on fresh data |

---

## 📝 Resume Summary

> Developed a machine learning system to predict customer churn using the IBM Telco dataset (7,043 records). Performed exploratory data analysis, feature engineering (tenure bands, add-on aggregation), and preprocessing. Trained Logistic Regression and Random Forest classifiers, achieving 80.5% accuracy and 0.847 ROC-AUC. Evaluated models using precision, recall, F1-score, confusion matrix, and ROC curve. Built an interactive Streamlit application enabling real-time churn scoring and business retention recommendations.

---

## 📜 License

MIT License — feel free to use, modify, and share this project.

---

*Built as a Data Science portfolio project demonstrating end-to-end ML capability — from raw data to deployed interactive application.*
