"""
train_model.py
--------------
Trains Logistic Regression and Random Forest models on the
IBM Telco Customer Churn dataset and persists the best model.

Usage:
    python train_model.py

Output:
    models/churn_model.pkl  – best trained pipeline (sklearn Pipeline)
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
# 1. CONSTANTS
# ──────────────────────────────────────────────────────────────
DATA_PATH  = os.path.join("data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
MODEL_DIR  = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "churn_model.pkl")
RANDOM_SEED = 42


# ──────────────────────────────────────────────────────────────
# 2. DATA LOADING & CLEANING
# ──────────────────────────────────────────────────────────────
def load_and_clean(path: str) -> pd.DataFrame:
    """Load CSV and apply basic cleaning steps."""
    df = pd.read_csv(path)

    # Drop customer ID – not a predictive feature
    df.drop(columns=["customerID"], inplace=True, errors="ignore")

    # TotalCharges arrives as string; coerce and impute
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    # Binary target encoding
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    return df


# ──────────────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ──────────────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features for richer signal."""
    df = df.copy()

    # Tenure bands (ordinal)
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 60, 72],
        labels=["0-1yr", "1-2yr", "2-4yr", "4-5yr", "5-6yr"]
    ).astype(str)

    # Average monthly spend
    df["avg_monthly_spend"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        df["MonthlyCharges"]
    )

    # Indicator: customer has internet service add-ons
    addon_cols = ["OnlineSecurity", "OnlineBackup",
                  "DeviceProtection", "TechSupport",
                  "StreamingTV", "StreamingMovies"]
    df["num_addons"] = (df[addon_cols] == "Yes").sum(axis=1)

    return df


# ──────────────────────────────────────────────────────────────
# 4. PREPROCESSING (label-encode all categoricals)
# ──────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    """Label-encode categoricals; return X, y arrays + encoder map."""
    df = df.copy()
    target = "Churn"

    cat_cols = df.select_dtypes(include="object").columns.tolist()
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    X = df.drop(columns=[target]).values
    y = df[target].values
    feature_names = df.drop(columns=[target]).columns.tolist()

    return X, y, feature_names, encoders


# ──────────────────────────────────────────────────────────────
# 5. MODEL TRAINING & EVALUATION
# ──────────────────────────────────────────────────────────────
def train_and_evaluate(X_train, X_test, y_train, y_test, feature_names):
    """Train both models, print metrics, return best pipeline."""

    # ── Logistic Regression ──────────────────────────────────
    lr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=1000, random_state=RANDOM_SEED))
    ])
    lr_pipeline.fit(X_train, y_train)
    lr_preds  = lr_pipeline.predict(X_test)
    lr_proba  = lr_pipeline.predict_proba(X_test)[:, 1]
    lr_auc    = roc_auc_score(y_test, lr_proba)
    lr_acc    = accuracy_score(y_test, lr_preds)

    print("\n" + "="*55)
    print("  LOGISTIC REGRESSION RESULTS")
    print("="*55)
    print(f"  Accuracy  : {lr_acc:.4f}")
    print(f"  ROC-AUC   : {lr_auc:.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_test, lr_preds, target_names=["No Churn", "Churn"]))

    # ── Random Forest ────────────────────────────────────────
    rf_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            random_state=RANDOM_SEED,
            n_jobs=-1
        ))
    ])
    rf_pipeline.fit(X_train, y_train)
    rf_preds  = rf_pipeline.predict(X_test)
    rf_proba  = rf_pipeline.predict_proba(X_test)[:, 1]
    rf_auc    = roc_auc_score(y_test, rf_proba)
    rf_acc    = accuracy_score(y_test, rf_preds)

    print("\n" + "="*55)
    print("  RANDOM FOREST RESULTS")
    print("="*55)
    print(f"  Accuracy  : {rf_acc:.4f}")
    print(f"  ROC-AUC   : {rf_auc:.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_test, rf_preds, target_names=["No Churn", "Churn"]))

    # Feature importance (Random Forest)
    importances = rf_pipeline.named_steps["clf"].feature_importances_
    feat_imp_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
          .sort_values("Importance", ascending=False)
          .head(10)
    )
    print("\n  Top 10 Feature Importances (Random Forest):")
    print(feat_imp_df.to_string(index=False))

    # Pick best model by ROC-AUC
    if rf_auc >= lr_auc:
        print(f"\n  ✔  Best model: Random Forest  (AUC={rf_auc:.4f})")
        return rf_pipeline
    else:
        print(f"\n  ✔  Best model: Logistic Regression  (AUC={lr_auc:.4f})")
        return lr_pipeline


# ──────────────────────────────────────────────────────────────
# 6. MAIN
# ──────────────────────────────────────────────────────────────
def main():
    print("\n  Loading data …")
    df = load_and_clean(DATA_PATH)

    print("  Engineering features …")
    df = engineer_features(df)

    print("  Preprocessing …")
    X, y, feature_names, encoders = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    print(f"  Train size: {len(X_train)} | Test size: {len(X_test)}")

    best_model = train_and_evaluate(
        X_train, X_test, y_train, y_test, feature_names
    )

    # Persist model + encoders + feature names
    os.makedirs(MODEL_DIR, exist_ok=True)
    artifact = {
        "pipeline":      best_model,
        "encoders":      encoders,
        "feature_names": feature_names
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(artifact, f)

    print(f"\n  Model saved → {MODEL_PATH}\n")


if __name__ == "__main__":
    main()
