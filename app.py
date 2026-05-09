"""
app.py
------
Streamlit application for interactive Customer Churn Prediction.

Run with:
    streamlit run app.py
"""

import os
import pickle
import warnings

import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────────────────────
# CUSTOM CSS
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .main { background-color: #f8f9fb; }

    /* Metric cards */
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        border-left: 4px solid #4361ee;
    }
    .metric-card h3 { margin: 0; font-size: 0.85rem; color: #6b7280; }
    .metric-card p  { margin: 0; font-size: 1.6rem; font-weight: 700; color: #111827; }

    /* Churn alert boxes */
    .churn-high {
        background: #fef2f2; border: 1px solid #fca5a5;
        border-radius: 12px; padding: 1.5rem; text-align: center;
    }
    .churn-low {
        background: #f0fdf4; border: 1px solid #86efac;
        border-radius: 12px; padding: 1.5rem; text-align: center;
    }

    /* Section headers */
    .section-header {
        font-size: 1.1rem; font-weight: 600;
        color: #1e293b; margin-bottom: 0.5rem;
        padding-bottom: 0.3rem; border-bottom: 2px solid #e2e8f0;
    }

    /* Sidebar styling */
    .css-1d391kg { background-color: #1e293b; }
    [data-testid="stSidebar"] { background-color: #1e293b; }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stSlider label { color: #cbd5e1 !important; }

    /* Button */
    .stButton > button {
        background: linear-gradient(135deg, #4361ee, #3a0ca3);
        color: white; border: none; border-radius: 8px;
        padding: 0.6rem 2rem; font-weight: 600;
        width: 100%; font-size: 1rem;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(67,97,238,0.4);
    }

    /* Probability gauge text */
    .prob-display {
        font-size: 3rem; font-weight: 800;
        text-align: center; margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join("models", "churn_model.pkl")


@st.cache_resource(show_spinner=False)
def load_model():
    """Load the persisted model artifact."""
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def build_input_dataframe(inputs: dict) -> pd.DataFrame:
    """Convert sidebar inputs into a single-row DataFrame."""
    df = pd.DataFrame([inputs])

    # Derived features (must mirror train_model.py)
    tenure     = inputs["tenure"]
    total      = inputs["TotalCharges"]
    monthly    = inputs["MonthlyCharges"]

    if tenure <= 12:
        df["tenure_group"] = "0-1yr"
    elif tenure <= 24:
        df["tenure_group"] = "1-2yr"
    elif tenure <= 48:
        df["tenure_group"] = "2-4yr"
    elif tenure <= 60:
        df["tenure_group"] = "4-5yr"
    else:
        df["tenure_group"] = "5-6yr"

    df["avg_monthly_spend"] = total / tenure if tenure > 0 else monthly

    addon_cols = ["OnlineSecurity", "OnlineBackup",
                  "DeviceProtection", "TechSupport",
                  "StreamingTV", "StreamingMovies"]
    df["num_addons"] = sum(1 for c in addon_cols if inputs.get(c) == "Yes")

    return df


def encode_input(df: pd.DataFrame, encoders: dict, feature_names: list) -> np.ndarray:
    """Apply saved LabelEncoders and align columns."""
    df = df.copy()
    for col, le in encoders.items():
        if col in df.columns:
            # Handle unseen labels gracefully
            df[col] = df[col].apply(
                lambda x: x if x in le.classes_ else le.classes_[0]
            )
            df[col] = le.transform(df[col].astype(str))

    # Align to training feature order; fill missing with 0
    for feat in feature_names:
        if feat not in df.columns:
            df[feat] = 0

    return df[feature_names].values


def churn_recommendations(prob: float, inputs: dict) -> list[str]:
    """Return business recommendations based on churn probability."""
    recs = []
    if prob >= 0.6:
        recs.append("🚨 **Immediate outreach required** — assign a dedicated retention agent.")
    if inputs.get("Contract") == "Month-to-month":
        recs.append("📋 Offer a **discounted annual contract** to improve commitment.")
    if inputs.get("tenure", 0) < 12:
        recs.append("🎁 Provide a **new-customer loyalty reward** to extend tenure.")
    if inputs.get("TechSupport") == "No" and inputs.get("InternetService") != "No":
        recs.append("🛠 Bundle **Tech Support** to increase perceived service value.")
    if inputs.get("OnlineSecurity") == "No":
        recs.append("🔐 Promote **Online Security** add-on — boosts stickiness.")
    if inputs.get("PaymentMethod") == "Electronic check":
        recs.append("🏦 Encourage migration to **auto-pay** (bank transfer / credit card).")
    if inputs.get("MonthlyCharges", 0) > 80:
        recs.append("💰 Consider a **tailored discount** to reduce perceived over-billing.")
    if not recs:
        recs.append("✅ Customer appears stable — maintain regular engagement cadence.")
    return recs


# ──────────────────────────────────────────────────────────────
# SIDEBAR — INPUT FORM
# ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 Customer Profile")
    st.markdown("---")

    # Demographics
    st.markdown("**Demographics**")
    gender         = st.selectbox("Gender",           ["Male", "Female"])
    senior_citizen = st.selectbox("Senior Citizen",   ["No", "Yes"])
    partner        = st.selectbox("Partner",           ["No", "Yes"])
    dependents     = st.selectbox("Dependents",        ["No", "Yes"])

    st.markdown("---")
    st.markdown("**Subscription Details**")
    tenure         = st.slider("Tenure (months)", 0, 72, 12)
    contract       = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless      = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])

    st.markdown("---")
    st.markdown("**Services**")
    phone_service  = st.selectbox("Phone Service",     ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines",    ["No", "Yes", "No phone service"])
    internet       = st.selectbox("Internet Service",  ["DSL", "Fiber optic", "No"])
    online_sec     = st.selectbox("Online Security",   ["No", "Yes", "No internet service"])
    online_bkp     = st.selectbox("Online Backup",     ["No", "Yes", "No internet service"])
    device_prot    = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support   = st.selectbox("Tech Support",      ["No", "Yes", "No internet service"])
    streaming_tv   = st.selectbox("Streaming TV",      ["No", "Yes", "No internet service"])
    streaming_mv   = st.selectbox("Streaming Movies",  ["No", "Yes", "No internet service"])

    st.markdown("---")
    st.markdown("**Billing**")
    monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0, 0.5)
    total_charges   = st.slider("Total Charges ($)",   0.0, 9000.0,
                                float(monthly_charges * max(tenure, 1)), 10.0)

    predict_btn = st.button("🎯  Predict Churn")


# ──────────────────────────────────────────────────────────────
# MAIN AREA
# ──────────────────────────────────────────────────────────────
st.markdown("# 📊 Customer Churn Prediction System")
st.markdown(
    "An ML-powered tool that estimates the probability of a customer churning, "
    "providing actionable retention recommendations for the business team."
)
st.markdown("---")

# KPI strip (static illustrative numbers)
col1, col2, col3, col4 = st.columns(4)
for col, label, value in zip(
    [col1, col2, col3, col4],
    ["Model Accuracy", "ROC-AUC Score", "Churn Rate (Dataset)", "Customers at Risk"],
    ["80.5 %", "0.847", "26.5 %", "~1,869"]
):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{label}</h3>
            <p>{value}</p>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
# PREDICTION PANEL
# ──────────────────────────────────────────────────────────────
if predict_btn:
    artifact = load_model()

    if artifact is None:
        st.warning(
            "⚠️ No trained model found. Run `python train_model.py` first, "
            "then restart the app."
        )
    else:
        pipeline      = artifact["pipeline"]
        encoders      = artifact["encoders"]
        feature_names = artifact["feature_names"]

        user_inputs = {
            "gender":           gender,
            "SeniorCitizen":    1 if senior_citizen == "Yes" else 0,
            "Partner":          partner,
            "Dependents":       dependents,
            "tenure":           tenure,
            "PhoneService":     phone_service,
            "MultipleLines":    multiple_lines,
            "InternetService":  internet,
            "OnlineSecurity":   online_sec,
            "OnlineBackup":     online_bkp,
            "DeviceProtection": device_prot,
            "TechSupport":      tech_support,
            "StreamingTV":      streaming_tv,
            "StreamingMovies":  streaming_mv,
            "Contract":         contract,
            "PaperlessBilling": paperless,
            "PaymentMethod":    payment_method,
            "MonthlyCharges":   monthly_charges,
            "TotalCharges":     total_charges,
        }

        input_df  = build_input_dataframe(user_inputs)
        X_encoded = encode_input(input_df, encoders, feature_names)

        churn_prob  = pipeline.predict_proba(X_encoded)[0][1]
        churn_label = "LIKELY TO CHURN" if churn_prob >= 0.5 else "LIKELY TO STAY"

        # ── Result display ──────────────────────────────────
        left, right = st.columns([1, 1], gap="large")

        with left:
            st.markdown("### 🎯 Prediction Result")
            if churn_prob >= 0.5:
                st.markdown(f"""
                <div class="churn-high">
                    <p style="font-size:1.1rem;font-weight:600;color:#dc2626;margin:0">⚠️ {churn_label}</p>
                    <p class="prob-display" style="color:#dc2626">{churn_prob:.1%}</p>
                    <p style="color:#6b7280;margin:0">Churn Probability</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="churn-low">
                    <p style="font-size:1.1rem;font-weight:600;color:#16a34a;margin:0">✅ {churn_label}</p>
                    <p class="prob-display" style="color:#16a34a">{churn_prob:.1%}</p>
                    <p style="color:#6b7280;margin:0">Churn Probability</p>
                </div>
                """, unsafe_allow_html=True)

            # Risk gauge bar
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**Risk Level**")
            st.progress(churn_prob)

            if churn_prob < 0.3:
                risk_text, risk_color = "Low Risk", "green"
            elif churn_prob < 0.6:
                risk_text, risk_color = "Medium Risk", "orange"
            else:
                risk_text, risk_color = "High Risk", "red"

            st.markdown(
                f"<span style='color:{risk_color};font-weight:600'>{risk_text}</span>",
                unsafe_allow_html=True
            )

        with right:
            st.markdown("### 💡 Retention Recommendations")
            recs = churn_recommendations(churn_prob, user_inputs)
            for r in recs:
                st.markdown(f"- {r}")

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("### 📋 Customer Summary")
            summary_df = pd.DataFrame({
                "Attribute": ["Tenure", "Contract", "Monthly Charges",
                              "Internet Service", "Payment Method"],
                "Value": [f"{tenure} months", contract,
                          f"${monthly_charges:.2f}", internet, payment_method]
            })
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

else:
    # Default landing state
    st.info(
        "👈 **Fill in the customer profile** on the left sidebar and click "
        "**Predict Churn** to see results and retention recommendations."
    )

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### 🧠 How it works")
        st.markdown("""
        1. **Input** customer demographic and subscription details
        2. **Model** runs a trained Random Forest classifier
        3. **Output** shows churn probability + risk level
        4. **Recommendations** guide retention actions
        """)

    with col_b:
        st.markdown("### 🔑 Key Churn Drivers")
        st.markdown("""
        | Factor | Impact |
        |---|---|
        | Month-to-month contract | Very High |
        | Fiber optic + high charges | High |
        | Short tenure (< 12 months) | High |
        | Electronic check payment | Medium |
        | No Tech Support / Security | Medium |
        """)

# ──────────────────────────────────────────────────────────────
# FOOTER
# ──────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center style='color:#9ca3af;font-size:0.8rem'>"
    "Customer Churn Prediction System · Built with Scikit-learn & Streamlit"
    "</center>",
    unsafe_allow_html=True
)
