# ============================================
# CUSTOMER CHURN PREDICTION APP
# ============================================

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ============================================
# PROJECT PATHS
# ============================================

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent

MODEL_PATH = PROJECT_DIR / "models" / "customer_churn_model.joblib"


# ============================================
# PAGE CONFIGURATION
# ============================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================
# CUSTOM CSS
# ============================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #666666;
        margin-bottom: 30px;
    }

    .prediction-card {
        padding: 25px;
        border-radius: 12px;
        border: 1px solid #dddddd;
        margin-top: 20px;
    }

    .risk-high {
        font-size: 28px;
        font-weight: 700;
    }

    .risk-low {
        font-size: 28px;
        font-weight: 700;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================
# LOAD MODEL
# ============================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


model = load_model()


# ============================================
# HEADER
# ============================================

st.markdown(
    '<div class="main-title">📊 Customer Churn Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
    Machine learning system for identifying customers at risk of churn.
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================
# MODEL CHECK
# ============================================

if model is None:

    st.error(
        "Final model not found. Please train the notebook first and "
        "ensure customer_churn_model.joblib exists inside the models folder."
    )

    st.stop()


# ============================================
# SIDEBAR
# ============================================

st.sidebar.title("Customer Information")

st.sidebar.markdown(
    """
    Enter the customer's information below.

    The model will estimate the probability that the customer will churn.
    """
)


# ============================================
# CUSTOMER PROFILE
# ============================================

st.subheader("Customer Profile")

col1, col2, col3 = st.columns(3)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    partner = st.selectbox(
        "Partner",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )


with col2:

    tenure = st.number_input(
        "Tenure (months)",
        min_value=0,
        max_value=100,
        value=12,
        step=1
    )

    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )


with col3:

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )


# ============================================
# SERVICES
# ============================================

st.subheader("Services")

col1, col2, col3 = st.columns(3)

with col1:

    device_protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )


with col2:

    streaming_tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )


with col3:

    contract = st.selectbox(
        "Contract",
        [
            "Month-to-month",
            "One year",
            "Two year"
        ]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )


# ============================================
# BILLING
# ============================================

st.subheader("Billing Information")

col1, col2, col3 = st.columns(3)

with col1:

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )


with col2:

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        max_value=500.0,
        value=70.0,
        step=1.0
    )


with col3:

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        max_value=10000.0,
        value=840.0,
        step=10.0
    )


# ============================================
# CREATE INPUT DATAFRAME
# ============================================

input_data = pd.DataFrame({
    "gender": [gender],
    "SeniorCitizen": [senior_citizen],
    "Partner": [partner],
    "Dependents": [dependents],
    "tenure": [tenure],
    "PhoneService": [phone_service],
    "MultipleLines": [multiple_lines],
    "InternetService": [internet_service],
    "OnlineSecurity": [online_security],
    "OnlineBackup": [online_backup],
    "DeviceProtection": [device_protection],
    "TechSupport": [tech_support],
    "StreamingTV": [streaming_tv],
    "StreamingMovies": [streaming_movies],
    "Contract": [contract],
    "PaperlessBilling": [paperless_billing],
    "PaymentMethod": [payment_method],
    "MonthlyCharges": [monthly_charges],
    "TotalCharges": [total_charges]
})


# ============================================
# PREDICTION
# ============================================

st.divider()

predict_button = st.button(
    "🔍 Predict Customer Churn",
    type="primary",
    use_container_width=True
)


if predict_button:

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(
        input_data
    )[0][1]

    probability_percentage = probability * 100


    # ========================================
    # RESULT
    # ========================================

    st.subheader("Prediction Result")

    if prediction == 1:

        st.error(
            "⚠️ High Churn Risk"
        )

        st.markdown(
            f"""
            <div class="prediction-card">

            <div class="risk-high">
            Churn Probability: {probability_percentage:.1f}%
            </div>

            <p>
            The model predicts that this customer is at higher risk
            of leaving the service.
            </p>

            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.success(
            "✅ Low Churn Risk"
        )

        st.markdown(
            f"""
            <div class="prediction-card">

            <div class="risk-low">
            Churn Probability: {probability_percentage:.1f}%
            </div>

            <p>
            The model predicts that this customer is less likely
            to churn.
            </p>

            </div>
            """,
            unsafe_allow_html=True
        )


    # ========================================
    # PROBABILITY METRIC
    # ========================================

    st.metric(
        label="Predicted Churn Probability",
        value=f"{probability_percentage:.1f}%"
    )

    st.progress(
        min(probability, 1.0)
    )


# ============================================
# FOOTER
# ============================================

st.divider()

st.caption(
    "Customer Churn Prediction • Machine Learning Portfolio Project"
)

st.caption(
    "Predictions are statistical estimates and should support "
    "rather than replace business decision-making."
)