"""
=============================================================================
  STREAMLIT DASHBOARD — Customer Churn Predictor
=============================================================================
  A beautiful, interactive dashboard for:
    • Viewing EDA plots and insights
    • Making real-time churn predictions
    • Exploring feature importance

  Run:  streamlit run streamlit_app.py
=============================================================================
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
DATA_PATH = os.path.join(BASE_DIR, "data", "telco_churn.csv")

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem; font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .sub-header { color: #888; font-size: 1.1rem; margin-top: -10px; }
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 12px; padding: 20px; text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #f0f2f6; border-radius: 8px;
        padding: 8px 20px; font-weight: 600;
    }
    .prediction-box {
        padding: 30px; border-radius: 16px; text-align: center;
        font-size: 1.5rem; font-weight: 700; margin-top: 20px;
    }
    .high-risk { background: linear-gradient(135deg, #ff6b6b, #ee5a24); color: white; }
    .low-risk { background: linear-gradient(135deg, #26de81, #20bf6b); color: white; }
</style>
""", unsafe_allow_html=True)


# ── Load Resources ───────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    rf = joblib.load(os.path.join(MODELS_DIR, "random_forest.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    feat_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))
    return rf, scaler, feat_names


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


# ── Header ───────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">📊 Customer Churn Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Telecom Churn Analysis & Real-Time Prediction Dashboard</p>',
            unsafe_allow_html=True)
st.markdown("---")

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/3d-fluency/94/analytics.png", width=80)
    st.title("Navigation")
    page = st.radio("Go to", ["📈 EDA & Insights", "🔮 Predict Churn", "📋 Data Explorer"],
                    label_visibility="collapsed")

# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — EDA & INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📈 EDA & Insights":
    st.header("📈 Exploratory Data Analysis")

    # Key Metrics
    try:
        df = load_data()
        df_clean = df.drop_duplicates()
        churn_rate = (df_clean["Churn"] == "Yes").mean()
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Customers", f"{len(df_clean):,}")
        col2.metric("Churn Rate", f"{churn_rate:.1%}")
        col3.metric("Avg Monthly Charge", f"${pd.to_numeric(df_clean['MonthlyCharges'], errors='coerce').mean():.2f}")
        col4.metric("Avg Tenure", f"{df_clean['tenure'].mean():.0f} months")
    except Exception:
        pass

    st.markdown("---")

    # Show plots in tabs
    tab1, tab2, tab3 = st.tabs(["Distribution & Demographics", "Services & Payments", "Model Performance"])

    with tab1:
        c1, c2 = st.columns(2)
        plot1 = os.path.join(PLOTS_DIR, "01_churn_distribution.png")
        plot3 = os.path.join(PLOTS_DIR, "03_tenure_by_churn.png")
        if os.path.exists(plot1):
            c1.image(plot1, caption="Churn Distribution", use_container_width=True)
        if os.path.exists(plot3):
            c2.image(plot3, caption="Tenure by Churn", use_container_width=True)

        c3, c4 = st.columns(2)
        plot2 = os.path.join(PLOTS_DIR, "02_churn_by_contract.png")
        plot4 = os.path.join(PLOTS_DIR, "04_monthly_charges_by_churn.png")
        if os.path.exists(plot2):
            c3.image(plot2, caption="Churn by Contract", use_container_width=True)
        if os.path.exists(plot4):
            c4.image(plot4, caption="Monthly Charges by Churn", use_container_width=True)

    with tab2:
        c5, c6 = st.columns(2)
        plot5 = os.path.join(PLOTS_DIR, "05_churn_by_internet.png")
        plot7 = os.path.join(PLOTS_DIR, "07_churn_by_payment.png")
        if os.path.exists(plot5):
            c5.image(plot5, caption="Churn by Internet Service", use_container_width=True)
        if os.path.exists(plot7):
            c6.image(plot7, caption="Churn by Payment Method", use_container_width=True)

        plot6 = os.path.join(PLOTS_DIR, "06_correlation_heatmap.png")
        if os.path.exists(plot6):
            st.image(plot6, caption="Correlation Heatmap", use_container_width=True)

    with tab3:
        c7, c8 = st.columns(2)
        plot8 = os.path.join(PLOTS_DIR, "08_model_comparison.png")
        plot9 = os.path.join(PLOTS_DIR, "09_roc_curves.png")
        if os.path.exists(plot8):
            c7.image(plot8, caption="Model Comparison", use_container_width=True)
        if os.path.exists(plot9):
            c8.image(plot9, caption="ROC Curves", use_container_width=True)

        plot10 = os.path.join(PLOTS_DIR, "10_confusion_matrices.png")
        plot11 = os.path.join(PLOTS_DIR, "11_feature_importance.png")
        if os.path.exists(plot10):
            st.image(plot10, caption="Confusion Matrices", use_container_width=True)
        if os.path.exists(plot11):
            st.image(plot11, caption="Top Features Driving Churn", use_container_width=True)

    # Business Insights
    st.markdown("---")
    st.header("💡 Key Business Insights")
    insights = {
        "📌 Month-to-month contracts are the #1 churn driver":
            "Customers on monthly contracts churn ~3× more. **Action:** Offer discounts to upgrade to annual plans.",
        "📌 New customers churn the most":
            "Customers with <12 months tenure are most likely to leave. **Action:** Implement a strong onboarding program with 90-day check-ins.",
        "📌 Fiber optic users are dissatisfied":
            "Despite paying more, fiber optic users churn more. **Action:** Review pricing, speed guarantees, and bundle with tech support.",
        "📌 Electronic check users are at risk":
            "This payment method correlates with high churn. **Action:** Incentivize switching to auto-pay.",
        "📌 Lack of tech support = churn":
            "Customers without TechSupport or OnlineSecurity churn far more. **Action:** Offer 3-month free trial of these services.",
        "📌 Senior citizens need attention":
            "They churn at disproportionately high rates. **Action:** Dedicated senior support line and simplified plans.",
    }
    for title, detail in insights.items():
        with st.expander(title):
            st.markdown(detail)


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — PREDICT CHURN
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Predict Churn":
    st.header("🔮 Real-Time Churn Prediction")
    st.markdown("Enter customer details below to predict their churn probability.")

    try:
        rf_model, scaler, feature_names = load_model()
    except Exception as e:
        st.error(f"⚠️ Models not found. Run `python churn_analysis.py` first.\n\nError: {e}")
        st.stop()

    # Input form
    st.markdown("### Customer Details")
    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)

    with col2:
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multi_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])

    with col3:
        protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

    col4, col5 = st.columns(2)
    with col4:
        billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox("Payment Method",
                               ["Electronic check", "Mailed check",
                                "Bank transfer (automatic)", "Credit card (automatic)"])
    with col5:
        monthly = st.number_input("Monthly Charges ($)", 18.0, 120.0, 50.0, step=5.0)
        total = st.number_input("Total Charges ($)", 0.0, 9000.0,
                                float(tenure * monthly), step=50.0)

    # Build feature vector matching the trained model
    if st.button("🔮 Predict Churn", type="primary", use_container_width=True):
        # Create a dict with raw values
        raw = {
            "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner, "Dependents": dependents, "tenure": tenure,
            "PhoneService": phone, "MultipleLines": multi_lines,
            "InternetService": internet, "OnlineSecurity": security,
            "OnlineBackup": backup, "DeviceProtection": protection,
            "TechSupport": tech, "StreamingTV": tv, "StreamingMovies": movies,
            "Contract": contract, "PaperlessBilling": billing,
            "PaymentMethod": payment, "MonthlyCharges": monthly,
            "TotalCharges": total,
        }

        # Encode to match training
        input_df = pd.DataFrame([raw])

        # Binary encode
        binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
        for col in input_df.select_dtypes("object").columns:
            if input_df[col].nunique() <= 2 and set(input_df[col].values).issubset(binary_map.keys()):
                input_df[col] = input_df[col].map(binary_map)

        # One-hot encode remaining object columns
        input_df = pd.get_dummies(input_df, drop_first=True)

        # Scale numeric
        num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
        input_df[num_cols] = scaler.transform(input_df[num_cols])

        # Align with training features
        for feat in feature_names:
            if feat not in input_df.columns:
                input_df[feat] = 0
        input_df = input_df[feature_names]

        # Predict
        prob = rf_model.predict_proba(input_df)[0][1]
        pred = "WILL CHURN ⚠️" if prob >= 0.5 else "WILL STAY ✅"
        css_class = "high-risk" if prob >= 0.5 else "low-risk"

        st.markdown(f"""
        <div class="prediction-box {css_class}">
            Prediction: {pred}<br>
            <span style="font-size: 1rem; font-weight: 400;">
                Churn Probability: {prob:.1%}
            </span>
        </div>
        """, unsafe_allow_html=True)

        # Risk factors
        st.markdown("### 🔍 Risk Factors for This Customer")
        risk_factors = []
        if contract == "Month-to-month":
            risk_factors.append("⚠️ Month-to-month contract (highest churn risk)")
        if tenure < 12:
            risk_factors.append("⚠️ Low tenure — new customer, high churn window")
        if internet == "Fiber optic":
            risk_factors.append("⚠️ Fiber optic service (correlated with higher churn)")
        if payment == "Electronic check":
            risk_factors.append("⚠️ Electronic check payment (high churn segment)")
        if tech == "No":
            risk_factors.append("⚠️ No tech support subscription")
        if security == "No":
            risk_factors.append("⚠️ No online security subscription")
        if senior == "Yes":
            risk_factors.append("⚠️ Senior citizen (higher churn demographic)")
        if monthly > 70:
            risk_factors.append("⚠️ High monthly charges (>$70)")

        if risk_factors:
            for rf_item in risk_factors:
                st.markdown(f"- {rf_item}")
        else:
            st.success("✅ No major risk factors detected!")


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 — DATA EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📋 Data Explorer":
    st.header("📋 Data Explorer")
    try:
        df = load_data()
        df_clean = df.drop_duplicates()

        st.markdown(f"**Dataset:** {len(df_clean)} customers × {df_clean.shape[1]} features")

        # Filters
        col1, col2, col3 = st.columns(3)
        with col1:
            churn_filter = st.multiselect("Churn", ["Yes", "No"], default=["Yes", "No"])
        with col2:
            contract_filter = st.multiselect("Contract", df_clean["Contract"].unique().tolist(),
                                             default=df_clean["Contract"].unique().tolist())
        with col3:
            internet_filter = st.multiselect("Internet", df_clean["InternetService"].unique().tolist(),
                                             default=df_clean["InternetService"].unique().tolist())

        filtered = df_clean[
            (df_clean["Churn"].isin(churn_filter)) &
            (df_clean["Contract"].isin(contract_filter)) &
            (df_clean["InternetService"].isin(internet_filter))
        ]

        st.dataframe(filtered, use_container_width=True, height=500)
        st.markdown(f"Showing **{len(filtered)}** of **{len(df_clean)}** customers")

    except Exception as e:
        st.error(f"⚠️ Could not load data: {e}")

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#888; font-size:0.85rem;'>"
    "Built with ❤️ using Streamlit · Customer Churn Prediction Project"
    "</div>",
    unsafe_allow_html=True
)
