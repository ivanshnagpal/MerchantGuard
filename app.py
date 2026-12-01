
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="MerchantGuard | Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. PROFESSIONAL FINTECH DESIGN
# =========================================================

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #081426 0%, #101f35 100%);
        color: #f1f5f9;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stSidebar"] {
        background: #101d31;
        border-right: 1px solid #263b59;
    }

    .block-container {
        max-width: 1250px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, p, label {
        color: #f1f5f9 !important;
    }

    .hero {
        background: linear-gradient(110deg, #12345a, #15518a);
        border: 1px solid #28639a;
        padding: 30px;
        border-radius: 20px;
        margin-bottom: 24px;
        box-shadow: 0 8px 30px rgba(0,0,0,.2);
    }

    .hero h1 {
        font-size: 40px;
        margin: 0;
        color: white !important;
    }

    .hero p {
        color: #d4e8ff !important;
        margin-top: 8px;
        font-size: 16px;
    }

    .metric-card {
        background: #172941;
        border: 1px solid #2c4565;
        border-radius: 16px;
        padding: 20px;
        min-height: 115px;
    }

    .metric-label {
        color: #a9bed8;
        font-size: 13px;
        margin-bottom: 10px;
    }

    .metric-value {
        color: #ffffff;
        font-size: 27px;
        font-weight: 700;
    }

    .section-heading {
        font-size: 21px;
        font-weight: 700;
        color: #e8f2ff;
        margin-top: 22px;
        margin-bottom: 12px;
    }

    div[data-testid="stForm"] {
        background: #14253c;
        padding: 24px;
        border: 1px solid #304967;
        border-radius: 18px;
    }

    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div {
        background: #20344e;
        border-color: #405a79;
    }

    div.stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(90deg, #1477e8, #13a6d8);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        padding: 12px 20px;
        min-height: 48px;
    }

    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        background: #0c64bd;
        color: white;
        border: none;
    }

    .result-card {
        background: #172941;
        border: 1px solid #365578;
        border-radius: 18px;
        padding: 25px;
        margin-top: 20px;
    }

    .small-note {
        color: #a9bed8;
        font-size: 13px;
    }

    hr {
        border-color: #304967;
    }
</style>
""", unsafe_allow_html=True)

# =========================================================
# 3. LOAD SAVED MODEL
# =========================================================

@st.cache_resource
def load_model():
    model_path = "models/merchantguard_logistic_regression.pkl"

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    artifact = joblib.load(model_path)

    return (
        artifact["preprocessor"],
        artifact["model"],
        artifact["feature_columns"]
    )


try:
    preprocessor, model, feature_columns = load_model()
except Exception as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()

# =========================================================
# 4. SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("## 🛡️ MerchantGuard")
    st.caption("Machine Learning-Based Fraud Risk Scoring for Merchant Onboarding")

    st.divider()

    st.markdown("### Navigation")
    page = st.radio(
        "Select page",
        ["Risk Assessment", "About MerchantGuard"]
    )

    st.divider()

    st.markdown("### Model Information")
    st.write("**Algorithm:** Logistic Regression")
    st.write(f"**Input features:** {len(feature_columns)}")
    st.write("**Dataset:** Bank Account Fraud")
    st.write("**Test PR-AUC:** 0.1611")
    st.write("**Test recall at 5% batch review:** 46.92%")
    st.write("**Review capacity studied:** 5%")

    st.divider()


# =========================================================
# 5. MAIN HEADER
# =========================================================


st.markdown("""
<style>

/* =====================================
   GLOBAL FONT: TIMES NEW ROMAN
===================================== */

html, body, [class*="css"], .stApp,
div, p, span, label, input, button,
textarea, select, option {
    font-family: "Times New Roman", Times, serif !important;
}

.stApp {
    background: linear-gradient(135deg, #081426 0%, #101f35 100%);
    color: #F1F5F9;
}

/* =====================================
   MAIN PAGE TITLE
===================================== */

.hero h1 {
    font-family: "Times New Roman", Times, serif !important;
    font-size: 38px !important;
    font-weight: bold !important;
    color: #60A5FA !important;
    letter-spacing: 1px;
}

.hero p {
    font-size: 17px !important;
    color: #E2EFFF !important;
}

/* =====================================
   SECTION HEADINGS
===================================== */

h2 {
    font-family: "Times New Roman", Times, serif !important;
    font-size: 27px !important;
    font-weight: bold !important;
    color: #22D3EE !important;
    border-bottom: 2px solid #28517B;
    padding-bottom: 8px;
}

h3 {
    font-family: "Times New Roman", Times, serif !important;
    font-size: 21px !important;
    font-weight: bold !important;
    color: #FBBF24 !important;
}

h4 {
    font-family: "Times New Roman", Times, serif !important;
    font-size: 17px !important;
    font-weight: bold !important;
    color: #93C5FD !important;
}

/* =====================================
   BODY TEXT
===================================== */

p, li, label {
    font-family: "Times New Roman", Times, serif !important;
    font-size: 16px !important;
    line-height: 1.65 !important;
    color: #F1F5F9 !important;
}

/* =====================================
   SIDEBAR
===================================== */

[data-testid="stSidebar"] {
    background: #101D31;
    border-right: 1px solid #263B59;
}

[data-testid="stSidebar"] h2 {
    color: #60A5FA !important;
    border-bottom: none;
    font-size: 25px !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #DCEBFA !important;
}

/* =====================================
   HERO BANNER
===================================== */

.hero {
    background: linear-gradient(110deg, #12345A, #15518A);
    border: 1px solid #28639A;
    padding: 30px;
    border-radius: 20px;
    margin-bottom: 24px;
    box-shadow: 0 8px 30px rgba(0,0,0,.2);
}

/* =====================================
   METRIC CARDS
===================================== */

.metric-card {
    background: #172941;
    border: 1px solid #2C4565;
    border-radius: 16px;
    padding: 20px;
    min-height: 115px;
}

.metric-label {
    color: #A9BED8;
    font-size: 14px;
}

.metric-value {
    color: #60A5FA;
    font-size: 27px;
    font-weight: bold;
}

/* =====================================
   FORM AND INPUTS
===================================== */

div[data-testid="stForm"] {
    background: #14253C;
    padding: 24px;
    border: 1px solid #304967;
    border-radius: 18px;
}

div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background: #20344E;
    border-color: #405A79;
}

/* =====================================
   BUTTONS
===================================== */

div.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(90deg, #1477E8, #13A6D8);
    color: white;
    border: none;
    border-radius: 10px;
    font-family: "Times New Roman", Times, serif !important;
    font-size: 17px !important;
    font-weight: bold;
    padding: 12px 20px;
}

div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: #0C64BD;
    color: white;
}

/* =====================================
   TABLES
===================================== */

[data-testid="stDataFrame"] {
    border: 1px solid #304967;
    border-radius: 10px;
}

/* =====================================
   METRICS AND ALERTS
===================================== */

div[data-testid="stMetric"] {
    background: #172941;
    border: 1px solid #2C4565;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

/* =====================================
   PAGE SPACING
===================================== */

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

hr {
    border-color: #304967;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 6. RISK ASSESSMENT PAGE
# =========================================================

if page == "Risk Assessment":

    st.markdown(
        '<div class="section-heading">Platform Overview</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Selected Model</div>
            <div class="metric-value">Logistic Regression</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Test PR-AUC</div>
            <div class="metric-value">0.1611</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Test Recall at 5% Review</div>
            <div class="metric-value">46.92%</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Test Precision at 5% Review</div>
            <div class="metric-value">13.83%</div>
        </div>
        """, unsafe_allow_html=True)

    st.caption(
        "Historical batch-test results: 4,843 of 96,843 applications were "
        "ranked for review; 670 fraud cases were identified. These metrics "
        "describe a batch-level top-5% review policy, not an individual "
        "application decision threshold."
    )

    st.markdown("---")

    st.markdown(
        '<div class="section-heading">Risk Intelligence Platform </div>',
        unsafe_allow_html=True
    )

    st.write(
    "Enter merchant application details to assess fraud risk "
    "and support informed manual-review decisions."
)

    # =====================================================
    # 7. APPLICATION INPUT FORM
    # =====================================================

    with st.form("merchant_application_form"):

        left, right = st.columns(2)

        with left:

            st.markdown("### 👤 Applicant Information")

            income = st.number_input(
                "Income (dataset scale 0.1–0.9)",
                min_value=0.1,
                max_value=0.9,
                value=0.5,
                step=0.1,
                format="%.1f",
                help="Income is a normalised value between 0.1 and 0.9 in the training data."
            )

            customer_age = st.selectbox(
                "Customer age (decade bucket)",
                [10, 20, 30, 40, 50, 60, 70, 80, 90],
                index=2,
                help="The training data records age in decade buckets only."
            )

            name_email_similarity = st.slider(
                "Name-email similarity",
                min_value=0.0,
                max_value=1.0,
                value=0.50
            )

            payment_type = st.selectbox(
                "Payment type",
                ["AA", "AB", "AC", "AD", "AE"]
            )

            employment_status = st.selectbox(
                "Employment status",
                ["CA", "CB", "CC", "CD", "CE", "CF", "CG"]
            )

            housing_status = st.selectbox(
                "Housing status",
                ["BA", "BB", "BC", "BD", "BE", "BF", "BG"]
            )

            prev_address_months_count_input = st.number_input(
                "Previous address history (months)",
                min_value=0,
                value=12
            )
            prev_address_missing = st.checkbox(
                "Previous address history unavailable (ignores the value above)",
                value=False,
                help="Sends a missing value (training-time median imputation) plus the missingness indicator, as in training."
            )
            prev_address_months_count = np.nan if prev_address_missing else prev_address_months_count_input

            current_address_months_count_input = st.number_input(
                "Current address history (months)",
                min_value=0,
                value=12
            )
            current_address_missing = st.checkbox(
                "Current address history unavailable (ignores the value above)",
                value=False,
                help="Sends a missing value (training-time median imputation) plus the missingness indicator, as in training."
            )
            current_address_months_count = np.nan if current_address_missing else current_address_months_count_input

            bank_months_count_input = st.number_input(
                "Bank history (months)",
                min_value=0,
                value=12
            )
            bank_history_missing = st.checkbox(
                "Bank history unavailable (ignores the value above)",
                value=False,
                help="Sends a missing value (training-time median imputation) plus the missingness indicator, as in training."
            )
            bank_months_count = np.nan if bank_history_missing else bank_months_count_input

            has_other_cards = st.selectbox(
                "Has other cards?",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        with right:

            st.markdown("### 💻 Digital & Behavioural Information")

            email_is_free = st.selectbox(
                "Free email?",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

            phone_home_valid = st.selectbox(
                "Home phone valid?",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

            phone_mobile_valid = st.selectbox(
                "Mobile phone valid?",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

            foreign_request = st.selectbox(
                "Foreign request?",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

            source = st.selectbox(
                "Application source",
                ["INTERNET", "TELEAPP"]
            )

            device_os = st.selectbox(
                "Device operating system",
                ["windows", "macintosh", "linux", "x11", "other"]
            )

            zip_count_4w = st.number_input(
                "ZIP count in 4 weeks",
                min_value=0,
                value=1263,
                help="Training data: median 1,263; 5th–95th percentile 478–3,677."
            )

            velocity_6h = st.number_input(
                "Velocity in 6 hours",
                min_value=0.0,
                value=5320.0,
                help="Training data: median ≈5,320; 5th–95th percentile ≈1,273–11,235."
            )

            velocity_24h = st.number_input(
                "Velocity in 24 hours",
                min_value=0.0,
                value=4750.0,
                help="Training data: median ≈4,750; 5th–95th percentile ≈2,573–7,349."
            )

            velocity_4w = st.number_input(
                "Velocity in 4 weeks",
                min_value=0.0,
                value=4913.0,
                help="Training data: median ≈4,913; 5th–95th percentile ≈3,118–6,458."
            )

            bank_branch_count_8w = st.number_input(
                "Bank branch count in 8 weeks",
                min_value=0,
                value=9,
                help="Training data: median 9; 5th–95th percentile 0–1,463 (heavily skewed)."
            )

            date_of_birth_distinct_emails_4w = st.number_input(
                "Distinct DOB emails in 4 weeks",
                min_value=0,
                value=9,
                help="Training data: median 9; 5th–95th percentile 2–19."
            )

            device_distinct_emails_8w = st.number_input(
                "Device distinct emails in 8 weeks",
                min_value=0,
                value=1
            )

        st.markdown("---")

        submitted = st.form_submit_button(
            "🔍 Assess Application Risk",
            use_container_width=True
        )

    # =====================================================
    # 8. MODEL PREDICTION
    # =====================================================

    if submitted:

        application = {
            "income": income,
            "name_email_similarity": name_email_similarity,
            "prev_address_months_count": prev_address_months_count,
            "current_address_months_count": current_address_months_count,
            "customer_age": customer_age,
            "payment_type": payment_type,
            "zip_count_4w": zip_count_4w,
            "velocity_6h": velocity_6h,
            "velocity_24h": velocity_24h,
            "velocity_4w": velocity_4w,
            "bank_branch_count_8w": bank_branch_count_8w,
            "date_of_birth_distinct_emails_4w": date_of_birth_distinct_emails_4w,
            "employment_status": employment_status,
            "email_is_free": email_is_free,
            "housing_status": housing_status,
            "phone_home_valid": phone_home_valid,
            "phone_mobile_valid": phone_mobile_valid,
            "bank_months_count": bank_months_count,
            "has_other_cards": has_other_cards,
            "foreign_request": foreign_request,
            "source": source,
            "device_os": device_os,
            "device_distinct_emails_8w": device_distinct_emails_8w,
            "prev_address_months_count_was_missing": int(prev_address_missing),
            "current_address_months_count_was_missing": int(current_address_missing),
            "bank_months_count_was_missing": int(bank_history_missing)
        }

        try:

            input_df = pd.DataFrame([application])

            # Enforce the exact saved model feature order.
            # This also detects feature-name mismatches.
            missing_features = [
                col for col in feature_columns
                if col not in input_df.columns
            ]

            extra_features = [
                col for col in input_df.columns
                if col not in feature_columns
            ]

            if missing_features or extra_features:
                st.error(
                    "The application form does not exactly match "
                    "the model's training features."
                )

                if missing_features:
                    st.write("Missing model features:", missing_features)

                if extra_features:
                    st.write("Unexpected form features:", extra_features)

                st.stop()

            input_df = input_df[feature_columns]

            transformed_input = preprocessor.transform(input_df)

            probability = model.predict_proba(
                transformed_input
            )[0, 1]

            st.markdown("---")

            st.markdown(
                '<div class="section-heading">Risk Assessment Result</div>',
                unsafe_allow_html=True
            )

            result_col1, result_col2 = st.columns(2)

            with result_col1:
                st.metric(
                    "Uncalibrated model risk score",
                    f"{probability:.2%}"
                )

            with result_col2:
                st.metric(
                    "Model",
                    "Logistic Regression"
                )

            st.progress(float(probability))

            if probability >= 0.50:
                st.error("High model score")
            elif probability >= 0.20:
                st.warning("Elevated model score")
            else:
                st.success("Lower model score")

            st.info(
                "This is an uncalibrated model risk score, not a calibrated "
                "real-world fraud probability. The 20% and 50% display "
                "bands are illustrative only; they are not validated "
                "decision thresholds."
            )

            st.markdown(
                """
                **Important:** The model's test performance was measured
                using a top-5% ranking of a batch of applications.
                A single application's score cannot by itself determine
                whether it belongs in that top-5% queue. The queue depends
                on the scores of the other applications in the same batch.
                """
            )

        except Exception as error:
            st.error(f"Prediction could not be completed: {error}")

# =========================================================
# 9. ABOUT PAGE
# =========================================================


elif page == "About MerchantGuard":

    st.markdown("## About MerchantGuard")

    report_file = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "reports",
        "final_project_report.md"
    )

    try:
        with open(report_file, "r", encoding="utf-8") as file:
            final_report = file.read()

        st.markdown(final_report)

    except FileNotFoundError:
        st.error(
            "The final report file was not found. "
            "Please make sure reports/final_project_report.md "
            "exists in the MerchantGuard project folder."
        )
