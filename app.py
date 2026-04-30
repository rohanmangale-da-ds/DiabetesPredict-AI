from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "random_forest_diabetes_model.pkl"
PREPROCESSOR_PATH = BASE_DIR / "diabetes_preprocessor.pkl"
THRESHOLD_PATH = BASE_DIR / "diabetes_threshold.pkl"

ALL_REQ_FEATURES = [
    "hba1c",
    "glucose_postprandial",
    "glucose_fasting",
    "family_history_diabetes",
    "systolic_bp",
    "hypertension_history",
    "bmi",
    "insulin_level",
    "triglycerides",
    "physical_activity_minutes_per_week",
    "hdl_cholesterol",
    "age",
    "waist_to_hip_ratio",
]


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    threshold = joblib.load(THRESHOLD_PATH)
    return model, preprocessor, threshold


def build_input_frame(values):
    return pd.DataFrame([{feature: values[feature] for feature in ALL_REQ_FEATURES}])


def predict_diabetes_risk(input_df, model, preprocessor, threshold):
    processed_input = preprocessor.transform(input_df)
    probability = model.predict_proba(processed_input)[0][1]
    prediction = int(probability >= threshold)
    return probability, prediction


st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon=":material/monitor_heart:",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(34, 197, 94, 0.12), transparent 30rem),
            linear-gradient(180deg, #f7fbff 0%, #eef7f6 100%);
        color: #102a43;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        background: linear-gradient(135deg, #0f766e 0%, #0ea5a4 52%, #2563eb 100%);
        border-radius: 8px;
        color: white;
        padding: 2rem;
        box-shadow: 0 18px 45px rgba(15, 118, 110, 0.22);
        margin-bottom: 1.5rem;
    }

    .hero-label {
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.08rem;
        text-transform: uppercase;
        opacity: 0.9;
        margin-bottom: 0.4rem;
    }

    .hero h1 {
        color: white;
        font-size: clamp(2rem, 4vw, 3.4rem);
        line-height: 1.05;
        margin: 0 0 0.7rem 0;
        letter-spacing: 0;
    }

    .hero p {
        max-width: 760px;
        color: rgba(255, 255, 255, 0.92);
        font-size: 1.06rem;
        margin: 0;
    }

    .section-title {
        color: #0f3d3e;
        font-size: 1.25rem;
        font-weight: 750;
        margin: 0.4rem 0 0.8rem;
    }

    div[data-testid="stForm"],
    div[data-testid="stForm"] label,
    div[data-testid="stForm"] p {
        color: #102a43;
    }

    div[data-testid="stForm"] [data-testid="stMarkdownContainer"] strong {
        color: #0f3d3e;
    }

    div[data-testid="stForm"] {
        background: rgba(255, 255, 255, 0.92);
        border: 1px solid #d7e8e8;
        border-radius: 8px;
        padding: 1.2rem;
        box-shadow: 0 12px 30px rgba(29, 78, 216, 0.08);
    }

    div[data-baseweb="select"] > div {
        background-color: #ffffff;
        border: 1px solid #b9d5d5;
        color: #102a43;
    }

    div[data-baseweb="select"] span,
    div[data-baseweb="select"] svg {
        color: #102a43;
        fill: #102a43;
    }

    div[data-baseweb="popover"] li,
    div[data-baseweb="popover"] div {
        color: #102a43;
        background-color: #ffffff;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #dbeafe;
        border-left: 5px solid #0ea5a4;
        border-radius: 8px;
        padding: 1rem;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.06);
    }

    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricLabel"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #102a43;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-weight: 800;
    }

    .result-box {
        background: white;
        border: 1px solid #d7e8e8;
        border-radius: 8px;
        padding: 1.1rem 1.2rem;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.07);
        margin-top: 1rem;
    }

    .result-title {
        font-size: 1.35rem;
        font-weight: 800;
        margin-bottom: 0.4rem;
    }

    .positive {
        color: #b42318;
    }

    .negative {
        color: #067647;
    }

    .next-steps {
        background: #effaf7;
        border-left: 5px solid #0f766e;
        border-radius: 8px;
        padding: 1rem;
        margin-top: 0.8rem;
        color: #164e48;
    }

    .note {
        color: #52677a;
        font-size: 0.92rem;
    }

    .stButton > button {
        border-radius: 8px;
        min-height: 2.8rem;
        font-weight: 750;
        background: #0f766e;
        border-color: #0f766e;
    }

    .stButton > button:hover {
        background: #115e59;
        border-color: #115e59;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <div class="hero-label">Clinical decision support</div>
        <h1>Diabetes Risk Predictor</h1>
        <p>
            Enter patient health measurements to estimate diabetes risk with a trained
            machine learning model. This tool is for screening support and should be
            confirmed with medical testing.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    rf_model, preprocessor_reduced, threshold = load_artifacts()
except FileNotFoundError as exc:
    st.error(f"Missing model artifact: {exc.filename}")
    st.stop()

with st.form("diabetes_prediction_form"):
    st.markdown('<div class="section-title">Patient Health Details</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Glucose and body profile**")
        hba1c = st.number_input("HbA1c (%)", min_value=3.0, max_value=15.0, value=5.7, step=0.1)
        glucose_fasting = st.number_input(
            "Fasting Glucose (mg/dL)", min_value=50.0, max_value=350.0, value=100.0, step=1.0
        )
        glucose_postprandial = st.number_input(
            "Postprandial Glucose (mg/dL)", min_value=70.0, max_value=500.0, value=140.0, step=1.0
        )
        systolic_bp = st.number_input(
            "Systolic Blood Pressure (mmHg)", min_value=80.0, max_value=240.0, value=120.0, step=1.0
        )
        bmi = st.number_input("BMI", min_value=10.0, max_value=70.0, value=24.5, step=0.1)
        age = st.number_input("Age", min_value=1, max_value=120, value=35, step=1)
        waist_to_hip_ratio = st.number_input(
            "Waist-to-Hip Ratio", min_value=0.50, max_value=1.50, value=0.90, step=0.01
        )

    with col2:
        st.markdown("**Cardiometabolic and history**")
        insulin_level = st.number_input(
            "Insulin Level", min_value=0.0, max_value=500.0, value=90.0, step=1.0
        )
        triglycerides = st.number_input(
            "Triglycerides (mg/dL)", min_value=30.0, max_value=800.0, value=150.0, step=1.0
        )
        hdl_cholesterol = st.number_input(
            "HDL Cholesterol (mg/dL)", min_value=10.0, max_value=150.0, value=50.0, step=1.0
        )
        physical_activity_minutes_per_week = st.number_input(
            "Physical Activity (minutes/week)", min_value=0.0, max_value=1500.0, value=150.0, step=10.0
        )
        family_history_diabetes = st.selectbox("Family History of Diabetes", ["No", "Yes"])
        hypertension_history = st.selectbox("History of Hypertension", ["No", "Yes"])

    st.markdown(
        '<p class="note">The result is generated from ML model and is not a medical diagnosis.</p>',
        unsafe_allow_html=True,
    )
    submitted = st.form_submit_button("Predict Risk", type="primary")

if submitted:
    user_values = {
        "hba1c": hba1c,
        "glucose_postprandial": glucose_postprandial,
        "glucose_fasting": glucose_fasting,
        "family_history_diabetes": int(family_history_diabetes == "Yes"),
        "systolic_bp": systolic_bp,
        "hypertension_history": int(hypertension_history == "Yes"),
        "bmi": bmi,
        "insulin_level": insulin_level,
        "triglycerides": triglycerides,
        "physical_activity_minutes_per_week": physical_activity_minutes_per_week,
        "hdl_cholesterol": hdl_cholesterol,
        "age": age,
        "waist_to_hip_ratio": waist_to_hip_ratio,
    }

    input_df = build_input_frame(user_values)
    probability, prediction = predict_diabetes_risk(
        input_df,
        rf_model,
        preprocessor_reduced,
        threshold,
    )

    st.markdown('<div class="section-title">Prediction Result</div>', unsafe_allow_html=True)

    result_class = "positive" if prediction else "negative"
    result_text = (
        "Prediction: The person may have diabetes."
        if prediction
        else "Prediction: The person likely does not have diabetes."
    )
    st.markdown(
        f"""
        <div class="result-box">
            <div class="result-title {result_class}">{result_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if prediction:
        st.markdown(
            """
            <div class="next-steps">
                <strong>What to do next:</strong><br>
                Book an appointment with a doctor or diabetologist. Confirm the result with
                clinical tests such as fasting glucose, HbA1c, or an oral glucose tolerance
                test. Do not start or change medicines based only on this prediction.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.progress(min(max(probability, 0.0), 1.0))

    with st.expander("View submitted model input"):
        st.dataframe(input_df, use_container_width=True)

    st.markdown(
        """
        <div class="next-steps">
            <strong>Note:</strong> These are ML model results and are not a confirmed
            medical diagnosis. Please consult a qualified doctor for proper clinical
            diagnosis and treatment advice.
        </div>
        """,
        unsafe_allow_html=True,
    )
