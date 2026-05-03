from pathlib import Path
import base64
import json
import os
from io import BytesIO

from dotenv import load_dotenv
from groq import Groq
import joblib
import pandas as pd
from PIL import Image, UnidentifiedImageError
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

DEFAULT_VALUES = {
    "hba1c": 5.7,
    "glucose_postprandial": 140.0,
    "glucose_fasting": 100.0,
    "family_history_diabetes": 0,
    "systolic_bp": 120.0,
    "hypertension_history": 0,
    "bmi": 24.5,
    "insulin_level": 90.0,
    "triglycerides": 150.0,
    "physical_activity_minutes_per_week": 150.0,
    "hdl_cholesterol": 50.0,
    "age": 35,
    "waist_to_hip_ratio": 0.90,
}

FIELD_LIMITS = {
    "hba1c": (3.0, 15.0),
    "glucose_postprandial": (70.0, 500.0),
    "glucose_fasting": (50.0, 350.0),
    "family_history_diabetes": (0, 1),
    "systolic_bp": (80.0, 240.0),
    "hypertension_history": (0, 1),
    "bmi": (10.0, 70.0),
    "insulin_level": (0.0, 500.0),
    "triglycerides": (30.0, 800.0),
    "physical_activity_minutes_per_week": (0.0, 1500.0),
    "hdl_cholesterol": (10.0, 150.0),
    "age": (1, 120),
    "waist_to_hip_ratio": (0.50, 1.50),
}

FIELD_LABELS = {
    "hba1c": "HbA1c (%)",
    "glucose_postprandial": "Postprandial Glucose (mg/dL)",
    "glucose_fasting": "Fasting Glucose (mg/dL)",
    "family_history_diabetes": "Family History of Diabetes",
    "systolic_bp": "Systolic Blood Pressure (mmHg)",
    "hypertension_history": "History of Hypertension",
    "bmi": "BMI",
    "insulin_level": "Insulin Level",
    "triglycerides": "Triglycerides (mg/dL)",
    "physical_activity_minutes_per_week": "Physical Activity (minutes/week)",
    "hdl_cholesterol": "HDL Cholesterol (mg/dL)",
    "age": "Age",
    "waist_to_hip_ratio": "Waist-to-Hip Ratio",
}

GROQ_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
MAX_GROQ_IMAGE_BYTES = 3_800_000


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


def get_groq_api_key():
    load_dotenv(BASE_DIR / ".env")
    return os.getenv("GROQ_API_KEY") or os.getenv("groq_api_key")


def prepare_image_data_url(uploaded_file):
    raw_bytes = uploaded_file.getvalue()
    mime_type = uploaded_file.type or "image/jpeg"

    if len(raw_bytes) <= MAX_GROQ_IMAGE_BYTES and mime_type in {"image/jpeg", "image/png", "image/webp"}:
        encoded = base64.b64encode(raw_bytes).decode("utf-8")
        return f"data:{mime_type};base64,{encoded}"

    try:
        image = Image.open(BytesIO(raw_bytes))
    except UnidentifiedImageError as exc:
        raise ValueError("Please upload a clear JPG, PNG, or WEBP photo of the report.") from exc

    image.thumbnail((1800, 1800))
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")

    quality = 88
    output = BytesIO()
    while quality >= 45:
        output.seek(0)
        output.truncate(0)
        image.save(output, format="JPEG", quality=quality, optimize=True)
        if output.tell() <= MAX_GROQ_IMAGE_BYTES:
            encoded = base64.b64encode(output.getvalue()).decode("utf-8")
            return f"data:image/jpeg;base64,{encoded}"
        quality -= 8

    raise ValueError("The uploaded image is too large. Please crop the report area and try again.")


def extract_json_object(text):
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Groq did not return usable JSON.")
    return json.loads(text[start : end + 1])


def normalize_binary(value):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"yes", "y", "true", "positive", "present", "1"}:
            return 1
        if normalized in {"no", "n", "false", "negative", "absent", "0"}:
            return 0
    return None


def clean_extracted_values(raw_values):
    cleaned = {}
    skipped = []

    for field in ALL_REQ_FEATURES:
        value = raw_values.get(field)
        if value in (None, ""):
            continue

        if field in {"family_history_diabetes", "hypertension_history"}:
            binary_value = normalize_binary(value)
            if binary_value is None:
                skipped.append(f"{FIELD_LABELS[field]} was unreadable")
                continue
            cleaned[field] = binary_value
            continue

        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            skipped.append(f"{FIELD_LABELS[field]} was not numeric")
            continue

        min_value, max_value = FIELD_LIMITS[field]
        if not min_value <= numeric_value <= max_value:
            skipped.append(f"{FIELD_LABELS[field]} was outside the accepted range")
            continue

        cleaned[field] = int(round(numeric_value)) if field == "age" else numeric_value

    return cleaned, skipped


def analyze_report_image(uploaded_file):
    api_key = get_groq_api_key()
    if not api_key:
        raise ValueError("Groq API key not found. Add GROQ_API_KEY or groq_api_key in .env.")

    image_data_url = prepare_image_data_url(uploaded_file)
    client = Groq(api_key=api_key)
    fields = ", ".join(ALL_REQ_FEATURES)
    prompt = f"""
Extract diabetes screening values from this medical report photo.
Return only a JSON object with these exact keys: {fields}.
Use numbers only for lab/vital values. For family_history_diabetes and hypertension_history,
use 1 for yes/present and 0 for no/absent. If a value is not visible or cannot be inferred
from the report, use null. Do not calculate a value unless the report explicitly gives enough
information, and do not include units or commentary.
"""

    completion = client.chat.completions.create(
        model=GROQ_VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ],
        temperature=0,
        max_completion_tokens=900,
        response_format={"type": "json_object"},
    )

    content = completion.choices[0].message.content or "{}"
    raw_values = extract_json_object(content)
    return clean_extracted_values(raw_values)


st.set_page_config(
    page_title="DiabetesPredict-AI",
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
        <h1>DiabetesPredict-AI</h1>
        <p>
            Predict possible diabetes risk from patient health inputs such as glucose,
            HbA1c, BMI, blood pressure, cholesterol, and medical history. Upload a report
            photo to auto-fill values, then review and edit them before prediction.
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

if "field_values" not in st.session_state:
    st.session_state.field_values = DEFAULT_VALUES.copy()

st.markdown('<div class="section-title">Auto-fill from Report Photo</div>', unsafe_allow_html=True)
upload_col, action_col = st.columns([2, 1])
with upload_col:
    report_photo = st.file_uploader(
        "Upload a clear report photo",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=False,
    )
with action_col:
    st.write("")
    analyze_photo = st.button(
        "Analyze Photo",
        type="secondary",
        disabled=report_photo is None,
        use_container_width=True,
    )

if analyze_photo and report_photo is not None:
    with st.spinner("Reading report with Groq..."):
        try:
            extracted_values, skipped_values = analyze_report_image(report_photo)
        except Exception as exc:
            st.error(f"Could not analyze the report photo: {exc}")
        else:
            if extracted_values:
                st.session_state.field_values.update(extracted_values)
                st.success(
                    f"Filled {len(extracted_values)} value(s). Please review and edit anything that looks off."
                )
                with st.expander("Values filled from photo", expanded=True):
                    preview_values = {
                        FIELD_LABELS[field]: (
                            "Yes" if value == 1 else "No"
                        )
                        if field in {"family_history_diabetes", "hypertension_history"}
                        else value
                        for field, value in extracted_values.items()
                    }
                    st.dataframe(pd.DataFrame([preview_values]), use_container_width=True)
            else:
                st.warning("No matching diabetes prediction values were found in the photo.")

            if skipped_values:
                st.info("Some detected values were skipped: " + "; ".join(skipped_values))

with st.form("diabetes_prediction_form"):
    st.markdown('<div class="section-title">Patient Health Details</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Glucose and body profile**")
        hba1c = st.number_input(
            "HbA1c (%)",
            min_value=3.0,
            max_value=15.0,
            value=float(st.session_state.field_values["hba1c"]),
            step=0.1,
        )
        glucose_fasting = st.number_input(
            "Fasting Glucose (mg/dL)",
            min_value=50.0,
            max_value=350.0,
            value=float(st.session_state.field_values["glucose_fasting"]),
            step=1.0,
        )
        glucose_postprandial = st.number_input(
            "Postprandial Glucose (mg/dL)",
            min_value=70.0,
            max_value=500.0,
            value=float(st.session_state.field_values["glucose_postprandial"]),
            step=1.0,
        )
        systolic_bp = st.number_input(
            "Systolic Blood Pressure (mmHg)",
            min_value=80.0,
            max_value=240.0,
            value=float(st.session_state.field_values["systolic_bp"]),
            step=1.0,
        )
        bmi = st.number_input(
            "BMI", min_value=10.0, max_value=70.0, value=float(st.session_state.field_values["bmi"]), step=0.1
        )
        age = st.number_input(
            "Age", min_value=1, max_value=120, value=int(st.session_state.field_values["age"]), step=1
        )
        waist_to_hip_ratio = st.number_input(
            "Waist-to-Hip Ratio",
            min_value=0.50,
            max_value=1.50,
            value=float(st.session_state.field_values["waist_to_hip_ratio"]),
            step=0.01,
        )

    with col2:
        st.markdown("**Cardiometabolic and history**")
        insulin_level = st.number_input(
            "Insulin Level",
            min_value=0.0,
            max_value=500.0,
            value=float(st.session_state.field_values["insulin_level"]),
            step=1.0,
        )
        triglycerides = st.number_input(
            "Triglycerides (mg/dL)",
            min_value=30.0,
            max_value=800.0,
            value=float(st.session_state.field_values["triglycerides"]),
            step=1.0,
        )
        hdl_cholesterol = st.number_input(
            "HDL Cholesterol (mg/dL)",
            min_value=10.0,
            max_value=150.0,
            value=float(st.session_state.field_values["hdl_cholesterol"]),
            step=1.0,
        )
        physical_activity_minutes_per_week = st.number_input(
            "Physical Activity (minutes/week)",
            min_value=0.0,
            max_value=1500.0,
            value=float(st.session_state.field_values["physical_activity_minutes_per_week"]),
            step=10.0,
        )
        family_history_diabetes = st.selectbox(
            "Family History of Diabetes",
            ["No", "Yes"],
            index=int(st.session_state.field_values["family_history_diabetes"]),
        )
        hypertension_history = st.selectbox(
            "History of Hypertension",
            ["No", "Yes"],
            index=int(st.session_state.field_values["hypertension_history"]),
        )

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
    st.session_state.field_values.update(user_values)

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
            <strong>Note:</strong> This is an ML model result and not a confirmed
            medical diagnosis. Please consult a qualified doctor for proper clinical
            diagnosis and treatment advice.
        </div>
        """,
        unsafe_allow_html=True,
    )
