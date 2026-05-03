# DiabetesPredict-AI

DiabetesPredict-AI is a Streamlit-based machine learning web app that predicts possible diabetes risk from patient health inputs such as glucose, HbA1c, BMI, blood pressure, cholesterol, and medical history. It also includes Groq-powered report photo analysis, so users can upload a medical report image and auto-fill visible values before running the prediction.

> Warning: This application is for educational and screening support only. Model results are not a confirmed medical diagnosis and should be reviewed by a qualified doctor.

## Screenshots

<img width="633" height="871" alt="image" src="https://github.com/user-attachments/assets/89a13aa7-c5fa-4ed5-807b-3be1ece88b94" />

## Key Features

- Medical-themed Streamlit frontend
- Groq vision-based report photo upload and analysis
- Auto-fills required prediction values from report images when visible
- Allows users to review and edit every Groq-filled value before prediction
- Manual health input form for missing or unclear report values
- Diabetes / no diabetes prediction output
- Uses saved ML model artifacts
- Applies the same preprocessing used during model training
- Shows next-step guidance when diabetes risk is predicted
- Includes medical disclaimer note
- Clean and simple interface for patient screening support

## Tech Stack

- UI: Streamlit
- Backend: Python
- AI Report Analysis: Groq API
- Vision Model: `meta-llama/llama-4-scout-17b-16e-instruct`
- ML Model: Random Forest Classifier
- Preprocessing: Scikit-learn ColumnTransformer
- Data Handling: Pandas
- Image Handling: Pillow
- Environment Variables: python-dotenv
- Model Persistence: Joblib
- Dependency Management: uv / pyproject.toml

## Project Structure

```text
diabetes_predictor/
|
|-- app.py                          # Streamlit frontend, Groq report analysis, and prediction logic
|-- main.py                         # Optional Python entry point
|-- ml_model_code.ipynb             # Model training and experimentation notebook
|-- random_forest_diabetes_model.pkl # Trained Random Forest model
|-- diabetes_preprocessor.pkl       # Saved preprocessing pipeline
|-- diabetes_threshold.pkl          # Saved decision threshold
|-- pyproject.toml                  # Project dependencies
|-- uv.lock                         # Locked dependency versions
|-- .python-version                 # Python version file
|-- .gitignore                      # Ignores local env files, logs, cache, and virtual environment
`-- README.md
```

## How It Works

### 1. User Input

Users can enter patient health details manually:

- HbA1c
- Fasting glucose
- Postprandial glucose
- Blood pressure
- BMI
- Insulin level
- Triglycerides
- HDL cholesterol
- Physical activity
- Age
- Waist-to-hip ratio
- Family history of diabetes
- Hypertension history

Users can also upload a clear photo of a medical report. The app sends the report image to Groq, extracts visible diabetes screening values, and fills the matching form fields automatically.

### 2. Groq Report Photo Analysis

When the user clicks **Analyze Photo**, the app:

- Reads the uploaded JPG, PNG, or WEBP report image
- Compresses large images with Pillow when needed
- Sends the image to Groq using a vision-capable model
- Requests structured JSON with the exact model input fields
- Treats missing or unclear values as `null`
- Converts yes/no fields such as family history and hypertension history into `1` or `0`
- Validates extracted values against accepted medical input ranges

### 3. Auto-Fill Review

Groq-filled values are placed into Streamlit session state and shown in the form. The user can review, correct, or manually enter any value before submitting the prediction.

### 4. Data Preparation

The app converts the final reviewed values into a Pandas DataFrame with the required feature order.

### 5. Preprocessing

The saved preprocessing pipeline transforms the input using the same preprocessing steps used during model training.

### 6. Prediction

The trained Random Forest model generates a diabetes risk probability and prediction using the saved decision threshold.

### 7. Result Display

The app displays a simple result:

- The person may have diabetes
- The person likely does not have diabetes

If diabetes is predicted, the app recommends consulting a doctor and confirming with clinical tests.

## Running the App Locally

### 1. Clone the Repository

```bash
git clone https://github.com/rohanmangale-da-ds/DiabetesPredict-AI.git
cd DiabetesPredict-AI
```

### 2. Create and Activate Virtual Environment

```bash
python -m venv .venv
```

For Windows:

```bash
.venv\Scripts\activate
```

For Mac/Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

Using uv:

```bash
uv sync
```

Or using pip:

```bash
pip install streamlit pandas joblib scikit-learn groq pillow python-dotenv
```

### 4. Configure Groq API Key

Create a local `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

The `.env` file is ignored by Git and should not be uploaded to GitHub. The app also supports `groq_api_key` as an environment variable name.

### 5. Run the Streamlit App

```bash
uv run streamlit run app.py
```

Or:

```bash
streamlit run app.py
```

### 6. Open in Browser

```text
http://localhost:8501
```

## UI Preview

- Medical-style interface
- Groq report photo upload section
- Auto-fill preview for extracted report values
- Clean patient input form
- Clear prediction output
- Doctor consultation guidance
- ML model disclaimer
- Responsive Streamlit layout

## Model Inputs

The app currently uses these required features. Groq tries to extract these same keys from uploaded report images:

```python
[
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
```

## Groq Notes

- The report photo feature requires a valid Groq API key.
- Uploaded images are used only for extracting visible health values through the configured Groq model.
- The app does not assume missing values. If Groq cannot read a value, the user can enter it manually.
- Groq output is validated before it is used in the prediction form.
- Users should always review extracted values before submitting the prediction.

## Medical Disclaimer

This project provides ML model results only. It does not replace professional medical diagnosis, clinical testing, or treatment advice. Groq report extraction may misread unclear images, so all auto-filled values should be checked before prediction. Users should consult a qualified doctor for proper diagnosis and care.

## Example Use Cases

- Diabetes screening support
- Report-photo-assisted health value entry
- ML healthcare project demo
- Streamlit frontend for trained ML models
- Medical risk prediction prototype
- Student machine learning portfolio project
