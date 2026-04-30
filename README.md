# 🩺 Diabetes Risk Predictor

A medical-style Streamlit web application that predicts whether a person may have diabetes based on patient health measurements. The app uses a trained machine learning model with saved preprocessing logic to generate quick screening results from user input.

> ⚠️ This application is for educational and screening support only. Model results are not a confirmed medical diagnosis and should be reviewed by a qualified doctor.

## 📸 Screenshots
<img width="859" height="911" alt="image" src="https://github.com/user-attachments/assets/ed8519a1-c5b7-4a19-9ba5-24e1399d83cc" />

<img width="641" height="897" alt="image" src="https://github.com/user-attachments/assets/92cc030e-cd7c-439a-b164-fd29dd3ca2db" />



## ✨ Key Features

- Medical-themed Streamlit frontend
- User-friendly health input form
- Diabetes / no diabetes prediction output
- Uses saved ML model artifacts
- Applies the same preprocessing used during training
- Shows next-step guidance when diabetes risk is predicted
- Includes medical disclaimer note
- Clean and simple interface for patient screening support

## 💡 Tech Stack

- UI -> Streamlit
- Backend -> Python
- ML Model -> Random Forest Classifier
- Preprocessing -> Scikit-learn ColumnTransformer
- Data Handling -> Pandas
- Model Persistence -> Joblib
- Dependency Management -> uv / pyproject.toml

## 📁 Project Structure

```text
diabetes_predictor/
│
├── app.py                         # Streamlit frontend and prediction logic
├── main.py                        # Optional Python entry point
├── ml_model_code.ipynb            # Model training and experimentation notebook
├── random_forest_diabetes_model.pkl # Trained Random Forest model
├── diabetes_preprocessor.pkl      # Saved preprocessing pipeline
├── diabetes_threshold.pkl         # Saved decision threshold
├── pyproject.toml                 # Project dependencies
├── uv.lock                        # Locked dependency versions
├── .python-version                # Python version file
├── .gitignore
└── README.md
```

## ⚙️ How It Works

### 1. User Input

Users enter patient health details such as:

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

### 2. Data Preparation

The app converts the form values into a Pandas DataFrame with the required feature order.

### 3. Preprocessing

The saved preprocessing pipeline transforms the input using the same preprocessing steps used during model training.

### 4. Prediction

The trained Random Forest model generates a diabetes risk prediction.

### 5. Result Display

The app displays a simple result:

- The person may have diabetes
- The person likely does not have diabetes

If diabetes is predicted, the app recommends consulting a doctor and confirming with clinical tests.

## 🖥️ Running the App Locally

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd diabetes_predictor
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
pip install streamlit pandas joblib scikit-learn
```

### 4. Run the Streamlit App

```bash
uv run streamlit run app.py
```

Or:

```bash
streamlit run app.py
```

### 5. Open in Browser

```text
http://localhost:8501
```

## 🎨 UI Preview

✔ Medical-style interface  
✔ Clean patient input form  
✔ Clear prediction output  
✔ Doctor consultation guidance  
✔ ML model disclaimer  
✔ Responsive Streamlit layout  

## 🧠 Model Inputs

The app currently uses these required features:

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

## 🛡️ Medical Disclaimer

This project provides ML model results only. It does not replace professional medical diagnosis, clinical testing, or treatment advice. Users should consult a qualified doctor for proper diagnosis and care.

## 🧪 Example Use Cases

- Diabetes screening support
- ML healthcare project demo
- Streamlit frontend for trained ML models
- Medical risk prediction prototype
- Student machine learning portfolio project
