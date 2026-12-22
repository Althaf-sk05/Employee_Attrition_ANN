import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

BASE_DIR = Path(__file__).parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

st.set_page_config(page_title="Employee Attrition Prediction", page_icon="👥", layout="wide")

@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model(ARTIFACT_DIR / "ann_model.keras")
    preprocessor = joblib.load(ARTIFACT_DIR / "preprocessor.pkl")
    with open(ARTIFACT_DIR / "model_metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, preprocessor, metadata

st.title("👥 Employee Attrition Prediction System")
st.caption("Artificial Neural Network · HR Analytics · Binary Classification")
st.write("Enter employee and workplace details to estimate the model's probability that the employee belongs to the **Left** class.")

try:
    model, preprocessor, metadata = load_assets()
except Exception as exc:
    st.error("Model artifacts could not be loaded. Run the notebook through its final save-artifacts section first.")
    st.code(str(exc))
    st.stop()

# Category options are from the supplied CSV. Keep the same strings as training.
options = {
    "Gender": ["Female", "Male"],
    "Job Role": ["Education", "Finance", "Healthcare", "Media", "Technology"],
    "Work-Life Balance": ["Excellent", "Good", "Fair", "Poor"],
    "Job Satisfaction": ["High", "Low", "Medium", "Very High"],
    "Performance Rating": ["Average", "Below Average", "High", "Low"],
    "Overtime": ["No", "Yes"],
    "Education Level": ["Associate Degree", "Bachelor’s Degree", "High School", "Master’s Degree", "PhD"],
    "Marital Status": ["Divorced", "Married", "Single"],
    "Job Level": ["Entry", "Mid", "Senior"],
    "Company Size": ["Large", "Medium", "Small"],
    "Remote Work": ["No", "Yes"],
    "Leadership Opportunities": ["No", "Yes"],
    "Innovation Opportunities": ["No", "Yes"],
    "Company Reputation": ["Excellent", "Fair", "Good", "Poor"],
    "Employee Recognition": ["High", "Low", "Medium", "Very High"]
}

st.sidebar.header("About this model")
st.sidebar.markdown("**Model:** Artificial Neural Network  \n**Task:** Binary classification  \n**Target:** Attrition  \n**Positive class:** Left")
st.sidebar.metric("Model decision threshold", f"{metadata.get('threshold', 0.5):.2f}")
st.sidebar.caption("Predictions are estimates from the training dataset, not certainty or causal explanations.")

# Input controls follow the actual CSV schema (Employee ID is intentionally omitted).
with st.form("employee_inputs"):
    st.subheader("1. Employee profile")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age", min_value=18, max_value=59, value=35, step=1)
        gender = st.selectbox("Gender", options["Gender"])
        marital = st.selectbox("Marital Status", options["Marital Status"])
        education = st.selectbox("Education Level", options["Education Level"])
        dependents = st.number_input("Number of Dependents", min_value=0, max_value=6, value=1, step=1)
    with c2:
        years_company = st.number_input("Years at Company", min_value=1, max_value=51, value=8, step=1)
        company_tenure = st.number_input("Company Tenure", min_value=2, max_value=128, value=40, step=1)
        job_role = st.selectbox("Job Role", options["Job Role"])
        job_level = st.selectbox("Job Level", options["Job Level"])
        promotions = st.number_input("Number of Promotions", min_value=0, max_value=4, value=1, step=1)
    with c3:
        income = st.number_input("Monthly Income", min_value=1316, max_value=16149, value=6000, step=100)
        distance = st.number_input("Distance from Home", min_value=1, max_value=99, value=25, step=1)
        company_size = st.selectbox("Company Size", options["Company Size"])
        remote = st.selectbox("Remote Work", options["Remote Work"])

    st.divider()
    st.subheader("2. Job experience and workplace")
    c1, c2, c3 = st.columns(3)
    with c1:
        work_life = st.selectbox("Work-Life Balance", options["Work-Life Balance"])
        satisfaction = st.selectbox("Job Satisfaction", options["Job Satisfaction"])
        performance = st.selectbox("Performance Rating", options["Performance Rating"])
        overtime = st.selectbox("Overtime", options["Overtime"])
    with c2:
        leadership = st.selectbox("Leadership Opportunities", options["Leadership Opportunities"])
        innovation = st.selectbox("Innovation Opportunities", options["Innovation Opportunities"])
        reputation = st.selectbox("Company Reputation", options["Company Reputation"])
    with c3:
        recognition = st.selectbox("Employee Recognition", options["Employee Recognition"])

    submitted = st.form_submit_button("Predict Attrition", type="primary", use_container_width=True)

if submitted:
    row = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "Years at Company": years_company,
        "Job Role": job_role,
        "Monthly Income": income,
        "Work-Life Balance": work_life,
        "Job Satisfaction": satisfaction,
        "Performance Rating": performance,
        "Number of Promotions": promotions,
        "Overtime": overtime,
        "Distance from Home": distance,
        "Education Level": education,
        "Marital Status": marital,
        "Number of Dependents": dependents,
        "Job Level": job_level,
        "Company Size": company_size,
        "Company Tenure": company_tenure,
        "Remote Work": remote,
        "Leadership Opportunities": leadership,
        "Innovation Opportunities": innovation,
        "Company Reputation": reputation,
        "Employee Recognition": recognition
    }])

    expected = metadata["input_columns"]
    row = row.reindex(columns=expected)
    transformed = preprocessor.transform(row).astype("float32")
    probability_left = float(model.predict(transformed, verbose=0).ravel()[0])
    threshold = float(metadata.get("threshold", 0.5))
    prediction = "Left" if probability_left >= threshold else "Stayed"

    st.divider()
    st.subheader("Prediction result")
    left, right = st.columns([1, 2])
    with left:
        if prediction == "Left":
            st.warning("Model prediction: Employee may leave")
        else:
            st.success("Model prediction: Employee may stay")
    with right:
        st.metric("Estimated probability of leaving", f"{probability_left:.1%}")
        st.progress(min(max(probability_left, 0.0), 1.0))
        st.caption(f"Decision threshold: {threshold:.2f}")

    st.info("This is a statistical estimate, not a certainty. Do not use it as the sole basis for employment, promotion, compensation or termination decisions. Review context fairly and protect employee privacy.")

st.divider()
st.caption("Employee Attrition Prediction System · Built with Python, TensorFlow/Keras and Streamlit")
