import streamlit as st
import pandas as pd
import joblib

# Load model and preprocessing files
model = joblib.load("heart_disease\Logistic_Regression_heart.pkl")
scaler = joblib.load("heart_disease\scaler.pkl")
expected_columns = joblib.load("heart_disease\columns.pkl")

# Title
st.title("❤️ Heart Disease Prediction")
st.markdown("### Provide the following details")

# User Inputs
age = st.slider("Age", 18, 100, 40)
sex = st.selectbox("Sex", ['M', 'F'])
chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200)
fasting = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1])
resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
max_hr = st.slider("Max Heart Rate", 60, 220, 150)
exercise_angina = st.selectbox("Exercise Induced Angina", ["Yes", "No"])
old_peak = st.slider("Oldpeak (ST depression)", 0.0, 6.0, 1.0)
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

# Prediction Button
if st.button("Predict"):

    # Create input dictionary
    raw_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting,
        "MaxHR": max_hr,
        "Oldpeak": old_peak,
        "Sex_" + sex: 1,
        "ChestPainType_" + chest_pain: 1,
        "RestingECG_" + resting_ecg: 1,
        "ExerciseAngina_" + exercise_angina: 1,
        "ST_Slope_" + st_slope: 1
    }

    # Convert to DataFrame (FIXED)
    input_df = pd.DataFrame([raw_input])

    # Add missing columns with 0
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Reorder columns
    input_df = input_df[expected_columns]

    # Apply scaling (if used during training)
    try:
        input_scaled = scaler.transform(input_df)
    except:
        input_scaled = input_df

    # Prediction
    prediction = model.predict(input_scaled)[0]

    # Output
    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")






