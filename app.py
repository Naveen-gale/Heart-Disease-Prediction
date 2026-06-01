import streamlit as st
import joblib
import pandas as pd

# Load model, scaler, and column names
model = joblib.load("mlp_model.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")

st.title("❤️ Heart Disease Prediction")
st.write("Enter the details below to predict heart disease risk.")

# Inputs
age = st.slider("Age", 20, 80, 50)

sex = st.selectbox(
    "Sex",
    ["Male", "Female"]
)

cp = st.selectbox(
    "Chest Pain Type",
    [
        "Typical Angina",
        "Atypical Angina",
        "Non-anginal Pain",
        "Asymptomatic"
    ]
)

trestbps = st.number_input(
    "Resting Blood Pressure (mm Hg)",
    min_value=80,
    max_value=200,
    value=120
)

chol = st.number_input(
    "Serum Cholesterol (mg/dl)",
    min_value=100,
    max_value=400,
    value=200
)

fastingBS = st.slider(
    "Fasting Blood Sugar > 120 mg/dl",
    0,
    1,
    0
)

resting_ecg = st.selectbox(
    "Resting ECG",
    ["Normal", "ST", "LVH"]
)

max_hr = st.slider(
    "Max Heart Rate",
    60,
    220,
    150
)

exercise_angina = st.selectbox(
    "Exercise-Induced Angina",
    ["Y", "N"]
)

oldpeak = st.slider(
    "Oldpeak (ST Depression)",
    0.0,
    6.0,
    1.0
)

st_slope = st.selectbox(
    "ST Slope",
    ["Up", "Flat", "Down"]
)

if st.button("Predict"):

    # Create all expected columns with default 0
    data = {col: 0 for col in expected_columns}

    # Numerical features
    data["Age"] = age
    data["RestingBP"] = trestbps
    data["Cholesterol"] = chol
    data["FastingBS"] = fastingBS
    data["MaxHR"] = max_hr
    data["Oldpeak"] = oldpeak

    # Sex
    if "Sex_M" in data:
        data["Sex_M"] = 1 if sex == "Male" else 0

    # Chest Pain Type
    if cp == "Atypical Angina" and "ChestPainType_ATA" in data:
        data["ChestPainType_ATA"] = 1

    elif cp == "Non-anginal Pain" and "ChestPainType_NAP" in data:
        data["ChestPainType_NAP"] = 1

    elif cp == "Typical Angina" and "ChestPainType_TA" in data:
        data["ChestPainType_TA"] = 1

    # Asymptomatic becomes all zeros
    # because it is the dropped reference category

    # Resting ECG
    if resting_ecg == "Normal" and "RestingECG_Normal" in data:
        data["RestingECG_Normal"] = 1

    elif resting_ecg == "ST" and "RestingECG_ST" in data:
        data["RestingECG_ST"] = 1

    # LVH becomes all zeros if it was dropped during training

    # Exercise Angina
    if "ExerciseAngina_Y" in data:
        data["ExerciseAngina_Y"] = 1 if exercise_angina == "Y" else 0

    # ST Slope
    if st_slope == "Flat" and "ST_Slope_Flat" in data:
        data["ST_Slope_Flat"] = 1

    elif st_slope == "Up" and "ST_Slope_Up" in data:
        data["ST_Slope_Up"] = 1

    # Down becomes all zeros if dropped during training

    # Create DataFrame
    input_df = pd.DataFrame([data])

    st.subheader("Processed Input")
    st.dataframe(input_df)

    try:
        # Scale
        scaled_input = scaler.transform(input_df)

        # Predict
        prediction = model.predict(scaled_input)[0]

        # Probability (if supported)
        try:
            probability = model.predict_proba(scaled_input)[0][1]

            st.metric(
                "Heart Disease Probability",
                f"{probability * 100:.2f}%"
            )

        except:
            pass

        if prediction == 1:
            st.error("⚠️ High Risk of Heart Disease")
        else:
            st.success("✅ Low Risk of Heart Disease")

    except Exception as e:
        st.error(f"Prediction Error: {e}")