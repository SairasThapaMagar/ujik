import joblib
import pandas as pd
import streamlit as st

model = joblib.load("classification_model.joblib")

st.title("Heart Disease Predictor")

age = st.number_input("Age", 18, 100, 54)
sex = st.selectbox("Sex (0 = Female, 1 = Male)", [0, 1])
cp = st.selectbox("Chest Pain Type (1-4)", [1, 2, 3, 4])
trestbps = st.number_input("Resting Blood Pressure", 70, 250, 130)
chol = st.number_input("Cholesterol", 100, 600, 246)
fbs = st.selectbox("Fasting Blood Sugar > 120 (0 = No, 1 = Yes)", [0, 1])
restecg = st.selectbox("Resting ECG (0-2)", [0, 1, 2])
thalach = st.number_input("Max Heart Rate", 60, 220, 150)
exang = st.selectbox("Exercise Induced Angina (0 = No, 1 = Yes)", [0, 1])
oldpeak = st.number_input("ST Depression (Oldpeak)", 0.0, 10.0, 1.0)
slope = st.selectbox("ST Slope (1-3)", [1, 2, 3])
ca = st.selectbox("Major Vessels (0-3)", [0.0, 1.0, 2.0, 3.0])
thal = st.selectbox("Thalassemia (3 = Normal, 6 = Fixed, 7 = Reversible)", [3.0, 6.0, 7.0])

if st.button("Predict"):
    data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal,
    }])

    prediction = model.predict(data)[0]

    if prediction == 1:
        st.error("Result: Heart Disease Detected")
    else:
        st.success("Result: No Heart Disease Detected")
