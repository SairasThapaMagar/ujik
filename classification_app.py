import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Heart Disease Risk Classifier",
    page_icon="🫀",
    layout="centered",
)


@st.cache_resource
def load_model():
    return joblib.load("classification_model.joblib")


model = load_model()

st.title("🫀 Cardiovascular Disease Risk Predictor")
st.markdown(
    """
    This clinical decision-support application uses a **Random Forest Classifier** trained on the 
    **UCI Heart Disease (Cleveland Cohort)** dataset (`id=45`) to estimate the likelihood of heart disease.
    
    **Instructions:** Enter the patient's clinical and exercise stress test measurements below, then click **Predict Heart Disease Risk**.
    """
)
st.divider()

with st.form("prediction_form"):
    st.subheader("Patient Clinical Measurements")
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age (years)", min_value=18, max_value=110, value=54)
        sex_label = st.selectbox("Biological Sex", ["Male", "Female"])
        cp_label = st.selectbox(
            "Chest Pain Type (cp)",
            [
                "1 - Typical Angina",
                "2 - Atypical Angina",
                "3 - Non-anginal Pain",
                "4 - Asymptomatic",
            ],
        )
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=70, max_value=250, value=130)
        chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=246)
        fbs_label = st.selectbox("Fasting Blood Sugar > 120 mg/dl (fbs)", ["No (0)", "Yes (1)"])
        restecg_label = st.selectbox(
            "Resting ECG Results (restecg)",
            [
                "0 - Normal",
                "1 - ST-T Wave Abnormality",
                "2 - Left Ventricular Hypertrophy",
            ],
        )

    with col2:
        thalach = st.number_input("Maximum Heart Rate Achieved (thalach)", min_value=60, max_value=230, value=150)
        exang_label = st.selectbox("Exercise-Induced Angina (exang)", ["No (0)", "Yes (1)"])
        oldpeak = st.number_input(
            "ST Depression (oldpeak)",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1,
        )
        slope_label = st.selectbox(
            "Slope of Peak Exercise ST Segment (slope)",
            ["1 - Upsloping", "2 - Flat", "3 - Downsloping"],
        )
        ca = st.selectbox("Major Vessels Colored by Fluoroscopy (ca)", [0.0, 1.0, 2.0, 3.0])
        thal_label = st.selectbox(
            "Thalassemia (thal)",
            ["3 - Normal", "6 - Fixed Defect", "7 - Reversible Defect"],
        )

    submitted = st.form_submit_button("Predict Heart Disease Risk", use_container_width=True, type="primary")

if submitted:
    input_df = pd.DataFrame(
        [
            {
                "age": int(age),
                "sex": 1 if sex_label == "Male" else 0,
                "cp": int(cp_label.split(" - ")[0]),
                "trestbps": int(trestbps),
                "chol": int(chol),
                "fbs": 1 if "Yes" in fbs_label else 0,
                "restecg": int(restecg_label.split(" - ")[0]),
                "thalach": int(thalach),
                "exang": 1 if "Yes" in exang_label else 0,
                "oldpeak": float(oldpeak),
                "slope": int(slope_label.split(" - ")[0]),
                "ca": float(ca),
                "thal": float(thal_label.split(" - ")[0]),
            }
        ]
    )

    prediction = model.predict(input_df)[0]
    risk_prob = model.predict_proba(input_df)[0][1] * 100

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"**Heart Disease Detected (Class 1)** — Estimated Risk Probability: **{risk_prob:.1f}%**")
    else:
        st.success(f"**No Heart Disease Detected (Class 0)** — Estimated Risk Probability: **{risk_prob:.1f}%**")

    st.progress(int(round(risk_prob)))
    st.caption("Disclaimer: Developed for BDA700: Health Analytics. For educational use only.")
