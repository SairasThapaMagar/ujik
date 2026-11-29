import joblib
import pandas as pd
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="CardioScreen | Heart Disease Risk Assessment",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom styling for clinical dashboard feel
st.markdown(
    """
    <style>
        .hero-box {
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            border-left: 6px solid #0d9488;
            background-color: rgba(13, 148, 136, 0.08);
            margin-bottom: 1.5rem;
        }
        .hero-box h1 {
            margin: 0;
            font-size: 2rem;
        }
        .hero-box p {
            margin: 0.4rem 0 0 0;
            opacity: 0.85;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load("classification_model.joblib")


model = load_model()

# Sidebar: About, Clinical Notes & Disclaimer
with st.sidebar:
    st.markdown("## 🩺 CardioScreen AI")
    st.caption("BDA700: Health Analytics — Project Milestone 2")
    st.divider()

    st.markdown("**Model Overview**")
    st.markdown(
        """
        - **Algorithm:** Random Forest Classifier
        - **Dataset:** UCI Heart Disease (Cleveland Cohort, `id=45`)
        - **Target:** Binary Coronary Artery Disease Risk
        """
    )

    st.markdown("**Key Biomarker Reference**")
    st.info(
        "Elevated **ST Depression (`oldpeak > 2.0`)** and reduced **Max Heart Rate (`thalach`)** "
        "during exercise stress testing are strong clinical indicators of heart disease."
    )

    st.divider()
    st.caption(
        "⚠️ **Educational Disclaimer:** This tool is built for academic demonstration only and "
        "should not be used for clinical diagnosis or treatment decisions."
    )

# Main Header Banner
st.markdown(
    """
    <div class="hero-box">
        <h1>🩺 CardioScreen: Heart Disease Risk Assessment</h1>
        <p>Enter patient demographics, resting vitals, and stress test measurements below to generate a real-time risk classification.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Input Form Organized into 3 Clinical Sections
with st.form("clinical_assessment_form"):
    sec1, sec2, sec3 = st.columns(3, gap="medium")

    with sec1:
        st.markdown("#### 👤 Demographics & Symptoms")
        age = st.slider("Age (years)", min_value=18, max_value=100, value=54)
        sex_label = st.radio("Biological Sex", ["Male", "Female"], horizontal=True)
        cp_label = st.selectbox(
            "Chest Pain Type (cp)",
            [
                "1 - Typical Angina",
                "2 - Atypical Angina",
                "3 - Non-anginal Pain",
                "4 - Asymptomatic",
            ],
        )
        exang_label = st.radio(
            "Exercise-Induced Angina (exang)",
            ["No (0)", "Yes (1)"],
            horizontal=True,
        )

    with sec2:
        st.markdown("#### 🩸 Resting Vitals & Labs")
        trestbps = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=70,
            max_value=250,
            value=130,
        )
        chol = st.number_input(
            "Serum Cholesterol (mg/dl)",
            min_value=100,
            max_value=600,
            value=246,
        )
        fbs_label = st.radio(
            "Fasting Blood Sugar > 120 mg/dl (fbs)",
            ["No (0)", "Yes (1)"],
            horizontal=True,
        )
        restecg_label = st.selectbox(
            "Resting ECG Results (restecg)",
            [
                "0 - Normal",
                "1 - ST-T Wave Abnormality",
                "2 - Left Ventricular Hypertrophy",
            ],
        )

    with sec3:
        st.markdown("#### 📈 Stress Test & Imaging")
        thalach = st.slider(
            "Max Heart Rate Achieved (thalach)",
            min_value=60,
            max_value=220,
            value=150,
        )
        oldpeak = st.number_input(
            "ST Depression (oldpeak)",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1,
            help="ST depression induced by exercise relative to rest.",
        )
        slope_label = st.selectbox(
            "Peak Exercise ST Slope (slope)",
            ["1 - Upsloping", "2 - Flat", "3 - Downsloping"],
        )
        ca = st.select_slider(
            "Major Vessels Colored by Fluoroscopy (ca)",
            options=[0.0, 1.0, 2.0, 3.0],
            value=0.0,
        )
        thal_label = st.selectbox(
            "Thalassemia (thal)",
            ["3 - Normal", "6 - Fixed Defect", "7 - Reversible Defect"],
        )

    st.markdown("")
    submitted = st.form_submit_button(
        "Run Risk Assessment",
        use_container_width=True,
        type="primary",
    )

# Prediction Output Dashboard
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
    probs = model.predict_proba(input_df)[0]
    healthy_prob = probs[0] * 100
    risk_prob = probs[1] * 100

    # Risk Tier Label
    if risk_prob >= 70:
        risk_tier = "High Risk"
    elif risk_prob >= 40:
        risk_tier = "Moderate Risk"
    else:
        risk_tier = "Low Risk"

    st.divider()
    st.subheader("Assessment Summary")

    m1, m2, m3 = st.columns(3)
    m1.metric("Classification", "Positive (Class 1)" if prediction == 1 else "Negative (Class 0)")
    m2.metric("Heart Disease Probability", f"{risk_prob:.1f}%", delta=risk_tier, delta_color="inverse")
    m3.metric("No Disease Probability", f"{healthy_prob:.1f}%")

    if prediction == 1:
        st.error(
            f"**Elevated Cardiovascular Risk Detected ({risk_tier})** — The model estimates a "
            f"**{risk_prob:.1f}%** likelihood of heart disease based on the entered clinical profile."
        )
    else:
        st.success(
            f"**Lower Cardiovascular Risk ({risk_tier})** — The model estimates a "
            f"**{healthy_prob:.1f}%** likelihood of no heart disease based on the entered clinical profile."
        )

    st.progress(int(round(risk_prob)))

    with st.expander("View Encoded Patient Input Vector"):
        st.dataframe(input_df, use_container_width=True, hide_index=True)
