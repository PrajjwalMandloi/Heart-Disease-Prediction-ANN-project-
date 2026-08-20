
import streamlit as st
import tensorflow as tf
import numpy as np
import joblib

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

@st.cache_resource
def load_model_and_scaler():
    model = tf.keras.models.load_model("heart_model.keras")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_model_and_scaler()

st.title("❤️ Heart Disease Prediction")
st.write(
    "Predict the likelihood of heart disease using "
    "an Artificial Neural Network (ANN)."
)

st.divider()

st.subheader("🩺 Patient Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 20, 100, 45)

    sex = st.selectbox(
        "Sex",
        [0, 1],
        format_func=lambda x: "Female" if x == 0 else "Male"
    )

    chest = st.selectbox("Chest Pain Type", [0, 1, 2, 3])

    bp = st.number_input(
        "Resting Blood Pressure",
        80, 250, 120
    )

    cholesterol = st.number_input(
        "Cholesterol",
        100, 600, 220
    )

    fasting = st.selectbox(
        "Fasting Blood Sugar",
        [0, 1]
    )

    ecg = st.selectbox(
        "Resting ECG",
        [0, 1, 2]
    )

with col2:
    hr = st.number_input(
        "Maximum Heart Rate",
        60, 220, 150
    )

    exercise = st.selectbox(
        "Exercise Angina",
        [0, 1]
    )

    oldpeak = st.number_input(
        "Old Peak",
        0.0, 10.0, 1.0, step=0.1
    )

    slope = st.selectbox(
        "ST Slope",
        [0, 1, 2]
    )

st.divider()

if st.button(
    "🔍 Predict Heart Disease",
    use_container_width=True
):

    sample = np.array([[
        age,
        sex,
        chest,
        bp,
        cholesterol,
        fasting,
        ecg,
        hr,
        exercise,
        oldpeak,
        slope,
    ]], dtype=float)

    sample_scaled = scaler.transform(sample)

    prediction = model.predict(
        sample_scaled,
        verbose=0
    )

    probability = float(prediction[0][0])
    risk_percentage = probability * 100

    st.divider()
    st.subheader("📊 Prediction Result")

    if probability >= 0.5:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")

    st.metric(
        "Prediction Probability",
        f"{risk_percentage:.2f}%"
    )

    st.progress(probability)

st.divider()

st.subheader("🤖 Model Information")

c1, c2, c3 = st.columns(3)

with c1:
    st.metric(
        "Model",
        "ANN + BatchNorm + Dropout"
    )

with c2:
    st.metric(
        "Test Accuracy",
        "87.50%"
    )

with c3:
    st.metric(
        "ROC-AUC",
        "91.91%"
    )

st.caption(
    "Educational demonstration only. "
    "This prediction should not replace professional medical advice."
)
