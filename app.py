
import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="centered"
)

# App title
st.title("🚢 Titanic Survival Prediction")
st.write("Predict passenger survival using Machine Learning.")

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

if not os.path.exists("model.joblib"):
    st.error("Model file not found!")
    st.stop()

model = load_model()

# User inputs
st.subheader("Enter Passenger Details")

pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

sex = st.selectbox(
    "Gender",
    ["male", "female"]
)

age = st.slider(
    "Age",
    1, 80, 25
)

fare = st.slider(
    "Ticket Fare",
    0.0, 600.0, 32.0
)

# Prediction
if st.button("Predict Survival"):

    input_data = pd.DataFrame({
        "Pclass": [pclass],
        "Sex": [sex],
        "Age": [age],
        "Fare": [fare]
    })

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("🎉 Passenger is likely to survive!")
    else:
        st.error("Passenger is unlikely to survive.")

    st.metric(
        "Survival Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

st.divider()

st.caption(
    "Educational ML project using the Titanic dataset."
)
