import streamlit as st
import joblib
import numpy as np
import os

# Path to saved model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "co2_model.pkl")

# Load model
model = joblib.load(MODEL_PATH)

st.title("🚗 Car CO₂ Emission Predictor")

engine_size = st.number_input("Engine Size (L)", min_value=1.0, max_value=10.0, value=2.0, step=0.1)
cylinders = st.number_input("Cylinders", min_value=2, max_value=16, value=4, step=1)
fuel_consumption = st.number_input("Fuel Consumption (L/100 km)", min_value=2.0, max_value=30.0, value=8.5, step=0.1)

if st.button("Predict CO₂ Emission"):
    features = np.array([[engine_size, cylinders, fuel_consumption]])
    prediction = model.predict(features)[0]
    st.success(f"Predicted CO₂ Emission: {prediction:.2f} g/km")
