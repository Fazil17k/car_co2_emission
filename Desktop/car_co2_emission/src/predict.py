import joblib
import numpy as np
import os

# Build path relative to project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "co2_model.pkl")

def predict_co2(engine_size, cylinders, fuel_consumption):
    model = joblib.load(MODEL_PATH)
    features = np.array([[engine_size, cylinders, fuel_consumption]])
    prediction = model.predict(features)
    return prediction[0]

if __name__ == "__main__":
    co2 = predict_co2(3.5, 6, 12.0)
    print(f"Predicted CO₂ Emission: {co2:.2f} g/km")
