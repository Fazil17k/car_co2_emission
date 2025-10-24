from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import joblib
from data_loader import load_data

def train_model():
    df = load_data()

    X = df[["engine_size", "cylinders", "fuel_consumption"]]
    y = df["co2_emission"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    # Evaluate model
    y_pred = model.predict(X_test)
    print("✅ Model Trained")
    print("R² Score:", r2_score(y_test, y_pred))
    print("MSE:", mean_squared_error(y_test, y_pred))

    # Save trained model
    joblib.dump(model, "../models/co2_model.pkl")
    print("Model saved at ../models/co2_model.pkl")

if __name__ == "__main__":
    train_model()
