
"""Make customer churn predictions using the trained model."""

from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "customer_churn_model.joblib"


def load_model():
    """Load the trained customer churn model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return joblib.load(MODEL_PATH)


def predict_churn(customer_data):
    """Predict churn for one or more customers."""

    model = load_model()

    if isinstance(customer_data, dict):
        customer_data = pd.DataFrame([customer_data])

    if not isinstance(customer_data, pd.DataFrame):
        raise TypeError("Customer data must be a dictionary or pandas DataFrame.")

    predictions = model.predict(customer_data)
    probabilities = model.predict_proba(customer_data)[:, 1]

    results = customer_data.copy()

    results["Predicted_Churn"] = [
        "Yes" if prediction == 1 else "No"
        for prediction in predictions
    ]

    results["Churn_Probability"] = probabilities

    results["Risk_Category"] = pd.cut(
        probabilities,
        bins=[-0.001, 0.40, 0.70, 1.00],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    )

    return results


if __name__ == "__main__":
    print("Prediction module loaded successfully.")
    print("Use predict_churn() to predict customer churn.")
