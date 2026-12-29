
"""Evaluate the trained customer churn prediction model."""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "customer_churn_cleaned.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "customer_churn_model.joblib"


def evaluate_model():
    """Load the saved model and evaluate it on a test dataset."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    from sklearn.model_selection import train_test_split

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = joblib.load(MODEL_PATH)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1 Score": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
    }

    print("\nCUSTOMER CHURN MODEL EVALUATION")
    print("-" * 40)

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    print("\nCLASSIFICATION REPORT")
    print(classification_report(y_test, predictions, target_names=["No Churn", "Churn"]))

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_test, predictions))


if __name__ == "__main__":
    evaluate_model()
