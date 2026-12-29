
"""Train and compare machine learning models for customer churn prediction."""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from preprocessing import create_preprocessor

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "customer_churn_cleaned.csv"
)

MODEL_PATH = PROJECT_ROOT / "models" / "customer_churn_model.joblib"


def load_data():
    """Load the cleaned customer churn dataset."""

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    return X, y


def train_models(X_train, X_test, y_train, y_test):
    """Train and compare Logistic Regression and Random Forest."""

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = []
    trained_models = {}

    for name, classifier in models.items():

        pipeline = Pipeline(
            steps=[
                ("preprocessor", create_preprocessor(X_train)),
                ("classifier", classifier),
            ]
        )

        print(f"\nTraining {name}...")

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(y_test, probabilities),
        }

        results.append(metrics)
        trained_models[name] = pipeline

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="F1 Score",
        ascending=False,
    )

    print("\nMODEL COMPARISON")
    print("-" * 60)
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    return best_model_name, best_model


def main():
    """Run the complete model training process."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    best_model_name, best_model = train_models(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, MODEL_PATH)

    print(f"\nBest model: {best_model_name}")
    print(f"Model saved successfully: {MODEL_PATH}")


if __name__ == "__main__":
    main()
