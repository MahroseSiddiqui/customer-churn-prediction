
"""Data loading utilities for the customer churn project."""

from pathlib import Path

import pandas as pd


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset paths
RAW_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

PROCESSED_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "customer_churn_cleaned.csv"
)


def load_raw_data():
    """Load the original customer churn dataset."""

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATA_PATH}"
        )

    return pd.read_csv(RAW_DATA_PATH)


def load_processed_data():
    """Load the cleaned customer churn dataset."""

    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {PROCESSED_DATA_PATH}"
        )

    return pd.read_csv(PROCESSED_DATA_PATH)


if __name__ == "__main__":
    df = load_processed_data()

    print("Processed dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    print("\nFirst five records:")
    print(df.head())
