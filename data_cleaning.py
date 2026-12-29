
from pathlib import Path
import pandas as pd

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# File paths
RAW_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw"
    / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "customer_churn_cleaned.csv"
)


def clean_data():
    print("Loading original dataset...")

    df = pd.read_csv(RAW_DATA_PATH)

    print(f"Original dataset shape: {df.shape}")

    # Remove accidental spaces from column names
    df.columns = df.columns.str.strip()

    # Remove duplicate records
    duplicate_count = df.duplicated().sum()
    df = df.drop_duplicates()

    print(f"Duplicates removed: {duplicate_count}")

    # Convert TotalCharges into numeric format
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(),
        errors="coerce"
    )

    # Check invalid TotalCharges values
    missing_charges = df["TotalCharges"].isna().sum()

    print(f"Missing TotalCharges before cleaning: {missing_charges}")

    # Confirm missing charges belong to customers with zero tenure
    invalid_rows = df["TotalCharges"].isna()
    unexpected_rows = df.loc[invalid_rows & (df["tenure"] != 0)]

    if not unexpected_rows.empty:
        raise ValueError(
            "Missing TotalCharges found for customers "
            "whose tenure is not zero. Review these records."
        )

    # New customers with zero tenure have no previous charges
    df.loc[invalid_rows, "TotalCharges"] = 0

    # Verify the conversion
    df["TotalCharges"] = df["TotalCharges"].astype(float)

    # Save cleaned dataset
    PROCESSED_DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(PROCESSED_DATA_PATH, index=False)

    print("\n========== CLEANING SUMMARY ==========")
    print(f"Final dataset shape: {df.shape}")
    print(f"Missing values remaining: {df.isna().sum().sum()}")
    print(f"TotalCharges data type: {df['TotalCharges'].dtype}")
    print(f"TotalCharges values filled: {missing_charges}")
    print(f"\nCleaned dataset saved to:\n{PROCESSED_DATA_PATH}")

    print("\nData cleaning completed successfully!")


if __name__ == "__main__":
    clean_data()
