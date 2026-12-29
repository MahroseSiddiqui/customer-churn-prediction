
"""Exploratory Data Analysis for Customer Churn Prediction."""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "customer_churn_cleaned.csv"
)

FIGURES_PATH = PROJECT_ROOT / "reports" / "figures"


def load_data():
    """Load the cleaned customer churn dataset."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    print(f"Dataset loaded successfully: {df.shape}")
    return df


def save_plot(filename):
    """Save the current chart."""
    FIGURES_PATH.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    plt.savefig(FIGURES_PATH / filename, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {filename}")


def plot_churn_distribution(df):
    """Show the overall distribution of customer churn."""
    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="Churn",
        hue="Churn",
        order=["No", "Yes"],
        palette={"No": "#16A085", "Yes": "#F05A7E"},
        legend=False,
    )

    plt.title("Customer Churn Distribution")
    plt.xlabel("Customer Churn")
    plt.ylabel("Number of Customers")

    save_plot("churn_distribution.png")


def plot_churn_by_contract(df):
    """Compare churn across contract types."""
    plt.figure(figsize=(9, 5))

    sns.countplot(
        data=df,
        x="Contract",
        hue="Churn",
        palette={"No": "#365CF5", "Yes": "#F05A7E"},
    )

    plt.title("Customer Churn by Contract Type")
    plt.xlabel("Contract Type")
    plt.ylabel("Number of Customers")
    plt.legend(title="Churn")

    save_plot("churn_by_contract.png")


def plot_tenure_by_churn(df):
    """Compare customer tenure by churn status."""
    plt.figure(figsize=(8, 5))

    sns.histplot(
        data=df,
        x="tenure",
        hue="Churn",
        bins=30,
        kde=True,
        palette={"No": "#16A085", "Yes": "#F05A7E"},
        element="step",
    )

    plt.title("Customer Tenure Distribution by Churn")
    plt.xlabel("Tenure (Months)")
    plt.ylabel("Number of Customers")

    save_plot("tenure_by_churn.png")


def plot_monthly_charges_by_churn(df):
    """Compare monthly charges for churned and retained customers."""
    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x="Churn",
        y="MonthlyCharges",
        hue="Churn",
        order=["No", "Yes"],
        palette={"No": "#16A085", "Yes": "#F05A7E"},
        legend=False,
    )

    plt.title("Monthly Charges by Churn Status")
    plt.xlabel("Customer Churn")
    plt.ylabel("Monthly Charges")

    save_plot("monthly_charges_by_churn.png")


def plot_churn_by_payment_method(df):
    """Explore churn across payment methods."""
    plt.figure(figsize=(10, 5))

    sns.countplot(
        data=df,
        x="PaymentMethod",
        hue="Churn",
        palette={"No": "#365CF5", "Yes": "#F05A7E"},
    )

    plt.title("Customer Churn by Payment Method")
    plt.xlabel("Payment Method")
    plt.ylabel("Number of Customers")
    plt.xticks(rotation=20, ha="right")
    plt.legend(title="Churn")

    save_plot("churn_by_payment_method.png")


def plot_churn_by_internet_service(df):
    """Explore churn across internet service types."""
    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="InternetService",
        hue="Churn",
        palette={"No": "#365CF5", "Yes": "#F05A7E"},
    )

    plt.title("Customer Churn by Internet Service")
    plt.xlabel("Internet Service")
    plt.ylabel("Number of Customers")
    plt.legend(title="Churn")

    save_plot("churn_by_internet_service.png")


def plot_correlation_heatmap(df):
    """Display correlations between numerical variables."""
    numerical_df = df.select_dtypes(include="number")

    plt.figure(figsize=(9, 6))

    sns.heatmap(
        numerical_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
    )

    plt.title("Numerical Feature Correlation Heatmap")

    save_plot("correlation_heatmap.png")


def main():
    """Run the exploratory data analysis."""
    sns.set_theme(style="whitegrid")

    df = load_data()

    plot_churn_distribution(df)
    plot_churn_by_contract(df)
    plot_tenure_by_churn(df)
    plot_monthly_charges_by_churn(df)
    plot_churn_by_payment_method(df)
    plot_churn_by_internet_service(df)
    plot_correlation_heatmap(df)

    print("\nExploratory Data Analysis completed successfully!")
    print(f"Charts saved in: {FIGURES_PATH}")


if __name__ == "__main__":
    main()
