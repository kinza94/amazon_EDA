# src/univariate_analysis.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/amazon_with_features.csv"
OUT = ROOT / "reports/univariate"
OUT.mkdir(parents=True, exist_ok=True)

sns.set(style="whitegrid")

def save_plot(fig, name):
    fig.savefig(OUT / name, bbox_inches='tight')
    plt.close(fig)


def histogram(df, col, bins=40):
    fig = plt.figure(figsize=(8, 5))
    sns.histplot(df[col].dropna(), bins=bins, kde=True)
    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Count")
    save_plot(fig, f"{col}_distribution.png")


def countplot(df, col, top=None):
    fig = plt.figure(figsize=(10, 5))

    if top:
        data = df[col].value_counts().head(top)
        sns.barplot(x=data.index, y=data.values)
        plt.title(f"Top {top} Categories in {col}")
        plt.xticks(rotation=45)
        plt.ylabel("Count")
    else:
        sns.countplot(data=df, x=col)
        plt.title(f"Count of {col}")
        plt.xticks(rotation=45)
        plt.ylabel("Count")

    save_plot(fig, f"{col}_count.png")


def run_univariate():
    print("🔵 Loading enhanced dataset...")
    df = pd.read_csv(DATA)

    print("Running univariate visualizations...")

    # Numeric distributions
    numeric_cols = ['price', 'final_price', 'discount_percent', 'review_rating', 'delivery_days']
    for col in numeric_cols:
        if col in df.columns:
            print(f"Plotting distribution: {col}")
            histogram(df, col)

    # Categorical distributions
    categorical_cols = [
        'main_category',
        'sub_category',
        'brand',
        'payment_method',
        'region',
        'customer_age_group',
        'device_type',
        'is_returned'
    ]

    for col in categorical_cols:
        if col == 'brand':
            print("Plotting Top 20 brands...")
            countplot(df, col, top=20)
        elif col == 'is_returned':
            print("Plotting return status...")
            fig = plt.figure(figsize=(6,4))
            sns.countplot(x=df[col])
            plt.title("Returned vs Not Returned")
            plt.xlabel("Is Returned (0 = No, 1 = Yes)")
            plt.ylabel("Count")
            save_plot(fig, "return_distribution.png")
        else:
            print(f"Plotting countplot: {col}")
            countplot(df, col)

    print("\n✨ UNIVARIATE ANALYSIS COMPLETE!")
    print("✨ All plots saved in: reports/univariate/")


if __name__ == "__main__":
    run_univariate()
