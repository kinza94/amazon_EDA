# src/analysis_exploration.py

import pandas as pd
import numpy as np
from data_utils import load_raw, basic_clean
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)


def run_initial_exploration():
    print("🔵 Loading cleaned data...")
    df = pd.read_csv(ROOT / "data/processed/amazon_cleaned.csv")

    print("\n========================")
    print("📌 DATA TYPES")
    print("========================")
    print(df.dtypes)

    print("\n========================")
    print("📌 MISSING VALUES (%)")
    print("========================")
    missing = df.isnull().mean() * 100
    print(missing.sort_values(ascending=False))

    print("\n========================")
    print("📌 SUMMARY STATISTICS")
    print("========================")
    print(df.describe(include='all').T)

    print("\n========================")
    print("📌 DUPLICATES CHECK")
    print("========================")
    dups = df.duplicated().sum()
    print(f"Total duplicate rows: {dups}")

    print("\n========================")
    print("📌 OUTLIERS SUMMARY")
    print("========================")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    iqr_report = {}
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5*IQR
        upper = Q3 + 1.5*IQR
        outliers = df[(df[col] < lower) | (df[col] > upper)][col].count()
        iqr_report[col] = outliers

    print("Outliers detected per numeric column:")
    for k, v in iqr_report.items():
        print(f"{k}: {v} outliers")

    print("\n========================")
    print("📌 FEATURE ENGINEERING")
    print("========================")

    # Add time-based features
    df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')
    df['order_month'] = df['order_date'].dt.to_period('M').astype(str)
    df['order_weekday'] = df['order_date'].dt.day_name()
    df['order_year'] = df['order_date'].dt.year

    # Discount amount
    df['discount_amount'] = df['price'] * df['discount_percent'] / 100

    # Delivery speed flag
    df['fast_delivery'] = df['delivery_days'].apply(lambda x: 1 if x <= 3 else 0)

    # Customer aggregates
    customer_agg = df.groupby('customer_id').agg(
        total_spend=('final_price', 'sum'),
        total_orders=('order_id', 'nunique'),
        avg_rating=('review_rating', 'mean'),
        return_rate=('is_returned', 'mean')
    )

    customer_agg.to_csv(OUT / "customer_aggregates.csv", index=True)
    print("Customer aggregates saved as customer_aggregates.csv")

    df.to_csv(ROOT / "data/processed/amazon_with_features.csv", index=False)
    print("Enhanced dataset saved as amazon_with_features.csv")




if __name__ == "__main__":
    run_initial_exploration()
