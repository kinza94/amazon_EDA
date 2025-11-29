# src/cohort_analysis.py
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/amazon_with_features.csv"
OUT = ROOT / "reports/advanced"
OUT.mkdir(parents=True, exist_ok=True)

def cohort_table(df):
    df = df.dropna(subset=['customer_id','order_date']).copy()
    df['order_date'] = pd.to_datetime(df['order_date'])
    df['order_period'] = df['order_date'].dt.to_period('M').dt.to_timestamp()
    # first purchase month per customer
    first = df.groupby('customer_id')['order_period'].min().reset_index().rename(columns={'order_period':'cohort_month'})
    df = df.merge(first, on='customer_id')
    df['cohort_index'] = ((df['order_period'].dt.year - df['cohort_month'].dt.year) * 12 +
                         (df['order_period'].dt.month - df['cohort_month'].dt.month)) + 1
    cohort_counts = df.groupby(['cohort_month','cohort_index'])['customer_id'].nunique().reset_index()
    cohort_pivot = cohort_counts.pivot(index='cohort_month', columns='cohort_index', values='customer_id')
    cohort_size = cohort_pivot.iloc[:,0]
    retention = cohort_pivot.divide(cohort_size, axis=0).round(3)
    return retention, cohort_pivot

def plot_retention(retention):
    fig, ax = plt.subplots(figsize=(12,6))
    sns = __import__('seaborn')
    sns.heatmap(retention, annot=True, fmt=".2f", cmap="Blues", ax=ax)
    ax.set_title("Cohort Retention (month index)")
    plt.tight_layout()
    fig_path = OUT / "cohort_retention.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", fig_path)

def main():
    df = pd.read_csv(DATA)
    retention, counts = cohort_table(df)
    retention.to_csv(OUT / "cohort_retention.csv")
    counts.to_csv(OUT / "cohort_counts.csv")
    print("Saved cohort_retention.csv and cohort_counts.csv")
    plot_retention(retention)

if __name__ == "__main__":
    main()
