# src/eda.py
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from data_utils import load_raw, basic_clean
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)

def small_eda(df):
    print("\n--- BASIC INFO ---")
    print(df.info())
    print("\n--- MISSING VALUES (top 20) ---")
    print(df.isnull().sum().sort_values(ascending=False).head(20))
    print("\n--- NUMERIC SUMMARY ---")
    print(df.describe().T)

def plot_price_dist(df):
    if 'price' not in df.columns:
        print("No 'price' column found, skipping price plot.")
        return
    plt.figure(figsize=(8,4))
    sns.histplot(df['price'].dropna(), bins=50)
    plt.title("Price distribution")
    plt.xlabel("Price")
    plt.tight_layout()
    plt.savefig(OUT / "price_distribution.png")
    plt.close()
    print("Saved price_distribution.png")

def plot_revenue_over_time(df):
    if 'order_date' not in df.columns or 'final_price' not in df.columns:
        print("Missing order_date or final_price, skipping revenue over time.")
        return
    df2 = df.dropna(subset=['order_date','final_price']).copy()
    df2['order_month'] = df2['order_date'].dt.to_period('M').astype(str)
    rev = df2.groupby('order_month')['final_price'].sum().reset_index()
    plt.figure(figsize=(10,4))
    sns.lineplot(data=rev, x='order_month', y='final_price', marker='o')
    plt.xticks(rotation=45)
    plt.title("Revenue by Month")
    plt.tight_layout()
    plt.savefig(OUT / "revenue_by_month.png")
    plt.close()
    print("Saved revenue_by_month.png")

def run_all():
    df = load_raw()
    df = basic_clean(df)
    small_eda(df)
    plot_price_dist(df)
    plot_revenue_over_time(df)
    print("EDA complete. Check reports/ folder.")

if __name__ == "__main__":
    run_all()
