# src/price_elasticity.py
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/amazon_with_features.csv"
OUT = ROOT / "reports/advanced"
OUT.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_csv(DATA)
    # drop bad rows
    df = df.dropna(subset=['price','quantity'])
    # create price bins (deciles)
    df['price_bin'] = pd.qcut(df['price'], 10, duplicates='drop')
    grouped = df.groupby('price_bin').agg(avg_price=('price','mean'), total_qty=('quantity','sum'), orders=('order_id','nunique')).reset_index()
    # approximate elasticity: percentage change in qty / percentage change in price between adjacent bins
    grouped['pct_price_change'] = grouped['avg_price'].pct_change()
    grouped['pct_qty_change'] = grouped['total_qty'].pct_change()
    grouped['elasticity'] = grouped['pct_qty_change'] / grouped['pct_price_change']
    grouped.to_csv(OUT / "price_elasticity.csv", index=False)
    # plot elasticity
    fig, ax = plt.subplots(figsize=(8,4))
    ax.plot(grouped['avg_price'], grouped['elasticity'], marker='o')
    ax.set_xlabel("Average Price (bin)")
    ax.set_ylabel("Estimated Elasticity (Δ% qty / Δ% price)")
    ax.set_title("Approximate Price Elasticity by Price Bin")
    plt.tight_layout()
    fig.savefig(OUT / "price_elasticity.png", bbox_inches='tight')
    plt.close(fig)
    print("Saved price_elasticity.csv and price_elasticity.png")

if __name__ == "__main__":
    main()
