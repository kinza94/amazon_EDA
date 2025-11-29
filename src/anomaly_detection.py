# src/anomaly_detection.py
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/amazon_with_features.csv"
OUT = ROOT / "reports/advanced"
OUT.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_csv(DATA)
    # criteria: discount high (top 5%), quantity high (top 5%), returned (is_returned==1), return quickly after purchase if possible
    disc_thresh = df['discount_percent'].quantile(0.95) if 'discount_percent' in df.columns else 999
    qty_thresh = df['quantity'].quantile(0.95) if 'quantity' in df.columns else 999
    cond = pd.Series(True, index=df.index)
    if 'discount_percent' in df.columns:
        cond &= df['discount_percent'] >= disc_thresh
    if 'quantity' in df.columns:
        cond &= df['quantity'] >= qty_thresh
    if 'is_returned' in df.columns:
        cond &= df['is_returned'] == 1
    anomalies = df[cond].copy()
    # if order_date and return_date exist, compute quick return; otherwise save basic anomalies
    anomalies.to_csv(OUT / "anomalies_highdisc_highqty_returns.csv", index=False)
    print("Saved anomalies_highdisc_highqty_returns.csv with", len(anomalies), "rows")

if __name__ == "__main__":
    main()
