# src/rfm_profiling.py
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/amazon_with_features.csv"
OUT = ROOT / "reports/advanced"
OUT.mkdir(parents=True, exist_ok=True)

def compute_rfm(df):
    df['order_date'] = pd.to_datetime(df['order_date'])
    snapshot = df['order_date'].max() + pd.Timedelta(days=1)
    rfm = df.groupby('customer_id').agg(
        recency = ('order_date', lambda x: (snapshot - x.max()).days),
        frequency = ('order_id', 'nunique'),
        monetary = ('final_price', 'sum'),
        avg_rating = ('review_rating','mean'),
        return_rate = ('is_returned','mean')
    ).reset_index().fillna(0)
    return rfm

def cluster_rfm(rfm, k=4):
    rfm_scaled = rfm[['recency','frequency','monetary']].copy()
    rfm_scaled['monetary'] = np.log1p(rfm_scaled['monetary'])
    scaler = StandardScaler()
    X = scaler.fit_transform(rfm_scaled)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    rfm['cluster'] = km.fit_predict(X)
    return rfm, km

def main():
    df = pd.read_csv(DATA)
    rfm = compute_rfm(df)
    rfm, km = cluster_rfm(rfm, k=4)
    rfm.to_csv(OUT / "rfm_segments.csv", index=False)
    summary = rfm.groupby('cluster').agg({
        'recency':'median','frequency':'median','monetary':'median',
        'avg_rating':'mean','return_rate':'mean','customer_id':'count'
    }).rename(columns={'customer_id':'n_customers'})
    summary.to_csv(OUT / "rfm_summary.csv")
    print("Saved rfm_segments.csv and rfm_summary.csv")

if __name__ == "__main__":
    main()
