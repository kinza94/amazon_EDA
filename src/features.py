# src/features.py
import os
import pandas as pd
from data_utils import load_raw, basic_clean, save_processed
from datetime import datetime

def safe_qcut(series, q=4, labels=None):
    """
    Wrapper around pd.qcut that falls back to pd.cut if there are not enough distinct values.
    Returns integer labels (1..q) when possible.
    """
    try:
        return pd.qcut(series, q, labels=labels).astype(int)
    except Exception:
        # fallback: use rank-based binning
        ranks = series.rank(method='first', pct=True)
        bins = pd.cut(ranks, bins=q, labels=labels)
        try:
            return bins.astype(int)
        except Exception:
            # final fallback: all ones
            return pd.Series([1] * len(series), index=series.index)

def compute_rfm(df, now=None):
    if now is None:
        now = df['order_date'].max() + pd.Timedelta(days=1)
    # require customer_id column
    if 'customer_id' not in df.columns:
        print("No 'customer_id' column found. RFM requires customer_id.")
        return None
    rfm = df.groupby('customer_id').agg({
        'order_date': lambda x: (now - x.max()).days,
        'order_id': 'nunique',
        'final_price': 'sum'
    }).reset_index().rename(columns={
        'order_date':'recency_days',
        'order_id':'frequency',
        'final_price':'monetary'
    })

    # simple scores (use safe_qcut to avoid errors when distributions are degenerate)
    r_labels = [4,3,2,1]  # higher recency_days -> lower score, so invert labels
    f_labels = [1,2,3,4]
    m_labels = [1,2,3,4]

    rfm['r_score'] = safe_qcut(rfm['recency_days'], q=4, labels=r_labels)
    rfm['f_score'] = safe_qcut(rfm['frequency'].rank(method='first'), q=4, labels=f_labels)
    rfm['m_score'] = safe_qcut(rfm['monetary'], q=4, labels=m_labels)

    # If safe_qcut returned non-intables (e.g. Series of objects), coerce
    rfm['r_score'] = pd.to_numeric(rfm['r_score'], errors='coerce').fillna(1).astype(int)
    rfm['f_score'] = pd.to_numeric(rfm['f_score'], errors='coerce').fillna(1).astype(int)
    rfm['m_score'] = pd.to_numeric(rfm['m_score'], errors='coerce').fillna(1).astype(int)

    rfm['rfm_score'] = rfm['r_score'].astype(str) + rfm['f_score'].astype(str) + rfm['m_score'].astype(str)
    return rfm

def main():
    df = load_raw()
    df = basic_clean(df)
    if 'order_date' not in df.columns:
        print("Order date required for RFM. Stop.")
        return
    df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')

    rfm = compute_rfm(df)
    if rfm is not None:
        print("Top 5 RFM rows:\n", rfm.head())

        # Ensure output directory exists before saving
        out_dir = os.path.join("data", "processed")
        try:
            os.makedirs(out_dir, exist_ok=True)
        except Exception as e:
            print(f"Failed to create directory {out_dir!r}: {e}")
            raise

        out_path = os.path.join(out_dir, "rfm_customers.csv")
        try:
            rfm.to_csv(out_path, index=False)
            print(f"Saved {out_path}")
        except Exception as e:
            print(f"Error saving RFM to {out_path!r}: {e}")
            raise

if __name__ == "__main__":
    main()
