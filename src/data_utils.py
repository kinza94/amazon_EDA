# src/data_utils.py
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # project root

def load_raw(filename="data/raw/_Amazon_Clothing_Sales_2025 DS12 .xlsx"):
    path = ROOT / filename
    print("Loading:", path)
    df = pd.read_excel(path)
    return df

def basic_clean(df):
    # show columns to verify names
    print("Columns in file:", df.columns.tolist())

    # parse date column if present (try common names)
    date_cols = [c for c in df.columns if 'date' in c.lower()]
    if date_cols:
        dcol = date_cols[0]
        df[dcol] = pd.to_datetime(df[dcol], errors='coerce')
        df.rename(columns={dcol: 'order_date'}, inplace=True)
        print(f"Using '{dcol}' as order_date")
    else:
        print("No date-like column found. Please check column names.")

    # numeric columns - try to find common names
    def try_rename(colnames):
        for name in colnames:
            for c in df.columns:
                if c.lower() == name:
                    return c
        return None

    price_col = try_rename(['price','unit_price','item_price'])
    final_col = try_rename(['final_price','total_price','amount_paid'])
    disc_col = try_rename(['discount_percent','discount','discount%'])
    qty_col = try_rename(['quantity','qty'])
    deliv_col = try_rename(['delivery_days','delivery_time','shipping_days'])
    rating_col = try_rename(['review_rating','rating','review'])

    if price_col: df.rename(columns={price_col:'price'}, inplace=True)
    if final_col: df.rename(columns={final_col:'final_price'}, inplace=True)
    if disc_col: df.rename(columns={disc_col:'discount_percent'}, inplace=True)
    if qty_col: df.rename(columns={qty_col:'quantity'}, inplace=True)
    if deliv_col: df.rename(columns={deliv_col:'delivery_days'}, inplace=True)
    if rating_col: df.rename(columns={rating_col:'review_rating'}, inplace=True)

    # coerce numeric columns
    for c in ['price','final_price','discount_percent','quantity','delivery_days','review_rating']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    # drop duplicates
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    print(f"Dropped duplicates: {before-after}")

    return df

def save_processed(df, filename="data/processed/amazon_cleaned.csv"):
    path = ROOT / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved cleaned file to {path}")
