
"""
Generate visuals required by the project and embed a one-line caption.
Saves outputs to reports/advanced/.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/amazon_with_features.csv"
OUT = ROOT / "reports/advanced"
OUT.mkdir(parents=True, exist_ok=True)

sns.set(style="whitegrid")

CAPTIONS = {
    "revenue_over_time.png": "Monthly revenue trend — shows seasonality and peaks for planning.",
    "order_volume_by_month.png": "Order volume trend — indicates demand seasonality and traffic peaks.",
    "price_by_category_boxplot.png": "Price distribution by category (boxplot) — compares medians and spreads.",
    "finalprice_by_category_violin.png": "Final price by category (violin) — shows distribution shapes and tails.",
    "return_rate_category_region_heatmap.png": "Return rate by category × region — highlights hotspots requiring attention.",
    "rfm_clusters.png": "RFM clustering identifies customer segments (high-value, at-risk, casual).",
    "returned_vs_notreturned_boxplots.png": "Compare numeric metrics for returned vs non-returned orders.",
    "price_vs_quantity_scatter.png": "Price vs quantity (smooth fit) — checks price sensitivity.",
    "price_vs_quantity_scatter_all.png": "Price vs quantity (all data sample) — scatter with a LOWESS fit."
}

def save_fig_with_caption(fig, fname, caption):
    p = OUT / fname
    # add caption below figure
    fig.text(0.5, -0.03, caption, ha='center', fontsize=10, wrap=True)
    fig.savefig(p, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print("Saved:", p.resolve())

def revenue_over_time(df):
    if 'order_date' not in df.columns or 'final_price' not in df.columns:
        print("Missing order_date or final_price for revenue_over_time")
        return
    df = df.dropna(subset=['order_date','final_price'])
    df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')
    df['order_month'] = df['order_date'].dt.to_period('M').dt.to_timestamp()
    rev = df.groupby('order_month')['final_price'].sum().reset_index()
    fig, ax = plt.subplots(figsize=(10,5))
    sns.lineplot(data=rev, x='order_month', y='final_price', marker='o', ax=ax)
    ax.set_title("Revenue Over Time (Monthly)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue (USD)")
    ax.tick_params(axis='x', rotation=45)
    save_fig_with_caption(fig, "revenue_over_time.png", CAPTIONS["revenue_over_time.png"])

def order_volume_by_month(df):
    if 'order_date' not in df.columns or 'order_id' not in df.columns:
        print("Missing order_date or order_id for order_volume")
        return
    df = df.dropna(subset=['order_date','order_id'])
    df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')
    df['order_month'] = df['order_date'].dt.to_period('M').dt.to_timestamp()
    vol = df.groupby('order_month')['order_id'].nunique().reset_index().rename(columns={'order_id':'n_orders'})
    fig, ax = plt.subplots(figsize=(10,5))
    sns.lineplot(data=vol, x='order_month', y='n_orders', marker='o', ax=ax)
    ax.set_title("Order Volume Over Time (Monthly)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Number of Orders")
    ax.tick_params(axis='x', rotation=45)
    save_fig_with_caption(fig, "order_volume_by_month.png", CAPTIONS["order_volume_by_month.png"])

def price_by_category_plots(df):
    if 'main_category' not in df.columns or 'price' not in df.columns:
        print("Missing main_category or price")
        return
    df2 = df.dropna(subset=['main_category','price'])
    top_cats = df2['main_category'].value_counts().index.tolist()
    # keep all categories (or limit to top N if too many)
    fig, ax = plt.subplots(figsize=(10,6))
    sns.boxplot(data=df2, x='main_category', y='price', ax=ax)
    ax.set_title("Price Distribution by Main Category (Boxplot)")
    ax.set_xlabel("Main Category")
    ax.set_ylabel("Price (USD)")
    ax.tick_params(axis='x', rotation=45)
    save_fig_with_caption(fig, "price_by_category_boxplot.png", CAPTIONS["price_by_category_boxplot.png"])

    if 'final_price' in df2.columns:
        fig, ax = plt.subplots(figsize=(10,6))
        sns.violinplot(data=df2, x='main_category', y='final_price', inner='quartile', ax=ax)
        ax.set_title("Final Price Distribution by Main Category (Violin)")
        ax.set_xlabel("Main Category")
        ax.set_ylabel("Final Price (USD)")
        ax.tick_params(axis='x', rotation=45)
        save_fig_with_caption(fig, "finalprice_by_category_violin.png", CAPTIONS["finalprice_by_category_violin.png"])

def return_rate_heatmap(df):
    if not all(c in df.columns for c in ['main_category','region','is_returned']):
        print("Missing columns for return rate heatmap.")
        return
    pivot = df.groupby(['main_category','region'])['is_returned'].mean().unstack()
    fig, ax = plt.subplots(figsize=(12,6))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="Reds", ax=ax, cbar_kws={'label':'Return Rate'})
    ax.set_title("Return Rate by Category × Region")
    ax.set_xlabel("Region")
    ax.set_ylabel("Main Category")
    save_fig_with_caption(fig, "return_rate_category_region_heatmap.png", CAPTIONS["return_rate_category_region_heatmap.png"])

def rfm_clusters(df, k=4):
    if 'customer_id' not in df.columns:
        print("Missing customer_id for RFM")
        return
    df2 = df.dropna(subset=['order_date','final_price'])
    df2['order_date'] = pd.to_datetime(df2['order_date'], errors='coerce')
    snapshot = df2['order_date'].max() + pd.Timedelta(days=1)
    rfm = df2.groupby('customer_id').agg(
        recency = ('order_date', lambda x: (snapshot - x.max()).days),
        frequency = ('order_id', 'nunique'),
        monetary = ('final_price', 'sum')
    ).reset_index()
    rfm['monetary_log'] = np.log1p(rfm['monetary'])
    scaler = StandardScaler()
    X = scaler.fit_transform(rfm[['recency','frequency','monetary_log']])
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    rfm['cluster'] = km.fit_predict(X)
    fig, ax = plt.subplots(figsize=(8,6))
    pal = sns.color_palette("tab10", k)
    sns.scatterplot(data=rfm, x='frequency', y='monetary_log', hue='cluster', palette=pal, ax=ax, alpha=0.7)
    ax.set_title("RFM Clusters (Frequency vs Monetary [log])")
    ax.set_xlabel("Frequency (orders)")
    ax.set_ylabel("Monetary (log(sum final_price))")
    ax.legend(title="Cluster")
    save_fig_with_caption(fig, "rfm_clusters.png", CAPTIONS["rfm_clusters.png"])
    rfm.groupby('cluster').agg(recency=('recency','median'), frequency=('frequency','median'), monetary=('monetary','median'), n_customers=('customer_id','count')).to_csv(OUT / "rfm_cluster_summary.csv")
    print("Saved RFM cluster summary")

def returned_vs_notreturned(df):
    if 'is_returned' not in df.columns:
        print("Missing is_returned")
        return
    cols = [c for c in ['price','final_price','discount_percent','quantity','review_rating','delivery_days'] if c in df.columns]
    if not cols:
        print("No numeric columns for returned comparison")
        return
    fig, axes = plt.subplots(len(cols),1, figsize=(10,4*len(cols)))
    if len(cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, cols):
        sns.boxplot(data=df, x='is_returned', y=col, ax=ax)
        ax.set_title(f"{col} by Return Status (0=Not returned, 1=Returned)")
        ax.set_xlabel("Is Returned")
        ax.set_ylabel(col)
    save_fig_with_caption(fig, "returned_vs_notreturned_boxplots.png", CAPTIONS["returned_vs_notreturned_boxplots.png"])

def price_vs_quantity(df):
    if 'price' not in df.columns or 'quantity' not in df.columns:
        print("Missing price or quantity")
        return
    df2 = df.dropna(subset=['price','quantity'])
    # sample if huge
    if len(df2) > 20000:
        df2 = df2.sample(20000, random_state=42)
    fig, ax = plt.subplots(figsize=(8,6))
    sns.scatterplot(data=df2, x='price', y='quantity', alpha=0.2, ax=ax)
    sns.regplot(data=df2, x='price', y='quantity', scatter=False, lowess=True, color='red', ax=ax)
    ax.set_title("Price vs Quantity (with smooth fit)")
    ax.set_xlabel("Price (USD)")
    ax.set_ylabel("Quantity")
    save_fig_with_caption(fig, "price_vs_quantity_scatter.png", CAPTIONS["price_vs_quantity_scatter.png"])

def run_all():
    if not DATA.exists():
        print("Processed data not found. Run cleaning & analysis_exploration first.")
        return
    df = pd.read_csv(DATA)
    # ensure order_date parsed
    if 'order_date' in df.columns:
        df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')

    # create visuals
    revenue_over_time(df)
    order_volume_by_month(df)
    price_by_category_plots(df)
    return_rate_heatmap(df)
    rfm_clusters(df, k=4)
    returned_vs_notreturned(df)
    price_vs_quantity(df)
    print("visuals generated in:", OUT.resolve())

if __name__ == "__main__":
    run_all()
