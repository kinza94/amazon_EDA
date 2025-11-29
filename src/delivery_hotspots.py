# src/delivery_hotspots.py
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/amazon_with_features.csv"
OUT = ROOT / "reports/advanced"
OUT.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_csv(DATA)
    if 'region' not in df.columns or 'delivery_days' not in df.columns:
        print("Required columns missing")
        return
    agg = df.groupby(['region','main_category']).agg(mean_delivery=('delivery_days','mean'), median_delivery=('delivery_days','median'), n_orders=('order_id','nunique')).reset_index()
    agg.to_csv(OUT / "delivery_hotspots.csv", index=False)
    print("Saved delivery_hotspots.csv")
    # plot top problematic region-category pairs by mean_delivery (top 20)
    top = agg.sort_values('mean_delivery', ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(10,6))
    ax.barh(top.apply(lambda r: f"{r['region']} | {r['main_category']}", axis=1), top['mean_delivery'])
    ax.set_xlabel("Mean Delivery Days")
    ax.set_title("Top Region × Category by Mean Delivery Days")
    plt.tight_layout()
    fig.savefig(OUT / "delivery_hotspots.png", bbox_inches='tight')
    plt.close(fig)
    print("Saved delivery_hotspots.png")

if __name__ == "__main__":
    main()
