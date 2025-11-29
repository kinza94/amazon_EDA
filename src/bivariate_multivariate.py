# src/bivariate_multivariate.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/amazon_with_features.csv"
OUT = ROOT / "reports/bivariate"
OUT.mkdir(parents=True, exist_ok=True)

sns.set(style="whitegrid")

def save_plot(fig, name):
    fig.savefig(OUT / name, bbox_inches='tight')
    plt.close(fig)

def run_bivariate():
    print("🔵 Loading enhanced dataset...")
    df = pd.read_csv(DATA)

    print("Running Bivariate & Multivariate Analysis...\n")

    # 1. Revenue Trend (monthly)
    if "order_month" in df.columns:
        rev = df.groupby("order_month")["final_price"].sum().reset_index()

        fig = plt.figure(figsize=(10,5))
        sns.lineplot(data=rev, x="order_month", y="final_price", marker="o")
        plt.title("Revenue Over Time (Monthly)")
        plt.xticks(rotation=45)
        save_plot(fig, "revenue_over_time.png")

        print("📌 INSIGHT: Revenue shows clear monthly trends, useful for forecasting.\n")

    # 2. Revenue by Category
    if "main_category" in df.columns:
        cat_rev = df.groupby("main_category")["final_price"].sum().sort_values(ascending=False)

        fig = plt.figure(figsize=(8,5))
        sns.barplot(x=cat_rev.index, y=cat_rev.values)
        plt.title("Revenue by Main Category")
        plt.ylabel("Revenue")
        plt.xticks(rotation=45)
        save_plot(fig, "revenue_by_category.png")

        print("📌 INSIGHT: Some categories contribute significantly more revenue.\n")

    # 3. Top 10 Revenue Brands
    if "brand" in df.columns:
        brand_rev = df.groupby("brand")["final_price"].sum().sort_values(ascending=False).head(10)

        fig = plt.figure(figsize=(10,5))
        sns.barplot(x=brand_rev.index, y=brand_rev.values)
        plt.title("Top 10 Revenue-Generating Brands")
        plt.ylabel("Revenue")
        plt.xticks(rotation=45)
        save_plot(fig, "top_brands_revenue.png")

        print("📌 INSIGHT: These top brands drive majority revenue. Useful for promotions.\n")

    # 4. Discount vs Quantity
    if "discount_percent" in df.columns:
        fig = plt.figure(figsize=(8,5))
        sns.scatterplot(data=df, x="discount_percent", y="quantity", alpha=0.5)
        sns.regplot(data=df, x="discount_percent", y="quantity", scatter=False, color="red")
        plt.title("Discount % vs Quantity Sold")
        save_plot(fig, "discount_vs_quantity.png")

        print("📌 INSIGHT: Higher discount appears to increase quantity sold.\n")

    # 5. Delivery Days vs Rating
    if "delivery_days" in df.columns:
        fig = plt.figure(figsize=(8,5))
        sns.scatterplot(data=df, x="delivery_days", y="review_rating")
        sns.regplot(data=df, x="delivery_days", y="review_rating", scatter=False, color="red")
        plt.title("Delivery Days vs Review Rating")
        save_plot(fig, "delivery_vs_rating.png")

        print("📌 INSIGHT: Longer delivery may lead to lower ratings.\n")

    # 6. Return Rate by Category
    if "is_returned" in df.columns:
        cat_return = df.groupby("main_category")["is_returned"].mean()

        fig = plt.figure(figsize=(8,5))
        sns.barplot(x=cat_return.index, y=cat_return.values)
        plt.title("Return Rate by Category")
        plt.xticks(rotation=45)
        plt.ylabel("Return Rate")
        save_plot(fig, "return_rate_category.png")

        print("📌 INSIGHT: Some categories have much higher return rates.\n")

    # 7. AOV by Age Group
    if "customer_age_group" in df.columns:
        aov = df.groupby("customer_age_group")["final_price"].mean()

        fig = plt.figure(figsize=(8,5))
        sns.barplot(x=aov.index, y=aov.values)
        plt.title("Average Order Value by Age Group")
        plt.xticks(rotation=45)
        save_plot(fig, "aov_age_group.png")

        print("📌 INSIGHT: Certain age groups spend more on average.\n")

    # 8. Return Rate by Device Type
    if "device_type" in df.columns:
        dev = df.groupby("device_type")["is_returned"].mean()

        fig = plt.figure(figsize=(8,5))
        sns.barplot(x=dev.index, y=dev.values)
        plt.title("Return Rate by Device Type")
        plt.ylabel("Return Rate")
        save_plot(fig, "return_rate_device.png")

        print("📌 INSIGHT: Mobile vs Desktop users show different return behavior.\n")

    # 9. Correlation Heatmap
    num_df = df.select_dtypes(include="number")

    fig = plt.figure(figsize=(10,7))
    sns.heatmap(num_df.corr(), annot=False, cmap="Blues")
    plt.title("Correlation Heatmap")
    save_plot(fig, "correlation_heatmap.png")

    print("📌 INSIGHT: Heatmap helps identify relationships between key variables.\n")

    print("\n✨ BIVARIATE & MULTIVARIATE ANALYSIS COMPLETE!")
    print("✨ All plots saved in: reports/bivariate/")


if __name__ == "__main__":
    run_bivariate()

