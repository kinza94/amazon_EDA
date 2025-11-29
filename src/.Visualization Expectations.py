# src/embed_captions.py
"""
Embed one-line captions into existing plot PNGs.
Saves captioned files next to originals with suffix "_cap.png".
This version uses robust text-size measurement to work across Pillow versions.
"""

from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import textwrap
import sys

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = [
    ROOT / "reports" / "univariate",
    ROOT / "reports" / "bivariate",
    ROOT / "reports" / "advanced"
]

CAPTIONS = {
    "price_distribution.png": "Price distribution is right-skewed — many low-price items with a long tail of expensive items.",
    "final_price_distribution.png": "Final price follows a similar skew — most purchases are low-to-mid price range.",
    "discount_percent_distribution.png": "Discounts are concentrated at lower tiers; large discounts are rare.",
    "review_rating_distribution.png": "Most ratings cluster around 4–5, indicating generally positive feedback.",
    "delivery_days_distribution.png": "Delivery times concentrate at expected values — majority arrive within expected window.",
    "main_category_count.png": "Women and Men categories dominate order counts; Kids/Baby are smaller segments.",
    "brand_count.png": "Top brands (shown) account for a substantial share of order counts.",
    "payment_method_count.png": "Credit Card/PayPal dominate payment methods across purchases.",
    "region_count.png": "Order volumes vary across regions; top regions represent the majority of sales.",
    "customer_age_group_count.png": "Most buyers fall within the 25–34 and 35–44 age groups.",
    "device_type_count.png": "Mobile devices account for a large proportion of purchases.",
    "return_distribution.png": "Returned orders are a minority of total orders but important to monitor operationally.",

    "revenue_over_time.png": "Monthly revenue shows seasonal/periodic variation — useful for forecasting and planning.",
    "revenue_by_category.png": "Some categories contribute far more revenue — prioritize marketing for those categories.",
    "top_brands_revenue.png": "Top brands drive a majority of revenue — consider targeted brand partnerships and promotions.",
    "discount_vs_quantity.png": "Higher discounts generally correlate with higher quantity sold, indicating price sensitivity.",
    "delivery_vs_rating.png": "Longer delivery times weakly correlate with lower ratings — logistics matters for CX.",
    "return_rate_category.png": "Certain categories have higher return rates — target these for sizing and description improvements.",
    "aov_age_group.png": "Customers aged 25–34 have slightly higher AOVs — prioritize this cohort for premium offers.",
    "return_rate_device.png": "Return behavior differs by device type — review mobile UX and product detail clarity.",
    "correlation_heatmap.png": "Correlation highlights relationships (discount↔quantity, delivery↔rating, etc.) for feature selection.",

    "order_volume_by_month.png": "Order volume follows monthly seasonality — useful for capacity planning.",
    "price_by_category_boxplot.png": "Price distributions differ by category — some categories have larger price spread.",
    "finalprice_by_category_violin.png": "Final price variability by category shows where pricing strategy differs.",
    "return_rate_category_region_heatmap.png": "Heatmap shows pockets of high return rates by category and region — target interventions there.",
    "price_vs_quantity_scatter.png": "Price vs quantity scatter shows price sensitivity and outliers; consider price bands.",
    "top_regions_revenue.png": "Top regions contribute most revenue — prioritize region-specific logistics and promos.",
    "rfm_clusters.png": "RFM clusters identify distinct customer groups (e.g., high-value, at-risk) for tailored campaigns.",
    "returned_vs_notreturned_boxplots.png": "Returned vs not-returned comparisons reveal differences in price, discount, rating, or delivery time."
}

DEFAULT_CAPTION = "Insight: (short one-line takeaway here) — replace with a specific caption if needed."

# Visual settings
FONT_SIZE = 14
MAX_LINE_WIDTH = 80  # characters before wrap
RECT_OPACITY = 180   # 0-255 alpha for caption rectangle


def measure_text(draw, text, font):
    """Return (w,h) in a way that works across Pillow versions."""
    # Try draw.textbbox (Pillow >=8)
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        return w, h
    except Exception:
        pass
    # Try font.getbbox (newer Pillow)
    try:
        bbox = font.getbbox(text)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        return w, h
    except Exception:
        pass
    # Try font.getsize (older)
    try:
        return font.getsize(text)
    except Exception:
        pass
    # Fallback to draw.textsize
    try:
        return draw.textsize(text, font=font)
    except Exception:
        # Last fallback approximate
        return (len(text) * FONT_SIZE * 0.6, FONT_SIZE + 4)


def draw_caption_on_image(img_path: Path, caption: str, out_path: Path):
    img = Image.open(img_path).convert("RGBA")
    W, H = img.size

    # Choose font: prefer a truetype if available, else default
    font = None
    try:
        # try to load a common system font (Windows)
        font = ImageFont.truetype("arial.ttf", FONT_SIZE)
    except Exception:
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None

    draw = ImageDraw.Draw(img)

    # Wrap caption
    wrapper = textwrap.TextWrapper(width=MAX_LINE_WIDTH)
    lines = wrapper.wrap(text=caption)
    # Compute text block height
    line_heights = []
    line_widths = []
    for line in lines:
        w, h = measure_text(draw, line, font)
        line_widths.append(w)
        line_heights.append(h)
    text_height = sum(line_heights) + 6 * len(lines)
    rect_height = text_height + 20
    rect_y0 = H - rect_height

    # Create semi-transparent rectangle (draw directly onto image)
    overlay = Image.new('RGBA', img.size, (255,255,255,0))
    ov_draw = ImageDraw.Draw(overlay)
    ov_draw.rectangle(((0, rect_y0), (W, H)), fill=(0, 0, 0, RECT_OPACITY))

    # Paste overlay on image
    img = Image.alpha_composite(img, overlay)
    draw = ImageDraw.Draw(img)

    # Draw each line centered
    y_text = rect_y0 + 10
    for idx, line in enumerate(lines):
        w = line_widths[idx] if idx < len(line_widths) else None
        if w is None:
            w, _ = measure_text(draw, line, font)
        x_text = (W - w) / 2
        draw.text((x_text, y_text), line, font=font, fill=(255,255,255,255))
        y_text += line_heights[idx] + 6

    # Save
    img.convert("RGB").save(out_path, "PNG")


def main():
    processed = []
    for folder in FOLDERS:
        if not folder.exists():
            continue
        for img_file in folder.glob("*.png"):
            name = img_file.name
            caption = CAPTIONS.get(name, DEFAULT_CAPTION)
            out_file = img_file.with_name(img_file.stem + "_cap.png")
            try:
                draw_caption_on_image(img_file, caption, out_file)
                print(f"Captioned: {name} -> {out_file.name}")
                processed.append(out_file)
            except Exception as e:
                print(f"Failed to caption {name}: {e}")

    if not processed:
        print("No images found to caption. Check reports folders.")
    else:
        print(f"\nDone. Captioned {len(processed)} images. Files saved with suffix '_cap.png' in same folders.")


if __name__ == "__main__":
    main()
