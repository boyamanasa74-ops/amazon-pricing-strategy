from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "amazon.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def clean_money(series):
    return pd.to_numeric(
        series.astype(str).str.replace(r"[₹,\s]", "", regex=True)
        .str.replace(r"[^\d.\-]", "", regex=True),
        errors="coerce"
    )

def load_and_clean(path=DATA_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Download the Amazon Sales Dataset CSV from Kaggle, name it amazon.csv, "
            "and place it inside the project's data/ folder."
        )

    df = pd.read_csv(path)
    print("\\n--- Original data ---")
    print("Shape:", df.shape)
    print(df.dtypes)
    print("\\nMissing values:\\n", df.isna().sum())

    required = [
        "product_id", "product_name", "category", "actual_price",
        "discounted_price", "discount_percentage", "rating", "rating_count"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["actual_price"] = clean_money(df["actual_price"])
    df["discounted_price"] = clean_money(df["discounted_price"])
    df["discount_percentage"] = pd.to_numeric(
        df["discount_percentage"].astype(str)
        .str.replace("%", "", regex=False)
        .str.replace(",", "", regex=False).str.strip(),
        errors="coerce"
    )
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["rating_count"] = pd.to_numeric(
        df["rating_count"].astype(str).str.replace(",", "", regex=False)
        .str.strip(), errors="coerce"
    )

    # Drop rows that cannot support the required analysis.
    df = df.dropna(subset=[
        "product_id", "category", "actual_price", "discounted_price",
        "discount_percentage", "rating", "rating_count"
    ]).copy()

    # Keep one row per product_id.
    df = df.drop_duplicates(subset=["product_id"], keep="first").copy()

    # Split category path into main category and remaining subcategory path.
    parts = df["category"].astype(str).str.split("|")
    df["main_category"] = parts.str[0].str.strip()
    df["sub_category"] = parts.str[1:].apply(
        lambda x: " | ".join(x).strip() if isinstance(x, list) else ""
    )

    df["discount_amount"] = df["actual_price"] - df["discounted_price"]

    discount_bins = [-0.001, 20, 40, 60, 80, np.inf]
    discount_labels = ["0–20%", "20–40%", "40–60%", "60–80%", "80%+"]
    df["discount_band"] = pd.cut(
        df["discount_percentage"], bins=discount_bins,
        labels=discount_labels, include_lowest=True, right=True
    )

    price_bins = [-0.001, 500, 2000, 10000, np.inf]
    price_labels = ["Under ₹500", "₹500–2,000", "₹2,000–10,000", "₹10,000+"]
    df["price_band"] = pd.cut(
        df["discounted_price"], bins=price_bins,
        labels=price_labels, include_lowest=True, right=True
    )

    # Basic sanity filters; preserve valid zero/low values rather than guessing.
    df = df[
        (df["actual_price"] >= 0) &
        (df["discounted_price"] >= 0) &
        (df["discount_percentage"].between(0, 100)) &
        (df["rating"].between(0, 5)) &
        (df["rating_count"] >= 0)
    ].copy()

    return df

def make_analysis(df):
    category_summary = (
        df.groupby("main_category", observed=True)
        .agg(
            product_count=("product_id", "nunique"),
            median_discount=("discount_percentage", "median"),
            median_rating_count=("rating_count", "median"),
            average_rating=("rating", "mean")
        )
        .sort_values("median_discount", ascending=False)
        .reset_index()
    )

    band_order = ["0–20%", "20–40%", "40–60%", "60–80%", "80%+"]
    discount_demand = (
        df.groupby("discount_band", observed=False)
        .agg(
            median_rating_count=("rating_count", "median"),
            product_count=("product_id", "nunique")
        ).reindex(band_order).reset_index()
    )
    discount_quality = (
        df.groupby("discount_band", observed=False)
        .agg(
            average_rating=("rating", "mean"),
            median_rating=("rating", "median"),
            product_count=("product_id", "nunique")
        ).reindex(band_order).reset_index()
    )

    correlation = df["discount_percentage"].corr(df["rating"])

    # Compare each product with the median rating_count for its own category.
    category_medians = df.groupby("main_category")["rating_count"].median()
    df = df.copy()
    df["category_median_rating_count"] = df["main_category"].map(category_medians)
    over_discounted = df[
        (df["discount_percentage"] > 60) &
        (df["rating_count"] < df["category_median_rating_count"]) &
        (df["rating"] < 4.0)
    ].sort_values(["discount_percentage", "rating_count"], ascending=[False, True])

    # Descriptive ceiling suggestion: highest discount band whose median demand
    # is at least the overall median demand and whose average rating is >= 4.
    overall_median_demand = df["rating_count"].median()
    band_stats = discount_demand.merge(discount_quality, on=["discount_band", "product_count"], how="left")
    acceptable = band_stats[
        (band_stats["median_rating_count"] >= overall_median_demand) &
        (band_stats["average_rating"] >= 4.0) &
        (band_stats["product_count"] > 0)
    ]
    suggested_band = acceptable["discount_band"].iloc[-1] if not acceptable.empty else "20–40% (conservative starting point)"

    # Per-category descriptive ceiling, using the category's observed median-demand
    # and average-rating pattern. This is a screening suggestion, not causal proof.
    ceilings = []
    for cat, group in df.groupby("main_category"):
        cat_median = group["rating_count"].median()
        by_band = group.groupby("discount_band", observed=False).agg(
            med_demand=("rating_count", "median"),
            avg_rating=("rating", "mean"),
            n=("product_id", "nunique")
        ).reindex(band_order)
        good = by_band[
            (by_band["med_demand"] >= cat_median) &
            (by_band["avg_rating"] >= 4.0) &
            (by_band["n"] > 0)
        ]
        ceiling = str(good.index[-1]) if not good.empty else "Test 20–40% first"
        ceilings.append({
            "main_category": cat,
            "suggested_discount_ceiling": ceiling,
            "category_median_rating_count": cat_median
        })
    ceiling_table = pd.DataFrame(ceilings)

    return category_summary, discount_demand, discount_quality, correlation, over_discounted, ceiling_table, suggested_band

def save_charts(df, category_summary, discount_demand, discount_quality):
    plt.figure(figsize=(12, 6))
    plt.bar(category_summary["main_category"], category_summary["median_discount"])
    plt.xticks(rotation=75, ha="right")
    plt.ylabel("Median discount (%)")
    plt.title("Median discount by main category")
    plt.tight_layout()
    plt.savefig(OUT / "category_discount.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    x = discount_demand["discount_band"].astype(str)
    plt.plot(x, discount_demand["median_rating_count"], marker="o")
    plt.xlabel("Discount band")
    plt.ylabel("Median rating count (demand proxy)")
    plt.title("Discount band vs median rating count")
    plt.tight_layout()
    plt.savefig(OUT / "discount_vs_demand.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(df["discount_percentage"], df["rating"], alpha=0.45)
    plt.xlabel("Discount (%)")
    plt.ylabel("Product rating")
    plt.title("Discount percentage vs rating")
    plt.tight_layout()
    plt.savefig(OUT / "discount_vs_rating.png", dpi=160)
    plt.close()

def main():
    df = load_and_clean()
    results = make_analysis(df)
    category_summary, demand, quality, corr, over, ceilings, suggested = results

    print("\\n--- Category summary ---")
    print(category_summary.to_string(index=False))
    print("\\n--- Discount vs demand ---")
    print(demand.to_string(index=False))
    print("\\n--- Discount vs quality ---")
    print(quality.to_string(index=False))
    print(f"\\nCorrelation (discount %, rating): {corr:.3f}")
    print("\\n--- Suggested category ceilings (descriptive) ---")
    print(ceilings.to_string(index=False))
    print("\\n--- Over-discounted products ---")
    print(over[["product_id", "product_name", "main_category", "discount_percentage",
               "rating_count", "rating", "actual_price", "discounted_price"]]
          .head(30).to_string(index=False))

    df.to_csv(OUT / "cleaned_amazon.csv", index=False)
    category_summary.to_csv(OUT / "category_summary.csv", index=False)
    demand.to_csv(OUT / "discount_demand_summary.csv", index=False)
    quality.to_csv(OUT / "discount_quality_summary.csv", index=False)
    over.to_csv(OUT / "over_discounted_products.csv", index=False)
    ceilings.to_csv(OUT / "category_discount_ceilings.csv", index=False)
    save_charts(df, category_summary, demand, quality)

    with open(OUT / "business_findings.txt", "w", encoding="utf-8") as f:
        f.write("Amazon India Pricing Strategy - Findings\\n")
        f.write(f"Discount-rating correlation: {corr:.3f}\\n")
        f.write(f"Overall descriptive reference band: {suggested}\\n")
        f.write("\\nImportant: rating_count is used only as a demand proxy, not units sold.\\n")
        f.write("These are observational patterns and do not prove discount causes demand.\\n")
    print(f"\\nDone. Outputs saved in: {OUT}")

if __name__ == "__main__":
    main()
