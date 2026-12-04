from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from analysis import load_and_clean, make_analysis

st.set_page_config(page_title="Amazon Pricing Strategy", page_icon="📊", layout="wide")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "amazon.csv"

st.title("Amazon India — E-commerce Pricing Strategy")
st.caption("Decision-support dashboard for reducing discount spend without unnecessarily sacrificing customer demand.")

@st.cache_data
def get_data():
    return load_and_clean(DATA)

try:
    df = get_data()
except Exception as e:
    st.error(str(e))
    st.stop()

category_summary, demand, quality, corr, over, ceilings, suggested = make_analysis(df)

categories = ["All categories"] + sorted(df["main_category"].dropna().unique().tolist())
selected = st.sidebar.selectbox("Filter by main category", categories)
view = df if selected == "All categories" else df[df["main_category"] == selected]
_, _, _, view_corr, view_over, view_ceilings, _ = make_analysis(view)

c1, c2, c3 = st.columns(3)
c1.metric("Average discount", f"{view['discount_percentage'].mean():.1f}%")
c2.metric("Median discounted price", f"₹{view['discounted_price'].median():,.0f}")
c3.metric("Average product rating", f"{view['rating'].mean():.2f} / 5")

st.info("Demand proxy: rating_count (number of ratings). This is not units sold and may reflect product age, visibility, and review behavior.")

left, right = st.columns(2)
with left:
    st.subheader("Median discount by category")
    plot_data = (view.groupby("main_category")["discount_percentage"].median()
                 .sort_values(ascending=False))
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_data.plot(kind="bar", ax=ax)
    ax.set_ylabel("Median discount (%)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", labelrotation=75)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with right:
    st.subheader("Discount band vs demand proxy")
    band = (view.groupby("discount_band", observed=False)["rating_count"]
            .median().reindex(["0–20%", "20–40%", "40–60%", "60–80%", "80%+"]))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(band.index.astype(str), band.values, marker="o")
    ax.set_ylabel("Median rating_count")
    ax.set_xlabel("Discount band")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

left, right = st.columns(2)
with left:
    st.subheader("Discount vs rating")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(view["discount_percentage"], view["rating"], alpha=0.45)
    ax.set_xlabel("Discount (%)")
    ax.set_ylabel("Rating")
    ax.set_ylim(0, 5.1)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.write(f"Pearson correlation (discount vs rating): **{view_corr:.3f}**")

with right:
    st.subheader("Average rating by discount band")
    avg = (view.groupby("discount_band", observed=False)["rating"]
           .mean().reindex(["0–20%", "20–40%", "40–60%", "60–80%", "80%+"]))
    st.bar_chart(avg)

st.subheader("Products to review for possible over-discounting")
st.caption("Rule: discount > 60%, rating_count below that product's category median, and rating < 4.0.")
columns = ["product_id", "product_name", "main_category", "discount_percentage",
           "rating_count", "rating", "actual_price", "discounted_price"]
if view_over.empty:
    st.success("No products match all three screening rules for this selection.")
else:
    st.dataframe(view_over[columns], use_container_width=True, hide_index=True)

st.subheader("Suggested category discount ceilings")
st.caption("A descriptive screening guide based on observed discount bands, category median rating_count, and average rating ≥ 4.0. Validate with a controlled test before changing policy.")
st.dataframe(view_ceilings, use_container_width=True, hide_index=True)

st.subheader("Interpretation checklist")
st.markdown("""
- Compare the median rating_count across discount bands to spot where the demand proxy rises or flattens.
- Do not interpret correlation as causation: popular products may receive discounts, and discounts may also affect visibility.
- Treat the over-discounted table as a review queue, not an automatic instruction to remove discounts.
- Ask for actual units sold, orders, revenue, contribution margin, traffic/impressions, stock availability, promotion dates, and product age for a stronger analysis.
""")
