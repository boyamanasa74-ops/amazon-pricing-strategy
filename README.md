# Amazon India E-commerce Pricing Strategy

## Client problem
An Indian marketplace category manager wants to reduce discount spend without unnecessarily losing customer demand. This project explores category discount depth, discount bands, ratings, and products that may be over-discounted.

## Dataset setup
1. Download the **Amazon Sales Dataset** CSV from Kaggle.
2. Rename the file to `amazon.csv`.
3. Place it at `data/amazon.csv`.

Expected columns include:
`product_id`, `product_name`, `category`, `actual_price`, `discounted_price`,
`discount_percentage`, `rating`, and `rating_count`.

The source dataset is commonly described as having about 1,465 rows and 16 columns. Your exact row count can differ by dataset version.

## Important analytical limitation
There is no `units_sold` column. Therefore, this project uses `rating_count` (number of ratings) as a **demand proxy**, not as sales. Rating count can be influenced by product age, traffic, visibility, review propensity, and platform exposure. It must not be reported as units sold.

## Run on Windows
Open Command Prompt or VS Code terminal in this project folder:

```bash
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python analysis.py
streamlit run app.py
```

If `py` is unavailable, use `python` instead. The dashboard opens in your browser.

## Outputs
The analysis script creates:
- `outputs/cleaned_amazon.csv`
- `outputs/category_summary.csv`
- `outputs/discount_demand_summary.csv`
- `outputs/discount_quality_summary.csv`
- `outputs/over_discounted_products.csv`
- `outputs/category_discount_ceilings.csv`
- `outputs/category_discount.png`
- `outputs/discount_vs_demand.png`
- `outputs/discount_vs_rating.png`
- `outputs/business_findings.txt`

## Analysis approach
- Cleans currency, percentage, rating, and rating-count fields.
- Drops rows with invalid required numeric values.
- Keeps one row per `product_id`.
- Splits category into main and subcategory.
- Adds discount amount, discount bands, and price bands.
- Uses category medians and discount-band medians to reduce outlier influence.
- Screens over-discounted products using: discount > 60%, rating_count below the category median, and rating < 4.0.

## Discount ceiling interpretation
The category ceiling output is a **descriptive starting point**, not a proven optimal discount. It identifies the highest observed discount band in which median rating_count is at least the category median and average rating is at least 4.0. If no band meets those rules, it recommends testing 20–40% first. Always validate with an A/B test and profit/margin data.

## Business recommendations to discuss
1. Avoid a single marketplace-wide discount cap; evaluate categories separately.
2. Prioritize reviewing products in the over-discounted list before cutting discounts broadly.
3. Compare the median rating_count by discount band and look for a plateau where deeper discounts no longer improve the proxy.
4. Protect contribution margin: a higher rating_count does not guarantee profitable sales.
5. Run a randomized A/B test on comparable traffic for the same product at two discount levels.

## Interview preparation
**Why rating_count?** Actual units sold are unavailable. Rating count is an observable popularity signal, but it is only a proxy.

**What is wrong with it?** Not every buyer leaves a rating. Older or more visible products may accumulate more ratings. It is cumulative and does not represent a time period or conversion rate.

**What data would you request?** Units sold by day/week, orders, revenue, net selling price, gross margin/contribution margin, product views, clicks, conversion rate, stock availability, promotion dates, and product age.

**Why median instead of mean?** Rating counts are typically skewed: a few products can have extremely high counts. The median is more robust to those outliers.

**Does discount cause demand?** The analysis is observational. Popular products may be discounted more, and other factors such as brand, price, ranking, advertising, and product age may explain the pattern. Correlation does not prove causation.

**What experiment would you run?** Randomly assign comparable eligible shoppers to two discount levels for the same product, keep other conditions consistent, and compare conversion, units sold, revenue, and contribution margin over the same period. Ensure stock and traffic are sufficient.
