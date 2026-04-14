import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os

# ── Settings ───────────────────────────────────────────────
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["font.family"] = "sans-serif"

os.makedirs("../outputs/charts", exist_ok=True)

# ── Load Data ──────────────────────────────────────────────
df_customers = pd.read_csv("../data/customers.csv")
df_products  = pd.read_csv("../data/products.csv")
df_orders    = pd.read_csv("../data/orders.csv")
df_returns   = pd.read_csv("../data/returns.csv")

# ── Fix Dates ──────────────────────────────────────────────
df_orders["order_date"]    = pd.to_datetime(df_orders["order_date"])
df_orders["delivery_date"] = pd.to_datetime(df_orders["delivery_date"])
df_customers["registration_date"] = pd.to_datetime(
    df_customers["registration_date"]
)

print("Data loaded successfully!")
print(f"  Customers : {len(df_customers):,}")
print(f"  Products  : {len(df_products):,}")
print(f"  Orders    : {len(df_orders):,}")
print(f"  Returns   : {len(df_returns):,}")
# ── Data Quality Check ─────────────────────────────────────
print("\n── MISSING VALUES ──────────────────────────")
print("\nOrders:")
print(df_orders.isnull().sum()[df_orders.isnull().sum() > 0])
print("\nCustomers:")
print(df_customers.isnull().sum()[df_customers.isnull().sum() > 0])

print("\n── DATA TYPES ──────────────────────────────")
print(df_orders.dtypes)

print("\n── ORDERS STATUS BREAKDOWN ─────────────────")
status_counts = df_orders["order_status"].value_counts()
status_pct    = df_orders["order_status"].value_counts(normalize=True) * 100
for status, count in status_counts.items():
    print(f"  {status:12} : {count:,} ({status_pct[status]:.1f}%)")

print("\n── DELIVERED ORDERS REVENUE STATS ──────────")
delivered = df_orders[df_orders["order_status"] == "Delivered"]
print(f"  Total Orders    : {len(delivered):,}")
print(f"  Total Revenue   : Rs.{delivered['total_amount_inr'].sum():,.0f}")
print(f"  Avg Order Value : Rs.{delivered['total_amount_inr'].mean():,.0f}")
print(f"  Min Order Value : Rs.{delivered['total_amount_inr'].min():,.0f}")
print(f"  Max Order Value : Rs.{delivered['total_amount_inr'].max():,.0f}")
# ── CHART 1: Monthly Revenue Trend ────────────────────────
print("\nGenerating Chart 1 — Monthly Revenue Trend...")

monthly = (
    delivered
    .groupby(delivered["order_date"].dt.to_period("M"))["total_amount_inr"]
    .sum()
    .reset_index()
)
monthly["order_date"]       = monthly["order_date"].astype(str)
monthly["revenue_cr"]       = monthly["total_amount_inr"] / 1e7
monthly["rolling_avg"]      = monthly["revenue_cr"].rolling(window=3).mean()

fig, ax = plt.subplots(figsize=(14, 5))

ax.fill_between(
    monthly["order_date"],
    monthly["revenue_cr"],
    alpha=0.15, color="#2E75B6"
)
ax.plot(
    monthly["order_date"],
    monthly["revenue_cr"],
    color="#2E75B6", linewidth=2, marker="o",
    markersize=4, label="Monthly Revenue"
)
ax.plot(
    monthly["order_date"],
    monthly["rolling_avg"],
    color="#E05C2A", linewidth=2,
    linestyle="--", label="3-Month Rolling Avg"
)

ax.set_title(
    "ShopNest — Monthly Revenue Trend (2023–2025)",
    fontsize=14, fontweight="bold", pad=15
)
ax.set_xlabel("Month", fontsize=11)
ax.set_ylabel("Revenue (₹ Crore)", fontsize=11)
ax.yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda x, _: f"₹{x:.1f}Cr")
)

step = max(1, len(monthly) // 12)
ax.set_xticks(range(0, len(monthly), step))
ax.set_xticklabels(
    monthly["order_date"].iloc[::step],
    rotation=45, ha="right", fontsize=9
)

ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig("../outputs/charts/C1_monthly_revenue_trend.png")
plt.close()
print("    Saved → outputs/charts/C1_monthly_revenue_trend.png")
# ── CHART 2: Revenue by Category ──────────────────────────
print("\nGenerating Chart 2 — Revenue by Category...")

cat_revenue = (
    delivered
    .merge(df_products[["product_id", "category"]], on="product_id")
    .groupby("category")["total_amount_inr"]
    .sum()
    .sort_values(ascending=True)
    / 1e7
)

colors = ["#BDD7EE", "#9DC3E6", "#2E75B6", "#1F4E79", "#0D2137"]

fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.barh(
    cat_revenue.index,
    cat_revenue.values,
    color=colors,
    edgecolor="white",
    height=0.6
)

for bar, val in zip(bars, cat_revenue.values):
    ax.text(
        val + 0.3, bar.get_y() + bar.get_height() / 2,
        f"₹{val:.1f}Cr",
        va="center", fontsize=10, fontweight="bold", color="#1F3864"
    )

ax.set_title(
    "ShopNest — Total Revenue by Product Category",
    fontsize=14, fontweight="bold", pad=15
)
ax.set_xlabel("Revenue (₹ Crore)", fontsize=11)
ax.set_ylabel("")
ax.xaxis.set_major_formatter(
    mticker.FuncFormatter(lambda x, _: f"₹{x:.0f}Cr")
)
ax.set_xlim(0, cat_revenue.max() * 1.15)
sns.despine(left=True, bottom=False)
plt.tight_layout()
plt.savefig("../outputs/charts/C2_revenue_by_category.png")
plt.close()
print("    Saved → outputs/charts/C2_revenue_by_category.png")
# ── CHART 3: Top 10 Cities by Revenue ─────────────────────
print("\nGenerating Chart 3 — Top 10 Cities by Revenue...")

city_revenue = (
    delivered
    .groupby("city")["total_amount_inr"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
    / 1e7
)

fig, ax = plt.subplots(figsize=(12, 5))

bar_colors = ["#1F4E79" if i < 3 else "#2E75B6"
              for i in range(len(city_revenue))]

bars = ax.bar(
    city_revenue.index,
    city_revenue.values,
    color=bar_colors,
    edgecolor="white",
    width=0.6
)

for bar, val in zip(bars, city_revenue.values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.1,
        f"₹{val:.1f}Cr",
        ha="center", fontsize=9,
        fontweight="bold", color="#1F3864"
    )

ax.set_title(
    "ShopNest — Top 10 Cities by Revenue",
    fontsize=14, fontweight="bold", pad=15
)
ax.set_xlabel("City", fontsize=11)
ax.set_ylabel("Revenue (₹ Crore)", fontsize=11)
ax.yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda x, _: f"₹{x:.0f}Cr")
)
ax.set_ylim(0, city_revenue.max() * 1.15)
plt.xticks(rotation=30, ha="right", fontsize=10)
sns.despine()
plt.tight_layout()
plt.savefig("../outputs/charts/C3_top10_cities_revenue.png")
plt.close()
print("    Saved → outputs/charts/C3_top10_cities_revenue.png")
# ── CHART 4: RFM Segment Distribution ─────────────────────
print("\nGenerating Chart 4 — RFM Segment Distribution...")

rfm_base = (
    delivered
    .groupby("customer_id")
    .agg(
        recency_days  = ("order_date", lambda x:
                         (pd.Timestamp("2025-12-31") - x.max()).days),
        frequency     = ("order_id", "count"),
        monetary_inr  = ("total_amount_inr", "sum")
    )
    .reset_index()
)

rfm_base["r_score"] = pd.qcut(
    rfm_base["recency_days"], q=5,
    labels=[5, 4, 3, 2, 1]
)
rfm_base["f_score"] = pd.qcut(
    rfm_base["frequency"].rank(method="first"), q=5,
    labels=[1, 2, 3, 4, 5]
)
rfm_base["m_score"] = pd.qcut(
    rfm_base["monetary_inr"].rank(method="first"), q=5,
    labels=[1, 2, 3, 4, 5]
)

rfm_base[["r_score","f_score","m_score"]] = (
    rfm_base[["r_score","f_score","m_score"]].astype(int)
)

def rfm_segment(row):
    r, f, m = row["r_score"], row["f_score"], row["m_score"]
    if r >= 4 and f >= 4 and m >= 4:
        return "Champion"
    elif r >= 3 and f >= 3:
        return "Loyal Customer"
    elif r >= 3 and f <= 2:
        return "Potential Loyalist"
    elif r <= 2 and f >= 3:
        return "At Risk"
    elif r == 1 and f == 1:
        return "Lost"
    else:
        return "Need Attention"

rfm_base["segment"] = rfm_base.apply(rfm_segment, axis=1)

seg_counts = rfm_base["segment"].value_counts()

seg_colors = {
    "Champion":           "#1F4E79",
    "Loyal Customer":     "#2E75B6",
    "Potential Loyalist": "#5BA3D9",
    "Need Attention":     "#F0A500",
    "At Risk":            "#E05C2A",
    "Lost":               "#C00000",
}
colors = [seg_colors.get(s, "#888888") for s in seg_counts.index]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

wedges, texts, autotexts = ax1.pie(
    seg_counts.values,
    labels=seg_counts.index,
    autopct="%1.1f%%",
    colors=colors,
    startangle=140,
    pctdistance=0.75,
    wedgeprops=dict(edgecolor="white", linewidth=2)
)
for text in autotexts:
    text.set_fontsize(9)
    text.set_fontweight("bold")
ax1.set_title(
    "Customer Segments — Distribution",
    fontsize=13, fontweight="bold"
)

bars = ax2.barh(
    seg_counts.index,
    seg_counts.values,
    color=colors,
    edgecolor="white",
    height=0.6
)
for bar, val in zip(bars, seg_counts.values):
    ax2.text(
        val + 10, bar.get_y() + bar.get_height() / 2,
        str(val), va="center",
        fontsize=10, fontweight="bold"
    )
ax2.set_title(
    "Customer Segments — Count",
    fontsize=13, fontweight="bold"
)
ax2.set_xlabel("Number of Customers", fontsize=11)
sns.despine(ax=ax2)

plt.suptitle(
    "ShopNest — RFM Customer Segmentation",
    fontsize=15, fontweight="bold", y=1.01
)
plt.tight_layout()
plt.savefig(
    "../outputs/charts/C4_rfm_segments.png",
    bbox_inches="tight"
)
plt.close()
print("    Saved → outputs/charts/C4_rfm_segments.png")
# ── CHART 5: Churn Rate by Acquisition Channel ────────────
print("\nGenerating Chart 5 — Churn Rate by Acquisition Channel...")

churn_cutoff = pd.Timestamp("2025-12-31") - pd.Timedelta(days=90)

last_order = (
    delivered
    .groupby("customer_id")["order_date"]
    .max()
    .reset_index()
    .rename(columns={"order_date": "last_order_date"})
)

customer_churn = df_customers.merge(last_order, on="customer_id", how="left")
customer_churn["churned"] = (
    customer_churn["last_order_date"] < churn_cutoff
).astype(int)

channel_churn = (
    customer_churn
    .groupby("acquisition_channel")
    .agg(
        total    = ("customer_id", "count"),
        churned  = ("churned", "sum")
    )
    .reset_index()
)
channel_churn["churn_rate_pct"] = (
    channel_churn["churned"] / channel_churn["total"] * 100
).round(1)
channel_churn = channel_churn.sort_values("churn_rate_pct", ascending=True)

colors = [
    "#C00000" if r > 20 else "#E05C2A" if r > 15 else "#2E75B6"
    for r in channel_churn["churn_rate_pct"]
]

fig, ax = plt.subplots(figsize=(11, 5))

bars = ax.barh(
    channel_churn["acquisition_channel"],
    channel_churn["churn_rate_pct"],
    color=colors,
    edgecolor="white",
    height=0.55
)

for bar, val in zip(bars, channel_churn["churn_rate_pct"]):
    ax.text(
        val + 0.3,
        bar.get_y() + bar.get_height() / 2,
        f"{val}%",
        va="center", fontsize=10, fontweight="bold"
    )

ax.axvline(
    x=channel_churn["churn_rate_pct"].mean(),
    color="gray", linestyle="--", linewidth=1.5,
    label=f'Avg: {channel_churn["churn_rate_pct"].mean():.1f}%'
)

ax.set_title(
    "ShopNest — Churn Rate by Acquisition Channel",
    fontsize=14, fontweight="bold", pad=15
)
ax.set_xlabel("Churn Rate (%)", fontsize=11)
ax.set_ylabel("")
ax.set_xlim(0, channel_churn["churn_rate_pct"].max() * 1.2)
ax.legend(fontsize=10)
sns.despine(left=True)
plt.tight_layout()
plt.savefig("../outputs/charts/C5_churn_by_channel.png")
plt.close()
print("    Saved → outputs/charts/C5_churn_by_channel.png")
# ── CHART 6: Correlation Heatmap ──────────────────────────
print("\nGenerating Chart 6 — Correlation Heatmap...")

customer_features = (
    delivered
    .groupby("customer_id")
    .agg(
        total_orders      = ("order_id",          "count"),
        total_revenue     = ("total_amount_inr",  "sum"),
        avg_order_value   = ("total_amount_inr",  "mean"),
        total_discount    = ("discount_inr",       "sum"),
        unique_products   = ("product_id",         "nunique"),
        recency_days      = ("order_date",
                             lambda x: (pd.Timestamp("2025-12-31")
                                        - x.max()).days)
    )
    .reset_index()
)

customer_features = customer_features.merge(
    df_customers[["customer_id", "is_premium_member", "city_tier"]],
    on="customer_id"
)

customer_features["churned"] = (
    customer_features["recency_days"] > 90
).astype(int)

corr_cols = [
    "total_orders", "total_revenue", "avg_order_value",
    "total_discount", "unique_products", "recency_days",
    "is_premium_member", "city_tier", "churned"
]

corr_matrix = customer_features[corr_cols].corr()

fig, ax = plt.subplots(figsize=(11, 8))

mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

sns.heatmap(
    corr_matrix,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1, vmax=1,
    square=True,
    linewidths=0.5,
    ax=ax,
    cbar_kws={"shrink": 0.8}
)

ax.set_title(
    "ShopNest — Feature Correlation Matrix",
    fontsize=14, fontweight="bold", pad=15
)
plt.xticks(rotation=45, ha="right", fontsize=10)
plt.yticks(rotation=0, fontsize=10)
plt.tight_layout()
plt.savefig("../outputs/charts/C6_correlation_heatmap.png")
plt.close()
print("    Saved → outputs/charts/C6_correlation_heatmap.png")
# ── CHART 7: Return Rate by Category ──────────────────────
print("\nGenerating Chart 7 — Return Rate by Category...")

delivered_count = (
    delivered
    .merge(df_products[["product_id","category"]], on="product_id")
    .groupby("category")["order_id"]
    .count()
    .reset_index()
    .rename(columns={"order_id":"delivered_orders"})
)

returns_count = (
    df_returns
    .merge(df_products[["product_id","category"]], on="product_id")
    .groupby("category")["return_id"]
    .count()
    .reset_index()
    .rename(columns={"return_id":"total_returns"})
)

return_analysis = delivered_count.merge(returns_count, on="category")
return_analysis["return_rate_pct"] = (
    return_analysis["total_returns"] /
    return_analysis["delivered_orders"] * 100
).round(2)
return_analysis = return_analysis.sort_values(
    "return_rate_pct", ascending=False
)

avg_return = return_analysis["return_rate_pct"].mean()

colors = [
    "#C00000" if r > avg_return else "#2E75B6"
    for r in return_analysis["return_rate_pct"]
]

fig, ax = plt.subplots(figsize=(11, 5))

bars = ax.bar(
    return_analysis["category"],
    return_analysis["return_rate_pct"],
    color=colors,
    edgecolor="white",
    width=0.55
)

for bar, val in zip(bars, return_analysis["return_rate_pct"]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.1,
        f"{val}%",
        ha="center", fontsize=10, fontweight="bold"
    )

ax.axhline(
    y=avg_return,
    color="gray", linestyle="--", linewidth=1.5,
    label=f"Avg Return Rate: {avg_return:.1f}%"
)

ax.set_title(
    "ShopNest — Product Return Rate by Category",
    fontsize=14, fontweight="bold", pad=15
)
ax.set_xlabel("Category", fontsize=11)
ax.set_ylabel("Return Rate (%)", fontsize=11)
ax.set_ylim(0, return_analysis["return_rate_pct"].max() * 1.2)
ax.legend(fontsize=10)
plt.xticks(fontsize=10)
sns.despine()
plt.tight_layout()
plt.savefig("../outputs/charts/C7_return_rate_category.png")
plt.close()
print("    Saved → outputs/charts/C7_return_rate_category.png")
# ── CHART 8: Cohort Retention Heatmap ─────────────────────
print("\nGenerating Chart 8 — Cohort Retention Heatmap...")

delivered["order_month"] = delivered["order_date"].dt.to_period("M")

first_order = (
    delivered
    .groupby("customer_id")["order_date"]
    .min()
    .reset_index()
    .rename(columns={"order_date": "first_order_date"})
)
first_order["cohort_month"] = (
    first_order["first_order_date"].dt.to_period("M")
)

cohort_df = delivered.merge(first_order[["customer_id","cohort_month"]],
                             on="customer_id")
cohort_df["month_number"] = (
    cohort_df["order_month"] - cohort_df["cohort_month"]
).apply(lambda x: x.n)

cohort_counts = (
    cohort_df[cohort_df["month_number"] <= 11]
    .groupby(["cohort_month","month_number"])["customer_id"]
    .nunique()
    .reset_index()
    .rename(columns={"customer_id":"customers"})
)

cohort_sizes = (
    first_order.groupby("cohort_month")["customer_id"]
    .nunique()
    .reset_index()
    .rename(columns={"customer_id":"cohort_size"})
)

cohort_counts = cohort_counts.merge(cohort_sizes, on="cohort_month")
cohort_counts["retention_pct"] = (
    cohort_counts["customers"] /
    cohort_counts["cohort_size"] * 100
).round(1)

cohort_pivot = cohort_counts.pivot_table(
    index="cohort_month",
    columns="month_number",
    values="retention_pct"
)
cohort_pivot.index = cohort_pivot.index.astype(str)
cohort_pivot.columns = [f"M{c}" for c in cohort_pivot.columns]

fig, ax = plt.subplots(figsize=(16, 10))

sns.heatmap(
    cohort_pivot,
    annot=True,
    fmt=".0f",
    cmap="YlOrRd_r",
    linewidths=0.5,
    linecolor="white",
    ax=ax,
    cbar_kws={"label": "Retention Rate (%)"},
    vmin=0, vmax=100
)

ax.set_title(
    "ShopNest — Monthly Cohort Retention Heatmap (%)",
    fontsize=15, fontweight="bold", pad=20
)
ax.set_xlabel("Month Number After Acquisition", fontsize=12)
ax.set_ylabel("Cohort (Acquisition Month)", fontsize=12)
plt.xticks(fontsize=9)
plt.yticks(fontsize=9, rotation=0)
plt.tight_layout()
plt.savefig("../outputs/charts/C8_cohort_retention_heatmap.png",
            bbox_inches="tight")
plt.close()
print("    Saved → outputs/charts/C8_cohort_retention_heatmap.png")

print("\n" + "="*50)
print("  ALL 8 CHARTS GENERATED SUCCESSFULLY")
print("  Saved in → outputs/charts/")
print("="*50)