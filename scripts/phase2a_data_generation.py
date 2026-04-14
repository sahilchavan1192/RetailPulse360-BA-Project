import pandas as pd
import numpy as np
import random
import os
from datetime import datetime, timedelta
from faker import Faker

fake = Faker('en_IN')
np.random.seed(42)
random.seed(42)

os.makedirs("../data", exist_ok=True)

print("Setup complete. Starting data generation...")
# ── Constants ──────────────────────────────────────────────
NUM_CUSTOMERS = 5000
NUM_ORDERS    = 45000
NUM_RETURNS   = 4500

START_DATE = datetime(2023, 1, 1)
END_DATE   = datetime(2025, 12, 31)

CITIES = {
    "Mumbai":      ("Maharashtra",    1),
    "Delhi":       ("Delhi",          1),
    "Bengaluru":   ("Karnataka",      1),
    "Hyderabad":   ("Telangana",      1),
    "Chennai":     ("Tamil Nadu",     1),
    "Pune":        ("Maharashtra",    1),
    "Kolkata":     ("West Bengal",    1),
    "Ahmedabad":   ("Gujarat",        2),
    "Jaipur":      ("Rajasthan",      2),
    "Lucknow":     ("Uttar Pradesh",  2),
    "Nagpur":      ("Maharashtra",    2),
    "Bhopal":      ("Madhya Pradesh", 3),
    "Indore":      ("Madhya Pradesh", 3),
    "Coimbatore":  ("Tamil Nadu",     3),
    "Surat":       ("Gujarat",        2),
}

CATEGORIES = ["Electronics", "Fashion", "Home & Kitchen",
               "Personal Care", "Books & Stationery"]

CATEGORY_PRICE_RANGE = {
    "Electronics":        (1500,  85000),
    "Fashion":            (299,   8000),
    "Home & Kitchen":     (199,   15000),
    "Personal Care":      (99,    2500),
    "Books & Stationery": (49,    999),
}

GENDERS        = ["Male", "Female", "Other"]
GENDER_WEIGHTS = [0.52, 0.44, 0.04]

AGE_GROUPS  = ["18-24", "25-34", "35-44", "45-54", "55+"]
AGE_WEIGHTS = [0.18, 0.35, 0.27, 0.14, 0.06]

PAYMENT_METHODS = ["UPI", "Credit Card", "Debit Card",
                   "Net Banking", "Cash on Delivery"]
PAYMENT_WEIGHTS = [0.38, 0.22, 0.18, 0.10, 0.12]

ACQUISITION        = ["Organic Search", "Instagram Ads", "Google Ads",
                      "Referral", "Email Campaign", "Influencer"]
ACQUISITION_WEIGHTS = [0.28, 0.22, 0.18, 0.14, 0.12, 0.06]
# ── Helper Function ────────────────────────────────────────
def random_date(start, end):
    delta = end - start
    return start + timedelta(days=random.randint(0, delta.days))
# ── TABLE 1: CUSTOMERS ─────────────────────────────────────
print("\n[1/4] Generating customers table...")

city_list = list(CITIES.keys())
city_weights = [
    5 if CITIES[c][1] == 1 else 3 if CITIES[c][1] == 2 else 1
    for c in city_list
]

customers = []

for i in range(1, NUM_CUSTOMERS + 1):
    city        = random.choices(city_list, weights=city_weights)[0]
    state, tier = CITIES[city]
    gender      = random.choices(GENDERS, weights=GENDER_WEIGHTS)[0]

    customers.append({
        "customer_id":          f"CUST{i:05d}",
        "full_name":            fake.name_male() if gender == "Male" else fake.name_female(),
        "email":                fake.email(),
        "phone":                fake.phone_number(),
        "gender":               gender,
        "age_group":            random.choices(AGE_GROUPS, weights=AGE_WEIGHTS)[0],
        "city":                 city,
        "state":                state,
        "city_tier":            tier,
        "registration_date":    random_date(START_DATE, datetime(2025, 6, 30)).strftime("%Y-%m-%d"),
        "acquisition_channel":  random.choices(ACQUISITION, weights=ACQUISITION_WEIGHTS)[0],
        "is_premium_member":    random.choices([1, 0], weights=[0.22, 0.78])[0],
    })

df_customers = pd.DataFrame(customers)
df_customers.to_csv("../data/customers.csv", index=False)
print(f"    Done! {len(df_customers):,} customers saved → data/customers.csv")
# ── TABLE 2: PRODUCTS ──────────────────────────────────────
print("\n[2/4] Generating products table...")

PRODUCT_NAMES = {
    "Electronics":        ["Wireless Earbuds", "Smart Watch", "Laptop Stand",
                           "USB-C Hub", "Bluetooth Speaker", "Mechanical Keyboard",
                           "Webcam HD", "Power Bank 20000mAh", "LED Desk Lamp", "Tablet Cover"],
    "Fashion":            ["Cotton Kurta", "Denim Jacket", "Formal Shirt",
                           "Ethnic Saree", "Jogger Pants", "Leather Wallet",
                           "Sports Shoes", "Sunglasses", "Handbag", "Watch Strap"],
    "Home & Kitchen":     ["Non-Stick Pan", "Steel Water Bottle", "Air Purifier",
                           "Mixer Grinder", "Bedsheet Set", "Curtain Pair",
                           "Wall Clock", "Storage Box", "Induction Cooktop", "Pressure Cooker"],
    "Personal Care":      ["Face Serum", "Shampoo Pro", "Electric Trimmer",
                           "Moisturiser SPF50", "Lip Balm Pack", "Hair Oil",
                           "Body Lotion", "Face Wash", "Sunscreen SPF70", "Eye Cream"],
    "Books & Stationery": ["Data Analytics Handbook", "Python for Everyone",
                           "Business Strategy Guide", "Planner 2025", "Notebook Set",
                           "Sketch Pad A4", "Fountain Pen", "Highlighter Pack",
                           "Sticky Notes", "Ruler Set"],
}

BRANDS = {
    "Electronics":        ["BoAt", "Realme", "Zebronics", "Portronics", "Noise"],
    "Fashion":            ["Fabindia", "Raymond", "W for Woman", "Biba", "Peter England"],
    "Home & Kitchen":     ["Prestige", "Bajaj", "Pigeon", "Milton", "Solimo"],
    "Personal Care":      ["Mamaearth", "WOW", "Himalaya", "Biotique", "Plum"],
    "Books & Stationery": ["Penguin India", "Oxford", "Camlin", "Classmate", "Luxor"],
}

VARIANTS = ["Pro", "Lite", "Plus", "Max", "Classic", ""]

products = []
pid = 1

for cat in CATEGORIES:
    names  = PRODUCT_NAMES[cat]
    brands = BRANDS[cat]
    lo, hi = CATEGORY_PRICE_RANGE[cat]

    for j in range(40):
        price = round(random.uniform(lo, hi), 2)
        name  = random.choice(names) + " " + random.choice(VARIANTS)

        products.append({
            "product_id":       f"PROD{pid:04d}",
            "product_name":     name.strip(),
            "category":         cat,
            "brand":            random.choice(brands),
            "price_inr":        price,
            "cost_price_inr":   round(price * random.uniform(0.45, 0.70), 2),
            "stock_qty":        random.randint(5, 500),
            "rating":           round(random.uniform(3.0, 5.0), 1),
            "is_active":        random.choices([1, 0], weights=[0.92, 0.08])[0],
        })
        pid += 1

df_products = pd.DataFrame(products)
df_products.to_csv("../data/products.csv", index=False)
print(f"    Done! {len(df_products):,} products saved → data/products.csv")
# ── TABLE 3: ORDERS ────────────────────────────────────────
print("\n[3/4] Generating orders table...")

customer_ids = df_customers["customer_id"].tolist()
product_ids  = df_products["product_id"].tolist()

STATUSES       = ["Delivered", "Cancelled", "Returned", "Pending"]
STATUS_WEIGHTS = [0.78, 0.08, 0.10, 0.04]

PROMO_CODES = ["SAVE10", "FLAT200", "NEWUSER", "FESTIVE20", "PREMIUM15",
               None, None, None]

orders = []
oid    = 1

for cust_id in customer_ids:

    cust_reg = datetime.strptime(
        df_customers.loc[df_customers["customer_id"] == cust_id,
                         "registration_date"].values[0], "%Y-%m-%d"
    )

    n_orders = random.randint(3, 25)

    for _ in range(n_orders):
        order_date = random_date(max(cust_reg, START_DATE), END_DATE)
        product    = df_products.sample(1).iloc[0]
        qty        = random.choices([1,2,3,4,5], weights=[0.55,0.25,0.10,0.06,0.04])[0]
        unit_price = round(product["price_inr"] * random.uniform(0.85, 1.05), 2)
        promo      = random.choice(PROMO_CODES)
        discount   = round(unit_price * qty * random.uniform(0.05, 0.20), 2) if promo else 0.0
        total      = round(unit_price * qty - discount, 2)
        status     = random.choices(STATUSES, weights=STATUS_WEIGHTS)[0]

        if status == "Delivered":
            delivery_date = (order_date + timedelta(days=random.randint(2, 10))).strftime("%Y-%m-%d")
        else:
            delivery_date = None

        orders.append({
            "order_id":          f"ORD{oid:07d}",
            "customer_id":       cust_id,
            "product_id":        product["product_id"],
            "order_date":        order_date.strftime("%Y-%m-%d"),
            "delivery_date":     delivery_date,
            "quantity":          qty,
            "unit_price_inr":    unit_price,
            "discount_inr":      discount,
            "total_amount_inr":  total,
            "payment_method":    random.choices(PAYMENT_METHODS, weights=PAYMENT_WEIGHTS)[0],
            "promo_code":        promo if promo else "",
            "order_status":      status,
            "city":              df_customers.loc[
                                     df_customers["customer_id"] == cust_id,
                                     "city"].values[0],
        })
        oid += 1

df_orders = pd.DataFrame(orders)
df_orders.to_csv("../data/orders.csv", index=False)
print(f"    Done! {len(df_orders):,} orders saved → data/orders.csv")
# ── TABLE 4: RETURNS ───────────────────────────────────────
print("\n[4/4] Generating returns table...")

returned_orders = df_orders[
    df_orders["order_status"] == "Returned"
]["order_id"].tolist()

RETURN_REASONS = [
    "Defective product",
    "Wrong item delivered",
    "Product not as described",
    "Size/fit issue",
    "Changed mind",
    "Damaged in transit",
    "Better price found elsewhere",
    "Late delivery",
]
REASON_WEIGHTS = [0.22, 0.15, 0.18, 0.12, 0.10, 0.11, 0.07, 0.05]

REFUND_STATUSES = ["Refunded", "Pending", "Rejected"]
REFUND_WEIGHTS  = [0.82, 0.12, 0.06]

returns = []

for rid, ord_id in enumerate(returned_orders, 1):
    order_row = df_orders[df_orders["order_id"] == ord_id].iloc[0]
    order_dt  = datetime.strptime(order_row["order_date"], "%Y-%m-%d")
    return_dt = order_dt + timedelta(days=random.randint(1, 15))
    refund    = round(order_row["total_amount_inr"] * random.uniform(0.80, 1.00), 2)

    returns.append({
        "return_id":          f"RET{rid:05d}",
        "order_id":           ord_id,
        "customer_id":        order_row["customer_id"],
        "product_id":         order_row["product_id"],
        "return_date":        return_dt.strftime("%Y-%m-%d"),
        "return_reason":      random.choices(RETURN_REASONS, weights=REASON_WEIGHTS)[0],
        "refund_amount_inr":  refund,
        "refund_status":      random.choices(REFUND_STATUSES, weights=REFUND_WEIGHTS)[0],
        "return_condition":   random.choice(["Sealed", "Opened", "Damaged"]),
    })

df_returns = pd.DataFrame(returns)
df_returns.to_csv("../data/returns.csv", index=False)
print(f"    Done! {len(df_returns):,} returns saved → data/returns.csv")
# ── SUMMARY ────────────────────────────────────────────────
total_revenue = df_orders[
    df_orders["order_status"] == "Delivered"
]["total_amount_inr"].sum()

avg_order_value = df_orders[
    df_orders["order_status"] == "Delivered"
]["total_amount_inr"].mean()

last_order = df_orders.groupby("customer_id")["order_date"].max().reset_index()
last_order["order_date"] = pd.to_datetime(last_order["order_date"])
churn_cutoff = END_DATE - timedelta(days=90)
churned = last_order[last_order["order_date"] < churn_cutoff].shape[0]

print("\n" + "=" * 50)
print("  DATA GENERATION COMPLETE — SHOPNEST")
print("=" * 50)
print(f"  Customers       : {len(df_customers):,}")
print(f"  Products        : {len(df_products):,}")
print(f"  Orders          : {len(df_orders):,}")
print(f"  Returns         : {len(df_returns):,}")
print(f"\n  Total Revenue   : Rs.{total_revenue:,.0f}")
print(f"  Avg Order Value : Rs.{avg_order_value:,.0f}")
print(f"  Churned Customers: {churned:,} ({churned/len(df_customers)*100:.1f}%)")
print("=" * 50)
print("\n  All 4 CSV files saved in /data folder")
print("  Phase 2A Complete. Ready for SQL Analysis.\n")