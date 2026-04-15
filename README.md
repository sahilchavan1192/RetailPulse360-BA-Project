# RetailPulse 360 — Customer Revenue Intelligence Platform

**Business Analyst Portfolio Project**  
**Client:** ShopNest E-Commerce Pvt. Ltd. (Simulated)  
**Prepared by:** Sahil Chavan 
**Period:** January 2023 – December 2025

---

## Project Overview

ShopNest, a mid-size Indian e-commerce company, was losing customers without understanding why. Revenue was growing on paper but monthly active customers had dropped 22% and only 31% of first-time buyers were coming back for a second purchase.

This project analyses three years of transaction data across 5,000 customers and 15 Indian cities to identify the root causes of churn, build a predictive model to catch at-risk customers early, and deliver actionable business recommendations backed by data.

---

## Business Problem

- 24.5% customer churn rate with no early warning system in place
- ₹95.66 Crore gross revenue heavily concentrated in one category (Electronics — 74.5%)
- Premium membership programme at 1.9% adoption vs 30% target
- No single source of truth — finance and marketing working from separate reports

---

## Tools & Technologies

| Tool | Purpose |
|------|---------|
| Python (Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, SHAP, Faker) | Data generation, EDA, machine learning |
| SQL (SQLite) | Data extraction, RFM segmentation, cohort analysis |
| Power BI | 3-page executive dashboard with DAX measures |
| Excel / Google Sheets | KPI summary, pivot analysis, business reporting |
| Git & GitHub | Version control and portfolio hosting |

---

## Project Structure

RetailPulse360-BA-Project/
├── data/                          # Raw CSV datasets (synthetic)
│   ├── customers.csv              # 5,000 customer records
│   ├── orders.csv                 # 70,433 order transactions
│   ├── products.csv               # 200 product catalogue
│   └── returns.csv                # 7,070 return records
├── scripts/
│   ├── phase2a_data_generation.py # Synthetic data generation using Faker
│   ├── phase3_eda.py              # EDA and 8 analytical visualisations
│   └── phase4_modelling.py        # ML models + SHAP explainability
├── outputs/
│   ├── charts/                    # 12 analytical charts (PNG)
│   └── models/                    # Churn predictions output (CSV)
├── Query_Results/                 # SQL query result screenshots
├── ShopNest_Dashboard.pbix        # Power BI 3-page dashboard
├── shopnest.db                    # SQLite database
└── README.md

---

## Project Phases

### Phase 1 — Business Problem Statement
Formal BPS document defining the problem, KPIs, scope, stakeholder map and sign-off. Written before any technical work began.

### Phase 2 — Data Generation & SQL Analysis
Generated 50,000+ rows of realistic Indian e-commerce data using Python Faker library. Wrote 7 SQL queries covering:
- Churn flag (90-day inactivity rule)
- Revenue by city × category (GROUP BY + HAVING)
- Month-over-month growth (LAG window function)
- RFM segmentation (NTILE + CASE WHEN)
- Customer Lifetime Value — top 10% (NTILE decile)
- Return rate by category (CTE + LEFT JOIN)
- Cohort retention table (4 CTEs + TIMESTAMPDIFF)

### Phase 3 — Python EDA & Visualisations
Data cleaning, feature engineering and 8 business charts:
- Monthly revenue trend with 3-month rolling average
- Revenue by product category
- Top 10 cities by revenue
- RFM customer segment distribution (pie + bar)
- Churn rate by acquisition channel
- Feature correlation heatmap
- Return rate by category
- Cohort retention heatmap

### Phase 4 — Predictive Modelling
Built and compared 3 ML models for churn prediction:

| Model | Accuracy | Recall | ROC-AUC |
|-------|----------|--------|---------|
| Logistic Regression | 78.1% | 33.1% | 80.1% |
| **Random Forest** | **79.0%** | **39.6%** | **78.2%** |
| XGBoost | 76.3% | 39.2% | 76.1% |

**Random Forest selected** — highest Recall matters most for churn (missing a churner is more costly than a false positive).

SHAP explainability identified top churn drivers:
1. `tenure_months` (0.0997) — new customers churn most
2. `frequency` (0.0502) — low order frequency = high risk
3. `unique_products` (0.0493) — single-category buyers churn more

Output: 79 High Risk, 249 Medium Risk, 625 Low Risk customers scored.

### Phase 5 — Excel Business Summary
Multi-tab Google Sheets workbook with:
- Live KPI dashboard with conditional formatting (9 KPIs)
- Revenue pivot table by city × order status
- RFM segment summary with colour coding
- 6 strategic recommendations with effort/timeline/impact

### Phase 6 — Power BI Dashboard
3-page interactive report with DAX measures, slicers and drill-through:
- **Page 1:** Executive Overview — 6 KPI cards, revenue by city, orders by status, revenue trend
- **Page 2:** Churn Intelligence — risk segment distribution, churn by channel, high-risk customer table
- **Page 3:** Revenue Intelligence — revenue by category, payment method breakdown, city tier analysis

### Phase 7 — Final BA Report
Formal business report covering problem background, methodology, key findings, model results, 6 prioritised recommendations and implementation priority matrix.

---

## Key Findings

1. **Churn is platform-wide** — all 6 acquisition channels show 23-26% churn. The problem happens after acquisition, not during.
2. **Electronics dependency** — 74.5% of revenue from one category is a concentration risk.
3. **Kolkata > Mumbai** — Kolkata generated ₹9.6 Cr vs Mumbai's ₹8.3 Cr. Marketing budget allocation does not reflect this.
4. **Cohort improvement** — 2023 cohorts retained at 20-30% by Month 2. 2025 cohorts retaining at 60-75%. Things are improving.
5. **Premium membership is broken** — SHAP value of 0.0046. Near-zero impact on churn. Needs full redesign.

---

## Recommendations Summary

| Priority | Recommendation | Effort | Impact | Timeline |
|----------|---------------|--------|--------|----------|
| 1 | Win-back + At-Risk campaigns (455 Lost, 825 At Risk customers) | Low | ₹35L recovery | 15 Days |
| 2 | 60-day onboarding retention sequence (Day 7, 30, 60) | Low | ₹20L/month saved | 30 Days |
| 3 | Reallocate marketing budget to Kolkata, Bengaluru, Pune | Low | 10-15% uplift | 45 Days |
| 4 | Redesign premium membership with real benefits | Medium | ₹15L/month | 60 Days |
| 5 | Cross-category recommendation engine | Medium | 36% churn reduction | 90 Days |
| 6 | Platform-wide returns root cause audit | High | ₹1.5Cr/year | 90 Days |

---

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/sahilchavan1192/RetailPulse360-BA-Project.git
cd RetailPulse360-BA-Project

# 2. Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows

# 3. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap faker imbalanced-learn

# 4. Generate data
python scripts/phase2a_data_generation.py

# 5. Run EDA
python scripts/phase3_eda.py

# 6. Run ML models
python scripts/phase4_modelling.py
```

---

## Dataset

All data is synthetically generated using Python's Faker library with Indian locale (`en_IN`). No real customer data is used. The dataset simulates realistic Indian e-commerce patterns — Indian names, cities, brands, price ranges and purchase behaviour.

---

## Contact

**Sahil Chavan**  
Aspiring Business Analyst 
📧 sahilchavan3344@gmail.com  
🔗 [LinkedIn](https://www.linkedin.com/in/sahil-chavan-228556225/)

---

*This project was built as part of a Business Analyst portfolio to demonstrate end-to-end BA capability across problem definition, data engineering, SQL analysis, Python EDA, Excel reporting, and Power BI dashboarding.*
