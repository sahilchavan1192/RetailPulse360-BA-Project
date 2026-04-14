import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")
import os

from sklearn.model_selection     import train_test_split, cross_val_score
from sklearn.preprocessing       import StandardScaler
from sklearn.linear_model        import LogisticRegression
from sklearn.ensemble            import RandomForestClassifier
from sklearn.metrics             import (accuracy_score, precision_score,
                                          recall_score, f1_score,
                                          roc_auc_score, roc_curve,
                                          confusion_matrix, classification_report)
from xgboost                     import XGBClassifier
import shap

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150
os.makedirs("../outputs/models", exist_ok=True)
os.makedirs("../outputs/charts", exist_ok=True)

# ── Load Data ──────────────────────────────────────────────
df_customers = pd.read_csv("../data/customers.csv")
df_orders    = pd.read_csv("../data/orders.csv")

df_orders["order_date"] = pd.to_datetime(df_orders["order_date"])
df_customers["registration_date"] = pd.to_datetime(
    df_customers["registration_date"]
)

delivered = df_orders[df_orders["order_status"] == "Delivered"].copy()

print("Data loaded successfully!")
print(f"  Delivered orders : {len(delivered):,}")
# ── Feature Engineering ────────────────────────────────────
print("\nBuilding customer features...")

REFERENCE_DATE = pd.Timestamp("2025-12-31")
CHURN_DAYS     = 90

customer_features = (
    delivered
    .groupby("customer_id")
    .agg(
        recency_days      = ("order_date",
                             lambda x: (REFERENCE_DATE - x.max()).days),
        frequency         = ("order_id",         "count"),
        monetary_inr      = ("total_amount_inr",  "sum"),
        avg_order_value   = ("total_amount_inr",  "mean"),
        total_discount    = ("discount_inr",       "sum"),
        unique_products   = ("product_id",         "nunique"),
        unique_categories = ("product_id",
                             lambda x: delivered.loc[
                                 x.index, "product_id"
                             ].map(
                                 df_orders.set_index("product_id").get(
                                     "product_id", {}
                                 )
                             ).nunique()),
        avg_quantity      = ("quantity",           "mean"),
        has_promo         = ("promo_code",
                             lambda x: (x != "").sum() / len(x)),
    )
    .reset_index()
)

# Simpler category count using orders directly
cat_per_customer = (
    delivered
    .merge(
        pd.read_csv("../data/products.csv")[["product_id","category"]],
        on="product_id"
    )
    .groupby("customer_id")["category"]
    .nunique()
    .reset_index()
    .rename(columns={"category": "unique_categories"})
)

customer_features = customer_features.drop(
    columns=["unique_categories"]
).merge(cat_per_customer, on="customer_id")

# Merge customer profile columns
customer_features = customer_features.merge(
    df_customers[[
        "customer_id", "city_tier",
        "is_premium_member", "acquisition_channel"
    ]],
    on="customer_id"
)

# Encode acquisition channel
customer_features = pd.get_dummies(
    customer_features,
    columns=["acquisition_channel"],
    drop_first=True
)

# Tenure in months
reg_dates = pd.to_datetime(
    df_customers.set_index("customer_id")
    .loc[customer_features["customer_id"], "registration_date"]
    .values
)
customer_features["tenure_months"] = (
    (REFERENCE_DATE - reg_dates) / np.timedelta64(30, "D")
).astype(int)

# Target variable — churn flag
customer_features["churned"] = (
    customer_features["recency_days"] > CHURN_DAYS
).astype(int)

print(f"  Total customers      : {len(customer_features):,}")
print(f"  Features built       : {customer_features.shape[1]-2}")
print(f"  Churned customers    : {customer_features['churned'].sum():,}")
print(f"  Active customers     : {(customer_features['churned']==0).sum():,}")
print(f"  Churn rate           : {customer_features['churned'].mean()*100:.1f}%")
# ── Train Test Split ───────────────────────────────────────
print("\nPreparing train/test split...")

feature_cols = [c for c in customer_features.columns
                if c not in ["customer_id", "churned",
                             "recency_days"]]

X = customer_features[feature_cols]
y = customer_features["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size    = 0.20,
    random_state = 42,
    stratify     = y
)

scaler  = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"  Training set   : {len(X_train):,} customers")
print(f"  Test set       : {len(X_test):,} customers")
print(f"  Features used  : {len(feature_cols)}")
print(f"  Churn rate (train) : {y_train.mean()*100:.1f}%")
print(f"  Churn rate (test)  : {y_test.mean()*100:.1f}%")
# ── Train Models ───────────────────────────────────────────
print("\nTraining models...")

models = {
    "Logistic Regression": LogisticRegression(
        random_state=42, max_iter=1000
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=100, random_state=42,
        eval_metric="logloss", verbosity=0
    ),
}

results = {}

for name, model in models.items():
    print(f"\n  Training {name}...")

    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        y_pred      = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred       = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

    cv_scores = cross_val_score(
        model,
        X_train_scaled if name == "Logistic Regression" else X_train,
        y_train,
        cv=5, scoring="roc_auc"
    )

    results[name] = {
        "model":        model,
        "y_pred":       y_pred,
        "y_pred_proba": y_pred_proba,
        "accuracy":     round(accuracy_score(y_test, y_pred) * 100, 2),
        "precision":    round(precision_score(y_test, y_pred) * 100, 2),
        "recall":       round(recall_score(y_test, y_pred) * 100, 2),
        "f1":           round(f1_score(y_test, y_pred) * 100, 2),
        "roc_auc":      round(roc_auc_score(y_test, y_pred_proba) * 100, 2),
        "cv_mean":      round(cv_scores.mean() * 100, 2),
        "cv_std":       round(cv_scores.std() * 100, 2),
    }

    print(f"    Accuracy  : {results[name]['accuracy']}%")
    print(f"    Precision : {results[name]['precision']}%")
    print(f"    Recall    : {results[name]['recall']}%")
    print(f"    F1 Score  : {results[name]['f1']}%")
    print(f"    ROC-AUC   : {results[name]['roc_auc']}%")
    print(f"    CV Score  : {results[name]['cv_mean']}% "
          f"(+/- {results[name]['cv_std']}%)")
    # ── Model Comparison Chart ─────────────────────────────────
print("\nGenerating model comparison charts...")

metrics   = ["accuracy", "precision", "recall", "f1", "roc_auc"]
model_names = list(results.keys())
x         = np.arange(len(metrics))
width     = 0.25
colors    = ["#2E75B6", "#1F4E79", "#E05C2A"]

fig, ax = plt.subplots(figsize=(13, 6))

for i, (name, color) in enumerate(zip(model_names, colors)):
    vals = [results[name][m] for m in metrics]
    bars = ax.bar(x + i * width, vals, width,
                  label=name, color=color,
                  edgecolor="white")
    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{val:.0f}%",
            ha="center", fontsize=7.5,
            fontweight="bold", color="#1F3864"
        )

ax.set_title(
    "ShopNest — Churn Model Comparison",
    fontsize=14, fontweight="bold", pad=15
)
ax.set_xticks(x + width)
ax.set_xticklabels(
    ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
    fontsize=11
)
ax.set_ylabel("Score (%)", fontsize=11)
ax.set_ylim(0, 105)
ax.axhline(y=80, color="gray", linestyle="--",
           linewidth=1, label="Target: 80%")
ax.legend(fontsize=10)
sns.despine()
plt.tight_layout()
plt.savefig("../outputs/charts/C9_model_comparison.png")
plt.close()
print("    Saved → C9_model_comparison.png")

# ── ROC Curve ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))

colors_roc = ["#2E75B6", "#1F4E79", "#E05C2A"]
for (name, res), color in zip(results.items(), colors_roc):
    fpr, tpr, _ = roc_curve(y_test, res["y_pred_proba"])
    ax.plot(fpr, tpr, color=color, linewidth=2,
            label=f"{name} (AUC = {res['roc_auc']}%)")

ax.plot([0,1], [0,1], "k--", linewidth=1, label="Random Classifier")
ax.fill_between(
    roc_curve(y_test, results["Logistic Regression"]["y_pred_proba"])[0],
    roc_curve(y_test, results["Logistic Regression"]["y_pred_proba"])[1],
    alpha=0.05, color="#2E75B6"
)
ax.set_title(
    "ShopNest — ROC Curve Comparison",
    fontsize=14, fontweight="bold", pad=15
)
ax.set_xlabel("False Positive Rate", fontsize=11)
ax.set_ylabel("True Positive Rate", fontsize=11)
ax.legend(fontsize=10, loc="lower right")
sns.despine()
plt.tight_layout()
plt.savefig("../outputs/charts/C10_roc_curve.png")
plt.close()
print("    Saved → C10_roc_curve.png")
# ── Confusion Matrix — Random Forest ──────────────────────
print("\nGenerating confusion matrix...")

best_model_name = "Random Forest"
best_res        = results[best_model_name]

cm = confusion_matrix(y_test, best_res["y_pred"])
tn, fp, fn, tp = cm.ravel()

fig, ax = plt.subplots(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=False,
    fmt="d",
    cmap="Blues",
    linewidths=2,
    linecolor="white",
    ax=ax,
    cbar=False
)

labels = [
    [f"True Negative\n{tn}\n(Correctly predicted Active)",
     f"False Positive\n{fp}\n(Active predicted as Churned)"],
    [f"False Negative\n{fn}\n(Churned missed by model)",
     f"True Positive\n{tp}\n(Correctly predicted Churned)"]
]

for i in range(2):
    for j in range(2):
        ax.text(
            j + 0.5, i + 0.5, labels[i][j],
            ha="center", va="center",
            fontsize=9, fontweight="bold",
            color="white" if (i == 1 and j == 1) else "#1F3864"
        )

ax.set_title(
    f"ShopNest — Confusion Matrix ({best_model_name})",
    fontsize=13, fontweight="bold", pad=15
)
ax.set_xlabel("Predicted Label", fontsize=11)
ax.set_ylabel("Actual Label",    fontsize=11)
ax.set_xticklabels(["Active", "Churned"], fontsize=11)
ax.set_yticklabels(["Active", "Churned"], fontsize=11, rotation=0)
plt.tight_layout()
plt.savefig("../outputs/charts/C11_confusion_matrix.png")
plt.close()
print("    Saved → C11_confusion_matrix.png")

print(f"\n  Confusion Matrix Breakdown:")
print(f"    True Negatives  (Active    → Active)   : {tn}")
print(f"    False Positives (Active    → Churned)  : {fp}")
print(f"    False Negatives (Churned   → Active)   : {fn}")
print(f"    True Positives  (Churned   → Churned)  : {tp}")
print(f"\n  Business Impact:")
print(f"    Churners correctly caught : {tp} / {tp+fn} "
      f"({tp/(tp+fn)*100:.1f}%)")
print(f"    Churners missed           : {fn} "
      f"(revenue at risk)")
print(f"    False alarms              : {fp} "
      f"(wasted retention spend)")
# ── SHAP Feature Importance ────────────────────────────────
print("\nGenerating SHAP feature importance...")

best_model = results["Random Forest"]["model"]

explainer   = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test)

if isinstance(shap_values, list):
    shap_vals = shap_values[1]
elif len(np.array(shap_values).shape) == 3:
    shap_vals = np.array(shap_values)[:, :, 1]
else:
    shap_vals = shap_values

feature_names = list(X_test.columns)
shap_importance = pd.DataFrame({
    "feature":    feature_names,
    "importance": np.abs(shap_vals).mean(axis=0)
}).sort_values("importance", ascending=True)

fig, ax = plt.subplots(figsize=(10, 7))

colors = [
    "#1F4E79" if i >= len(shap_importance) - 3
    else "#2E75B6" if i >= len(shap_importance) - 6
    else "#BDD7EE"
    for i in range(len(shap_importance))
]

bars = ax.barh(
    shap_importance["feature"],
    shap_importance["importance"],
    color=colors,
    edgecolor="white",
    height=0.65
)

for bar, val in zip(bars, shap_importance["importance"]):
    ax.text(
        val + 0.0005,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.4f}",
        va="center", fontsize=9, fontweight="bold",
        color="#1F3864"
    )

ax.set_title(
    "ShopNest — SHAP Feature Importance (Random Forest)",
    fontsize=13, fontweight="bold", pad=15
)
ax.set_xlabel("Mean |SHAP Value| — Impact on Churn Prediction",
              fontsize=11)
ax.set_ylabel("")
sns.despine(left=True)
plt.tight_layout()
plt.savefig("../outputs/charts/C12_shap_importance.png")
plt.close()
print("    Saved → C12_shap_importance.png")
# ── Save Churn Predictions ─────────────────────────────────
print("\nSaving churn predictions...")

best_model = results["Random Forest"]["model"]

churn_proba = best_model.predict_proba(X_test)[:, 1]
churn_pred  = best_model.predict(X_test)

predictions_df = customer_features.iloc[X_test.index].copy()
predictions_df["churn_probability"] = (churn_proba * 100).round(1)
predictions_df["churn_predicted"]   = churn_pred
predictions_df["risk_segment"] = pd.cut(
    predictions_df["churn_probability"],
    bins    = [0, 30, 60, 100],
    labels  = ["Low Risk", "Medium Risk", "High Risk"]
)

predictions_df[[
    "customer_id", "frequency", "monetary_inr",
    "avg_order_value", "tenure_months", "unique_categories",
    "is_premium_member", "churned",
    "churn_probability", "churn_predicted", "risk_segment"
]].to_csv("../outputs/models/churn_predictions.csv", index=False)

print(f"    Saved → outputs/models/churn_predictions.csv")

risk_summary = predictions_df["risk_segment"].value_counts()
print(f"\n  Risk Segment Summary:")
for seg, count in risk_summary.items():
    print(f"    {seg:15} : {count} customers")

print("\n" + "="*50)
print("  PHASE 4 COMPLETE — MODEL SUMMARY")
print("="*50)
print(f"\n  Best Model     : Random Forest")
print(f"  ROC-AUC        : {results['Random Forest']['roc_auc']}%")
print(f"  Recall         : {results['Random Forest']['recall']}%")
print(f"  F1 Score       : {results['Random Forest']['f1']}%")
print(f"\n  Churners caught      : {tp} / {tp+fn}")
print(f"  High risk customers  : "
      f"{risk_summary.get('High Risk', 0)}")
print(f"  Model output saved   : outputs/models/")
print("="*50)
print("\n  Phase 4 Complete. Ready for Excel Summary.")