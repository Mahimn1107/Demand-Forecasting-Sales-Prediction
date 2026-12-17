
import pandas as pd
from pathlib import Path

# ==========================================
# STEP 1: PROJECT DIRECTORY
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_DIR / "Dataset"
MODEL_DIR = PROJECT_DIR / "Machine_Learning"

OUTPUT_DIR = PROJECT_DIR / "PowerBI_Dashboard"

OUTPUT_DIR.mkdir(exist_ok=True)

print("Preparing Power BI datasets...")

# ==========================================
# STEP 2: LOAD HISTORICAL SALES
# ==========================================

df = pd.read_csv(
    DATASET_DIR / "train.csv",
    parse_dates=["date"]
)

print("Historical dataset loaded:", df.shape)

# ==========================================
# STEP 3: CREATE MONTHLY SALES DATA
# ==========================================

df["year_month"] = df["date"].dt.to_period("M").astype(str)

monthly_sales = (
    df.groupby(
        ["year_month", "store_nbr", "family"],
        as_index=False
    )
    .agg(
        total_sales=("sales", "sum"),
        average_sales=("sales", "mean"),
        total_promotions=("onpromotion", "sum")
    )
)

monthly_sales.to_csv(
    OUTPUT_DIR / "monthly_sales.csv",
    index=False
)

print("Monthly sales dataset created!")

# ==========================================
# STEP 4: CREATE DAILY SALES SUMMARY
# ==========================================

daily_sales = (
    df.groupby("date", as_index=False)
    .agg(
        total_sales=("sales", "sum"),
        total_promotions=("onpromotion", "sum")
    )
)

daily_sales.to_csv(
    OUTPUT_DIR / "daily_sales.csv",
    index=False
)

print("Daily sales dataset created!")

# ==========================================
# STEP 5: CREATE STORE SUMMARY
# ==========================================

store_summary = (
    df.groupby("store_nbr", as_index=False)
    .agg(
        total_sales=("sales", "sum"),
        average_sales=("sales", "mean"),
        total_promotions=("onpromotion", "sum")
    )
    .sort_values("total_sales", ascending=False)
)

store_summary.to_csv(
    OUTPUT_DIR / "store_summary.csv",
    index=False
)

print("Store summary created!")

# ==========================================
# STEP 6: CREATE PRODUCT FAMILY SUMMARY
# ==========================================

family_summary = (
    df.groupby("family", as_index=False)
    .agg(
        total_sales=("sales", "sum"),
        average_sales=("sales", "mean"),
        total_promotions=("onpromotion", "sum")
    )
    .sort_values("total_sales", ascending=False)
)

family_summary.to_csv(
    OUTPUT_DIR / "product_family_summary.csv",
    index=False
)

print("Product family summary created!")

# ==========================================
# STEP 7: LOAD FUTURE PREDICTIONS
# ==========================================

predictions = pd.read_csv(
    MODEL_DIR / "final_demand_predictions.csv",
    parse_dates=["date"]
)

forecast_daily = (
    predictions.groupby("date", as_index=False)
    .agg(
        predicted_sales=("predicted_sales", "sum")
    )
)

forecast_daily.to_csv(
    OUTPUT_DIR / "forecast_daily.csv",
    index=False
)

print("Daily forecast dataset created!")

# ==========================================
# STEP 8: SAVE DETAILED FORECAST
# ==========================================

predictions.to_csv(
    OUTPUT_DIR / "detailed_forecast.csv",
    index=False
)

print("Detailed forecast dataset created!")

# ==========================================
# STEP 9: FINAL SUMMARY
# ==========================================

print("\n===================================")
print("POWER BI DATA PREPARATION COMPLETED")
print("===================================")

print("\nFiles created:")

for file in OUTPUT_DIR.glob("*.csv"):
    print(file.name)

print("\nAll Power BI datasets are ready!")
