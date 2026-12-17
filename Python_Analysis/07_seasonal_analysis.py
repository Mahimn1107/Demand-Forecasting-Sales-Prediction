
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Dataset path
DATASET_PATH = PROJECT_DIR / "Dataset" / "train.csv"

print("Loading sales dataset...")

df = pd.read_csv(DATASET_PATH, parse_dates=["date"])

# Extract month from date
df["month"] = df["date"].dt.month

# Calculate average sales for each month
monthly_seasonality = (
    df.groupby("month")["sales"]
    .mean()
)

month_names = [
    "Jan", "Feb", "Mar", "Apr",
    "May", "Jun", "Jul", "Aug",
    "Sep", "Oct", "Nov", "Dec"
]

monthly_seasonality.index = month_names

print("\nAverage Sales by Month:")
print(monthly_seasonality)

# Create chart
plt.figure(figsize=(12, 6))

monthly_seasonality.plot(
    kind="bar",
    color="steelblue"
)

plt.title("Average Monthly Sales Seasonality")
plt.xlabel("Month")
plt.ylabel("Average Sales")

plt.xticks(rotation=0)
plt.grid(axis="y")
plt.tight_layout()

# Save chart
OUTPUT_PATH = (
    PROJECT_DIR /
    "Python_Analysis" /
    "seasonal_sales_analysis.png"
)

plt.savefig(OUTPUT_PATH, dpi=300)

plt.show()

print("\nSeasonal analysis completed!")
print("Chart saved at:", OUTPUT_PATH)
