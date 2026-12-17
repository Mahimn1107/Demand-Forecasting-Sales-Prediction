
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Dataset location
DATASET_PATH = PROJECT_DIR / "Dataset" / "train.csv"

print("Loading sales dataset...")

df = pd.read_csv(DATASET_PATH, parse_dates=["date"])

# Calculate monthly sales
monthly_sales = (
    df.set_index("date")["sales"]
    .resample("MS")
    .sum()
)

# Display monthly sales
print("\nMonthly Sales:")
print(monthly_sales)

# Create monthly sales chart
plt.figure(figsize=(15, 6))

plt.plot(
    monthly_sales.index,
    monthly_sales.values,
    marker="o"
)

plt.title("Monthly Sales Trend (2013–2017)")
plt.xlabel("Month")
plt.ylabel("Total Sales")

plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()

# Save chart
OUTPUT_PATH = (
    PROJECT_DIR /
    "Python_Analysis" /
    "monthly_sales_trend.png"
)

plt.savefig(OUTPUT_PATH, dpi=300)

plt.show()

print("\nMonthly sales analysis completed!")
print("Chart saved at:", OUTPUT_PATH)
