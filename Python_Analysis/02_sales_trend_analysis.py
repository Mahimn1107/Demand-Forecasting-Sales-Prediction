
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Load dataset
DATASET_PATH = PROJECT_DIR / "Dataset" / "train.csv"

print("Loading sales dataset...")

df = pd.read_csv(DATASET_PATH, parse_dates=["date"])

# Calculate total sales for each date
daily_sales = df.groupby("date")["sales"].sum()

# Display first few results
print("\nDaily Sales:")
print(daily_sales.head())

# Plot daily sales
plt.figure(figsize=(15, 6))

plt.plot(daily_sales.index, daily_sales.values)

plt.title("Daily Sales Trend (2013–2017)")
plt.xlabel("Date")
plt.ylabel("Total Sales")

plt.grid(True)
plt.tight_layout()

# Save chart
OUTPUT_PATH = PROJECT_DIR / "Python_Analysis" / "daily_sales_trend.png"

plt.savefig(OUTPUT_PATH, dpi=300)

plt.show()

print("\nDaily sales analysis completed!")
print("Chart saved at:", OUTPUT_PATH)
