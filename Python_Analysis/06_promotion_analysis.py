
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Dataset path
DATASET_PATH = PROJECT_DIR / "Dataset" / "train.csv"

print("Loading sales dataset...")

df = pd.read_csv(DATASET_PATH)

# Separate records with and without promotions
df["promotion_status"] = df["onpromotion"].apply(
    lambda x: "Promotion Active" if x > 0 else "No Promotion"
)

# Calculate average sales
promotion_sales = (
    df.groupby("promotion_status")["sales"]
    .mean()
)

print("\nAverage Sales by Promotion Status:")
print(promotion_sales)

# Calculate total sales
total_promotion_sales = (
    df.groupby("promotion_status")["sales"]
    .sum()
)

print("\nTotal Sales by Promotion Status:")
print(total_promotion_sales)

# Create chart
plt.figure(figsize=(9, 6))

promotion_sales.plot(kind="bar")

plt.title("Average Sales: Promotion vs No Promotion")
plt.xlabel("Promotion Status")
plt.ylabel("Average Sales")

plt.xticks(rotation=0)
plt.grid(axis="y")
plt.tight_layout()

# Save chart
OUTPUT_PATH = (
    PROJECT_DIR /
    "Python_Analysis" /
    "promotion_sales_analysis.png"
)

plt.savefig(OUTPUT_PATH, dpi=300)

plt.show()

print("\nPromotion analysis completed!")
print("Chart saved at:", OUTPUT_PATH)
