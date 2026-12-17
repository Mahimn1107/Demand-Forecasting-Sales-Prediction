
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Dataset path
DATASET_PATH = PROJECT_DIR / "Dataset" / "train.csv"

print("Loading sales dataset...")

df = pd.read_csv(DATASET_PATH)

# Calculate total sales by product family
family_sales = (
    df.groupby("family")["sales"]
    .sum()
    .sort_values(ascending=False)
)

print("\nSales by Product Family:")
print(family_sales)

# Top 10 product families
top_10_families = family_sales.head(10)

# Bottom 10 product families
bottom_10_families = family_sales.tail(10)

# Plot top 10 product families
plt.figure(figsize=(13, 6))

top_10_families.plot(kind="bar")

plt.title("Top 10 Product Families by Total Sales")
plt.xlabel("Product Family")
plt.ylabel("Total Sales")

plt.xticks(rotation=45, ha="right")
plt.grid(axis="y")
plt.tight_layout()

# Save chart
OUTPUT_PATH = (
    PROJECT_DIR /
    "Python_Analysis" /
    "top_10_product_families.png"
)

plt.savefig(OUTPUT_PATH, dpi=300)

plt.show()

print("\nBottom 10 Product Families:")
print(bottom_10_families)

print("\nProduct family analysis completed!")
print("Chart saved at:", OUTPUT_PATH)
