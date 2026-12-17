
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Dataset path
DATASET_PATH = PROJECT_DIR / "Dataset" / "train.csv"

print("Loading sales dataset...")

df = pd.read_csv(DATASET_PATH)

# Calculate total sales for each store
store_sales = (
    df.groupby("store_nbr")["sales"]
    .sum()
    .sort_values(ascending=False)
)

print("\nStore-wise Sales:")
print(store_sales)

# Top 10 stores
top_10_stores = store_sales.head(10)

# Bottom 10 stores
bottom_10_stores = store_sales.tail(10)

# Plot top 10 stores
plt.figure(figsize=(12, 6))

top_10_stores.plot(kind="bar")

plt.title("Top 10 Stores by Total Sales")
plt.xlabel("Store Number")
plt.ylabel("Total Sales")
plt.xticks(rotation=0)
plt.grid(axis="y")
plt.tight_layout()

# Save chart
OUTPUT_PATH = PROJECT_DIR / "Python_Analysis" / "top_10_stores.png"

plt.savefig(OUTPUT_PATH, dpi=300)

plt.show()

# Display bottom 10 stores
print("\nBottom 10 Stores:")
print(bottom_10_stores)

print("\nStore-wise analysis completed!")
print("Chart saved at:", OUTPUT_PATH)
