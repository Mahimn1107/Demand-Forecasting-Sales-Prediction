
import pandas as pd
from pathlib import Path

# Project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Dataset path
DATASET_PATH = PROJECT_DIR / "Dataset" / "train.csv"

print("Loading dataset...")

# Load required columns
df = pd.read_csv(
    DATASET_PATH,
    parse_dates=["date"]
)

print("\nOriginal Dataset Shape:")
print(df.shape)

# Sort data by store, product family and date
df = df.sort_values(
    ["store_nbr", "family", "date"]
).reset_index(drop=True)

# Check duplicate records
duplicates = df.duplicated(
    subset=["date", "store_nbr", "family"]
).sum()

print("\nDuplicate Records:", duplicates)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Extract date-related features
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["day_of_week"] = df["date"].dt.dayofweek
df["week_of_year"] = (
    df["date"].dt.isocalendar().week.astype(int)
)

# Display prepared dataset
print("\nPrepared Dataset:")
print(df.head())

print("\nNew Dataset Shape:")
print(df.shape)

# Save prepared dataset
OUTPUT_PATH = (
    PROJECT_DIR /
    "Dataset" /
    "prepared_sales_data.csv"
)

df.to_csv(OUTPUT_PATH, index=False)

print("\nData preparation completed!")
print("Saved at:", OUTPUT_PATH)
