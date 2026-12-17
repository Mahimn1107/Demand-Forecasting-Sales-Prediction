
import pandas as pd
from pathlib import Path

# Find the project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Dataset location
DATASET_PATH = PROJECT_DIR / "Dataset" / "train.csv"

# Load the training dataset
print("Loading the dataset...")

df = pd.read_csv(DATASET_PATH, parse_dates=["date"])

# Display basic information
print("\nDataset loaded successfully!")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDate range:")
print("Start date:", df["date"].min())
print("End date:", df["date"].max())





# Basic statistical analysis

print("\nSales Statistics:")
print(df["sales"].describe())

print("\nNumber of Unique Stores:")
print(df["store_nbr"].nunique())

print("\nNumber of Product Families:")
print(df["family"].nunique())

print("\nTotal Sales:")
print(df["sales"].sum())

print("\nAverage Daily Record Sales:")
print(df["sales"].mean())
