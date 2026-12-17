
import pandas as pd
from pathlib import Path

# ==========================================
# STEP 1: PROJECT DIRECTORY
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_DIR / "Dataset" / "test.csv"

print("Loading Kaggle test dataset...")

# ==========================================
# STEP 2: LOAD TEST DATA
# ==========================================

df = pd.read_csv(
    DATASET_PATH,
    parse_dates=["date"]
)

# ==========================================
# STEP 3: BASIC INFORMATION
# ==========================================

print("\nTEST DATASET INFORMATION")
print("===================================")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 10 Records:")
print(df.head(10))

print("\nColumn Names:")
print(df.columns.tolist())

# ==========================================
# STEP 4: DATE RANGE
# ==========================================

print("\nDATE RANGE")
print("===================================")

print("Starting Date:", df["date"].min())
print("Ending Date:", df["date"].max())

# ==========================================
# STEP 5: STORE AND PRODUCT INFORMATION
# ==========================================

print("\nSTORE INFORMATION")
print("===================================")

print("Unique Stores:", df["store_nbr"].nunique())

print("\nPRODUCT INFORMATION")
print("===================================")

print("Unique Product Families:", df["family"].nunique())

# ==========================================
# STEP 6: PROMOTION INFORMATION
# ==========================================

print("\nPROMOTION INFORMATION")
print("===================================")

print("Total Promotion Records:", df["onpromotion"].sum())

print(
    "Records with Promotions:",
    (df["onpromotion"] > 0).sum()
)

# ==========================================
# STEP 7: MISSING VALUES
# ==========================================

print("\nMISSING VALUES")
print("===================================")

print(df.isnull().sum())

# ==========================================
# STEP 8: DUPLICATE CHECK
# ==========================================

duplicates = df.duplicated(
    subset=["date", "store_nbr", "family"]
).sum()

print("\nDuplicate Records:", duplicates)

# ==========================================
# STEP 9: FINAL RESULT
# ==========================================

print("\n===================================")
print("TEST DATA INSPECTION COMPLETED!")
print("===================================")
