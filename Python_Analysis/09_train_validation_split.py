
import pandas as pd
from pathlib import Path

# ==========================================
# STEP 1: PROJECT DIRECTORY
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_DIR /
    "Dataset" /
    "prepared_sales_data.csv"
)

print("Loading prepared dataset...")

# ==========================================
# STEP 2: LOAD DATASET
# ==========================================

df = pd.read_csv(
    DATASET_PATH,
    parse_dates=["date"]
)

print("\nOriginal Dataset Shape:")
print(df.shape)

# ==========================================
# STEP 3: CREATE TRAINING DATA
# ==========================================

train_df = df[
    df["date"] < "2017-01-01"
].copy()

# ==========================================
# STEP 4: CREATE VALIDATION DATA
# ==========================================

validation_df = df[
    (df["date"] >= "2017-01-01") &
    (df["date"] < "2017-07-01")
].copy()

# ==========================================
# STEP 5: DISPLAY DATASET INFORMATION
# ==========================================

print("\n========== TRAINING DATA ==========")

print("Shape:", train_df.shape)

print(
    "Date Range:",
    train_df["date"].min(),
    "to",
    train_df["date"].max()
)

print("\n======= VALIDATION DATA =========")

print("Shape:", validation_df.shape)

print(
    "Date Range:",
    validation_df["date"].min(),
    "to",
    validation_df["date"].max()
)

# ==========================================
# STEP 6: SAVE DATASETS
# ==========================================

train_path = (
    PROJECT_DIR /
    "Dataset" /
    "train_prepared.csv"
)

validation_path = (
    PROJECT_DIR /
    "Dataset" /
    "validation_prepared.csv"
)

train_df.to_csv(
    train_path,
    index=False
)

validation_df.to_csv(
    validation_path,
    index=False
)

# ==========================================
# STEP 7: FINAL CONFIRMATION
# ==========================================

print("\n===================================")
print("DATA SPLITTING COMPLETED SUCCESSFULLY!")
print("===================================")

print("\nTraining file saved:")
print(train_path)

print("\nValidation file saved:")
print(validation_path)

print("\nTotal training records:", len(train_df))
print("Total validation records:", len(validation_df))
