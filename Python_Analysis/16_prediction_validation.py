
import pandas as pd
from pathlib import Path

# Project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_DIR / "Machine_Learning"
DATASET_DIR = PROJECT_DIR / "Dataset"

print("Loading prediction files...")

# Load files
predictions = pd.read_csv(
    MODEL_DIR / "final_demand_predictions.csv",
    parse_dates=["date"]
)

submission = pd.read_csv(
    MODEL_DIR / "kaggle_submission.csv"
)

test = pd.read_csv(
    DATASET_DIR / "test.csv"
)

sample_submission = pd.read_csv(
    DATASET_DIR / "sample_submission.csv"
)

# Check prediction count
print("\nPrediction Shape:")
print(predictions.shape)

print("\nSubmission Shape:")
print(submission.shape)

# Check missing values
print("\nMissing Values:")
print(predictions.isnull().sum())

# Check duplicate IDs
print("\nDuplicate Prediction IDs:")
print(predictions["id"].duplicated().sum())

# Check IDs against test dataset
print("\nAll Test IDs Present:")
print(set(test["id"]) == set(predictions["id"]))

# Check submission structure
print("\nSubmission Columns:")
print(submission.columns.tolist())

print("\nExpected Columns:")
print(sample_submission.columns.tolist())

# Check prediction values
print("\nPrediction Statistics:")
print(predictions["predicted_sales"].describe())

# Check Kaggle submission IDs
print("\nSubmission IDs Match:")
print(
    submission["id"].tolist()
    == sample_submission["id"].tolist()
)

# Final result
print("\n===================================")
print("PREDICTION VALIDATION COMPLETED!")
print("===================================")
