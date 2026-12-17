
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==========================================
# STEP 1: PROJECT DIRECTORY
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_DIR / "Dataset"

print("Loading training and validation data...")

# ==========================================
# STEP 2: LOAD REQUIRED DATA
# ==========================================

columns = ["date", "store_nbr", "family", "sales"]

train_df = pd.read_csv(
    DATASET_PATH / "train_prepared.csv",
    usecols=columns,
    parse_dates=["date"]
)

validation_df = pd.read_csv(
    DATASET_PATH / "validation_prepared.csv",
    usecols=columns,
    parse_dates=["date"]
)

# Combine data to calculate historical sales features
df = pd.concat(
    [train_df, validation_df],
    ignore_index=True
)

# Sort by each store, product family and date
df = df.sort_values(
    ["store_nbr", "family", "date"]
).reset_index(drop=True)

print("\nCombined Dataset Shape:")
print(df.shape)

# ==========================================
# STEP 3: CREATE LAG FEATURES
# ==========================================

group_columns = ["store_nbr", "family"]

# Sales from 7 days ago
df["sales_lag_7"] = (
    df.groupby(group_columns)["sales"].shift(7)
)

# Sales from 14 days ago
df["sales_lag_14"] = (
    df.groupby(group_columns)["sales"].shift(14)
)

# Average sales from previous 7 days
df["rolling_mean_7"] = (
    df.groupby(group_columns)["sales"]
    .transform(lambda x: x.shift(1).rolling(7).mean())
)

# ==========================================
# STEP 4: REMOVE ROWS WITHOUT HISTORY
# ==========================================

df = df.dropna(
    subset=["sales_lag_7", "sales_lag_14", "rolling_mean_7"]
).copy()

# ==========================================
# STEP 5: SPLIT TRAINING AND VALIDATION
# ==========================================

train_data = df[
    df["date"] < "2017-01-01"
].copy()

validation_data = df[
    (df["date"] >= "2017-01-01") &
    (df["date"] < "2017-07-01")
].copy()

print("\nTraining Records:", len(train_data))
print("Validation Records:", len(validation_data))

# ==========================================
# STEP 6: BASELINE PREDICTION
# ==========================================

# Predict sales using sales from 7 days ago
y_actual = validation_data["sales"]

y_predicted = validation_data["sales_lag_7"].clip(lower=0)

# ==========================================
# STEP 7: MODEL EVALUATION
# ==========================================

mae = mean_absolute_error(
    y_actual,
    y_predicted
)

rmse = np.sqrt(
    mean_squared_error(y_actual, y_predicted)
)

wape = (
    np.abs(y_actual - y_predicted).sum()
    / np.abs(y_actual).sum()
) * 100

print("\n===================================")
print("BASELINE FORECASTING RESULTS")
print("===================================")

print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"WAPE: {wape:.2f}%")

# ==========================================
# STEP 8: SAVE PREDICTIONS
# ==========================================

predictions = validation_data[
    ["date", "store_nbr", "family", "sales"]
].copy()

predictions["predicted_sales"] = y_predicted.values

OUTPUT_PATH = (
    PROJECT_DIR /
    "Machine_Learning" /
    "baseline_predictions.csv"
)

predictions.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nBaseline forecasting completed!")

print("Predictions saved at:")
print(OUTPUT_PATH)
