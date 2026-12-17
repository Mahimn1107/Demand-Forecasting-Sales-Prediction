
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==========================================
# STEP 1: PROJECT DIRECTORY
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_DIR / "Dataset"

print("Loading dataset...")

# ==========================================
# STEP 2: LOAD DATA
# ==========================================

columns = [
    "date",
    "store_nbr",
    "family",
    "sales",
    "onpromotion"
]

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

df = pd.concat(
    [train_df, validation_df],
    ignore_index=True
)

df = df.sort_values(
    ["store_nbr", "family", "date"]
).reset_index(drop=True)

print("Dataset loaded:", df.shape)

# ==========================================
# STEP 3: FEATURE ENGINEERING
# ==========================================

group_columns = ["store_nbr", "family"]

df["sales_lag_7"] = (
    df.groupby(group_columns)["sales"].shift(7)
)

df["sales_lag_14"] = (
    df.groupby(group_columns)["sales"].shift(14)
)

df["rolling_mean_7"] = (
    df.groupby(group_columns)["sales"]
    .transform(lambda x: x.shift(1).rolling(7).mean())
)

df["month"] = df["date"].dt.month
df["day_of_week"] = df["date"].dt.day_of_week

df = df.dropna(
    subset=[
        "sales_lag_7",
        "sales_lag_14",
        "rolling_mean_7"
    ]
).copy()

# ==========================================
# STEP 4: TRAINING AND VALIDATION SPLIT
# ==========================================

train_data = df[
    df["date"] < "2017-01-01"
].copy()

validation_data = df[
    (df["date"] >= "2017-01-01") &
    (df["date"] < "2017-07-01")
].copy()

# ==========================================
# STEP 5: SELECT FEATURES
# ==========================================

features = [
    "store_nbr",
    "family",
    "onpromotion",
    "month",
    "day_of_week",
    "sales_lag_7",
    "sales_lag_14",
    "rolling_mean_7"
]

target = "sales"

# Keep store and family as categorical variables
for data in [train_data, validation_data]:
    data["store_nbr"] = data["store_nbr"].astype("category")
    data["family"] = data["family"].astype("category")

X_train = train_data[features]
y_train = train_data[target]

X_validation = validation_data[features]
y_validation = validation_data[target]

# ==========================================
# STEP 6: SAMPLE TRAINING DATA
# ==========================================

# Use a representative sample to control memory usage
X_train_sample = X_train.sample(
    n=min(500000, len(X_train)),
    random_state=42
)

y_train_sample = y_train.loc[X_train_sample.index]

print("\nTraining sample:", X_train_sample.shape)
print("Validation data:", X_validation.shape)

# ==========================================
# STEP 7: BUILD MACHINE LEARNING MODEL
# ==========================================

print("\nTraining HistGradientBoosting model...")

model = HistGradientBoostingRegressor(
    max_iter=100,
    max_leaf_nodes=31,
    learning_rate=0.1,
    l2_regularization=1.0,
    categorical_features="from_dtype",
    random_state=42
)

model.fit(
    X_train_sample,
    y_train_sample
)

print("Model training completed!")

# ==========================================
# STEP 8: MAKE PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

predictions = model.predict(X_validation)

predictions = np.maximum(predictions, 0)

# ==========================================
# STEP 9: EVALUATE MODEL
# ==========================================

mae = mean_absolute_error(
    y_validation,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(y_validation, predictions)
)

wape = (
    np.abs(y_validation - predictions).sum()
    / np.abs(y_validation).sum()
) * 100

print("\n===================================")
print("ADVANCED MODEL RESULTS")
print("===================================")

print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"WAPE: {wape:.2f}%")

# ==========================================
# STEP 10: SAVE PREDICTIONS
# ==========================================

results = validation_data[
    ["date", "store_nbr", "family", "sales"]
].copy()

results["predicted_sales"] = predictions

OUTPUT_PATH = (
    PROJECT_DIR /
    "Machine_Learning" /
    "advanced_predictions.csv"
)

results.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nAdvanced forecasting completed!")

print("Predictions saved at:")
print(OUTPUT_PATH)
