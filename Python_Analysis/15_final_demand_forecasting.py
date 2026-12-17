
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor

# ==========================================
# STEP 1: PROJECT DIRECTORY
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "Dataset"
MODEL_DIR = PROJECT_DIR / "Machine_Learning"

print("Starting final demand forecasting...")

# ==========================================
# STEP 2: LOAD HISTORICAL DATA
# ==========================================

columns = [
    "date",
    "store_nbr",
    "family",
    "sales",
    "onpromotion"
]

train_df = pd.read_csv(
    DATASET_DIR / "train.csv",
    usecols=columns,
    parse_dates=["date"]
)

test_df = pd.read_csv(
    DATASET_DIR / "test.csv",
    parse_dates=["date"]
)

print("Historical data:", train_df.shape)
print("Future test data:", test_df.shape)

# ==========================================
# STEP 3: CREATE TRAINING FEATURES
# ==========================================

groups = ["store_nbr", "family"]

train_df = train_df.sort_values(
    groups + ["date"]
).reset_index(drop=True)

train_df["sales_lag_7"] = (
    train_df.groupby(groups)["sales"].shift(7)
)

train_df["sales_lag_14"] = (
    train_df.groupby(groups)["sales"].shift(14)
)

train_df["rolling_mean_7"] = (
    train_df.groupby(groups)["sales"]
    .transform(lambda x: x.shift(1).rolling(7).mean())
)

train_df["month"] = train_df["date"].dt.month

train_df["day_of_week"] = (
    train_df["date"].dt.day_of_week
)

train_df = train_df.dropna(
    subset=[
        "sales_lag_7",
        "sales_lag_14",
        "rolling_mean_7"
    ]
).copy()

# ==========================================
# STEP 4: SELECT FEATURES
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

for column in ["store_nbr", "family"]:
    train_df[column] = train_df[column].astype("category")

X = train_df[features]
y = train_df["sales"]

# ==========================================
# STEP 5: TRAIN FINAL MODEL
# ==========================================

print("\nPreparing training sample...")

X_sample = X.sample(
    n=min(500000, len(X)),
    random_state=42
)

y_sample = y.loc[X_sample.index]

print("Training records:", len(X_sample))

model = HistGradientBoostingRegressor(
    max_iter=100,
    max_leaf_nodes=31,
    learning_rate=0.1,
    l2_regularization=1.0,
    categorical_features="from_dtype",
    random_state=42
)

print("\nTraining final model...")

model.fit(X_sample, y_sample)

print("Final model trained successfully!")

# ==========================================
# STEP 6: PREPARE FUTURE DATA
# ==========================================

test_df = test_df.sort_values(
    ["date", "store_nbr", "family"]
).reset_index(drop=True)

# Keep the last 14 days of actual historical sales
history = train_df.sort_values(
    "date"
).groupby(groups).tail(14)

# Create lookup dictionary
history_dict = {}

for row in history[
    ["date", "store_nbr", "family", "sales"]
].itertuples(index=False):

    date, store, family, sales = row

    history_dict[
        (store, family, date)
    ] = float(sales)

# ==========================================
# STEP 7: RECURSIVE FORECASTING
# ==========================================

all_predictions = []

forecast_dates = sorted(test_df["date"].unique())

print("\nStarting future sales prediction...")

for current_date in forecast_dates:

    daily_test = test_df[
        test_df["date"] == current_date
    ].copy()

    lag_7 = []
    lag_14 = []
    rolling_mean = []

    for row in daily_test.itertuples(index=False):

        store = row.store_nbr
        family = row.family

        sales_7 = history_dict.get(
            (store, family, current_date - pd.Timedelta(days=7)),
            0.0
        )

        sales_14 = history_dict.get(
            (store, family, current_date - pd.Timedelta(days=14)),
            0.0
        )

        previous_7_days = [
            history_dict.get(
                (store, family, current_date - pd.Timedelta(days=day)),
                0.0
            )
            for day in range(1, 8)
        ]

        lag_7.append(sales_7)
        lag_14.append(sales_14)
        rolling_mean.append(np.mean(previous_7_days))

    daily_test["sales_lag_7"] = lag_7
    daily_test["sales_lag_14"] = lag_14
    daily_test["rolling_mean_7"] = rolling_mean

    daily_test["month"] = daily_test["date"].dt.month

    daily_test["day_of_week"] = (
        daily_test["date"].dt.day_of_week
    )

    for column in ["store_nbr", "family"]:
        daily_test[column] = daily_test[column].astype("category")

    # Generate predictions
    predictions = model.predict(
        daily_test[features]
    )

    predictions = np.maximum(predictions, 0)

    daily_test["predicted_sales"] = predictions

    # Save daily predictions
    all_predictions.append(
        daily_test[
            ["id", "date", "store_nbr", "family", "predicted_sales"]
        ]
    )

    # Update history with predictions
    for row, prediction in zip(
        daily_test.itertuples(index=False),
        predictions
    ):

        history_dict[
            (row.store_nbr, row.family, current_date)
        ] = float(prediction)

    print(
        "Forecast completed:",
        pd.Timestamp(current_date).date()
    )

# ==========================================
# STEP 8: COMBINE ALL PREDICTIONS
# ==========================================

final_predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

# ==========================================
# STEP 9: SAVE FORECAST RESULTS
# ==========================================

OUTPUT_PATH = (
    MODEL_DIR /
    "final_demand_predictions.csv"
)

final_predictions.to_csv(
    OUTPUT_PATH,
    index=False
)

# ==========================================
# STEP 10: CREATE KAGGLE SUBMISSION
# ==========================================

submission = final_predictions[
    ["id", "predicted_sales"]
].rename(
    columns={"predicted_sales": "sales"}
)

submission = submission.sort_values("id")

SUBMISSION_PATH = (
    MODEL_DIR /
    "kaggle_submission.csv"
)

submission.to_csv(
    SUBMISSION_PATH,
    index=False
)

# ==========================================
# STEP 11: FINAL SUMMARY
# ==========================================

print("\n===================================")
print("FINAL FORECASTING COMPLETED!")
print("===================================")

print("\nTotal Predictions:", len(final_predictions))

print("\nPrediction Date Range:")
print(
    final_predictions["date"].min(),
    "to",
    final_predictions["date"].max()
)

print("\nAverage Predicted Sales:")
print(final_predictions["predicted_sales"].mean())

print("\nFinal Prediction File:")
print(OUTPUT_PATH)

print("\nKaggle Submission File:")
print(SUBMISSION_PATH)

print("\nAll forecasting tasks completed!")
