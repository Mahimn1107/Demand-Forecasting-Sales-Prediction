
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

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
# STEP 4: SPLIT DATA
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

for data in [train_data, validation_data]:
    data["store_nbr"] = data["store_nbr"].astype("category")
    data["family"] = data["family"].astype("category")

X_train = train_data[features]
y_train = train_data["sales"]

X_validation = validation_data[features]
y_validation = validation_data["sales"]

# ==========================================
# STEP 6: SAMPLE DATA
# ==========================================

X_train_sample = X_train.sample(
    n=min(500000, len(X_train)),
    random_state=42
)

y_train_sample = y_train.loc[X_train_sample.index]

# ==========================================
# STEP 7: TRAIN MODEL
# ==========================================

print("\nTraining model...")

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

print("Model trained successfully!")

# ==========================================
# STEP 8: SAMPLE VALIDATION DATA
# ==========================================

validation_sample = X_validation.sample(
    n=min(20000, len(X_validation)),
    random_state=42
)

y_validation_sample = y_validation.loc[
    validation_sample.index
]

# ==========================================
# STEP 9: PERMUTATION IMPORTANCE
# ==========================================

print("\nCalculating feature importance...")

importance = permutation_importance(
    model,
    validation_sample,
    y_validation_sample,
    n_repeats=3,
    random_state=42,
    scoring="neg_mean_absolute_error",
    n_jobs=1
)

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance.importances_mean
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE RESULTS")
print(importance_df.to_string(index=False))

# ==========================================
# STEP 10: CREATE CHART
# ==========================================

plt.figure(figsize=(11, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.title("Feature Importance - Demand Forecasting")
plt.xlabel("Importance (Increase in MAE)")
plt.ylabel("Features")

plt.gca().invert_yaxis()

plt.grid(axis="x")
plt.tight_layout()

# ==========================================
# STEP 11: SAVE OUTPUTS
# ==========================================

OUTPUT_PATH = (
    PROJECT_DIR /
    "Python_Analysis" /
    "feature_importance.png"
)

CSV_PATH = (
    PROJECT_DIR /
    "Python_Analysis" /
    "feature_importance.csv"
)

plt.savefig(
    OUTPUT_PATH,
    dpi=300,
    bbox_inches="tight"
)

importance_df.to_csv(
    CSV_PATH,
    index=False
)

plt.show()

print("\nFeature importance analysis completed!")
print("Chart saved:", OUTPUT_PATH)
print("CSV saved:", CSV_PATH)
