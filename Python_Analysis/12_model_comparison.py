
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# STEP 1: PROJECT DIRECTORY
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_DIR / "Python_Analysis"

# ==========================================
# STEP 2: MODEL PERFORMANCE DATA
# ==========================================

results = {
    "Model": [
        "Baseline Model",
        "Advanced Model"
    ],
    "MAE": [
        102.19,
        80.66
    ],
    "RMSE": [
        443.21,
        341.21
    ],
    "WAPE": [
        21.30,
        16.81
    ]
}

comparison_df = pd.DataFrame(results)

print("\nMODEL PERFORMANCE COMPARISON")
print("===================================")

print(comparison_df.to_string(index=False))

# ==========================================
# STEP 3: CALCULATE IMPROVEMENT
# ==========================================

mae_improvement = (
    (102.19 - 80.66) / 102.19
) * 100

rmse_improvement = (
    (443.21 - 341.21) / 443.21
) * 100

wape_improvement = (
    (21.30 - 16.81) / 21.30
) * 100

print("\nMODEL IMPROVEMENT")
print("===================================")

print(f"MAE Improvement: {mae_improvement:.2f}%")
print(f"RMSE Improvement: {rmse_improvement:.2f}%")
print(f"WAPE Improvement: {wape_improvement:.2f}%")

# ==========================================
# STEP 4: CREATE COMPARISON CHART
# ==========================================

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

metrics = ["MAE", "RMSE", "WAPE"]
titles = ["Mean Absolute Error", "Root Mean Squared Error", "Weighted Absolute Percentage Error"]

for ax, metric, title in zip(axes, metrics, titles):

    bars = ax.bar(
        comparison_df["Model"],
        comparison_df[metric]
    )

    ax.set_title(title)
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3
    )

fig.suptitle(
    "Demand Forecasting Model Performance Comparison",
    fontsize=15
)

plt.tight_layout()

# ==========================================
# STEP 5: SAVE CHART
# ==========================================

CHART_PATH = OUTPUT_DIR / "model_comparison.png"

plt.savefig(
    CHART_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==========================================
# STEP 6: SAVE COMPARISON DATA
# ==========================================

CSV_PATH = OUTPUT_DIR / "model_comparison.csv"

comparison_df.to_csv(
    CSV_PATH,
    index=False
)

print("\nModel comparison completed!")

print("Chart saved:", CHART_PATH)
print("Comparison CSV saved:", CSV_PATH)
