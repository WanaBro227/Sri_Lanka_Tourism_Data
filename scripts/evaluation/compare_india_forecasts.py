
import pandas as pd
import numpy as np

# Load predictions
sarima = pd.read_csv(
    "data/processed/sarima_india_predictions.csv"
)

seasonal = pd.read_csv(
    "data/processed/seasonal_naive_predictions.csv"
)

# Select India
seasonal = seasonal[
    seasonal["standardized_country"] == "INDIA"
].copy()

# Merge forecasts
comparison = sarima.merge(
    seasonal[
        ["date", "arrivals", "predicted_arrivals"]
    ],
    on="date",
    how="inner"
)

comparison = comparison.rename(
    columns={
        "predicted_arrivals_x": "sarima_prediction",
        "predicted_arrivals_y": "seasonal_naive_prediction",
        "arrivals": "seasonal_actual"
    }
)

comparison = comparison[
    [
        "date",
        "actual_arrivals",
        "sarima_prediction",
        "seasonal_naive_prediction"
    ]
]

# Calculate absolute errors
comparison["sarima_absolute_error"] = (
    comparison["actual_arrivals"]
    - comparison["sarima_prediction"]
).abs()

comparison["seasonal_naive_absolute_error"] = (
    comparison["actual_arrivals"]
    - comparison["seasonal_naive_prediction"]
).abs()

comparison["sarima_improvement"] = (
    comparison["seasonal_naive_absolute_error"]
    - comparison["sarima_absolute_error"]
)

# Identify which model performs better each month
comparison["better_model"] = np.where(
    comparison["sarima_absolute_error"]
    < comparison["seasonal_naive_absolute_error"],
    "SARIMA",
    np.where(
        comparison["sarima_absolute_error"]
        > comparison["seasonal_naive_absolute_error"],
        "Seasonal Naive",
        "Equal"
    )
)

comparison.to_csv(
    "reports/india_forecast_comparison.csv",
    index=False
)

print("=" * 110)
print("INDIA: SARIMA VS SEASONAL NAIVE")
print("=" * 110)

print("\n1. MONTHLY FORECAST COMPARISON")
print(comparison.round(2).to_string(index=False))

print("\n2. MODEL WINS")
print(comparison["better_model"].value_counts().to_string())

print("\n3. MEAN ABSOLUTE ERROR")
print(
    "SARIMA:",
    round(comparison["sarima_absolute_error"].mean(), 2)
)

print(
    "Seasonal Naive:",
    round(comparison["seasonal_naive_absolute_error"].mean(), 2)
)

print("\nGenerated:")
print("reports/india_forecast_comparison.csv")

print("\nComparison completed.")
print("=" * 110)
