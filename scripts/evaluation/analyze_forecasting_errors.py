
import pandas as pd
import numpy as np

# Load comparison dataset
df = pd.read_csv(
    "data/processed/all_model_predictions_comparison.csv"
)

df["date"] = pd.to_datetime(df["date"])

# Calculate absolute errors
df["naive_error"] = (
    df["actual_arrivals"] - df["naive_prediction"]
).abs()

df["seasonal_naive_error"] = (
    df["actual_arrivals"] - df["seasonal_naive_prediction"]
).abs()

df["sarima_error"] = (
    df["actual_arrivals"] - df["predicted_arrivals"]
).abs()

# Calculate percentage errors
for model, prediction_column in {
    "naive": "naive_prediction",
    "seasonal_naive": "seasonal_naive_prediction",
    "sarima": "predicted_arrivals"
}.items():

    df[f"{model}_percentage_error"] = np.where(
        df["actual_arrivals"] != 0,
        (
            df["actual_arrivals"] - df[prediction_column]
        ).abs() / df["actual_arrivals"] * 100,
        np.nan
    )

# Country-level error analysis
country_errors = (
    df.groupby("country")
    .agg(
        naive_MAE=("naive_error", "mean"),
        seasonal_naive_MAE=("seasonal_naive_error", "mean"),
        sarima_MAE=("sarima_error", "mean"),
        average_actual_arrivals=("actual_arrivals", "mean")
    )
    .reset_index()
)

country_errors.to_csv(
    "reports/country_error_analysis.csv",
    index=False
)

# Monthly error analysis
monthly_errors = (
    df.groupby("date")
    .agg(
        naive_MAE=("naive_error", "mean"),
        seasonal_naive_MAE=("seasonal_naive_error", "mean"),
        sarima_MAE=("sarima_error", "mean")
    )
    .reset_index()
)

monthly_errors.to_csv(
    "reports/monthly_error_analysis.csv",
    index=False
)

# Top 20 largest Seasonal Naive errors
largest_errors = (
    df.sort_values(
        "seasonal_naive_error",
        ascending=False
    )
    .head(20)
)

largest_errors.to_csv(
    "reports/largest_forecasting_errors.csv",
    index=False
)

print("=" * 110)
print("FORECASTING ERROR ANALYSIS")
print("=" * 110)

print("\n1. COUNTRY-LEVEL ERROR ANALYSIS")
print(country_errors.round(2).to_string(index=False))

print("\n2. MONTHLY ERROR ANALYSIS")
print(monthly_errors.round(2).to_string(index=False))

print("\n3. TOP 20 SEASONAL NAIVE FORECASTING ERRORS")

print(
    largest_errors[
        [
            "date",
            "country",
            "actual_arrivals",
            "seasonal_naive_prediction",
            "seasonal_naive_error"
        ]
    ].round(2).to_string(index=False)
)

print("\nGenerated:")
print("reports/country_error_analysis.csv")
print("reports/monthly_error_analysis.csv")
print("reports/largest_forecasting_errors.csv")

print("\nForecasting error analysis completed.")
print("=" * 110)
