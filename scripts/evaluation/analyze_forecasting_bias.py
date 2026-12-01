
import pandas as pd
import numpy as np

# Load model comparison data
df = pd.read_csv(
    "data/processed/all_model_predictions_comparison.csv"
)

df["date"] = pd.to_datetime(df["date"])

models = {
    "Naive": "naive_prediction",
    "Seasonal Naive": "seasonal_naive_prediction",
    "SARIMA": "predicted_arrivals"
}

# Calculate signed errors: prediction - actual
for model, column in models.items():
    df[f"{model}_bias"] = (
        df[column] - df["actual_arrivals"]
    )

    df[f"{model}_absolute_error"] = (
        df[f"{model}_bias"].abs()
    )

    df[f"{model}_percentage_error"] = np.where(
        df["actual_arrivals"] != 0,
        df[f"{model}_absolute_error"]
        / df["actual_arrivals"] * 100,
        np.nan
    )

# Overall bias by model
overall_bias = []

for model in models:
    bias_column = f"{model}_bias"

    overall_bias.append({
        "model": model,
        "mean_bias": df[bias_column].mean(),
        "mean_absolute_bias": df[bias_column].abs().mean(),
        "overpredictions": (df[bias_column] > 0).sum(),
        "underpredictions": (df[bias_column] < 0).sum(),
        "exact_predictions": (df[bias_column] == 0).sum()
    })

overall_bias = pd.DataFrame(overall_bias)

# Country-level bias
country_bias = (
    df.groupby("country")
    .agg(
        naive_bias=("Naive_bias", "mean"),
        seasonal_naive_bias=("Seasonal Naive_bias", "mean"),
        sarima_bias=("SARIMA_bias", "mean")
    )
    .reset_index()
)

# Largest percentage errors for Seasonal Naive
largest_percentage_errors = (
    df.sort_values(
        "Seasonal Naive_percentage_error",
        ascending=False
    )
    .head(10)
    [[
        "date",
        "country",
        "actual_arrivals",
        "seasonal_naive_prediction",
        "Seasonal Naive_bias",
        "Seasonal Naive_percentage_error"
    ]]
)

# Save results
overall_bias.to_csv(
    "reports/overall_forecasting_bias.csv",
    index=False
)

country_bias.to_csv(
    "reports/country_forecasting_bias.csv",
    index=False
)

largest_percentage_errors.to_csv(
    "reports/largest_percentage_errors.csv",
    index=False
)

# Display results
print("=" * 110)
print("FORECASTING BIAS ANALYSIS")
print("=" * 110)

print("\n1. OVERALL MODEL BIAS")
print(overall_bias.round(2).to_string(index=False))

print("\n2. COUNTRY-LEVEL MODEL BIAS")
print(country_bias.round(2).to_string(index=False))

print("\n3. TOP 10 SEASONAL NAIVE PERCENTAGE ERRORS")
print(
    largest_percentage_errors.round(2).to_string(index=False)
)

print("\nGenerated:")
print("reports/overall_forecasting_bias.csv")
print("reports/country_forecasting_bias.csv")
print("reports/largest_percentage_errors.csv")

print("\nForecasting bias analysis completed.")
print("=" * 110)
