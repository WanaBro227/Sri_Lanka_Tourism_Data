
import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load prediction datasets
naive = pd.read_csv(
    "data/processed/naive_predictions.csv"
)

seasonal = pd.read_csv(
    "data/processed/seasonal_naive_predictions.csv"
)

sarima = pd.read_csv(
    "data/processed/sarima_all_countries_predictions.csv"
)

# Standardize column names
naive = naive.rename(columns={
    "standardized_country": "country",
    "arrivals": "actual_arrivals",
    "predicted_arrivals": "naive_prediction"
})

seasonal = seasonal.rename(columns={
    "standardized_country": "country",
    "arrivals": "actual_arrivals",
    "predicted_arrivals": "seasonal_naive_prediction"
})

# Merge all predictions
comparison = sarima.merge(
    naive[["date", "country", "naive_prediction"]],
    on=["date", "country"],
    how="inner"
)

comparison = comparison.merge(
    seasonal[
        ["date", "country", "seasonal_naive_prediction"]
    ],
    on=["date", "country"],
    how="inner"
)

# Calculate metrics for each model
models = {
    "Naive": "naive_prediction",
    "Seasonal Naive": "seasonal_naive_prediction",
    "SARIMA": "predicted_arrivals"
}

country_results = []

for country, group in comparison.groupby("country"):

    actual = group["actual_arrivals"].values

    for model_name, prediction_column in models.items():

        predicted = group[prediction_column].values

        mae = mean_absolute_error(actual, predicted)

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        nonzero = actual != 0

        mape = np.mean(
            np.abs(
                (actual[nonzero] - predicted[nonzero])
                / actual[nonzero]
            )
        ) * 100

        denominator = np.abs(actual) + np.abs(predicted)

        smape_values = np.divide(
            2 * np.abs(actual - predicted),
            denominator,
            out=np.zeros_like(denominator, dtype=float),
            where=denominator != 0
        )

        smape = np.mean(smape_values) * 100

        country_results.append({
            "country": country,
            "model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "MAPE_percentage": mape,
            "sMAPE_percentage": smape
        })

country_metrics = pd.DataFrame(country_results)

# Macro-average metrics
overall = (
    country_metrics
    .groupby("model")[
        ["MAE", "RMSE", "MAPE_percentage", "sMAPE_percentage"]
    ]
    .mean()
    .reset_index()
)

# Save results
comparison.to_csv(
    "data/processed/all_model_predictions_comparison.csv",
    index=False
)

country_metrics.to_csv(
    "reports/all_country_model_metrics.csv",
    index=False
)

overall.to_csv(
    "reports/overall_model_comparison.csv",
    index=False
)

print("=" * 110)
print("ALL COUNTRY FORECASTING MODEL COMPARISON")
print("=" * 110)

print("\n1. MACRO-AVERAGE MODEL PERFORMANCE")
print(overall.round(2).to_string(index=False))

print("\n2. COUNTRY-LEVEL MAE COMPARISON")

mae_comparison = country_metrics.pivot(
    index="country",
    columns="model",
    values="MAE"
)

print(mae_comparison.round(2).to_string())

print("\n3. BEST MODEL BY COUNTRY")

best_models = (
    country_metrics
    .loc[
        country_metrics.groupby("country")["MAE"].idxmin(),
        ["country", "model", "MAE"]
    ]
    .sort_values("country")
)

print(best_models.round(2).to_string(index=False))

print("\nGenerated:")
print("data/processed/all_model_predictions_comparison.csv")
print("reports/all_country_model_metrics.csv")
print("reports/overall_model_comparison.csv")

print("\nModel comparison completed.")
print("=" * 110)
