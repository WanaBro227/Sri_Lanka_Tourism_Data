
import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load prediction datasets
sarima = pd.read_csv(
    "data/processed/sarima_india_final_predictions.csv"
)

seasonal = pd.read_csv(
    "data/processed/seasonal_naive_predictions.csv"
)

naive = pd.read_csv(
    "data/processed/naive_predictions.csv"
)

# Select India
seasonal = seasonal[
    seasonal["standardized_country"] == "INDIA"
]

naive = naive[
    naive["standardized_country"] == "INDIA"
]

# Merge predictions
comparison = sarima[
    ["date", "actual_arrivals", "predicted_arrivals"]
].rename(
    columns={"predicted_arrivals": "SARIMA"}
)

comparison = comparison.merge(
    seasonal[["date", "predicted_arrivals"]].rename(
        columns={"predicted_arrivals": "Seasonal_Naive"}
    ),
    on="date"
)

comparison = comparison.merge(
    naive[["date", "predicted_arrivals"]].rename(
        columns={"predicted_arrivals": "Naive"}
    ),
    on="date"
)

# Calculate evaluation metrics
actual = comparison["actual_arrivals"].values

models = {
    "Naive": comparison["Naive"].values,
    "Seasonal Naive": comparison["Seasonal_Naive"].values,
    "SARIMA": comparison["SARIMA"].values
}

results = []

for name, predicted in models.items():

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

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_percentage": mape,
        "sMAPE_percentage": smape
    })

metrics = pd.DataFrame(results)

metrics.to_csv(
    "reports/india_final_model_comparison.csv",
    index=False
)

print("=" * 100)
print("INDIA - FINAL FORECASTING MODEL COMPARISON")
print("=" * 100)

print("\nTEST PERIOD: NOVEMBER 2025 - OCTOBER 2026")
print(metrics.round(2).to_string(index=False))

print("\nGenerated:")
print("reports/india_final_model_comparison.csv")

print("\nFinal model comparison completed.")
print("=" * 100)
