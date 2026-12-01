
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

train = pd.read_csv(
    "data/processed/forecasting_train.csv"
)

test = pd.read_csv(
    "data/processed/forecasting_test.csv"
)

train["date"] = pd.to_datetime(train["date"])
test["date"] = pd.to_datetime(test["date"])

# Get the last training observation for each country
last_values = (
    train.sort_values("date")
    .groupby("standardized_country")
    .tail(1)[
        ["standardized_country", "arrivals"]
    ]
    .rename(
        columns={"arrivals": "predicted_arrivals"}
    )
)

# Apply the last observed value to every test month
predictions = test.merge(
    last_values,
    on="standardized_country",
    how="left"
)

if predictions["predicted_arrivals"].isna().any():
    raise ValueError("Some predictions could not be generated.")

# Evaluation metrics
def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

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
        out=np.zeros_like(denominator),
        where=denominator != 0
    )

    smape = np.mean(smape_values) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_percentage": mape,
        "sMAPE_percentage": smape
    }

# Country-level evaluation
results = []

for country, group in predictions.groupby(
    "standardized_country"
):

    metrics = calculate_metrics(
        group["arrivals"],
        group["predicted_arrivals"]
    )

    metrics["country"] = country
    results.append(metrics)

country_metrics = pd.DataFrame(results)

country_metrics = country_metrics[
    [
        "country",
        "MAE",
        "RMSE",
        "MAPE_percentage",
        "sMAPE_percentage"
    ]
]

# Overall evaluation
overall_metrics = calculate_metrics(
    predictions["arrivals"],
    predictions["predicted_arrivals"]
)

# Save outputs
predictions.to_csv(
    "data/processed/naive_predictions.csv",
    index=False
)

country_metrics.to_csv(
    "reports/naive_country_metrics.csv",
    index=False
)

# Display results
print("=" * 100)
print("NAIVE BASELINE FORECASTING RESULTS")
print("=" * 100)

print("\n1. COUNTRY-LEVEL EVALUATION")
print(country_metrics.round(2).to_string(index=False))

print("\n2. OVERALL EVALUATION")

for metric, value in overall_metrics.items():
    print(f"{metric}: {value:.2f}")

print("\n3. PREDICTION DETAILS")
print("Total predictions:", len(predictions))
print("Countries:", predictions["standardized_country"].nunique())

print("\nGenerated files:")
print("data/processed/naive_predictions.csv")
print("reports/naive_country_metrics.csv")

print("\nNaive baseline evaluation completed.")
print("=" * 100)
