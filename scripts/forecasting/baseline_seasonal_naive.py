
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load training and testing datasets
train = pd.read_csv(
    "data/processed/forecasting_train.csv"
)

test = pd.read_csv(
    "data/processed/forecasting_test.csv"
)

train["date"] = pd.to_datetime(train["date"])
test["date"] = pd.to_datetime(test["date"])

# Prepare previous-year observations
reference = train[
    ["standardized_country", "date", "arrivals"]
].copy()

reference = reference.rename(
    columns={
        "date": "reference_date",
        "arrivals": "predicted_arrivals"
    }
)

# Find the same month from the previous year
test["reference_date"] = (
    test["date"] - pd.DateOffset(years=1)
)

# Match previous-year arrivals with test records
predictions = test.merge(
    reference,
    on=["standardized_country", "reference_date"],
    how="left"
)

# Check whether all predictions were generated
if predictions["predicted_arrivals"].isna().any():
    raise ValueError(
        "Some seasonal naive predictions could not be generated."
    )

# Calculate evaluation metrics
def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    # MAPE calculated only where actual values are non-zero
    nonzero_mask = actual != 0

    if nonzero_mask.any():
        mape = np.mean(
            np.abs(
                (actual[nonzero_mask] - predicted[nonzero_mask])
                / actual[nonzero_mask]
            )
        ) * 100
    else:
        mape = np.nan

    # Symmetric MAPE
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

# Evaluate each country separately
results = []

for country, group in predictions.groupby(
    "standardized_country"
):

    metrics = calculate_metrics(
        group["arrivals"],
        group["predicted_arrivals"]
    )

    metrics["country"] = country
    metrics["test_observations"] = len(group)

    results.append(metrics)

country_metrics = pd.DataFrame(results)

country_metrics = country_metrics[
    [
        "country",
        "test_observations",
        "MAE",
        "RMSE",
        "MAPE_percentage",
        "sMAPE_percentage"
    ]
]

# Calculate overall pooled metrics
overall_metrics = calculate_metrics(
    predictions["arrivals"],
    predictions["predicted_arrivals"]
)

# Save predictions and evaluation results
predictions.to_csv(
    "data/processed/seasonal_naive_predictions.csv",
    index=False
)

country_metrics.to_csv(
    "reports/seasonal_naive_country_metrics.csv",
    index=False
)

# Display results
print("=" * 110)
print("SEASONAL NAIVE BASELINE FORECASTING RESULTS")
print("=" * 110)

print("\n1. COUNTRY-LEVEL EVALUATION")
print(country_metrics.round(2).to_string(index=False))

print("\n2. OVERALL EVALUATION")
for metric, value in overall_metrics.items():
    print(f"{metric}: {value:.2f}")

print("\n3. PREDICTION DETAILS")
print("Total predictions:", len(predictions))
print("Countries:", predictions["standardized_country"].nunique())
print("Forecast period:", predictions["date"].min(), "to", predictions["date"].max())

print("\nGenerated files:")
print("data/processed/seasonal_naive_predictions.csv")
print("reports/seasonal_naive_country_metrics.csv")

print("\nBaseline evaluation completed.")
print("=" * 110)
