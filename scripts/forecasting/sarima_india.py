
import warnings
import pandas as pd
import numpy as np

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# Load datasets
train = pd.read_csv(
    "data/processed/forecasting_train.csv"
)

test = pd.read_csv(
    "data/processed/forecasting_test.csv"
)

train["date"] = pd.to_datetime(train["date"])
test["date"] = pd.to_datetime(test["date"])

# Select India
country = "INDIA"

train_series = (
    train[
        train["standardized_country"] == country
    ]
    .sort_values("date")
    .set_index("date")["arrivals"]
)

test_series = (
    test[
        test["standardized_country"] == country
    ]
    .sort_values("date")
    .set_index("date")["arrivals"]
)

# Define SARIMA model
model = SARIMAX(
    train_series,
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, 12),
    enforce_stationarity=False,
    enforce_invertibility=False
)

# Fit model
fitted_model = model.fit(disp=False)

print("=" * 100)
print("SARIMA FORECASTING - INDIA")
print("=" * 100)

print("\n1. MODEL SUMMARY")
print(fitted_model.summary())

# Generate 12-month forecast
forecast = fitted_model.get_forecast(
    steps=len(test_series)
)

predictions = forecast.predicted_mean

# Align prediction dates
predictions.index = test_series.index

# Evaluation
actual = test_series.values
predicted = predictions.values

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

print("\n2. FORECASTING METRICS")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"MAPE: {mape:.2f}%")
print(f"sMAPE: {smape:.2f}%")

# Save predictions
results = pd.DataFrame({
    "date": test_series.index,
    "country": country,
    "actual_arrivals": actual,
    "predicted_arrivals": predicted
})

results.to_csv(
    "data/processed/sarima_india_predictions.csv",
    index=False
)

print("\n3. FORECAST COMPARISON")
print(results.round(2).to_string(index=False))

print("\nGenerated:")
print("data/processed/sarima_india_predictions.csv")

print("\nSARIMA India experiment completed.")
print("=" * 100)
