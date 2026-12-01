
import warnings
import pandas as pd
import numpy as np

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# Load original training dataset
df = pd.read_csv(
    "data/processed/forecasting_train.csv"
)

df["date"] = pd.to_datetime(df["date"])

# Select India
india = (
    df[df["standardized_country"] == "INDIA"]
    .sort_values("date")
    .set_index("date")["arrivals"]
)

# Internal chronological validation split
training = india[
    india.index < "2024-11-01"
]

validation = india[
    (india.index >= "2024-11-01")
    & (india.index <= "2025-10-01")
]

# Two best configurations by AIC
configurations = [
    {
        "name": "SARIMA(0,1,1)(1,1,1,12)",
        "order": (0, 1, 1),
        "seasonal_order": (1, 1, 1, 12)
    },
    {
        "name": "SARIMA(0,1,1)(0,1,1,12)",
        "order": (0, 1, 1),
        "seasonal_order": (0, 1, 1, 12)
    }
]

results = []

print("=" * 100)
print("INDIA SARIMA CHRONOLOGICAL VALIDATION")
print("=" * 100)

print(f"\nTraining observations: {len(training)}")
print(f"Validation observations: {len(validation)}")

for config in configurations:

    model = SARIMAX(
        training,
        order=config["order"],
        seasonal_order=config["seasonal_order"],
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted = model.fit(disp=False)

    predictions = fitted.get_forecast(
        steps=len(validation)
    ).predicted_mean

    predictions.index = validation.index

    actual = validation.values
    predicted = predictions.values

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    denominator = np.abs(actual) + np.abs(predicted)

    smape_values = np.divide(
        2 * np.abs(actual - predicted),
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0
    )

    smape = np.mean(smape_values) * 100

    results.append({
        "model": config["name"],
        "MAE": mae,
        "RMSE": rmse,
        "sMAPE_percentage": smape,
        "AIC": fitted.aic
    })

    print(f"\nModel: {config['name']}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"sMAPE: {smape:.2f}%")
    print(f"AIC: {fitted.aic:.2f}")

# Save comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "MAE"
).reset_index(drop=True)

results_df.to_csv(
    "reports/india_sarima_validation.csv",
    index=False
)

print("\n" + "=" * 100)
print("VALIDATION MODEL RANKING")
print("=" * 100)

print(results_df.round(2).to_string(index=False))

print("\nGenerated:")
print("reports/india_sarima_validation.csv")

print("\nValidation completed.")
print("=" * 100)
