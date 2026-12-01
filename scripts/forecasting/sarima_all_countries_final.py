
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

best_models = pd.read_csv(
    "reports/best_sarima_model_by_country.csv"
)

train["date"] = pd.to_datetime(train["date"])
test["date"] = pd.to_datetime(test["date"])

# Candidate configuration definitions
configurations = {
    "SARIMA_011_111": {
        "order": (0, 1, 1),
        "seasonal_order": (1, 1, 1, 12)
    },
    "SARIMA_011_011": {
        "order": (0, 1, 1),
        "seasonal_order": (0, 1, 1, 12)
    }
}

all_predictions = []
all_metrics = []

print("=" * 110)
print("FINAL SARIMA FORECASTING - ALL 10 ORIGIN MARKETS")
print("=" * 110)

for _, selected in best_models.iterrows():

    country = selected["country"]
    model_name = selected["model"]

    config = configurations[model_name]

    # Country training data
    country_train = (
        train[train["standardized_country"] == country]
        .sort_values("date")
        .set_index("date")["arrivals"]
    )

    # Country test data
    country_test = (
        test[test["standardized_country"] == country]
        .sort_values("date")
        .set_index("date")["arrivals"]
    )

    # Fit selected SARIMA configuration
    model = SARIMAX(
        country_train,
        order=config["order"],
        seasonal_order=config["seasonal_order"],
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted = model.fit(disp=False)

    # Forecast test period
    forecast = fitted.get_forecast(
        steps=len(country_test)
    )

    predictions = forecast.predicted_mean
    predictions.index = country_test.index

    actual = country_test.values
    predicted = predictions.values

    # Evaluation metrics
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

    # Save predictions
    for date, actual_value, predicted_value in zip(
        country_test.index, actual, predicted
    ):
        all_predictions.append({
            "date": date,
            "country": country,
            "model": model_name,
            "actual_arrivals": actual_value,
            "predicted_arrivals": predicted_value
        })

    # Save country metrics
    all_metrics.append({
        "country": country,
        "model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_percentage": mape,
        "sMAPE_percentage": smape
    })

    print(
        f"{country:22} {model_name:18} "
        f"MAE: {mae:10.2f} "
        f"RMSE: {rmse:10.2f} "
        f"sMAPE: {smape:7.2f}%"
    )

# Convert to DataFrames
predictions_df = pd.DataFrame(all_predictions)
metrics_df = pd.DataFrame(all_metrics)

# Save results
predictions_df.to_csv(
    "data/processed/sarima_all_countries_predictions.csv",
    index=False
)

metrics_df.to_csv(
    "reports/sarima_all_countries_metrics.csv",
    index=False
)

# Macro-average metrics
macro_metrics = metrics_df[
    ["MAE", "RMSE", "MAPE_percentage", "sMAPE_percentage"]
].mean()

# Pooled metrics across all country-month observations
actual_all = predictions_df["actual_arrivals"].values
predicted_all = predictions_df["predicted_arrivals"].values

pooled_mae = mean_absolute_error(
    actual_all, predicted_all
)

pooled_rmse = np.sqrt(
    mean_squared_error(actual_all, predicted_all)
)

nonzero_all = actual_all != 0

pooled_mape = np.mean(
    np.abs(
        (actual_all[nonzero_all] - predicted_all[nonzero_all])
        / actual_all[nonzero_all]
    )
) * 100

pooled_denominator = (
    np.abs(actual_all) + np.abs(predicted_all)
)

pooled_smape = np.mean(
    np.divide(
        2 * np.abs(actual_all - predicted_all),
        pooled_denominator,
        out=np.zeros_like(pooled_denominator, dtype=float),
        where=pooled_denominator != 0
    )
) * 100

print("\n" + "=" * 110)
print("COUNTRY-LEVEL SARIMA TEST METRICS")
print("=" * 110)

print(metrics_df.round(2).to_string(index=False))

print("\n" + "=" * 110)
print("MACRO-AVERAGE METRICS (EQUAL WEIGHT PER COUNTRY)")
print("=" * 110)

print(macro_metrics.round(2).to_string())

print("\n" + "=" * 110)
print("POOLED METRICS (ALL COUNTRY-MONTH OBSERVATIONS)")
print("=" * 110)

print(f"MAE: {pooled_mae:.2f}")
print(f"RMSE: {pooled_rmse:.2f}")
print(f"MAPE: {pooled_mape:.2f}%")
print(f"sMAPE: {pooled_smape:.2f}%")

print("\nGenerated:")
print("data/processed/sarima_all_countries_predictions.csv")
print("reports/sarima_all_countries_metrics.csv")

print("\nAll-country SARIMA forecasting completed.")
print("=" * 110)
