
import warnings
import pandas as pd
import numpy as np

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# Load training dataset
df = pd.read_csv(
    "data/processed/forecasting_train.csv"
)

df["date"] = pd.to_datetime(df["date"])

countries = sorted(df["standardized_country"].unique())

# Two candidate configurations
configurations = [
    {
        "name": "SARIMA_011_111",
        "order": (0, 1, 1),
        "seasonal_order": (1, 1, 1, 12)
    },
    {
        "name": "SARIMA_011_011",
        "order": (0, 1, 1),
        "seasonal_order": (0, 1, 1, 12)
    }
]

results = []

print("=" * 110)
print("SARIMA VALIDATION - ALL 10 ORIGIN MARKETS")
print("=" * 110)

for country in countries:

    country_data = (
        df[df["standardized_country"] == country]
        .sort_values("date")
        .set_index("date")["arrivals"]
    )

    training = country_data[
        country_data.index < "2024-11-01"
    ]

    validation = country_data[
        (country_data.index >= "2024-11-01")
        & (country_data.index <= "2025-10-01")
    ]

    for config in configurations:

        try:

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
                "country": country,
                "model": config["name"],
                "MAE": mae,
                "RMSE": rmse,
                "sMAPE_percentage": smape,
                "AIC": fitted.aic,
                "converged": fitted.mle_retvals.get(
                    "converged", False
                )
            })

            print(
                f"{country:22} {config['name']:18} "
                f"MAE: {mae:10.2f} "
                f"RMSE: {rmse:10.2f}"
            )

        except Exception as error:

            print(
                f"FAILED: {country} - {config['name']}: {error}"
            )

# Save complete validation results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/all_country_sarima_validation.csv",
    index=False
)

# Select the lowest-MAE candidate for each country
best_models = (
    results_df
    .sort_values("MAE")
    .groupby("country")
    .first()
    .reset_index()
)

best_models.to_csv(
    "reports/best_sarima_model_by_country.csv",
    index=False
)

print("\n" + "=" * 110)
print("BEST SARIMA CONFIGURATION BY COUNTRY")
print("=" * 110)

print(
    best_models[
        ["country", "model", "MAE", "RMSE", "sMAPE_percentage", "converged"]
    ].round(2).to_string(index=False)
)

print("\nGenerated:")
print("reports/all_country_sarima_validation.csv")
print("reports/best_sarima_model_by_country.csv")

print("\nAll-country SARIMA validation completed.")
print("=" * 110)
