
import pandas as pd
import numpy as np
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

COUNTRIES = [
    "AUSTRALIA",
    "CANADA",
    "CHINA",
    "FRANCE",
    "GERMANY",
    "INDIA",
    "MALDIVES",
    "RUSSIAN FEDERATION",
    "UNITED KINGDOM",
    "UNITED STATES"
]

FEATURE_COLUMNS = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "rolling_mean_12",
    "month",
    "year"
]

MODEL_PARAMETERS = {
    "n_estimators": 300,
    "max_depth": 6,
    "min_samples_leaf": 2,
    "random_state": 42,
    "n_jobs": -1
}


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

features = pd.read_csv(
    "data/processed/tourism_forecasting_features.csv"
)

raw = pd.read_csv(
    "data/processed/tourism_arrivals_country_month.csv"
)

features["date"] = pd.to_datetime(features["date"])
raw["date"] = pd.to_datetime(raw["date"])

features = features[
    features["standardized_country"].isin(COUNTRIES)
].copy()

raw = raw[
    raw["standardized_country"].isin(COUNTRIES)
].copy()


# --------------------------------------------------
# 3. RECURSIVE FORECAST FUNCTION
# --------------------------------------------------

def recursive_forecast(model, history, forecast_dates):

    history = list(history)
    predictions = []

    for date in forecast_dates:

        if len(history) < 12:
            raise ValueError(
                "At least 12 historical observations are required."
            )

        feature_row = {
            "lag_1": history[-1],
            "lag_2": history[-2],
            "lag_3": history[-3],
            "lag_6": history[-6],
            "lag_12": history[-12],
            "rolling_mean_12": np.mean(history[-12:]),
            "month": date.month,
            "year": date.year
        }

        X = pd.DataFrame(
            [feature_row],
            columns=FEATURE_COLUMNS
        )

        prediction = float(model.predict(X)[0])

        # Tourist arrivals cannot be negative
        prediction = max(0, prediction)

        predictions.append(prediction)

        # Use the prediction for the next forecast month
        history.append(prediction)

    return predictions


# --------------------------------------------------
# 4. VALIDATION FORECAST
# --------------------------------------------------

validation_origin = pd.Timestamp("2024-10-01")

validation_dates = pd.date_range(
    start="2024-11-01",
    end="2025-10-01",
    freq="MS"
)

validation_results = []

# NEW: Store individual monthly predictions
validation_predictions = []

print("=" * 110)
print("RANDOM FOREST - CHRONOLOGICAL VALIDATION")
print("=" * 110)

for country in COUNTRIES:

    country_features = features[
        features["standardized_country"] == country
    ].copy()

    country_raw = raw[
        raw["standardized_country"] == country
    ].sort_values("date")

    train = country_features[
        country_features["date"] <= validation_origin
    ]

    history = country_raw.loc[
        country_raw["date"] <= validation_origin,
        "arrivals"
    ].tolist()

    actual = country_raw.loc[
        country_raw["date"].isin(validation_dates)
    ].sort_values("date")["arrivals"].tolist()

    if len(train) == 0 or len(history) < 12:
        print(f"Skipping {country}: insufficient training history")
        continue

    if len(actual) != 12:
        print(f"Skipping {country}: incomplete validation period")
        continue

    model = RandomForestRegressor(**MODEL_PARAMETERS)

    model.fit(
        train[FEATURE_COLUMNS],
        train["arrivals"]
    )

    predicted = recursive_forecast(
        model,
        history,
        validation_dates
    )

    # Convert values into NumPy arrays
    actual_array = np.array(actual)
    predicted_array = np.array(predicted)

    # --------------------------------------------------
    # 4.1 SAVE INDIVIDUAL MONTHLY PREDICTIONS
    # --------------------------------------------------

    for date, actual_value, predicted_value in zip(
        validation_dates,
        actual_array,
        predicted_array
    ):

        validation_predictions.append({
            "date": date,
            "country": country,
            "actual_arrivals": actual_value,
            "predicted_arrivals": predicted_value
        })

    # --------------------------------------------------
    # 4.2 CALCULATE EVALUATION METRICS
    # --------------------------------------------------

    mae = mean_absolute_error(
        actual_array,
        predicted_array
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual_array,
            predicted_array
        )
    )

    mape = np.mean(
        np.abs(
            (actual_array - predicted_array)
            / actual_array
        )
    ) * 100

    smape = np.mean(
        2 * np.abs(
            actual_array - predicted_array
        ) / (
            np.abs(actual_array)
            + np.abs(predicted_array)
            + 1e-8
        )
    ) * 100

    validation_results.append({
        "country": country,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_percentage": mape,
        "sMAPE_percentage": smape
    })

    print(
        f"{country:22s} "
        f"MAE: {mae:10.2f} "
        f"RMSE: {rmse:10.2f} "
        f"MAPE: {mape:8.2f}% "
        f"sMAPE: {smape:8.2f}%"
    )


# --------------------------------------------------
# 5. SAVE VALIDATION RESULTS AND PREDICTIONS
# --------------------------------------------------

os.makedirs("reports", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# Save country-level evaluation metrics
validation_df = pd.DataFrame(validation_results)

validation_df.to_csv(
    "reports/random_forest_validation.csv",
    index=False
)

# Save individual monthly predictions
predictions_df = pd.DataFrame(validation_predictions)

predictions_df.to_csv(
    "data/processed/random_forest_validation_predictions.csv",
    index=False
)


# --------------------------------------------------
# 6. DISPLAY VALIDATION SUMMARY
# --------------------------------------------------

print("\nVALIDATION MACRO-AVERAGE")

if not validation_df.empty:

    print(
        validation_df[
            [
                "MAE",
                "RMSE",
                "MAPE_percentage",
                "sMAPE_percentage"
            ]
        ].mean().round(2).to_string()
    )

print("\nPREDICTION DATASET SUMMARY")

print("Countries:", predictions_df["country"].nunique())
print("Total predictions:", len(predictions_df))

if not predictions_df.empty:
    print("Start date:", predictions_df["date"].min())
    print("End date:", predictions_df["date"].max())

print("\nGenerated files:")
print("1. reports/random_forest_validation.csv")
print(
    "2. data/processed/random_forest_validation_predictions.csv"
)

print("\nRandom Forest validation completed successfully.")
print("=" * 110)
