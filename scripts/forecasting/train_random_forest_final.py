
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

        prediction = max(0, prediction)

        predictions.append(prediction)

        history.append(prediction)

    return predictions


# --------------------------------------------------
# 4. FINAL TEST CONFIGURATION
# --------------------------------------------------

training_cutoff = pd.Timestamp("2025-10-01")

test_dates = pd.date_range(
    start="2025-11-01",
    end="2026-10-01",
    freq="MS"
)

final_results = []
final_predictions = []

print("=" * 110)
print("RANDOM FOREST - FINAL TEST EVALUATION")
print("=" * 110)


# --------------------------------------------------
# 5. TRAIN AND FORECAST EACH COUNTRY
# --------------------------------------------------

for country in COUNTRIES:

    country_features = features[
        features["standardized_country"] == country
    ].copy()

    country_raw = raw[
        raw["standardized_country"] == country
    ].sort_values("date")

    train = country_features[
        country_features["date"] <= training_cutoff
    ]

    history = country_raw.loc[
        country_raw["date"] <= training_cutoff,
        "arrivals"
    ].tolist()

    actual = country_raw.loc[
        country_raw["date"].isin(test_dates)
    ].sort_values("date")["arrivals"].tolist()

    if len(train) == 0 or len(history) < 12:
        print(f"Skipping {country}: insufficient training history")
        continue

    if len(actual) != 12:
        print(f"Skipping {country}: incomplete test period")
        continue

    model = RandomForestRegressor(**MODEL_PARAMETERS)

    model.fit(
        train[FEATURE_COLUMNS],
        train["arrivals"]
    )

    predicted = recursive_forecast(
        model,
        history,
        test_dates
    )

    actual_array = np.array(actual)
    predicted_array = np.array(predicted)

    # --------------------------------------------------
    # 5.1 SAVE MONTHLY PREDICTIONS
    # --------------------------------------------------

    for date, actual_value, predicted_value in zip(
        test_dates,
        actual_array,
        predicted_array
    ):

        final_predictions.append({
            "date": date,
            "country": country,
            "actual_arrivals": actual_value,
            "predicted_arrivals": predicted_value
        })

    # --------------------------------------------------
    # 5.2 CALCULATE METRICS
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

    final_results.append({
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
# 6. SAVE FINAL RESULTS
# --------------------------------------------------

os.makedirs("reports", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

final_metrics_df = pd.DataFrame(final_results)

final_predictions_df = pd.DataFrame(final_predictions)

final_metrics_df.to_csv(
    "reports/random_forest_final_metrics.csv",
    index=False
)

final_predictions_df.to_csv(
    "data/processed/random_forest_final_predictions.csv",
    index=False
)


# --------------------------------------------------
# 7. DISPLAY MACRO-AVERAGE RESULTS
# --------------------------------------------------

print("\nFINAL TEST MACRO-AVERAGE")

if not final_metrics_df.empty:

    print(
        final_metrics_df[
            [
                "MAE",
                "RMSE",
                "MAPE_percentage",
                "sMAPE_percentage"
            ]
        ].mean().round(2).to_string()
    )


# --------------------------------------------------
# 8. DISPLAY DATASET SUMMARY
# --------------------------------------------------

print("\nFINAL PREDICTION DATASET SUMMARY")

print("Countries:", final_predictions_df["country"].nunique())
print("Total predictions:", len(final_predictions_df))

if not final_predictions_df.empty:
    print("Start date:", final_predictions_df["date"].min())
    print("End date:", final_predictions_df["date"].max())


print("\nGenerated files:")
print("1. reports/random_forest_final_metrics.csv")
print("2. data/processed/random_forest_final_predictions.csv")

print("\nRandom Forest final evaluation completed.")
print("=" * 110)
