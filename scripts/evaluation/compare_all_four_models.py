
import pandas as pd
import numpy as np
import os

from sklearn.metrics import mean_absolute_error, mean_squared_error


# --------------------------------------------------
# 1. LOAD PREDICTION DATASETS
# --------------------------------------------------

naive = pd.read_csv(
    "data/processed/naive_predictions.csv"
)

seasonal = pd.read_csv(
    "data/processed/seasonal_naive_predictions.csv"
)

sarima = pd.read_csv(
    "data/processed/sarima_all_countries_predictions.csv"
)

random_forest = pd.read_csv(
    "data/processed/random_forest_final_predictions.csv"
)

# --------------------------------------------------
# 2. STANDARDIZE COLUMN NAMES
# --------------------------------------------------

naive["date"] = pd.to_datetime(naive["date"])
seasonal["date"] = pd.to_datetime(seasonal["date"])
sarima["date"] = pd.to_datetime(sarima["date"])
random_forest["date"] = pd.to_datetime(random_forest["date"])

# Naive
naive = naive.rename(
    columns={
        "standardized_country": "country",
        "arrivals": "actual_arrivals",
        "predicted_arrivals": "prediction"
    }
)

# Seasonal Naive
seasonal = seasonal.rename(
    columns={
        "standardized_country": "country",
        "arrivals": "actual_arrivals",
        "predicted_arrivals": "prediction"
    }
)

# SARIMA
sarima = sarima.rename(
    columns={
        "predicted_arrivals": "prediction"
    }
)

# Random Forest already has standardized columns
random_forest = random_forest.rename(
    columns={
        "predicted_arrivals": "prediction"
    }
)

# --------------------------------------------------
# 3. PREPARE MODEL DATASETS
# --------------------------------------------------

def prepare_model(df, model_name):

    required = [
        "date",
        "country",
        "actual_arrivals",
        "prediction"
    ]

    result = df[required].copy()

    result["model"] = model_name

    return result


datasets = [
    prepare_model(naive, "Naive"),
    prepare_model(seasonal, "Seasonal Naive"),
    prepare_model(sarima, "SARIMA"),
    prepare_model(random_forest, "Random Forest")
]

all_predictions = pd.concat(
    datasets,
    ignore_index=True
)

# --------------------------------------------------
# 4. DATA VALIDATION
# --------------------------------------------------

print("=" * 110)
print("FINAL FOUR-MODEL FORECASTING COMPARISON")
print("=" * 110)

print("\n1. DATASET VALIDATION")

for dataset in datasets:

    print(
        f"{dataset['model'].iloc[0]:18s} "
        f"Rows: {len(dataset):3d} "
        f"Countries: {dataset['country'].nunique():2d}"
    )

if all_predictions.isnull().any().any():
    raise ValueError("Missing values detected in prediction datasets.")

if all_predictions.duplicated(
    subset=["date", "country", "model"]
).any():
    raise ValueError("Duplicate date-country-model records detected.")

if all_predictions.groupby("model").size().nunique() != 1:
    raise ValueError("Models do not contain equal numbers of predictions.")

# Verify all models use identical actual values
actual_check = (
    all_predictions.groupby(["date", "country"])["actual_arrivals"]
    .nunique()
)

if (actual_check != 1).any():
    raise ValueError("Actual arrivals differ between models.")

print("\nAll four prediction datasets passed validation.")

# --------------------------------------------------
# 5. CALCULATE COUNTRY-LEVEL METRICS
# --------------------------------------------------

country_results = []

for (country, model), group in all_predictions.groupby(
    ["country", "model"]
):

    actual = group["actual_arrivals"].to_numpy()
    predicted = group["prediction"].to_numpy()

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mape = np.mean(
        np.abs((actual - predicted) / actual)
    ) * 100

    smape = np.mean(
        2 * np.abs(actual - predicted) /
        (np.abs(actual) + np.abs(predicted) + 1e-8)
    ) * 100

    country_results.append({
        "country": country,
        "model": model,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_percentage": mape,
        "sMAPE_percentage": smape
    })

country_metrics = pd.DataFrame(country_results)

# --------------------------------------------------
# 6. CALCULATE MACRO-AVERAGE METRICS
# --------------------------------------------------

overall = (
    country_metrics.groupby("model")[
        [
            "MAE",
            "RMSE",
            "MAPE_percentage",
            "sMAPE_percentage"
        ]
    ]
    .mean()
    .reset_index()
)

overall = overall.sort_values("MAE")

# --------------------------------------------------
# 7. IDENTIFY BEST MODEL BY COUNTRY
# --------------------------------------------------

best_models = (
    country_metrics.sort_values("MAE")
    .groupby("country")
    .first()
    .reset_index()
)

# --------------------------------------------------
# 8. COUNT MODEL WINS
# --------------------------------------------------

model_wins = (
    best_models["model"]
    .value_counts()
    .rename_axis("model")
    .reset_index(name="countries_won")
)

# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

os.makedirs("reports", exist_ok=True)

all_predictions.to_csv(
    "data/processed/all_four_models_predictions.csv",
    index=False
)

country_metrics.to_csv(
    "reports/four_model_country_metrics.csv",
    index=False
)

overall.to_csv(
    "reports/four_model_overall_comparison.csv",
    index=False
)

best_models.to_csv(
    "reports/four_model_best_by_country.csv",
    index=False
)

model_wins.to_csv(
    "reports/four_model_country_wins.csv",
    index=False
)

# --------------------------------------------------
# 10. DISPLAY RESULTS
# --------------------------------------------------

print("\n2. OVERALL MACRO-AVERAGE PERFORMANCE")
print(
    overall.round(2).to_string(index=False)
)

print("\n3. BEST MODEL BY COUNTRY (MAE)")
print(
    best_models[
        ["country", "model", "MAE"]
    ].round(2).to_string(index=False)
)

print("\n4. MODEL WINS")
print(model_wins.to_string(index=False))

print("\n5. GENERATED FILES")

print("- data/processed/all_four_models_predictions.csv")
print("- reports/four_model_country_metrics.csv")
print("- reports/four_model_overall_comparison.csv")
print("- reports/four_model_best_by_country.csv")
print("- reports/four_model_country_wins.csv")

print("\nFinal four-model comparison completed.")
print("=" * 110)
