
import pandas as pd
import numpy as np

# --------------------------------------------------
# 1. LOAD VALIDATION RESULTS
# --------------------------------------------------

rf = pd.read_csv(
    "reports/random_forest_validation.csv"
)

sarima = pd.read_csv(
    "reports/best_sarima_model_by_country.csv"
)

seasonal = pd.read_csv(
    "data/processed/seasonal_naive_validation_predictions.csv"
)

# --------------------------------------------------
# 2. CALCULATE SEASONAL NAIVE METRICS
# --------------------------------------------------

seasonal_results = []

for country, group in seasonal.groupby("country"):

    actual = group["actual_arrivals"].to_numpy()
    predicted = group["predicted_arrivals"].to_numpy()

    mae = np.mean(np.abs(actual - predicted))

    rmse = np.sqrt(
        np.mean((actual - predicted) ** 2)
    )

    mape = np.mean(
        np.abs((actual - predicted) / actual)
    ) * 100

    smape = np.mean(
        2 * np.abs(actual - predicted) /
        (np.abs(actual) + np.abs(predicted) + 1e-8)
    ) * 100

    seasonal_results.append({
        "country": country,
        "model": "Seasonal Naive",
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_percentage": mape,
        "sMAPE_percentage": smape
    })

seasonal_metrics = pd.DataFrame(seasonal_results)

# --------------------------------------------------
# 3. PREPARE RANDOM FOREST RESULTS
# --------------------------------------------------

rf_results = rf.copy()

rf_results["model"] = "Random Forest"

# --------------------------------------------------
# 4. PREPARE SARIMA RESULTS
# --------------------------------------------------

sarima_results = sarima.copy()

sarima_results["model"] = "SARIMA"

# MAPE was not calculated in the SARIMA validation script.
# Leave it unavailable rather than inventing a value.

sarima_results["MAPE_percentage"] = np.nan

# --------------------------------------------------
# 5. COMBINE ALL MODELS
# --------------------------------------------------

all_results = pd.concat(
    [
        rf_results,
        seasonal_metrics,
        sarima_results
    ],
    ignore_index=True
)

all_results = all_results[
    [
        "country",
        "model",
        "MAE",
        "RMSE",
        "MAPE_percentage",
        "sMAPE_percentage"
    ]
]

# --------------------------------------------------
# 6. CALCULATE MACRO-AVERAGE METRICS
# --------------------------------------------------

overall = (
    all_results.groupby("model")[
        ["MAE", "RMSE", "MAPE_percentage", "sMAPE_percentage"]
    ]
    .mean()
    .reset_index()
    .sort_values("MAE")
)

# --------------------------------------------------
# 7. IDENTIFY BEST MODEL PER COUNTRY
# --------------------------------------------------

best_models = (
    all_results.sort_values("MAE")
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

seasonal_metrics.to_csv(
    "reports/seasonal_naive_validation.csv",
    index=False
)

all_results.to_csv(
    "reports/all_model_validation_comparison.csv",
    index=False
)

overall.to_csv(
    "reports/overall_validation_comparison.csv",
    index=False
)

best_models.to_csv(
    "reports/best_validation_model_by_country.csv",
    index=False
)

model_wins.to_csv(
    "reports/validation_model_wins.csv",
    index=False
)

# --------------------------------------------------
# 10. DISPLAY RESULTS
# --------------------------------------------------

print("=" * 110)
print("FINAL VALIDATION MODEL COMPARISON")
print("=" * 110)

print("\n1. DATASET CHECK")
print("Random Forest countries:", rf_results["country"].nunique())
print("Seasonal Naive countries:", seasonal_metrics["country"].nunique())
print("SARIMA countries:", sarima_results["country"].nunique())

print("\n2. OVERALL MACRO-AVERAGE PERFORMANCE")
print(overall.round(2).to_string(index=False))

print("\n3. COUNTRY-LEVEL MODEL COMPARISON")
print(
    all_results[
        ["country", "model", "MAE", "RMSE", "sMAPE_percentage"]
    ].round(2).to_string(index=False)
)

print("\n4. BEST MODEL BY COUNTRY (MAE)")
print(
    best_models[
        ["country", "model", "MAE"]
    ].round(2).to_string(index=False)
)

print("\n5. MODEL WINS")
print(model_wins.to_string(index=False))

print("\nGenerated files:")
print("- reports/seasonal_naive_validation.csv")
print("- reports/all_model_validation_comparison.csv")
print("- reports/overall_validation_comparison.csv")
print("- reports/best_validation_model_by_country.csv")
print("- reports/validation_model_wins.csv")

print("\nValidation comparison completed successfully.")
print("=" * 110)
