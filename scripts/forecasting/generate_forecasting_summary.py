
import pandas as pd
import os

# Load evaluation results
overall = pd.read_csv(
    "reports/overall_model_comparison.csv"
)

country = pd.read_csv(
    "reports/all_country_model_metrics.csv"
)

# Create reports directory
os.makedirs("reports", exist_ok=True)

# Overall model ranking based on MAE
overall = overall.sort_values(
    "MAE",
    ascending=True
).reset_index(drop=True)

overall["MAE_Rank"] = range(1, len(overall) + 1)

# Best model for each country based on MAE
best_country_models = (
    country.sort_values("MAE")
    .groupby("country")
    .first()
    .reset_index()
)

best_country_models = best_country_models[
    ["country", "model", "MAE", "RMSE",
     "MAPE_percentage", "sMAPE_percentage"]
]

best_country_models = best_country_models.rename(
    columns={"model": "best_model"}
)

# Count best-model selections
model_wins = (
    best_country_models["best_model"]
    .value_counts()
    .reset_index()
)

model_wins.columns = [
    "model",
    "number_of_countries"
]

# Save results
overall.to_csv(
    "reports/ranked_overall_model_performance.csv",
    index=False
)

best_country_models.to_csv(
    "reports/best_model_by_country.csv",
    index=False
)

model_wins.to_csv(
    "reports/model_wins_by_country.csv",
    index=False
)

# Display
print("=" * 100)
print("FORECASTING RESULTS SUMMARY")
print("=" * 100)

print("\n1. OVERALL MODEL RANKING (BASED ON MAE)")
print(overall.round(2).to_string(index=False))

print("\n2. BEST MODEL FOR EACH COUNTRY")
print(best_country_models.round(2).to_string(index=False))

print("\n3. MODEL SELECTION COUNTS")
print(model_wins.to_string(index=False))

print("\nGenerated:")
print("reports/ranked_overall_model_performance.csv")
print("reports/best_model_by_country.csv")
print("reports/model_wins_by_country.csv")

print("\nForecasting summary completed.")
print("=" * 100)
