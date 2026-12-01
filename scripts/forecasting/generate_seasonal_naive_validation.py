
import pandas as pd
import numpy as np
import os

# Load complete country-month dataset
df = pd.read_csv(
    "data/processed/tourism_arrivals_country_month.csv"
)

df["date"] = pd.to_datetime(df["date"])

countries = [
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

validation_dates = pd.date_range(
    "2024-11-01",
    "2025-10-01",
    freq="MS"
)

results = []

for country in countries:

    country_df = (
        df[df["standardized_country"] == country]
        .sort_values("date")
        .set_index("date")
    )

    for date in validation_dates:

        reference_date = date - pd.DateOffset(years=1)

        if date not in country_df.index:
            raise ValueError(
                f"Missing actual value: {country}, {date}"
            )

        if reference_date not in country_df.index:
            raise ValueError(
                f"Missing reference value: {country}, {reference_date}"
            )

        actual = country_df.loc[date, "arrivals"]
        prediction = country_df.loc[reference_date, "arrivals"]

        if pd.isna(actual) or pd.isna(prediction):
            raise ValueError(
                f"Missing arrivals: {country}, {date}"
            )

        results.append({
            "date": date,
            "country": country,
            "actual_arrivals": actual,
            "predicted_arrivals": prediction,
            "reference_date": reference_date
        })

results_df = pd.DataFrame(results)

os.makedirs("data/processed", exist_ok=True)

results_df.to_csv(
    "data/processed/seasonal_naive_validation_predictions.csv",
    index=False
)

print("=" * 100)
print("SEASONAL NAIVE VALIDATION PREDICTIONS")
print("=" * 100)

print("Countries:", results_df["country"].nunique())
print("Predictions:", len(results_df))
print("Start:", results_df["date"].min())
print("End:", results_df["date"].max())

print("\nFirst 10 predictions:")
print(results_df.head(10).to_string(index=False))

print("\nGenerated:")
print(
    "data/processed/seasonal_naive_validation_predictions.csv"
)

print("\nValidation predictions generated successfully.")
print("=" * 100)
