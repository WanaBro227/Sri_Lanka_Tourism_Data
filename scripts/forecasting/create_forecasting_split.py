
import pandas as pd

# Load standardized country-month dataset
df = pd.read_csv(
    "data/processed/tourism_arrivals_country_month.csv"
)

top_countries = [
    "INDIA",
    "UNITED KINGDOM",
    "RUSSIAN FEDERATION",
    "CHINA",
    "GERMANY",
    "AUSTRALIA",
    "FRANCE",
    "UNITED STATES",
    "MALDIVES",
    "CANADA"
]

df = df[
    df["standardized_country"].isin(top_countries)
].copy()

df["date"] = pd.to_datetime(df["date"])

# Define chronological split
training_df = df[
    df["date"] <= "2025-10-01"
].copy()

testing_df = df[
    (df["date"] >= "2025-11-01") &
    (df["date"] <= "2026-10-01")
].copy()

# Save datasets
training_df.to_csv(
    "data/processed/forecasting_train.csv",
    index=False
)

testing_df.to_csv(
    "data/processed/forecasting_test.csv",
    index=False
)

# Display split summary
print("=" * 100)
print("FORECASTING DATASET SPLIT")
print("=" * 100)

print("\nTraining dataset:")
print("Records:", len(training_df))
print("Countries:", training_df["standardized_country"].nunique())
print("Start:", training_df["date"].min())
print("End:", training_df["date"].max())

print("\nTesting dataset:")
print("Records:", len(testing_df))
print("Countries:", testing_df["standardized_country"].nunique())
print("Start:", testing_df["date"].min())
print("End:", testing_df["date"].max())

print("\nObservations per country:")

print(
    training_df.groupby("standardized_country").size()
)

print(
    testing_df.groupby("standardized_country").size()
)

print("\nGenerated files:")
print("data/processed/forecasting_train.csv")
print("data/processed/forecasting_test.csv")

print("\nDataset splitting completed.")
print("=" * 100)
