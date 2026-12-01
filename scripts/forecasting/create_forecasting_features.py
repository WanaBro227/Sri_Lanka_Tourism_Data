
import pandas as pd
import os

# Load the complete monthly country-level dataset
df = pd.read_csv(
    "data/processed/tourism_arrivals_country_month.csv"
)

df["date"] = pd.to_datetime(df["date"])

# Sort observations chronologically within each country
df = df.sort_values(
    ["standardized_country", "date"]
).reset_index(drop=True)

# Create historical features separately for each country
grouped = df.groupby("standardized_country")["arrivals"]

# Lag features
for lag in [1, 2, 3, 6, 12]:
    df[f"lag_{lag}"] = grouped.shift(lag)

# Rolling average using only previous months
df["rolling_mean_12"] = (
    df.groupby("standardized_country")["arrivals"]
    .transform(
        lambda series: series.shift(1).rolling(
            window=12,
            min_periods=12
        ).mean()
    )
)

# Calendar features
df["month"] = df["date"].dt.month
df["year"] = df["date"].dt.year

# Remove records without sufficient historical information
feature_columns = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "rolling_mean_12",
    "month",
    "year"
]

features_df = df.dropna(
    subset=feature_columns + ["arrivals"]
).copy()

# Save feature dataset
os.makedirs("data/processed", exist_ok=True)

features_df.to_csv(
    "data/processed/tourism_forecasting_features.csv",
    index=False
)

print("=" * 100)
print("FORECASTING FEATURE ENGINEERING")
print("=" * 100)

print("\n1. ORIGINAL DATASET")
print("Rows:", len(df))
print("Countries:", df["standardized_country"].nunique())

print("\n2. FEATURE DATASET")
print("Rows:", len(features_df))
print("Countries:", features_df["standardized_country"].nunique())

print("\n3. FEATURES CREATED")
for column in feature_columns:
    print("-", column)

print("\n4. DATE RANGE")
print("Start:", features_df["date"].min())
print("End:", features_df["date"].max())

print("\n5. MISSING VALUES")
print(features_df[feature_columns].isnull().sum())

print("\nGenerated:")
print("data/processed/tourism_forecasting_features.csv")

print("\nFeature engineering completed.")
print("=" * 100)
