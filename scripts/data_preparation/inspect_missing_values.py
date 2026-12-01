
import pandas as pd
from pathlib import Path

file_path = Path(
    "data/processed/tourism_arrivals_cleaned.csv"
)

df = pd.read_csv(file_path)

# Find records with missing arrival values
missing_df = df[df["arrivals"].isna()].copy()

print("=" * 75)
print("MISSING ARRIVAL VALUE INVESTIGATION")
print("=" * 75)

print(f"\nTotal missing records: {len(missing_df)}")

# 1. Missing values by year
print("\n1. MISSING VALUES BY YEAR")

year_summary = (
    missing_df.groupby("year")
    .size()
    .reset_index(name="missing_records")
)

print(year_summary.to_string(index=False))

# 2. Missing values by month
print("\n2. MISSING VALUES BY MONTH")

month_summary = (
    missing_df.groupby(["year", "month"])
    .size()
    .reset_index(name="missing_records")
    .sort_values(["year", "month"])
)

print(month_summary.to_string(index=False))

# 3. Countries containing missing values
print("\n3. COUNTRIES WITH MISSING VALUES")

country_summary = (
    missing_df.groupby(["year", "country"])
    .agg(
        missing_months=("month", "count"),
        months=("month", lambda x: ", ".join(
            map(str, sorted(x))
        ))
    )
    .reset_index()
    .sort_values(["year", "country"])
)

print(country_summary.to_string(index=False))

# 4. Original records containing missing values
print("\n4. MISSING RECORD DETAILS")

print(
    missing_df[
        ["date", "year", "month", "country", "arrivals"]
    ].to_string(index=False)
)

print("\n" + "=" * 75)
print("MISSING VALUE INVESTIGATION COMPLETED")
print("=" * 75)
