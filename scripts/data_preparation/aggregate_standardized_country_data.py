
import pandas as pd

# Load standardized dataset
df = pd.read_csv(
    "data/processed/tourism_arrivals_standardized.csv"
)

print("=" * 85)
print("STANDARDIZED COUNTRY-MONTH AGGREGATION")
print("=" * 85)

# Aggregate records with the same geographical name, year, and month
aggregated = (
    df.groupby(
        ["standardized_country", "year", "month"],
        as_index=False
    )
    .agg(
        arrivals=("arrivals", lambda x: x.sum(min_count=1)),
        source_name_count=("original_country", "nunique")
    )
)

# Sort records
aggregated = aggregated.sort_values(
    ["standardized_country", "year", "month"]
).reset_index(drop=True)

# Create date column
aggregated["date"] = pd.to_datetime(
    dict(
        year=aggregated["year"],
        month=aggregated["month"],
        day=1
    )
)

# Reorder columns
aggregated = aggregated[
    [
        "date",
        "standardized_country",
        "year",
        "month",
        "arrivals",
        "source_name_count"
    ]
]

# Save aggregated dataset
output_path = (
    "data/processed/"
    "tourism_arrivals_country_month.csv"
)

aggregated.to_csv(output_path, index=False)

# Summary
print("\nDataset dimensions:")
print(f"Rows: {len(aggregated)}")
print(f"Columns: {len(aggregated.columns)}")

print(
    "\nUnique geographical names:",
    aggregated["standardized_country"].nunique()
)

print(
    "\nDuplicate geographical name-year-month records:",
    aggregated.duplicated(
        ["standardized_country", "year", "month"]
    ).sum()
)

print(
    "\nMissing arrival values:",
    aggregated["arrivals"].isna().sum()
)

print("\nRecords with multiple original names combined:")
print(
    aggregated[
        aggregated["source_name_count"] > 1
    ].head(15).to_string(index=False)
)

print("\nGenerated file:")
print(output_path)

print("\nAggregation completed.")
print("=" * 85)
