
import pandas as pd

# Load aggregated country-month dataset
df = pd.read_csv(
    "data/processed/tourism_arrivals_country_month.csv"
)

# Calculate total arrivals by geographical name
country_summary = (
    df.groupby("standardized_country")
    .agg(
        total_arrivals=("arrivals", "sum"),
        available_months=("arrivals", "count"),
        first_year=("year", "min"),
        last_year=("year", "max")
    )
    .reset_index()
)

# Calculate contribution to total arrivals
grand_total = country_summary["total_arrivals"].sum()

country_summary["contribution_percentage"] = (
    country_summary["total_arrivals"]
    / grand_total * 100
)

# Sort by total arrivals
country_summary = country_summary.sort_values(
    "total_arrivals",
    ascending=False
).reset_index(drop=True)

# Add ranking
country_summary.insert(
    0,
    "rank",
    range(1, len(country_summary) + 1)
)

# Save complete summary
country_summary.to_csv(
    "data/processed/standardized_country_arrival_summary.csv",
    index=False
)

print("=" * 100)
print("TOP 20 STANDARDIZED TOURIST ORIGIN GEOGRAPHIES")
print("=" * 100)

print(
    country_summary.head(20).to_string(index=False)
)

print("\nTotal geographical names:", len(country_summary))
print("Total arrivals:", int(grand_total))

print("\nGenerated file:")
print(
    "data/processed/standardized_country_arrival_summary.csv"
)

print("\nAnalysis completed.")
print("=" * 100)
