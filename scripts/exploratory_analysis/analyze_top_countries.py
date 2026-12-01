
import pandas as pd

# Load cleaned country-level data
df = pd.read_csv(
    "data/processed/tourism_arrivals_cleaned.csv"
)

# Calculate total arrivals by country
country_totals = (
    df.groupby("country")
    .agg(
        Total_Arrivals=("arrivals", "sum"),
        Available_Records=("arrivals", "count"),
        First_Year=("year", "min"),
        Last_Year=("year", "max")
    )
    .reset_index()
)

# Sort countries by total arrivals
country_totals = country_totals.sort_values(
    "Total_Arrivals",
    ascending=False
)

# Calculate percentage contribution
grand_total = country_totals["Total_Arrivals"].sum()

country_totals["Percentage_Contribution"] = (
    country_totals["Total_Arrivals"] / grand_total
) * 100

print("=" * 90)
print("TOP TOURIST SOURCE COUNTRIES")
print("=" * 90)

print("\n1. Top 20 countries by total tourist arrivals:")

print(
    country_totals.head(20).round(2).to_string(index=False)
)

print("\n2. Total number of country names:")
print(country_totals["country"].nunique())

print("\n3. Total tourist arrivals:")
print(f"{grand_total:,.0f}")

# Save results
country_totals.to_csv(
    "data/processed/country_arrival_summary.csv",
    index=False
)

print("\nGenerated file:")
print("data/processed/country_arrival_summary.csv")

print("\nAnalysis completed.")
print("=" * 90)
