
import pandas as pd

df = pd.read_csv(
    "data/processed/tourism_arrivals_cleaned.csv"
)

# Get all unique country names
countries = sorted(
    df["country"].dropna().unique()
)

print("=" * 85)
print("COUNTRY NAME STANDARDIZATION INVESTIGATION")
print("=" * 85)

print(f"\nTotal unique country names: {len(countries)}")

print("\n1. Complete list of country names:")

for i, country in enumerate(countries, start=1):
    print(f"{i:3}. {country}")

# Save country names for manual inspection
country_list = pd.DataFrame({
    "Country_Name": countries
})

country_list.to_csv(
    "data/processed/unique_country_names.csv",
    index=False
)

print("\nGenerated file:")
print("data/processed/unique_country_names.csv")

print("\nAnalysis completed.")
print("=" * 85)
