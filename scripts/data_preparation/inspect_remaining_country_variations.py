
import pandas as pd

df = pd.read_csv(
    "data/processed/tourism_arrivals_standardized.csv"
)

# Get unique standardized country names
countries = sorted(
    df["standardized_country"].dropna().unique()
)

print("=" * 85)
print("REMAINING COUNTRY-NAME INVESTIGATION")
print("=" * 85)

print(f"\nRemaining unique names: {len(countries)}")

print("\nComplete standardized country-name list:")

for i, country in enumerate(countries, start=1):
    print(f"{i:3}. {country}")

print("\nPotential special classifications:")

keywords = [
    "EUROPEAN UNION",
    "ANTARCTICA",
    "KOSOV",
    "NETHERLAND",
    "MACEDONIA",
    "SWAZILAND",
    "PALESTIN",
    "TAIWAN",
    "CONGO",
    "LIBYA",
    "ZIMBABWE",
    "YEMEN"
]

for country in countries:
    if any(keyword in country for keyword in keywords):
        print("-", country)

print("\nAnalysis completed.")
print("=" * 85)
