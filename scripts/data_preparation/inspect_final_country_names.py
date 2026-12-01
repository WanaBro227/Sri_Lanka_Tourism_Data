import pandas as pd

df = pd.read_csv(
    "data/processed/tourism_arrivals_standardized.csv"
)

countries = sorted(
    df["standardized_country"].dropna().unique()
)

print("=" * 80)
print("FINAL COUNTRY NAME INSPECTION")
print("=" * 80)

print(f"\nTotal standardized geographical names: {len(countries)}")

print("\nRemaining special classifications:")

keywords = [
    "REPUBLIC OF",
    "KINGDOM OF",
    "STATE OF",
    "DEMOCRATIC",
    "COMMONWEALTH",
    "EUROPEAN UNION",
    "KOSOV",
    "CONGO",
    "ANTARCTICA",
    "ANTILLES",
    "PALESTIN",
    "ESWATINI",
    "TAIWAN"
]

for country in countries:
    if any(keyword in country for keyword in keywords):
        print("-", country)

print("\nComplete country-name list:")

for i, country in enumerate(countries, start=1):
    print(f"{i:3}. {country}")

print("\nInspection completed.")
print("=" * 80)