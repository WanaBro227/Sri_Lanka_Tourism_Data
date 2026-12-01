
import pandas as pd

df = pd.read_csv(
    "data/processed/tourism_arrivals_country_month.csv",
    parse_dates=["date"]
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

top_df = df[
    df["standardized_country"].isin(top_countries)
].copy()

print("=" * 85)
print("ZERO-ARRIVAL MONTH INVESTIGATION")
print("=" * 85)

for country in top_countries:

    country_data = top_df[
        top_df["standardized_country"] == country
    ]

    zero_months = country_data[
        country_data["arrivals"] == 0
    ]["date"]

    print(f"\n{country}")
    print("Zero-arrival months:", len(zero_months))

    for date in zero_months:
        print(" -", date.strftime("%Y-%m"))

# Check whether all countries have zeros in the same months
zero_matrix = (
    top_df.pivot(
        index="date",
        columns="standardized_country",
        values="arrivals"
    )
)

common_zero_dates = zero_matrix[
    (zero_matrix == 0).all(axis=1)
].index

print("\n" + "=" * 85)
print("MONTHS WITH ZERO ARRIVALS ACROSS ALL TOP 10 ORIGINS")
print("=" * 85)

for date in common_zero_dates:
    print(date.strftime("%Y-%m"))

print("\nTotal common zero-arrival months:", len(common_zero_dates))

print("\nInvestigation completed.")
print("=" * 85)
