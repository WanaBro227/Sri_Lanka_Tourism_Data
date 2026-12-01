
import pandas as pd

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

top_df = df[
    df["standardized_country"].isin(top_countries)
].copy()

# Exclude the COVID disruption period from the
# initial seasonal comparison.
seasonal_df = top_df[
    (top_df["year"] >= 2018) &
    (top_df["year"] <= 2019)
].copy()

# Calculate average arrivals for each calendar month
seasonality = (
    seasonal_df.groupby(
        ["standardized_country", "month"]
    )["arrivals"]
    .mean()
    .reset_index()
)

# Pivot into a country-by-month table
seasonality_pivot = seasonality.pivot(
    index="standardized_country",
    columns="month",
    values="arrivals"
)

seasonality_pivot.columns = [
    pd.Timestamp(year=2000, month=int(m), day=1).strftime("%b")
    for m in seasonality_pivot.columns
]

# Save results
seasonality_pivot.to_csv(
    "data/processed/top_10_country_seasonality.csv"
)

print("=" * 110)
print("TOP 10 ORIGIN MARKETS: PRE-COVID MONTHLY SEASONALITY")
print("=" * 110)

print("\nAverage monthly arrivals by origin and calendar month:")
print(seasonality_pivot.round(2).to_string())

print("\nHighest average arrival month for each origin:")

for country, row in seasonality_pivot.iterrows():

    peak_month = row.idxmax()
    peak_value = row.max()

    print(
        f"{country}: {peak_month} "
        f"({peak_value:,.2f} arrivals)"
    )

print("\nLowest average arrival month for each origin:")

for country, row in seasonality_pivot.iterrows():

    low_month = row.idxmin()
    low_value = row.min()

    print(
        f"{country}: {low_month} "
        f"({low_value:,.2f} arrivals)"
    )

print("\nGenerated file:")
print("data/processed/top_10_country_seasonality.csv")

print("\nAnalysis completed.")
print("=" * 110)
