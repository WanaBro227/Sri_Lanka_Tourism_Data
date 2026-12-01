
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

# Calculate yearly statistics
yearly_summary = (
    top_df.groupby(
        ["standardized_country", "year"]
    )
    .agg(
        monthly_observations=("arrivals", "count"),
        average_monthly_arrivals=("arrivals", "mean"),
        total_arrivals=("arrivals", "sum")
    )
    .reset_index()
)

# Create pivot table
average_pivot = yearly_summary.pivot(
    index="standardized_country",
    columns="year",
    values="average_monthly_arrivals"
)

total_pivot = yearly_summary.pivot(
    index="standardized_country",
    columns="year",
    values="total_arrivals"
)

# Save detailed results
yearly_summary.to_csv(
    "data/processed/top_10_country_yearly_trends.csv",
    index=False
)

average_pivot.to_csv(
    "data/processed/top_10_country_yearly_average.csv"
)

print("=" * 110)
print("TOP 10 ORIGIN MARKETS: YEARLY ARRIVAL TRENDS")
print("=" * 110)

print("\n1. AVERAGE MONTHLY ARRIVALS BY YEAR")
print(average_pivot.round(2).to_string())

print("\n2. YEARLY TOTAL ARRIVALS")
print(total_pivot.fillna(0).round(0).astype(int).to_string())

print("\n3. MONTHLY OBSERVATIONS PER YEAR")
print(
    yearly_summary.pivot(
        index="standardized_country",
        columns="year",
        values="monthly_observations"
    ).to_string()
)

print("\nGenerated files:")
print("data/processed/top_10_country_yearly_trends.csv")
print("data/processed/top_10_country_yearly_average.csv")

print("\nAnalysis completed.")
print("=" * 110)
