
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

# Define periods
def assign_period(year):
    if year <= 2019:
        return "Pre-COVID"
    elif year <= 2021:
        return "COVID"
    else:
        return "Recovery"

top_df["period"] = top_df["year"].apply(assign_period)

# Calculate period statistics
period_summary = (
    top_df.groupby(
        ["standardized_country", "period"]
    )
    .agg(
        monthly_observations=("arrivals", "count"),
        average_monthly_arrivals=("arrivals", "mean"),
        total_arrivals=("arrivals", "sum")
    )
    .reset_index()
)

# Pivot for comparison
comparison = period_summary.pivot(
    index="standardized_country",
    columns="period",
    values="average_monthly_arrivals"
)

comparison["COVID_change_percentage"] = (
    (comparison["COVID"] - comparison["Pre-COVID"])
    / comparison["Pre-COVID"] * 100
)

comparison["Recovery_change_percentage"] = (
    (comparison["Recovery"] - comparison["Pre-COVID"])
    / comparison["Pre-COVID"] * 100
)

comparison = comparison.reset_index()

comparison.to_csv(
    "data/processed/top_10_country_period_comparison.csv",
    index=False
)

print("=" * 110)
print("TOP 10 ORIGIN MARKETS: PERIOD COMPARISON")
print("=" * 110)

print("\n1. AVERAGE MONTHLY ARRIVALS BY PERIOD")
print(comparison.to_string(index=False))

print("\n2. PERIOD OBSERVATIONS")
print(
    period_summary.groupby("period")["monthly_observations"]
    .sum()
    .to_string()
)

print("\nGenerated file:")
print("data/processed/top_10_country_period_comparison.csv")

print("\nAnalysis completed.")
print("=" * 110)
