

import pandas as pd

df = pd.read_csv(
    "data/processed/monthly_total_arrivals.csv"
)

# Calculate annual tourist arrivals
yearly = (
    df.groupby("year")
    .agg(
        Total_Arrivals=("arrivals", "sum"),
        Months_Available=("month", "nunique")
    )
    .reset_index()
)

# Calculate year-over-year growth
yearly["Growth_Percentage"] = (
    yearly["Total_Arrivals"].pct_change() * 100
)

# Correct the 2026 comparison using January–October only
arrivals_2025_jan_oct = df[
    (df["year"] == 2025) &
    (df["month"] <= 10)
]["arrivals"].sum()

arrivals_2026_jan_oct = df[
    (df["year"] == 2026) &
    (df["month"] <= 10)
]["arrivals"].sum()

growth_2026_jan_oct = (
    (arrivals_2026_jan_oct - arrivals_2025_jan_oct)
    / arrivals_2025_jan_oct
) * 100

yearly.loc[
    yearly["year"] == 2026,
    "Growth_Percentage"
] = growth_2026_jan_oct

print("=" * 85)
print("ANNUAL TOURISM GROWTH ANALYSIS")
print("=" * 85)

print("\n1. Annual tourist arrivals and growth:")
print(yearly.round(2).to_string(index=False))

# Highest complete-year total
complete_years = yearly[
    yearly["Months_Available"] == 12
]

highest = complete_years.loc[
    complete_years["Total_Arrivals"].idxmax()
]

print("\n2. Highest complete-year arrivals:")
print(f"Year: {int(highest['year'])}")
print(f"Arrivals: {highest['Total_Arrivals']:,.0f}")

# Largest annual decline
declines = yearly[
    yearly["Growth_Percentage"].notna()
]

largest_decline = declines.loc[
    declines["Growth_Percentage"].idxmin()
]

print("\n3. Largest year-over-year decline:")
print(f"Year: {int(largest_decline['year'])}")
print(
    f"Growth: {largest_decline['Growth_Percentage']:.2f}%"
)

# Save results
yearly.to_csv(
    "data/processed/yearly_tourism_trends.csv",
    index=False
)

print("\nGenerated file:")
print("data/processed/yearly_tourism_trends.csv")

print("\nAnalysis completed.")
print("=" * 85)
