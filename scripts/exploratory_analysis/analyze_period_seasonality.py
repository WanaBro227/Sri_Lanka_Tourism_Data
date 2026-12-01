
import pandas as pd

df = pd.read_csv(
    "data/processed/monthly_total_arrivals.csv"
)

# Define tourism periods
def classify_period(year):
    if year <= 2019:
        return "Pre-COVID"
    elif year <= 2021:
        return "COVID"
    elif year <= 2025:
        return "Recovery"
    return "Other"

df["Period"] = df["year"].apply(classify_period)

# Exclude 2026 because it is a partial year
df = df[df["Period"] != "Other"]

# Calculate average arrivals by period and month
seasonality = (
    df.groupby(["Period", "month"])
    .agg(
        Average_Arrivals=("arrivals", "mean"),
        Median_Arrivals=("arrivals", "median")
    )
    .reset_index()
)

# Display results in a month-by-period table
average_table = seasonality.pivot(
    index="month",
    columns="Period",
    values="Average_Arrivals"
)

average_table.index = [
    pd.Timestamp(
        year=2000, month=int(month), day=1
    ).strftime("%B")
    for month in average_table.index
]

print("=" * 85)
print("SEASONALITY COMPARISON ACROSS TOURISM PERIODS")
print("=" * 85)

print("\n1. Average monthly arrivals by period:")
print(average_table.round(0).to_string())

print("\n2. Highest average-arrival month in each period:")

for period in ["Pre-COVID", "COVID", "Recovery"]:
    period_data = seasonality[
        seasonality["Period"] == period
    ]

    highest = period_data.loc[
        period_data["Average_Arrivals"].idxmax()
    ]

    print(
        f"{period}: Month {int(highest['month'])} "
        f"({highest['Average_Arrivals']:,.0f} arrivals)"
    )

# Save results
seasonality.to_csv(
    "data/processed/period_seasonality.csv",
    index=False
)

print("\nGenerated file:")
print("data/processed/period_seasonality.csv")

print("\nAnalysis completed.")
print("=" * 85)
