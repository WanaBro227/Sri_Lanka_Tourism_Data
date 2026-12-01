
import pandas as pd

df = pd.read_csv(
    "data/processed/monthly_total_arrivals.csv"
)

# Calculate average arrivals for each calendar month
seasonality = (
    df.groupby("month")
    .agg(
        Average_Arrivals=("arrivals", "mean"),
        Median_Arrivals=("arrivals", "median"),
        Minimum_Arrivals=("arrivals", "min"),
        Maximum_Arrivals=("arrivals", "max"),
        Observations=("arrivals", "count")
    )
    .reset_index()
)

# Add month names
seasonality["Month_Name"] = seasonality["month"].apply(
    lambda month: pd.Timestamp(
        month=int(month), day=1, year=2000
    ).month_name()
)

# Sort by average arrivals
seasonality = seasonality.sort_values(
    "Average_Arrivals",
    ascending=False
)

print("=" * 85)
print("MONTHLY TOURISM SEASONALITY ANALYSIS")
print("=" * 85)

print("\n1. Monthly arrivals statistics:")
print(seasonality.round(2).to_string(index=False))

print("\n2. Month with highest average arrivals:")
highest = seasonality.iloc[0]
print(
    f"{highest['Month_Name']}: "
    f"{highest['Average_Arrivals']:,.0f}"
)

print("\n3. Month with lowest average arrivals:")
lowest = seasonality.iloc[-1]
print(
    f"{lowest['Month_Name']}: "
    f"{lowest['Average_Arrivals']:,.0f}"
)

# Save results
seasonality.to_csv(
    "data/processed/monthly_seasonality.csv",
    index=False
)

print("\nGenerated file:")
print("data/processed/monthly_seasonality.csv")

print("\nAnalysis completed.")
print("=" * 85)
