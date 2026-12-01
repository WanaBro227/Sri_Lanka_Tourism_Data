
import pandas as pd
from pathlib import Path

# Load cleaned dataset
df = pd.read_csv(
    "data/processed/tourism_arrivals_cleaned.csv"
)

# Convert year and month to a proper date
df["date"] = pd.to_datetime(
    df["year"].astype(str)
    + "-"
    + df["month"].astype(str)
    + "-01"
)

# Calculate total monthly arrivals
monthly_arrivals = (
    df.groupby(["date", "year", "month"], as_index=False)
    ["arrivals"]
    .sum(min_count=1)
    .sort_values("date")
)

# Create output directory
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

# Save monthly aggregated dataset
monthly_arrivals.to_csv(
    output_dir / "monthly_total_arrivals.csv",
    index=False
)

print("=" * 75)
print("MONTHLY TOURIST ARRIVALS ANALYSIS")
print("=" * 75)

print("\n1. First 15 monthly records:")
print(
    monthly_arrivals.head(15).to_string(index=False)
)

print("\n2. Last 15 monthly records:")
print(
    monthly_arrivals.tail(15).to_string(index=False)
)

print("\n3. Monthly dataset information:")
print(f"Total months: {len(monthly_arrivals)}")
print(
    f"Date range: {monthly_arrivals['date'].min().date()} "
    f"to {monthly_arrivals['date'].max().date()}"
)

print("\n4. Annual totals calculated from monthly data:")
print(
    monthly_arrivals.groupby("year")["arrivals"]
    .sum()
    .to_string()
)

print("\nGenerated file:")
print("data/processed/monthly_total_arrivals.csv")

print("\nMonthly analysis completed.")
print("=" * 75)
