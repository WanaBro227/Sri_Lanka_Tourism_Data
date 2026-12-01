
import pandas as pd
from pathlib import Path

df = pd.read_csv(
    "data/processed/tourism_arrivals_cleaned.csv"
)

output_dir = Path("reports")
output_dir.mkdir(exist_ok=True)

# Overall dataset information
summary = {
    "Total Records": len(df),
    "Total Columns": len(df.columns),
    "Unique Countries": df["country"].nunique(),
    "Years Covered": (
        f"{df['year'].min()} - {df['year'].max()}"
    ),
    "Missing Arrival Values": df["arrivals"].isna().sum(),
    "Missing Percentage": round(
        df["arrivals"].isna().mean() * 100, 4
    ),
    "Duplicate Country-Month Records": df.duplicated(
        subset=["year", "month", "country"]
    ).sum(),
    "Negative Arrival Values": (
        df["arrivals"] < 0
    ).sum(),
}

# Save general quality report
report = pd.DataFrame(
    list(summary.items()),
    columns=["Metric", "Value"]
)

report.to_csv(
    output_dir / "data_quality_report.csv",
    index=False
)

# Save year-wise dataset summary
year_summary = (
    df.groupby("year")
    .agg(
        Country_Count=("country", "nunique"),
        Records=("country", "count"),
        Missing_Values=("arrivals", lambda x: x.isna().sum()),
        Total_Arrivals=("arrivals", "sum"),
        Months_Available=("month", "nunique")
    )
    .reset_index()
)

year_summary.to_csv(
    output_dir / "yearly_data_summary.csv",
    index=False
)

print("=" * 70)
print("DATA QUALITY REPORT GENERATED")
print("=" * 70)

print("\nOverall Quality:")
print(report.to_string(index=False))

print("\nYear-wise Summary:")
print(year_summary.to_string(index=False))

print("\nGenerated files:")
print("reports/data_quality_report.csv")
print("reports/yearly_data_summary.csv")

print("\nReport generation completed.")
