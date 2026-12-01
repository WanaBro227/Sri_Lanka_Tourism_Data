
import pandas as pd

# Load original cleaned and aggregated datasets
original = pd.read_csv(
    "data/processed/tourism_arrivals_cleaned.csv"
)

aggregated = pd.read_csv(
    "data/processed/tourism_arrivals_country_month.csv"
)

# Calculate annual totals
original_totals = (
    original.groupby("year")["arrivals"]
    .sum()
    .rename("original_total")
)

aggregated_totals = (
    aggregated.groupby("year")["arrivals"]
    .sum()
    .rename("aggregated_total")
)

# Compare annual totals
comparison = pd.concat(
    [original_totals, aggregated_totals],
    axis=1
)

comparison["difference"] = (
    comparison["aggregated_total"]
    - comparison["original_total"]
)

comparison["status"] = comparison["difference"].apply(
    lambda x: "PASS" if x == 0 else "FAIL"
)

print("=" * 85)
print("AGGREGATED DATA VALIDATION")
print("=" * 85)

print("\n1. ANNUAL ARRIVAL TOTAL COMPARISON")
print(comparison.to_string())

print("\n2. VALIDATION SUMMARY")

print(
    "\nAll annual totals match:",
    (comparison["status"] == "PASS").all()
)

print(
    "Original records:",
    len(original)
)

print(
    "Aggregated records:",
    len(aggregated)
)

print(
    "Duplicate country-month records:",
    aggregated.duplicated(
        ["standardized_country", "year", "month"]
    ).sum()
)

print(
    "Missing arrival values:",
    aggregated["arrivals"].isna().sum()
)

print("\n3. FINAL RESULT")

if (comparison["status"] == "PASS").all():
    print("PASS: All annual totals are preserved.")
else:
    print("FAIL: Some annual totals have changed.")

print("=" * 85)
