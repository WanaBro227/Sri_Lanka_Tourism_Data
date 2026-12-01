
import pandas as pd

df = pd.read_csv(
    "data/processed/tourism_arrivals_cleaned.csv"
)

# Expected annual totals from the original Excel workbooks
expected_totals = {
    2018: 2333796,
    2019: 1913702,
    2020: 507704,
    2021: 194495,
    2022: 719978,
    2023: 1487303,
    2024: 2053465,
    2025: 2362521,
    2026: 1862304
}

# Calculate annual totals from cleaned data
actual_totals = (
    df.groupby("year")["arrivals"]
    .sum(min_count=1)
)

print("=" * 85)
print("ANNUAL ARRIVAL TOTAL VALIDATION")
print("=" * 85)

results = []

for year, expected in expected_totals.items():

    actual = actual_totals.get(year, 0)

    difference = actual - expected

    status = "PASS" if difference == 0 else "CHECK"

    results.append({
        "Year": year,
        "Original Total": expected,
        "Cleaned Total": actual,
        "Difference": difference,
        "Status": status
    })

result_df = pd.DataFrame(results)

print(result_df.to_string(index=False))

print("\n" + "=" * 85)
print(
    "Years passed:",
    (result_df["Status"] == "PASS").sum()
)
print(
    "Years requiring investigation:",
    (result_df["Status"] == "CHECK").sum()
)
print("=" * 85)
