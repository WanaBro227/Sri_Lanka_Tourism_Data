
import pandas as pd

df = pd.read_csv(
    "data/processed/tourism_arrivals_cleaned.csv"
)

ambiguous_names = [
    "KOSOVAR",
    "KOSOVO",
    "CONGO",
    "CONGO, DEMOCRATIC REPUBLIC OF THE",
    "CONGO, REPUBLIC OF THE"
]

print("=" * 85)
print("AMBIGUOUS COUNTRY-NAME INVESTIGATION")
print("=" * 85)

for name in ambiguous_names:

    records = df[df["country"].str.strip() == name].copy()

    print(f"\n{'=' * 70}")
    print(f"COUNTRY LABEL: {name}")
    print(f"{'=' * 70}")

    if records.empty:
        print("No records found.")
        continue

    print(f"Number of monthly records: {len(records)}")
    print(f"Years available: {sorted(records['year'].unique())}")

    print(
        "Total recorded arrivals:",
        records["arrivals"].sum()
    )

    print("\nRecords by year:")

    yearly = (
        records.groupby("year")
        .agg(
            records=("arrivals", "count"),
            total_arrivals=("arrivals", "sum")
        )
        .reset_index()
    )

    print(yearly.to_string(index=False))

print("\nInvestigation completed.")
print("=" * 85)
