
import pandas as pd

df = pd.read_csv(
    "data/processed/tourism_arrivals_cleaned.csv"
)

print("=" * 75)
print("CLEANED DATASET VALIDATION")
print("=" * 75)

# 1. Dataset dimensions
print("\n1. Dataset dimensions:")
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")

# 2. Duplicate country-month records
duplicates = df[
    df.duplicated(
        subset=["year", "month", "country"],
        keep=False
    )
]

print("\n2. Duplicate country-month records:")
print(f"Count: {len(duplicates)}")

if not duplicates.empty:
    print(duplicates.to_string(index=False))

# 3. Negative arrival values
negative = df[df["arrivals"] < 0]

print("\n3. Negative arrival values:")
print(f"Count: {len(negative)}")

# 4. Invalid year values
print("\n4. Years included:")
print(sorted(df["year"].dropna().unique()))

# 5. Invalid month values
print("\n5. Month range:")
print(
    f"Minimum: {df['month'].min()}, "
    f"Maximum: {df['month'].max()}"
)

invalid_months = df[
    ~df["month"].between(1, 12)
]

print(f"Invalid month records: {len(invalid_months)}")

# 6. Negative or non-integer arrival values
valid_arrivals = df["arrivals"].dropna()

non_integer = valid_arrivals[
    valid_arrivals % 1 != 0
]

print("\n6. Non-integer arrival values:")
print(f"Count: {len(non_integer)}")

# 7. Records per year
print("\n7. Records per year:")
print(df.groupby("year").size())

print("\n" + "=" * 75)
print("VALIDATION COMPLETED")
print("=" * 75)
