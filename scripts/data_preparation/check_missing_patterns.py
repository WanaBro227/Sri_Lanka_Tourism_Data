
import pandas as pd

df = pd.read_csv(
    "data/processed/tourism_arrivals_cleaned.csv"
)

print("=" * 75)
print("MISSING VALUE SUMMARY")
print("=" * 75)

print("\n1. Missing values by year:")
print(
    df.groupby("year")["arrivals"]
    .apply(lambda x: x.isna().sum())
)

print("\n2. Countries with missing values:")
print(
    df[df["arrivals"].isna()]
    .groupby("country")
    .size()
    .sort_values(ascending=False)
)

print("\n3. Missing values by month:")
print(
    df[df["arrivals"].isna()]
    .groupby("month")
    .size()
    .sort_index()
)

print("\n4. Percentage of missing values:")
print(
    f"{df['arrivals'].isna().mean() * 100:.4f}%"
)

print("\n" + "=" * 75)
