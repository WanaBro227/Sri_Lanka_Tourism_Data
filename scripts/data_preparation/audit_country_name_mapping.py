import pandas as pd

mapping = pd.read_csv(
    "data/processed/country_name_mapping.csv"
)

print("=" * 80)
print("COUNTRY NAME MAPPING AUDIT")
print("=" * 80)

print("\nMapping file columns:")
print(mapping.columns.tolist())

print("\nFirst 20 mapping records:")
print(mapping.head(20).to_string(index=False))

print("\nTotal mapping records:", len(mapping))

print("\nMapping file summary:")
print(mapping.info())

print("\nAudit completed.")
print("=" * 80)