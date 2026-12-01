
import pandas as pd
from pathlib import Path

file_path = Path("data/raw/tourism_2020.xlsx")

df = pd.read_excel(
    file_path,
    sheet_name=" Tourist Arrivals ",
    header=3
)

country_col = "Country"

# Display country names containing the repeated words
search_terms = ["REPUBLIC", "GUINEA", "SAINT VINCENT"]

for term in search_terms:

    print("\n" + "=" * 80)
    print(f"SEARCH TERM: {term}")
    print("=" * 80)

    mask = (
        df[country_col]
        .astype("string")
        .str.contains(term, case=False, na=False)
    )

    print(df.loc[mask].to_string(index=False))

# Display the original country records around the anomalies
print("\n" + "=" * 80)
print("COUNTRY RECORDS AROUND THE ANOMALIES")
print("=" * 80)

for start, end in [(27, 35), (47, 58), (138, 150)]:

    print(f"\nRows {start} to {end}")

    print(
        df.iloc[start:end].to_string(index=True)
    )
