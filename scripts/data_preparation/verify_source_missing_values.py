
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

FILES = {
    2018: ("tourism_2018.xlsx", "Sheet1", 3),
    2019: ("tourism_2019.xlsx", "Jan ~ Dec", 2),
    2020: ("tourism_2020.xlsx", " Tourist Arrivals ", 3),
    2021: ("tourism_2021.xlsx", "Sheet1", 2),
    2022: ("tourism_2022.xlsx", "Jan ~ Dec", 2),
    2023: ("tourism_2023.xlsx", "Sheet1", 2),
}

MONTHS = {
    1: "jan", 2: "feb", 3: "mar",
    4: "apr", 5: "may", 6: "jun",
    7: "jul", 8: "aug", 9: "sep",
    10: "oct", 11: "nov", 12: "dec"
}

cleaned = pd.read_csv(
    "data/processed/tourism_arrivals_cleaned.csv"
)

missing = cleaned[cleaned["arrivals"].isna()]

print("=" * 85)
print("VERIFY MISSING VALUES AGAINST ORIGINAL EXCEL FILES")
print("=" * 85)

verified_count = 0

for year, (filename, sheet, header) in FILES.items():

    year_missing = missing[missing["year"] == year]

    if year_missing.empty:
        continue

    df = pd.read_excel(
        DATA_DIR / filename,
        sheet_name=sheet,
        header=header
    )

    df.columns = [str(col).strip() for col in df.columns]

    country_col = next(
        col for col in df.columns
        if col.lower() == "country"
    )

    # Identify month columns using their first three letters.
    month_columns = {
        col.strip().lower()[:3]: col
        for col in df.columns
        if col.strip().lower()[:3] in MONTHS.values()
    }

    print(f"\nYEAR: {year}")
    print("-" * 85)

    for _, record in year_missing.iterrows():

        country = str(record["country"]).strip()
        month = int(record["month"])
        month_key = MONTHS[month]

        matching = df[
            df[country_col]
            .astype(str)
            .str.strip()
            .str.upper()
            == country.upper()
        ]

        print(f"{country} | Month: {month_key.upper()}")

        if matching.empty:
            print("  Source row not found.")
            continue

        if month_key not in month_columns:
            print("  Month column not found.")
            continue

        month_column = month_columns[month_key]

        for index, source_row in matching.iterrows():

            original_value = source_row[month_column]

            print(
                f"  Source index: {index} | "
                f"Original value: {repr(original_value)}"
            )

            if pd.isna(original_value):
                verified_count += 1

print("\n" + "=" * 85)
print(f"Confirmed source missing values: {verified_count}")
print(f"Missing records in cleaned dataset: {len(missing)}")
print("=" * 85)
