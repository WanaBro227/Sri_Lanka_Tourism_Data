
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

# Main candidate sheet and Excel header row for each year
files = {
    2018: ("tourism_2018.xlsx", "Sheet1", 3),
    2019: ("tourism_2019.xlsx", "Jan ~ Dec", 2),
    2020: ("tourism_2020.xlsx", " Tourist Arrivals ", 3),
    2021: ("tourism_2021.xlsx", "Sheet1", 2),
    2022: ("tourism_2022.xlsx", "Jan ~ Dec", 2),
    2023: ("tourism_2023.xlsx", "Sheet1", 2),
    2024: ("tourism_2024.xlsx", "Sheet1", 1),
    2025: ("tourism_2025.xlsx", "All Country", 2),
    2026: ("tourism_2026.xlsx", "All Country", 2),
}

for year, (filename, sheet, header_row) in files.items():

    path = DATA_DIR / filename

    df = pd.read_excel(
        path,
        sheet_name=sheet,
        header=header_row
    )

    # Find the country column
    country_col = next(
        (col for col in df.columns
         if "country" in str(col).lower()),
        None
    )

    print("\n" + "=" * 80)
    print(f"YEAR: {year}")
    print(f"FILE: {filename}")
    print(f"SHEET: {sheet}")
    print("=" * 80)

    print("\nColumns:")
    print(df.columns.tolist())

    if country_col is not None:

        countries = df[country_col].dropna().astype(str).str.strip()

        print("\nTotal rows:", len(df))
        print("Non-empty country entries:", len(countries))
        print("Unique country names:", countries.nunique())

        duplicates = countries[
            countries.duplicated(keep=False)
        ].unique()

        print("Duplicate country names:", list(duplicates))

    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))

    print("\nLast 8 rows:")
    print(df.tail(8).to_string(index=False))

print("\nDATA STRUCTURE AUDIT COMPLETED")
