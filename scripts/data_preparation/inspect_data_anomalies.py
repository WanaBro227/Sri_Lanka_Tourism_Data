
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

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

    df = pd.read_excel(
        DATA_DIR / filename,
        sheet_name=sheet,
        header=header_row
    )

    country_col = next(
        col for col in df.columns
        if "country" in str(col).lower()
    )

    countries = df[country_col].astype("string").str.strip()

    print("\n" + "=" * 80)
    print(f"YEAR: {year}")
    print("=" * 80)

    # Find repeated country names
    duplicate_mask = (
        countries.notna()
        & countries.duplicated(keep=False)
    )

    print("\nDUPLICATE COUNTRY RECORDS:")

    if duplicate_mask.any():
        print(
            df.loc[duplicate_mask].to_string(index=True)
        )
    else:
        print("No duplicate country records.")

    # Find unusual rows
    unusual_mask = (
        countries.isna()
        | countries.str.upper().isin(
            ["TOTAL", "COUNTRY", "A", "B", "C"]
        )
    )

    print("\nBLANK, HEADER, OR SUMMARY ROWS:")

    if unusual_mask.any():
        print(
            df.loc[unusual_mask].to_string(index=True)
        )
    else:
        print("No unusual rows detected.")

print("\nANOMALY INSPECTION COMPLETED")
