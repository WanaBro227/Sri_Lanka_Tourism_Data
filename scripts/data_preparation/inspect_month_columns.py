
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

FILES = {
    2018: ("tourism_2018.xlsx", "Sheet1", 3),
    2020: ("tourism_2020.xlsx", " Tourist Arrivals ", 3),
    2021: ("tourism_2021.xlsx", "Sheet1", 2),
}

for year, (filename, sheet, header) in FILES.items():

    print("\n" + "=" * 70)
    print(f"YEAR: {year}")
    print("=" * 70)

    df = pd.read_excel(
        DATA_DIR / filename,
        sheet_name=sheet,
        header=header
    )

    print("Original column names:")

    for column in df.columns:
        print(repr(column))