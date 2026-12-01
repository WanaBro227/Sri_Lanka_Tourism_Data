import pandas as pd
from pathlib import Path

# Project data directory
DATA_DIR = Path("data/raw")

# Find all Excel files
excel_files = sorted(DATA_DIR.glob("*.xlsx"))

print("=" * 70)
print("SRI LANKA TOURISM DATASET INSPECTION")
print("=" * 70)

if not excel_files:
    print("No Excel files found. Please check the data/raw folder.")
else:
    print(f"\nTotal Excel files found: {len(excel_files)}")

    for file in excel_files:
        print("\n" + "=" * 70)
        print(f"FILE: {file.name}")
        print("=" * 70)

        try:
            # Read workbook sheet names
            workbook = pd.ExcelFile(file)

            print("\nAvailable Sheets:")
            for sheet in workbook.sheet_names:
                print(f" - {sheet}")

                # Read each sheet
                df = pd.read_excel(file, sheet_name=sheet)

                print(f"\nSheet: {sheet}")
                print(f"Rows: {df.shape[0]}")
                print(f"Columns: {df.shape[1]}")

                print("\nColumn Names:")
                print(df.columns.tolist())

                print("\nFirst 5 Rows:")
                print(df.head().to_string(index=False))

                print("\nMissing Values:")
                print(df.isnull().sum().to_string())

        except Exception as error:
            print(f"Error reading {file.name}: {error}")

print("\n" + "=" * 70)
print("DATASET INSPECTION COMPLETED")
print("=" * 70)
