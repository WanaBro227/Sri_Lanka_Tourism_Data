
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

for file in sorted(DATA_DIR.glob("*.xlsx")):

    print("\n" + "=" * 80)
    print(f"FILE: {file.name}")
    print("=" * 80)

    workbook = pd.ExcelFile(file)

    for sheet in workbook.sheet_names:

        df = pd.read_excel(
            file,
            sheet_name=sheet,
            header=None,
            nrows=15
        )

        print(f"\nWORKSHEET: {sheet}")

        for index, row in df.iterrows():

            values = [
                str(value).strip().lower()
                for value in row.tolist()
                if pd.notna(value)
            ]

            row_text = " ".join(values)

            # Find rows that appear to contain table headings
            if "country" in row_text and (
                "jan" in row_text or "january" in row_text
            ):
                print(f"\nPossible header row: Excel row {index + 1}")
                print(row.tolist())

                print("\nFollowing records:")

                print(
                    df.iloc[index + 1:index + 5]
                    .to_string(index=False, header=False)
                )

print("\nHEADER INSPECTION COMPLETED")
