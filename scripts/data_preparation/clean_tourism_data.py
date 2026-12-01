
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

DATA_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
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

MONTHS = {
    "jan": 1, "feb": 2, "mar": 3,
    "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9,
    "oct": 10, "nov": 11, "dec": 12
}

# Split country names found in the 2020 workbook
SPLIT_COUNTRIES_2020 = {
    "CENTRAL AFRICAN": "REPUBLIC",
    "DOMINICAN": "REPUBLIC",
    "EQUATORIAL": "GUINEA"
}

SAINT_VINCENT_2020 = "SAINT VINCENT THE GRENADI"
SAINT_VINCENT_CANONICAL = "SAINT VINCENT AND THE GRENADINES"


# --------------------------------------------------
# 2. HELPER FUNCTIONS
# --------------------------------------------------

def normalize_country(value):

    if pd.isna(value):
        return None

    country = str(value).strip().upper()

    country = " ".join(country.split())

    return country if country else None


def convert_to_number(value):

    if pd.isna(value):
        return np.nan

    if isinstance(value, str):
        value = value.replace(",", "").strip()

    return pd.to_numeric(value, errors="coerce")


def add_values(values):

    return pd.Series(
        values,
        dtype="float64"
    ).sum(min_count=1)


# --------------------------------------------------
# 3. PROCESS EACH YEAR
# --------------------------------------------------

all_records = []

for year, (filename, sheet, header_row) in FILES.items():

    print("\n" + "=" * 70)
    print(f"PROCESSING YEAR: {year}")
    print("=" * 70)

    file_path = DATA_DIR / filename

    raw_df = pd.read_excel(
        file_path,
        sheet_name=sheet,
        header=header_row
    )

    # Clean column names
    raw_df.columns = [
        str(col).strip()
        for col in raw_df.columns
    ]

    # Identify country column
    country_col = next(
        (
            col for col in raw_df.columns
            if col.strip().lower() == "country"
        ),
        None
    )

    if country_col is None:
        raise ValueError(
            f"Country column not found in {filename}"
        )

    # Identify available month columns
    month_columns = []

    for col in raw_df.columns:

        month_key = str(col).strip().lower()[:3]

        if month_key in MONTHS:

            month_number = MONTHS[month_key]

            month_columns.append(
                (col, month_number)
            )

    month_columns.sort(key=lambda item: item[1])

    if not month_columns:
        raise ValueError(
            f"No month columns found in {filename}"
        )

    print(f"Month columns found: {len(month_columns)}")

    year_records = []

    # --------------------------------------------------
    # 4. READ COUNTRY RECORDS
    # --------------------------------------------------

    i = 0

    while i < len(raw_df):

        row = raw_df.iloc[i]

        country = normalize_country(row[country_col])

        monthly_values = {
            month_number: convert_to_number(row[col])
            for col, month_number in month_columns
        }

        # Skip blank country rows
        if country is None:
            i += 1
            continue

        # Skip repeated headers and summary rows
        if country in {"COUNTRY", "TOTAL"}:
            i += 1
            continue

        # Skip alphabetical separator rows in 2021
        if (
            year == 2021
            and len(country) == 1
            and country.isalpha()
            and all(pd.isna(v) for v in monthly_values.values())
        ):
            i += 1
            continue

        # --------------------------------------------------
        # 5. RECONSTRUCT SPLIT COUNTRY NAMES IN 2020
        # --------------------------------------------------

        if year == 2020 and country in SPLIT_COUNTRIES_2020:

            expected_next_part = SPLIT_COUNTRIES_2020[country]

            if i + 1 < len(raw_df):

                next_row = raw_df.iloc[i + 1]

                next_country = normalize_country(
                    next_row[country_col]
                )

                if next_country == expected_next_part:

                    next_monthly_values = {
                        month_number: convert_to_number(
                            next_row[col]
                        )
                        for col, month_number in month_columns
                    }

                    # Combine monthly values from both rows
                    monthly_values = {
                        month_number: add_values([
                            monthly_values[month_number],
                            next_monthly_values[month_number]
                        ])
                        for _, month_number in month_columns
                    }

                    country = (
                        country + " " + expected_next_part
                    )

                    # Skip the continuation row
                    i += 1

        # Standardize the truncated Saint Vincent name
        if year == 2020 and country == SAINT_VINCENT_2020:

            country = SAINT_VINCENT_CANONICAL

        year_records.append({
            "year": year,
            "country": country,
            "monthly_values": monthly_values
        })

        i += 1

    # --------------------------------------------------
    # 6. COMBINE SAINT VINCENT RECORDS IN 2020
    # --------------------------------------------------

    if year == 2020:

        saint_records = [
            record for record in year_records
            if record["country"] == SAINT_VINCENT_CANONICAL
        ]

        if len(saint_records) > 1:

            combined_monthly_values = {}

            for month_number in saint_records[0]["monthly_values"]:

                combined_monthly_values[month_number] = add_values([
                    record["monthly_values"][month_number]
                    for record in saint_records
                ])

            year_records = [
                record for record in year_records
                if record["country"] != SAINT_VINCENT_CANONICAL
            ]

            year_records.append({
                "year": 2020,
                "country": SAINT_VINCENT_CANONICAL,
                "monthly_values": combined_monthly_values
            })

            print(
                "Combined Saint Vincent records:",
                len(saint_records)
            )

    # --------------------------------------------------
    # 7. CONVERT TO LONG FORMAT
    # --------------------------------------------------

    for record in year_records:

        for month_number, arrivals in record["monthly_values"].items():

            date = pd.Timestamp(
                year=year,
                month=month_number,
                day=1
            )

            all_records.append({
                "date": date,
                "year": year,
                "month": month_number,
                "country": record["country"],
                "arrivals": arrivals
            })

    print(f"Country records processed: {len(year_records)}")


# --------------------------------------------------
# 8. CREATE FINAL DATAFRAME
# --------------------------------------------------

cleaned_df = pd.DataFrame(all_records)

cleaned_df = cleaned_df.sort_values(
    by=["date", "country"]
).reset_index(drop=True)


# --------------------------------------------------
# 9. CHECK DUPLICATE COUNTRY-MONTH RECORDS
# --------------------------------------------------

duplicates = cleaned_df[
    cleaned_df.duplicated(
        subset=["year", "month", "country"],
        keep=False
    )
]

print("\n" + "=" * 70)
print("DUPLICATE RECORD CHECK")
print("=" * 70)

if duplicates.empty:

    print("No duplicate country-month records found.")

else:

    print("WARNING: Duplicate records require investigation.")

    print(
        duplicates.to_string(index=False)
    )


# --------------------------------------------------
# 10. GENERATE CLEANING SUMMARY
# --------------------------------------------------

summary = (
    cleaned_df.groupby("year")
    .agg(
        unique_countries=("country", "nunique"),
        records=("country", "size"),
        months_available=("month", "nunique"),
        missing_values=("arrivals", lambda x: x.isna().sum()),
        total_arrivals=("arrivals", "sum")
    )
    .reset_index()
)

print("\n" + "=" * 70)
print("CLEANING SUMMARY")
print("=" * 70)

print(summary.to_string(index=False))


# --------------------------------------------------
# 11. SAVE OUTPUT FILES
# --------------------------------------------------

cleaned_file = OUTPUT_DIR / "tourism_arrivals_cleaned.csv"

summary_file = OUTPUT_DIR / "cleaning_summary.csv"

cleaned_df.to_csv(
    cleaned_file,
    index=False
)

summary.to_csv(
    summary_file,
    index=False
)

print("\n" + "=" * 70)
print("DATA CLEANING COMPLETED")
print("=" * 70)

print(f"Cleaned dataset: {cleaned_file}")
print(f"Cleaning summary: {summary_file}")

print(f"Total records: {len(cleaned_df)}")
print(f"Total countries: {cleaned_df['country'].nunique()}")
print(f"Missing arrival values: {cleaned_df['arrivals'].isna().sum()}")
