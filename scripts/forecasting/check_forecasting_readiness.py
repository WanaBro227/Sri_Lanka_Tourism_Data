
import pandas as pd

df = pd.read_csv(
    "data/processed/tourism_arrivals_country_month.csv"
)

top_countries = [
    "INDIA",
    "UNITED KINGDOM",
    "RUSSIAN FEDERATION",
    "CHINA",
    "GERMANY",
    "AUSTRALIA",
    "FRANCE",
    "UNITED STATES",
    "MALDIVES",
    "CANADA"
]

df = df[
    df["standardized_country"].isin(top_countries)
].copy()

df["date"] = pd.to_datetime(df["date"])

expected_dates = pd.date_range(
    start="2018-01-01",
    end="2026-10-01",
    freq="MS"
)

print("=" * 100)
print("FORECASTING DATASET READINESS CHECK")
print("=" * 100)

results = []

for country in top_countries:

    country_df = (
        df[df["standardized_country"] == country]
        .sort_values("date")
    )

    actual_dates = pd.DatetimeIndex(country_df["date"])

    missing_dates = expected_dates.difference(actual_dates)

    duplicate_dates = actual_dates[
        actual_dates.duplicated()
    ]

    missing_arrivals = country_df["arrivals"].isna().sum()

    negative_arrivals = (
        country_df["arrivals"] < 0
    ).sum()

    results.append({
        "country": country,
        "records": len(country_df),
        "missing_months": len(missing_dates),
        "duplicate_dates": len(duplicate_dates),
        "missing_arrivals": missing_arrivals,
        "negative_arrivals": negative_arrivals,
        "first_date": actual_dates.min(),
        "last_date": actual_dates.max()
    })

results_df = pd.DataFrame(results)

print("\n1. COUNTRY-LEVEL DATA QUALITY")
print(results_df.to_string(index=False))

print("\n2. OVERALL CHECKS")

print("Expected monthly observations:", len(expected_dates))
print("Total country records:", len(df))

print(
    "Duplicate country-month records:",
    df.duplicated(
        subset=["standardized_country", "year", "month"]
    ).sum()
)

print(
    "Missing arrival values:",
    df["arrivals"].isna().sum()
)

print(
    "Negative arrival values:",
    (df["arrivals"] < 0).sum()
)

print("\n3. FORECASTING READINESS")

if (
    (results_df["records"] == len(expected_dates)).all()
    and (results_df["missing_months"] == 0).all()
    and (results_df["duplicate_dates"] == 0).all()
    and (results_df["missing_arrivals"] == 0).all()
    and (results_df["negative_arrivals"] == 0).all()
):
    print("PASS: All top 10 country time series are ready for forecasting.")
else:
    print("WARNING: Some data quality issues require investigation.")

results_df.to_csv(
    "reports/forecasting_readiness.csv",
    index=False
)

print("\nGenerated:")
print("reports/forecasting_readiness.csv")

print("=" * 100)
