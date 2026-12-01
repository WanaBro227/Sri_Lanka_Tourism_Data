
import pandas as pd

df = pd.read_csv(
    "data/processed/monthly_total_arrivals.csv",
    parse_dates=["date"]
)

print("=" * 75)
print("MONTHLY TOURISM TREND ANALYSIS")
print("=" * 75)

# 1. Highest and lowest monthly arrivals
highest = df.loc[df["arrivals"].idxmax()]
lowest = df.loc[df["arrivals"].idxmin()]

print("\n1. Highest monthly arrivals:")
print(f"Date: {highest['date'].strftime('%B %Y')}")
print(f"Arrivals: {highest['arrivals']:,.0f}")

print("\n2. Lowest monthly arrivals:")
print(f"Date: {lowest['date'].strftime('%B %Y')}")
print(f"Arrivals: {lowest['arrivals']:,.0f}")

# 2. Average monthly arrivals by year
yearly_average = (
    df.groupby("year")["arrivals"]
    .mean()
)

print("\n3. Average monthly arrivals by year:")
print(yearly_average.round(2).to_string())

# 3. Monthly averages across years
monthly_average = (
    df.groupby("month")["arrivals"]
    .mean()
)

month_names = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

monthly_average.index = month_names

print("\n4. Average arrivals by calendar month:")
print(monthly_average.round(2).to_string())

# 4. COVID-19 period comparison
periods = {
    "Pre-COVID (2018–2019)": [2018, 2019],
    "COVID period (2020–2021)": [2020, 2021],
    "Recovery (2022–2025)": [2022, 2023, 2024, 2025]
}

print("\n5. Tourism period comparison:")

for period, years in periods.items():
    average = df[df["year"].isin(years)]["arrivals"].mean()
    print(f"{period}: {average:,.2f} average monthly arrivals")

# 5. Save monthly averages
monthly_average.rename("average_arrivals").to_csv(
    "data/processed/monthly_seasonal_averages.csv"
)

print("\n" + "=" * 75)
print("ANALYSIS COMPLETED")
print("=" * 75)
