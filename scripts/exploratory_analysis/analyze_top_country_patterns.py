
import pandas as pd
import matplotlib.pyplot as plt

# Load aggregated dataset
df = pd.read_csv(
    "data/processed/tourism_arrivals_country_month.csv",
    parse_dates=["date"]
)

# Select top 10 origins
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

# Filter records
top_df = df[
    df["standardized_country"].isin(top_countries)
].copy()

# Generate country-level statistics
summary = (
    top_df.groupby("standardized_country")
    .agg(
        monthly_observations=("arrivals", "count"),
        average_monthly_arrivals=("arrivals", "mean"),
        median_monthly_arrivals=("arrivals", "median"),
        minimum_arrivals=("arrivals", "min"),
        maximum_arrivals=("arrivals", "max"),
        standard_deviation=("arrivals", "std"),
        zero_arrival_months=(
            "arrivals",
            lambda x: (x == 0).sum()
        )
    )
    .reset_index()
)

summary = summary.sort_values(
    "average_monthly_arrivals",
    ascending=False
)

# Save statistics
summary.to_csv(
    "data/processed/top_10_country_patterns.csv",
    index=False
)

print("=" * 100)
print("TOP 10 TOURIST ORIGIN MONTHLY PATTERN ANALYSIS")
print("=" * 100)

print("\n1. COUNTRY-LEVEL STATISTICS")
print(summary.to_string(index=False))

print("\n2. MONTHLY DATA COVERAGE")
print(
    top_df.groupby("standardized_country")
    .size()
    .to_string()
)

# Create monthly trend charts
fig, axes = plt.subplots(
    5, 2,
    figsize=(18, 20),
    sharex=True
)

for ax, country in zip(axes.flatten(), top_countries):

    country_data = top_df[
        top_df["standardized_country"] == country
    ].sort_values("date")

    ax.plot(
        country_data["date"],
        country_data["arrivals"],
        linewidth=1.5
    )

    ax.set_title(country)
    ax.set_ylabel("Arrivals")
    ax.grid(True, alpha=0.3)

fig.suptitle(
    "Monthly Tourist Arrivals from Top 10 Origin Markets (2018–2026)",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "reports/figures/top_10_country_monthly_trends.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nGenerated files:")
print("data/processed/top_10_country_patterns.csv")
print("reports/figures/top_10_country_monthly_trends.png")

print("\nAnalysis completed.")
print("=" * 100)
