
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "reports/india_forecast_comparison.csv"
)

df["date"] = pd.to_datetime(df["date"])

plt.figure(figsize=(14, 7))

plt.plot(
    df["date"],
    df["actual_arrivals"],
    marker="o",
    linewidth=2.5,
    label="Actual Arrivals"
)

plt.plot(
    df["date"],
    df["sarima_prediction"],
    marker="s",
    linestyle="--",
    linewidth=2,
    label="SARIMA Forecast"
)

plt.plot(
    df["date"],
    df["seasonal_naive_prediction"],
    marker="^",
    linestyle=":",
    linewidth=2,
    label="Seasonal Naive Forecast"
)

plt.title(
    "India: Actual vs Forecasted Tourist Arrivals",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Month")
plt.ylabel("Tourist Arrivals")

plt.xticks(
    df["date"],
    df["date"].dt.strftime("%b %Y"),
    rotation=45
)

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/figures/india_forecast_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Generated:")
print("reports/figures/india_forecast_comparison.png")
