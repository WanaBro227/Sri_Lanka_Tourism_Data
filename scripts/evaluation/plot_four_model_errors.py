
import pandas as pd
import matplotlib.pyplot as plt
import os


# --------------------------------------------------
# 1. LOAD ERROR ANALYSIS RESULTS
# --------------------------------------------------

country_errors = pd.read_csv(
    "reports/four_model_country_error_analysis.csv"
)

monthly_errors = pd.read_csv(
    "reports/four_model_monthly_error_analysis.csv"
)

overall_bias = pd.read_csv(
    "reports/four_model_overall_bias.csv"
)

monthly_errors["date"] = pd.to_datetime(
    monthly_errors["date"]
)

os.makedirs("reports/figures", exist_ok=True)


# --------------------------------------------------
# 2. COUNTRY-LEVEL MAE COMPARISON
# --------------------------------------------------

country_mae = country_errors.pivot(
    index="country",
    columns="model",
    values="MAE"
)

country_mae = country_mae.sort_index()

ax = country_mae.plot(
    kind="bar",
    figsize=(15, 7),
    width=0.8
)

ax.set_title(
    "Country-Level MAE Comparison Across Four Models"
)

ax.set_xlabel("Country of Origin")
ax.set_ylabel("Mean Absolute Error (MAE)")

plt.xticks(rotation=45, ha="right")
plt.legend(title="Forecasting Model")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/figures/four_model_country_mae.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 3. MONTHLY MAE COMPARISON
# --------------------------------------------------

monthly_mae = monthly_errors.pivot(
    index="date",
    columns="model",
    values="MAE"
)

ax = monthly_mae.plot(
    kind="line",
    marker="o",
    figsize=(14, 7)
)

ax.set_title(
    "Monthly Forecasting Error Comparison"
)

ax.set_xlabel("Forecast Month")
ax.set_ylabel("Mean Absolute Error (MAE)")

plt.xticks(rotation=45)
plt.legend(title="Forecasting Model")
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/figures/four_model_monthly_mae.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 4. OVERALL FORECASTING BIAS
# --------------------------------------------------

bias_data = overall_bias.set_index("model")[
    "Mean_Bias"
].sort_values()

ax = bias_data.plot(
    kind="barh",
    figsize=(11, 6)
)

ax.axvline(
    x=0,
    linestyle="--",
    linewidth=1
)

ax.set_title(
    "Overall Forecasting Bias Across Four Models"
)

ax.set_xlabel("Mean Bias (Predicted - Actual)")
ax.set_ylabel("Forecasting Model")

plt.grid(axis="x", alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/figures/four_model_forecasting_bias.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 5. SUMMARY
# --------------------------------------------------

print("=" * 100)
print("FOUR-MODEL FORECASTING ERROR VISUALIZATIONS")
print("=" * 100)

print("\nGenerated figures:")

print(
    "1. reports/figures/four_model_country_mae.png"
)

print(
    "2. reports/figures/four_model_monthly_mae.png"
)

print(
    "3. reports/figures/four_model_forecasting_bias.png"
)

print("\nAll visualizations generated successfully.")

print("=" * 100)
