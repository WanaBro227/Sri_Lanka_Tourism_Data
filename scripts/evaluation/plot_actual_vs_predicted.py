
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load prediction comparison data
df = pd.read_csv(
    "data/processed/all_model_predictions_comparison.csv"
)

df["date"] = pd.to_datetime(df["date"])

# Create output directory
os.makedirs(
    "reports/figures/actual_vs_predicted",
    exist_ok=True
)

countries = sorted(df["country"].unique())

for country in countries:

    country_df = (
        df[df["country"] == country]
        .sort_values("date")
    )

    plt.figure(figsize=(12, 6))

    plt.plot(
        country_df["date"],
        country_df["actual_arrivals"],
        marker="o",
        label="Actual Arrivals"
    )

    plt.plot(
        country_df["date"],
        country_df["naive_prediction"],
        marker="s",
        linestyle="--",
        label="Naive"
    )

    plt.plot(
        country_df["date"],
        country_df["seasonal_naive_prediction"],
        marker="^",
        linestyle="--",
        label="Seasonal Naive"
    )

    plt.plot(
        country_df["date"],
        country_df["predicted_arrivals"],
        marker="d",
        linestyle="--",
        label="SARIMA"
    )

    plt.title(
        f"Actual vs Predicted Tourist Arrivals - {country}"
    )

    plt.xlabel("Month")
    plt.ylabel("Tourist Arrivals")

    plt.xticks(rotation=45)

    plt.legend()
    plt.grid(
        linestyle="--",
        alpha=0.4
    )

    plt.tight_layout()

    filename = (
        country.replace(" ", "_").lower()
        + "_actual_vs_predicted.png"
    )

    plt.savefig(
        os.path.join(
            "reports/figures/actual_vs_predicted",
            filename
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

print("Generated actual vs predicted charts for:")
for country in countries:
    print("-", country)

print("\nOutput directory:")
print("reports/figures/actual_vs_predicted/")
