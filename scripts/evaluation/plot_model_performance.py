
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load country-level metrics
df = pd.read_csv(
    "reports/all_country_model_metrics.csv"
)

# Prepare data
countries = df["country"].unique()

models = [
    "Naive",
    "Seasonal Naive",
    "SARIMA"
]

mae_column = "MAE"

# Pivot model metrics
pivot = df.pivot(
    index="country",
    columns="model",
    values=mae_column
)

pivot = pivot[models]

# Plot
fig, ax = plt.subplots(figsize=(14, 7))

x = np.arange(len(pivot.index))
width = 0.25

for i, model in enumerate(models):
    ax.bar(
        x + (i - 1) * width,
        pivot[model],
        width,
        label=model
    )

ax.set_title(
    "Forecasting Model Comparison Across Top 10 Origin Markets",
    fontsize=15
)

ax.set_xlabel("Country")
ax.set_ylabel("Mean Absolute Error (MAE)")

ax.set_xticks(x)
ax.set_xticklabels(
    pivot.index,
    rotation=35,
    ha="right"
)

ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

plt.savefig(
    "reports/figures/all_country_model_mae_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Generated:")
print(
    "reports/figures/all_country_model_mae_comparison.png"
)
