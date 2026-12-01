
import pandas as pd
import matplotlib.pyplot as plt

# Load overall comparison results
df = pd.read_csv(
    "reports/overall_model_comparison.csv"
)

metrics = [
    "MAE",
    "RMSE",
    "MAPE_percentage",
    "sMAPE_percentage"
]

titles = [
    "Mean Absolute Error (MAE)",
    "Root Mean Squared Error (RMSE)",
    "Mean Absolute Percentage Error (MAPE)",
    "Symmetric Mean Absolute Percentage Error (sMAPE)"
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10)
)

axes = axes.flatten()

for i, metric in enumerate(metrics):

    ax = axes[i]

    ax.bar(
        df["model"],
        df[metric]
    )

    ax.set_title(titles[i])
    ax.set_ylabel("Error")

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

    for j, value in enumerate(df[metric]):
        ax.text(
            j,
            value,
            f"{value:.2f}",
            ha="center",
            va="bottom"
        )

fig.suptitle(
    "Overall Forecasting Model Performance Comparison",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "reports/figures/overall_model_performance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Generated:")
print("reports/figures/overall_model_performance.png")
