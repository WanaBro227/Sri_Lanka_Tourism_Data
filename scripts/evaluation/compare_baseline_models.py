
import pandas as pd

seasonal = pd.read_csv(
    "reports/seasonal_naive_country_metrics.csv"
)

naive = pd.read_csv(
    "reports/naive_country_metrics.csv"
)

metrics = [
    "MAE",
    "RMSE",
    "MAPE_percentage",
    "sMAPE_percentage"
]

# Add model names
seasonal["model"] = "Seasonal Naive"
naive["model"] = "Naive"

# Combine results
combined = pd.concat(
    [seasonal, naive],
    ignore_index=True
)

# Create overall comparison
overall = (
    combined.groupby("model")[metrics]
    .mean()
    .reset_index()
)

# Save reports
combined.to_csv(
    "reports/baseline_country_comparison.csv",
    index=False
)

overall.to_csv(
    "reports/baseline_overall_comparison.csv",
    index=False
)

print("=" * 100)
print("BASELINE MODEL COMPARISON")
print("=" * 100)

print("\n1. OVERALL BASELINE COMPARISON")
print(overall.round(2).to_string(index=False))

print("\n2. BEST MODEL BY EVALUATION METRIC")

for metric in metrics:

    best_model = overall.loc[
        overall[metric].idxmin()
    ]

    print(
        f"{metric}: {best_model['model']} "
        f"({best_model[metric]:.2f})"
    )

print("\nGenerated files:")
print("reports/baseline_country_comparison.csv")
print("reports/baseline_overall_comparison.csv")

print("\nBaseline comparison completed.")
print("=" * 100)
