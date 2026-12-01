
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load seasonality data
df = pd.read_csv(
    "data/processed/period_seasonality.csv"
)

# Month names
month_names = {
    1: "Jan", 2: "Feb", 3: "Mar",
    4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep",
    10: "Oct", 11: "Nov", 12: "Dec"
}

df["Month_Name"] = df["month"].map(month_names)

# Plot configuration
sns.set_theme(style="whitegrid")

plt.figure(figsize=(14, 7))

sns.lineplot(
    data=df,
    x="Month_Name",
    y="Average_Arrivals",
    hue="Period",
    marker="o",
    linewidth=2.5
)

plt.title(
    "Monthly Tourist Arrivals: Pre-COVID, COVID and Recovery",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Month", fontsize=12)
plt.ylabel("Average Tourist Arrivals", fontsize=12)

plt.xticks(
    list(month_names.values()),
    rotation=0
)

plt.legend(
    title="Tourism Period",
    loc="upper right"
)

plt.tight_layout()

# Save figure
plt.savefig(
    "reports/figures/period_seasonality_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Generated:")
print("reports/figures/period_seasonality_comparison.png")