
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(
    "data/processed/top_10_country_seasonality.csv",
    index_col=0
)

plt.figure(figsize=(15, 8))

sns.heatmap(
    df,
    annot=True,
    fmt=".0f",
    cmap="YlGnBu",
    linewidths=0.5,
    cbar_kws={
        "label": "Average Monthly Tourist Arrivals"
    }
)

plt.title(
    "Pre-COVID Monthly Seasonality by Tourist Origin Market (2018–2019)",
    fontsize=15,
    fontweight="bold",
    pad=20
)

plt.xlabel("Month", fontsize=12)
plt.ylabel("Country of Origin", fontsize=12)

plt.xticks(rotation=0)
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    "reports/figures/top_10_country_seasonality_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Generated:")
print("reports/figures/top_10_country_seasonality_heatmap.png")
