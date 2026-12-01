
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load monthly aggregated data
df = pd.read_csv(
    "data/processed/monthly_total_arrivals.csv",
    parse_dates=["date"]
)

# Create output directory
output_dir = Path("reports/figures")
output_dir.mkdir(parents=True, exist_ok=True)

# Create monthly arrivals time-series chart
plt.figure(figsize=(15, 6))

plt.plot(
    df["date"],
    df["arrivals"],
    marker="o",
    markersize=3,
    linewidth=1.5
)

plt.title(
    "Monthly Tourist Arrivals to Sri Lanka (2018–2026)",
    fontsize=15
)

plt.xlabel("Year", fontsize=12)
plt.ylabel("Number of Tourist Arrivals", fontsize=12)

plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)

plt.tight_layout()

# Save chart
plt.savefig(
    output_dir / "monthly_tourist_arrivals.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Chart saved:")
print("reports/figures/monthly_tourist_arrivals.png")
