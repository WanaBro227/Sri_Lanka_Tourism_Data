
import warnings
import pandas as pd

from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

# Load training dataset
df = pd.read_csv(
    "data/processed/forecasting_train.csv"
)

df["date"] = pd.to_datetime(df["date"])

# Select India
series = (
    df[df["standardized_country"] == "INDIA"]
    .sort_values("date")
    .set_index("date")["arrivals"]
)

# Candidate SARIMA configurations
orders = [
    (1, 1, 1),
    (1, 1, 0),
    (0, 1, 1),
    (2, 1, 1),
    (1, 0, 1),
    (2, 1, 0)
]

seasonal_orders = [
    (1, 1, 1, 12),
    (1, 1, 0, 12),
    (0, 1, 1, 12),
    (0, 1, 0, 12)
]

results = []

print("=" * 100)
print("SARIMA PARAMETER SELECTION - INDIA")
print("=" * 100)

for order in orders:

    for seasonal_order in seasonal_orders:

        try:

            model = SARIMAX(
                series,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False
            )

            fitted = model.fit(disp=False)

            results.append({
                "order": str(order),
                "seasonal_order": str(seasonal_order),
                "AIC": fitted.aic,
                "BIC": fitted.bic,
                "converged": fitted.mle_retvals.get(
                    "converged", False
                )
            })

            print(
                f"Completed: {order} x {seasonal_order} "
                f"| AIC: {fitted.aic:.2f}"
            )

        except Exception as error:

            print(
                f"Failed: {order} x {seasonal_order} "
                f"| {error}"
            )

# Sort by AIC
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "AIC"
).reset_index(drop=True)

results_df.to_csv(
    "reports/india_sarima_parameter_comparison.csv",
    index=False
)

print("\n" + "=" * 100)
print("SARIMA CONFIGURATION RANKING")
print("=" * 100)

print(results_df.round(2).to_string(index=False))

if not results_df.empty:
    print("\nBEST CONFIGURATION BY AIC")
    print(results_df.iloc[0].to_string())

print("\nGenerated:")
print("reports/india_sarima_parameter_comparison.csv")

print("\nParameter selection completed.")
print("=" * 100)
