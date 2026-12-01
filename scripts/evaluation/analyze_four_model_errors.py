
import pandas as pd
import numpy as np
import os


# --------------------------------------------------
# 1. LOAD FINAL PREDICTIONS
# --------------------------------------------------

df = pd.read_csv(
    "data/processed/all_four_models_predictions.csv"
)

df["date"] = pd.to_datetime(df["date"])

df["error"] = (
    df["prediction"] - df["actual_arrivals"]
)

df["absolute_error"] = df["error"].abs()

df["percentage_error"] = (
    df["absolute_error"]
    / df["actual_arrivals"]
) * 100


# --------------------------------------------------
# 2. COUNTRY-LEVEL ERROR ANALYSIS
# --------------------------------------------------

country_errors = (
    df.groupby(["country", "model"])
    .agg(
        MAE=("absolute_error", "mean"),
        RMSE=("error", lambda x: np.sqrt(np.mean(x ** 2))),
        MAPE=("percentage_error", "mean"),
        Mean_Bias=("error", "mean"),
        Overpredictions=("error", lambda x: (x > 0).sum()),
        Underpredictions=("error", lambda x: (x < 0).sum())
    )
    .reset_index()
)

country_errors.to_csv(
    "reports/four_model_country_error_analysis.csv",
    index=False
)


# --------------------------------------------------
# 3. MONTHLY ERROR ANALYSIS
# --------------------------------------------------

monthly_errors = (
    df.groupby(["date", "model"])
    .agg(
        MAE=("absolute_error", "mean"),
        RMSE=("error", lambda x: np.sqrt(np.mean(x ** 2))),
        MAPE=("percentage_error", "mean"),
        Mean_Bias=("error", "mean")
    )
    .reset_index()
)

monthly_errors.to_csv(
    "reports/four_model_monthly_error_analysis.csv",
    index=False
)


# --------------------------------------------------
# 4. LARGEST ABSOLUTE ERRORS
# --------------------------------------------------

largest_absolute_errors = (
    df.sort_values(
        "absolute_error",
        ascending=False
    )
    .head(40)
    [
        [
            "date",
            "country",
            "model",
            "actual_arrivals",
            "prediction",
            "error",
            "absolute_error",
            "percentage_error"
        ]
    ]
)

largest_absolute_errors.to_csv(
    "reports/four_model_largest_absolute_errors.csv",
    index=False
)


# --------------------------------------------------
# 5. LARGEST PERCENTAGE ERRORS
# --------------------------------------------------

largest_percentage_errors = (
    df.sort_values(
        "percentage_error",
        ascending=False
    )
    .head(40)
    [
        [
            "date",
            "country",
            "model",
            "actual_arrivals",
            "prediction",
            "error",
            "absolute_error",
            "percentage_error"
        ]
    ]
)

largest_percentage_errors.to_csv(
    "reports/four_model_largest_percentage_errors.csv",
    index=False
)


# --------------------------------------------------
# 6. OVERALL MODEL BIAS
# --------------------------------------------------

overall_bias = (
    df.groupby("model")
    .agg(
        Mean_Bias=("error", "mean"),
        Mean_Absolute_Error=("absolute_error", "mean"),
        Overpredictions=("error", lambda x: (x > 0).sum()),
        Underpredictions=("error", lambda x: (x < 0).sum())
    )
    .reset_index()
)

overall_bias.to_csv(
    "reports/four_model_overall_bias.csv",
    index=False
)


# --------------------------------------------------
# 7. COUNTRY-LEVEL MODEL BIAS
# --------------------------------------------------

country_bias = (
    df.groupby(["country", "model"])
    .agg(
        Mean_Bias=("error", "mean"),
        Overpredictions=("error", lambda x: (x > 0).sum()),
        Underpredictions=("error", lambda x: (x < 0).sum())
    )
    .reset_index()
)

country_bias.to_csv(
    "reports/four_model_country_bias.csv",
    index=False
)


# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("=" * 110)
print("FOUR-MODEL FORECASTING ERROR ANALYSIS")
print("=" * 110)

print("\n1. DATASET SUMMARY")

print("Total predictions:", len(df))
print("Countries:", df["country"].nunique())
print("Models:", df["model"].nunique())
print("Date range:", df["date"].min(), "to", df["date"].max())


print("\n2. OVERALL MODEL BIAS")

print(
    overall_bias.round(2).to_string(index=False)
)


print("\n3. COUNTRY-LEVEL ERROR ANALYSIS")

print(
    country_errors.round(2).to_string(index=False)
)


print("\n4. MONTHLY ERROR ANALYSIS")

print(
    monthly_errors.round(2).to_string(index=False)
)


print("\n5. TOP 20 LARGEST ABSOLUTE ERRORS")

print(
    largest_absolute_errors.head(20)
    .round(2)
    .to_string(index=False)
)


print("\n6. TOP 20 LARGEST PERCENTAGE ERRORS")

print(
    largest_percentage_errors.head(20)
    .round(2)
    .to_string(index=False)
)


# --------------------------------------------------
# 9. SAVE SUMMARY
# --------------------------------------------------

print("\n7. GENERATED FILES")

print("- reports/four_model_country_error_analysis.csv")
print("- reports/four_model_monthly_error_analysis.csv")
print("- reports/four_model_largest_absolute_errors.csv")
print("- reports/four_model_largest_percentage_errors.csv")
print("- reports/four_model_overall_bias.csv")
print("- reports/four_model_country_bias.csv")

print("\nFour-model error analysis completed.")

print("=" * 110)
