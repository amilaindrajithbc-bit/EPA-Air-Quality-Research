
from pathlib import Path
import pandas as pd

BASE = Path(
    "reports/temporal_analysis/"
    "matched_temporal_validation_method_consistent"
)

OUTPUT = BASE / "extreme_error_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

FILES = [
    "site_prediction_diagnostics_Primary_Persistence.csv",
    "site_prediction_diagnostics_Primary_Ridge.csv",
    "site_prediction_diagnostics_Primary_HistGradientBoosting.csv",
    "site_prediction_diagnostics_RequestExclusionSensitivity_Persistence.csv",
    "site_prediction_diagnostics_RequestExclusionSensitivity_Ridge.csv",
    "site_prediction_diagnostics_RequestExclusionSensitivity_HistGradientBoosting.csv",
]

frames = []

for filename in FILES:
    path = BASE / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing diagnostic file: {path}")

    df = pd.read_csv(path)

    required = {
        "state_code", "county_code", "site_num",
        "target_timestamp_gmt", "experiment", "model",
        "actual_pm25", "lag_pm25", "predicted_pm25",
        "prediction_error", "absolute_error"
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{filename}: missing columns {missing}")

    frames.append(df)

data = pd.concat(frames, ignore_index=True)

# Check that every model has unique site/time observations.
key = [
    "experiment", "model", "state_code",
    "county_code", "site_num", "target_timestamp_gmt"
]

if data.duplicated(key).any():
    raise ValueError("Duplicate site/time/model records detected.")

# Error thresholds in micrograms per cubic metre.
thresholds = [10, 25, 50]

summary = []

for (experiment, model), group in data.groupby(
    ["experiment", "model"]
):
    row = {
        "experiment": experiment,
        "model": model,
        "observations": len(group),
        "MAE": group["absolute_error"].mean(),
        "RMSE": (
            group["prediction_error"].pow(2).mean() ** 0.5
        ),
        "mean_bias": group["prediction_error"].mean(),
        "underprediction_rate_pct": (
            group["prediction_error"].lt(0).mean() * 100
        ),
        "overprediction_rate_pct": (
            group["prediction_error"].gt(0).mean() * 100
        ),
        "maximum_absolute_error": group["absolute_error"].max(),
    }

    for threshold in thresholds:
        count = group["absolute_error"].ge(threshold).sum()
        row[f"errors_ge_{threshold}"] = count
        row[f"errors_ge_{threshold}_pct"] = (
            count / len(group) * 100
        )

    summary.append(row)

summary_df = pd.DataFrame(summary)
summary_df.to_csv(
    OUTPUT / "extreme_error_model_summary.csv", index=False
)

# Largest individual errors.
worst = data.sort_values(
    "absolute_error", ascending=False
).groupby(
    ["experiment", "model"], group_keys=False
).head(100)

worst.to_csv(
    OUTPUT / "largest_100_errors_per_model.csv", index=False
)

# Compare models on the same site and timestamp.
wide = data.pivot_table(
    index=[
        "state_code", "county_code", "site_num",
        "target_timestamp_gmt"
    ],
    columns=["experiment", "model"],
    values=["actual_pm25", "lag_pm25", "predicted_pm25",
            "prediction_error", "absolute_error"],
    aggfunc="first"
)

wide.to_csv(OUTPUT / "same_event_model_comparison.csv")

print("\nMODEL SUMMARY")
print(summary_df.to_string(index=False))

print("\nTOP 20 LARGEST ERRORS")
print(
    worst.sort_values("absolute_error", ascending=False)
    .head(20)[[
        "experiment", "model", "state_code", "county_code",
        "site_num", "target_timestamp_gmt", "actual_pm25",
        "lag_pm25", "predicted_pm25", "prediction_error",
        "absolute_error"
    ]].to_string(index=False)
)

print(f"\nOutputs saved to: {OUTPUT}")
