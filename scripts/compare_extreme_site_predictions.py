
"""
Compare extreme PM2.5 predictions across three models
for physical monitoring site 25-009-2006.

Models:
    1. Persistence
    2. Ridge
    3. HistGradientBoosting

Extreme threshold:
    Actual PM2.5 >= 500

The comparison uses exactly the same observations
for all three models.
"""

import os
import sys
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = "reports/temporal_analysis/matched_temporal_validation"

SITE = {
    "state_code": 25,
    "county_code": 9,
    "site_num": 2006
}

EXTREME_THRESHOLD = 500

MODELS = [
    "Persistence",
    "Ridge",
    "HistGradientBoosting"
]

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "site_25_009_2006_extreme_comparison.csv"
)


# ============================================================
# 2. VALIDATE INPUT DIRECTORY
# ============================================================

if not os.path.isdir(BASE_DIR):
    print(f"ERROR: Directory not found: {BASE_DIR}")
    sys.exit(1)


# ============================================================
# 3. LOAD AND FILTER EACH MODEL
# ============================================================

dataframes = []

for model in MODELS:

    filename = f"site_prediction_diagnostics_Primary_{model}.csv"
    filepath = os.path.join(BASE_DIR, filename)

    if not os.path.isfile(filepath):
        print(f"ERROR: File not found: {filepath}")
        sys.exit(1)

    print(f"\nReading: {filename}")

    df = pd.read_csv(filepath)

    required_columns = [
        "state_code",
        "county_code",
        "site_num",
        "actual_pm25",
        "lag_pm25",
        "predicted_pm25",
        "prediction_error",
        "absolute_error"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        print(f"ERROR: Missing columns in {filename}:")
        print(missing_columns)
        print("Available columns:")
        print(df.columns.tolist())
        sys.exit(1)

    # Convert identifiers to numeric values
    state = pd.to_numeric(
        df["state_code"], errors="coerce"
    )

    county = pd.to_numeric(
        df["county_code"], errors="coerce"
    )

    site = pd.to_numeric(
        df["site_num"], errors="coerce"
    )

    # Select the required physical monitoring site
    site_mask = (
        (state == SITE["state_code"])
        & (county == SITE["county_code"])
        & (site == SITE["site_num"])
    )

    site_df = df.loc[site_mask].copy()

    if site_df.empty:
        print(f"WARNING: No observations found for {model}")

    # Ensure numeric measurements
    numeric_columns = [
        "actual_pm25",
        "lag_pm25",
        "predicted_pm25",
        "prediction_error",
        "absolute_error"
    ]

    for column in numeric_columns:
        site_df[column] = pd.to_numeric(
            site_df[column], errors="coerce"
        )

    site_df["model"] = model

    dataframes.append(site_df)

    print(f"Site observations: {len(site_df):,}")


# ============================================================
# 4. COMBINE MODEL RESULTS
# ============================================================

combined = pd.concat(
    dataframes,
    ignore_index=True
)

# Remove rows with missing actual or predicted values
combined = combined.dropna(
    subset=[
        "actual_pm25",
        "predicted_pm25",
        "prediction_error",
        "absolute_error"
    ]
)


# ============================================================
# 5. SELECT EXTREME OBSERVATIONS
# ============================================================

extreme = combined.loc[
    combined["actual_pm25"] >= EXTREME_THRESHOLD
].copy()


# ============================================================
# 6. VERIFY IDENTICAL OBSERVATION COUNTS
# ============================================================

print("\n" + "=" * 65)
print("EXTREME OBSERVATION COMPARISON")
print("=" * 65)

print(
    f"Monitoring site: "
    f"{SITE['state_code']}-"
    f"{SITE['county_code']:03d}-"
    f"{SITE['site_num']:04d}"
)

print(f"Extreme threshold: PM2.5 >= {EXTREME_THRESHOLD}")
print(f"Total model-observation rows: {len(extreme):,}")

observation_counts = extreme.groupby("model").size()

print("\nNumber of extreme observations per model:")
print(observation_counts.to_string())

if len(observation_counts) != len(MODELS):
    print("\nERROR: Not all three models have results.")
    sys.exit(1)

if observation_counts.nunique() != 1:
    print(
        "\nERROR: Models do not have identical "
        "extreme observation counts."
    )
    sys.exit(1)

print(
    "\nPASS: All three models have the same "
    "number of extreme observations."
)


# ============================================================
# 7. PERFORMANCE COMPARISON
# ============================================================

summary = extreme.groupby("model").agg(
    Observation_Count=("actual_pm25", "count"),

    MAE=(
        "absolute_error",
        "mean"
    ),

    RMSE=(
        "prediction_error",
        lambda x: (x.pow(2).mean()) ** 0.5
    ),

    Mean_Bias=(
        "prediction_error",
        "mean"
    ),

    Max_Absolute_Error=(
        "absolute_error",
        "max"
    )
)

# Arrange models in the configured order
summary = summary.reindex(MODELS)

print("\n" + "=" * 65)
print("EXTREME-EVENT PERFORMANCE")
print("=" * 65)

print(summary.to_string(float_format=lambda x: f"{x:.4f}"))


# ============================================================
# 8. DETAILED HISTGRADIENTBOOSTING ERRORS
# ============================================================

hgb = extreme.loc[
    extreme["model"] == "HistGradientBoosting"
].copy()

hgb = hgb.sort_values(
    "absolute_error",
    ascending=False
)

columns = [
    "target_timestamp_gmt",
    "actual_pm25",
    "lag_pm25",
    "predicted_pm25",
    "prediction_error",
    "absolute_error"
]

print("\n" + "=" * 65)
print("LARGEST HISTGRADIENTBOOSTING ERRORS")
print("=" * 65)

print(
    hgb[columns]
    .head(10)
    .to_string(index=False)
)


# ============================================================
# 9. DETAILED COMPARISON FOR ALL THREE MODELS
# ============================================================

print("\n" + "=" * 65)
print("ALL MODEL PREDICTIONS FOR EXTREME OBSERVATIONS")
print("=" * 65)

comparison_columns = [
    "target_timestamp_gmt",
    "model",
    "actual_pm25",
    "lag_pm25",
    "predicted_pm25",
    "prediction_error",
    "absolute_error"
]

detailed = extreme[comparison_columns].sort_values(
    ["target_timestamp_gmt", "model"]
)

print(detailed.to_string(index=False))


# ============================================================
# 10. SAVE RESULTS
# ============================================================

extreme.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n" + "=" * 65)
print("OUTPUT")
print("=" * 65)

print(f"Comparison saved successfully:\n{OUTPUT_FILE}")

print("\nAnalysis completed.")
