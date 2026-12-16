
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(r"D:\EPA_Air_Quality_Research")

INPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "temporal_analysis"
    / "matched_temporal_validation_method_consistent"
    / "matched_temporal_validation_per_site.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "temporal_analysis"
    / "matched_temporal_validation_method_consistent"
    / "site_performance_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_OBSERVATIONS = 1000
TOP_N = 10


# --------------------------------------------------
# 2. Load and validate data
# --------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE, sep=None, engine="python")

required_columns = [
    "experiment",
    "model",
    "state_code",
    "county_code",
    "site_num",
    "observations",
    "MAE",
    "RMSE",
    "R2",
    "mean_bias_pred_minus_actual",
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

numeric_columns = [
    "state_code",
    "county_code",
    "site_num",
    "observations",
    "MAE",
    "RMSE",
    "R2",
    "mean_bias_pred_minus_actual",
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df["site_id"] = (
    df["state_code"].astype("Int64").astype(str)
    + "-"
    + df["county_code"].astype("Int64").astype(str)
    + "-"
    + df["site_num"].astype("Int64").astype(str)
)

print("\nDATASET AUDIT")
print("-" * 60)
print("Rows:", len(df))
print("Experiments:", sorted(df["experiment"].dropna().unique()))
print("Models:", sorted(df["model"].dropna().unique()))
print("Unique physical sites:", df["site_id"].nunique())

print("\nMissing values:")
print(df[required_columns].isnull().sum())


# --------------------------------------------------
# 3. Check duplicate site/model records
# --------------------------------------------------

group_columns = ["experiment", "model"]

duplicate_mask = df.duplicated(
    subset=["experiment", "model", "site_id"],
    keep=False,
)

if duplicate_mask.any():
    print("\nWARNING: Duplicate site/model records found:")
    print(df.loc[duplicate_mask].sort_values(
        ["experiment", "model", "site_id"]
    ).head(20))
    raise ValueError("Resolve duplicate site/model records before analysis.")

print("\nDuplicate site/model records: 0")


# --------------------------------------------------
# 4. Overall site-level distribution
# --------------------------------------------------

eligible = df[df["observations"] >= MIN_OBSERVATIONS].copy()

summary = (
    eligible.groupby(group_columns)
    .agg(
        monitoring_sites=("site_id", "nunique"),
        total_observations=("observations", "sum"),

        mean_site_MAE=("MAE", "mean"),
        median_site_MAE=("MAE", "median"),
        p90_site_MAE=("MAE", lambda x: x.quantile(0.90)),

        mean_site_RMSE=("RMSE", "mean"),
        median_site_RMSE=("RMSE", "median"),
        p90_site_RMSE=("RMSE", lambda x: x.quantile(0.90)),

        negative_R2_sites=("R2", lambda x: (x < 0).sum()),
        valid_R2_sites=("R2", "count"),

        mean_site_bias=("mean_bias_pred_minus_actual", "mean"),
    )
    .reset_index()
)

summary["negative_R2_percentage"] = (
    summary["negative_R2_sites"]
    / summary["valid_R2_sites"]
    * 100
)

summary.to_csv(
    OUTPUT_DIR / "site_performance_summary.csv",
    index=False,
)


# --------------------------------------------------
# 5. Worst-performing sites by MAE
# --------------------------------------------------

worst_sites = (
    eligible.sort_values("MAE", ascending=False)
    .groupby(group_columns, group_keys=False)
    .head(TOP_N)
    .copy()
)

worst_sites.to_csv(
    OUTPUT_DIR / "worst_sites_by_MAE.csv",
    index=False,
)


# --------------------------------------------------
# 6. Worst-performing sites by RMSE
# --------------------------------------------------

worst_rmse = (
    eligible.sort_values("RMSE", ascending=False)
    .groupby(group_columns, group_keys=False)
    .head(TOP_N)
    .copy()
)

worst_rmse.to_csv(
    OUTPUT_DIR / "worst_sites_by_RMSE.csv",
    index=False,
)


# --------------------------------------------------
# 7. Sites with negative R2
# --------------------------------------------------

negative_r2 = eligible[eligible["R2"] < 0].copy()

negative_r2 = negative_r2.sort_values(
    ["experiment", "model", "R2"]
)

negative_r2.to_csv(
    OUTPUT_DIR / "negative_R2_sites.csv",
    index=False,
)


# --------------------------------------------------
# 8. Compare recurring high-error sites
# --------------------------------------------------

top_site_frequency = (
    worst_sites.groupby(["experiment", "site_id"])
    .agg(
        models_in_top_10=("model", "nunique"),
        models=("model", lambda x: ", ".join(sorted(x.unique()))),
        highest_site_MAE=("MAE", "max"),
    )
    .reset_index()
    .sort_values(
        ["experiment", "models_in_top_10", "highest_site_MAE"],
        ascending=[True, False, False],
    )
)

top_site_frequency.to_csv(
    OUTPUT_DIR / "recurring_high_error_sites.csv",
    index=False,
)


# --------------------------------------------------
# 9. Print results
# --------------------------------------------------

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 180)

print("\nSITE-LEVEL PERFORMANCE SUMMARY")
print("=" * 90)
print(summary.round(4).to_string(index=False))

print("\nTOP 10 HIGH-MAE SITES")
print("=" * 90)

display_columns = [
    "experiment",
    "model",
    "site_id",
    "observations",
    "MAE",
    "RMSE",
    "R2",
    "mean_bias_pred_minus_actual",
]

print(worst_sites[display_columns].round(4).to_string(index=False))

print("\nRECURRING HIGH-ERROR SITES")
print("=" * 90)
print(top_site_frequency.head(30).to_string(index=False))

print("\nNEGATIVE R2 COUNTS")
print("=" * 90)

print(
    negative_r2.groupby(group_columns)
    .size()
    .rename("negative_R2_sites")
    .reset_index()
    .to_string(index=False)
)

print("\nAnalysis completed successfully.")
print("Output directory:", OUTPUT_DIR)
