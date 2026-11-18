
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "spatial_modeling"

PREDICTIONS_FILE = REPORT_DIR / "spatial_predictions.csv"

# Change this if your CSV uses different column names.
SITE_COLUMNS = ["state_key", "county_key", "site_key"]

CONCENTRATION_BINS = [-np.inf, 5, 12, 35, 55, 150, np.inf]
CONCENTRATION_LABELS = [
    "<=5", ">5 to 12", ">12 to 35",
    ">35 to 55", ">55 to 150", ">150"
]


# ============================================================
# METRIC FUNCTIONS
# ============================================================

def metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = predicted - actual
    absolute_errors = np.abs(errors)

    return {
        "n": len(actual),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": (
            r2_score(actual, predicted)
            if len(actual) >= 2 and np.unique(actual).size > 1
            else np.nan
        ),
        "mean_actual": actual.mean(),
        "mean_prediction": predicted.mean(),
        "mean_error_prediction_minus_actual": errors.mean(),
        "median_absolute_error": np.median(absolute_errors),
        "P90_absolute_error": np.quantile(absolute_errors, 0.90),
        "P95_absolute_error": np.quantile(absolute_errors, 0.95),
        "underprediction_rate": np.mean(predicted < actual),
        "overprediction_rate": np.mean(predicted > actual),
    }


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Predictions file not found:\n{PREDICTIONS_FILE}"
        )

    print("=" * 70)
    print("CORRECTED SPATIAL ERROR ANALYSIS")
    print("=" * 70)

    print("\nLoading predictions...")
    df = pd.read_csv(PREDICTIONS_FILE, low_memory=False)

    required = {
        "experiment", "model", "actual", "predicted",
        *SITE_COLUMNS
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    df["actual"] = pd.to_numeric(df["actual"], errors="coerce")
    df["predicted"] = pd.to_numeric(
        df["predicted"], errors="coerce"
    )

    initial_rows = len(df)
    df = df.dropna(
        subset=["actual", "predicted"] + SITE_COLUMNS
    ).copy()

    print(f"Rows loaded: {initial_rows:,}")
    print(f"Valid prediction rows: {len(df):,}")
    print(f"Rows removed: {initial_rows - len(df):,}")

    df["error"] = df["predicted"] - df["actual"]
    df["absolute_error"] = df["error"].abs()

    # --------------------------------------------------------
    # 1. Overall performance by experiment and model
    # --------------------------------------------------------

    print("\n1. Calculating overall metrics...")

    overall_rows = []

    for (experiment, model), group in df.groupby(
        ["experiment", "model"], sort=False
    ):
        row = metrics(group["actual"], group["predicted"])
        row.update({"experiment": experiment, "model": model})
        overall_rows.append(row)

    overall = pd.DataFrame(overall_rows)

    overall.to_csv(
        REPORT_DIR / "corrected_overall_metrics.csv",
        index=False
    )

    # --------------------------------------------------------
    # 2. Correct site-level metrics
    # --------------------------------------------------------

    print("2. Calculating metrics by complete site identifier...")

    group_cols = ["experiment", "model"] + SITE_COLUMNS
    site_rows = []

    for keys, group in df.groupby(group_cols, sort=False):
        row = metrics(group["actual"], group["predicted"])

        if not isinstance(keys, tuple):
            keys = (keys,)

        row.update(dict(zip(group_cols, keys)))
        site_rows.append(row)

    site_metrics = pd.DataFrame(site_rows)

    site_metrics.to_csv(
        REPORT_DIR / "corrected_per_site_metrics.csv",
        index=False
    )

    # IMPORTANT:
    # Count site rows, not unique site_key values.
    # The full identifier is state + county + site number.
    site_summary = (
        site_metrics.groupby(["experiment", "model"])
        .agg(
            number_of_sites=("site_key", "size"),
            total_predictions=("n", "sum"),
            median_site_MAE=("MAE", "median"),
            mean_site_MAE=("MAE", "mean"),
            P25_site_MAE=("MAE", lambda x: x.quantile(0.25)),
            P75_site_MAE=("MAE", lambda x: x.quantile(0.75)),
            P90_site_MAE=("MAE", lambda x: x.quantile(0.90)),
            maximum_site_MAE=("MAE", "max"),
            median_site_RMSE=("RMSE", "median"),
            median_site_R2=("R2", "median"),
            sites_with_R2=("R2", "count"),
        )
        .reset_index()
    )

    site_summary.to_csv(
        REPORT_DIR / "corrected_site_distribution.csv",
        index=False
    )

    # Worst sites, with a minimum sample size.
    eligible = site_metrics[site_metrics["n"] >= 100].copy()

    worst_sites = (
        eligible.sort_values("MAE", ascending=False)
        .groupby(["experiment", "model"], group_keys=False)
        .head(25)
    )

    worst_sites.to_csv(
        REPORT_DIR / "corrected_worst_25_sites.csv",
        index=False
    )

    # --------------------------------------------------------
    # 3. Concentration-specific errors
    # --------------------------------------------------------

    print("3. Analysing errors by observed concentration...")

    df["concentration_band"] = pd.cut(
        df["actual"],
        bins=CONCENTRATION_BINS,
        labels=CONCENTRATION_LABELS,
        right=True,
        include_lowest=True
    )

    band_rows = []

    for (experiment, model, band), group in df.groupby(
        ["experiment", "model", "concentration_band"],
        observed=True,
        sort=False
    ):
        row = metrics(group["actual"], group["predicted"])
        row.update({
            "experiment": experiment,
            "model": model,
            "concentration_band": str(band),
            "share_of_predictions": len(group) / len(
                df[
                    (df["experiment"] == experiment)
                    & (df["model"] == model)
                ]
            ),
        })
        band_rows.append(row)

    band_metrics = pd.DataFrame(band_rows)

    band_metrics.to_csv(
        REPORT_DIR / "corrected_concentration_metrics.csv",
        index=False
    )

    # --------------------------------------------------------
    # 4. High concentration diagnostic
    # --------------------------------------------------------

    print("4. Analysing observations above 35 µg/m³...")

    high = df[df["actual"] > 35].copy()
    high_rows = []

    for (experiment, model), group in high.groupby(
        ["experiment", "model"], sort=False
    ):
        row = metrics(group["actual"], group["predicted"])
        row.update({
            "experiment": experiment,
            "model": model,
            "threshold": 35,
        })
        high_rows.append(row)

    high_metrics = pd.DataFrame(high_rows)

    high_metrics.to_csv(
        REPORT_DIR / "corrected_high_concentration_metrics.csv",
        index=False
    )

    # Examine extreme underpredictions.
    # This ranks individual predictions; it does not remove them.
    extreme = df[df["actual"] > 35].copy()

    extreme["underprediction_amount"] = (
        extreme["actual"] - extreme["predicted"]
    )

    extreme = extreme.sort_values(
        "underprediction_amount", ascending=False
    ).head(500)

    extreme.to_csv(
        REPORT_DIR / "largest_high_concentration_underpredictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # 5. Save readable summary
    # --------------------------------------------------------

    report = [
        "CORRECTED EPA PM2.5 SPATIAL ERROR ANALYSIS",
        "=" * 70,
        f"Prediction rows analysed: {len(df):,}",
        "",
        "OVERALL METRICS",
        "-" * 70,
        overall.to_string(index=False),
        "",
        "SITE COUNTS AND SITE-LEVEL PERFORMANCE",
        "-" * 70,
        site_summary.to_string(index=False),
        "",
        "ERROR BY OBSERVED CONCENTRATION",
        "-" * 70,
        band_metrics.to_string(index=False),
        "",
        "OBSERVED PM2.5 ABOVE 35 MICROGRAMS PER CUBIC METRE",
        "-" * 70,
        high_metrics.to_string(index=False),
        "",
        "INTERPRETATION NOTES",
        "-" * 70,
        "MAE and RMSE use the same units as the PM2.5 target.",
        "Positive mean error means overprediction.",
        "Negative mean error means underprediction.",
        "Sites are grouped by state, county and site identifier.",
        "Concentration bands are descriptive, not regulatory classifications.",
        "Extreme underpredictions are retained in the analysis.",
    ]

    report_path = REPORT_DIR / "corrected_spatial_error_summary.txt"
    report_path.write_text("\n".join(report), encoding="utf-8")

    print("\n" + "=" * 70)
    print("CORRECTED SITE DISTRIBUTION")
    print("=" * 70)
    print(site_summary.to_string(index=False))

    print("\n" + "=" * 70)
    print("HIGH-CONCENTRATION METRICS")
    print("=" * 70)
    print(high_metrics.to_string(index=False))

    print("\nCompleted successfully. Files saved in:")
    print(REPORT_DIR)

    print("\nMain output files:")
    for name in [
        "corrected_overall_metrics.csv",
        "corrected_per_site_metrics.csv",
        "corrected_site_distribution.csv",
        "corrected_worst_25_sites.csv",
        "corrected_concentration_metrics.csv",
        "corrected_high_concentration_metrics.csv",
        "largest_high_concentration_underpredictions.csv",
        "corrected_spatial_error_summary.txt",
    ]:
        print(f"  {name}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise

