
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(r"D:\EPA_Air_Quality_Research")

DATA_DIR = ROOT / "data/processed/matched_temporal_dataset"
MODEL_DIR = ROOT / "artifacts/matched_temporal_models"
REPORT_DIR = ROOT / "reports/matched_temporal_diagnostics"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TEST_FILES = {
    "2025_shared_sites": DATA_DIR / "matched_test_2025_shared.parquet",
    "2025_new_sites": DATA_DIR / "matched_test_2025_new.parquet",
}

FEATURES = [
    "lag_pm25",
    "hour",
    "day_of_week",
    "month",
    "latitude",
    "longitude",
]

BATCH_SIZE = 250_000

BANDS = [
    (0, 5, "0-5"),
    (5, 12, "5-12"),
    (12, 35, "12-35"),
    (35, 100, "35-100"),
    (100, float("inf"), "100+"),
]


# ============================================================
# LOAD MODELS
# ============================================================

models = {
    "Ridge": joblib.load(MODEL_DIR / "ridge_model.pkl"),
    "HistGradientBoosting": joblib.load(
        MODEL_DIR / "hgb_model.pkl"
    ),
}


# ============================================================
# ACCUMULATOR
# ============================================================

def create_accumulator():
    return {
        "count": 0,
        "absolute_error": 0.0,
        "squared_error": 0.0,
        "sum_actual": 0.0,
        "sum_actual_squared": 0.0,
        "sum_residual": 0.0,
        "max_absolute_error": 0.0,
        "over_10": 0,
        "over_25": 0,
        "over_50": 0,
        "over_100": 0,
    }


def update_accumulator(acc, actual, predicted):

    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)

    residual = predicted - actual
    absolute_error = np.abs(residual)

    acc["count"] += len(actual)
    acc["absolute_error"] += absolute_error.sum()
    acc["squared_error"] += np.square(residual).sum()
    acc["sum_actual"] += actual.sum()
    acc["sum_actual_squared"] += np.square(actual).sum()
    acc["sum_residual"] += residual.sum()

    acc["max_absolute_error"] = max(
        acc["max_absolute_error"],
        absolute_error.max()
    )

    acc["over_10"] += int((absolute_error > 10).sum())
    acc["over_25"] += int((absolute_error > 25).sum())
    acc["over_50"] += int((absolute_error > 50).sum())
    acc["over_100"] += int((absolute_error > 100).sum())


def finalize_accumulator(acc):

    n = acc["count"]

    mean_actual = acc["sum_actual"] / n

    total_ss = (
        acc["sum_actual_squared"]
        - n * mean_actual ** 2
    )

    r2 = (
        1 - acc["squared_error"] / total_ss
        if total_ss > 0 else np.nan
    )

    return {
        "observations": n,
        "MAE": acc["absolute_error"] / n,
        "RMSE": np.sqrt(acc["squared_error"] / n),
        "R2": r2,
        "Mean_Bias": acc["sum_residual"] / n,
        "Max_Absolute_Error": acc["max_absolute_error"],
        "Errors_Over_10": acc["over_10"],
        "Errors_Over_25": acc["over_25"],
        "Errors_Over_50": acc["over_50"],
        "Errors_Over_100": acc["over_100"],
    }


# ============================================================
# MAIN DIAGNOSTIC
# ============================================================

con = duckdb.connect()

all_summary = []
all_band_results = []

try:

    for dataset_name, file_path in TEST_FILES.items():

        print("\n" + "=" * 75)
        print("DATASET:", dataset_name)
        print("=" * 75)

        query = """
            SELECT
                state_code,
                county_code,
                site_num,
                poc,
                target_timestamp_gmt,
                target_pm25,
                lag_pm25,
                latitude,
                longitude,
                hour,
                day_of_week,
                month
            FROM read_parquet(?)
        """

        reader = con.execute(
            query,
            [str(file_path)]
        ).fetch_record_batch(rows_per_batch=BATCH_SIZE)

        model_acc = {
            name: create_accumulator()
            for name in ["Persistence", *models.keys()]
        }

        band_acc = {
            (model_name, band_name): create_accumulator()
            for model_name in model_acc
            for _, _, band_name in BANDS
        }

        top_errors = {
            name: pd.DataFrame()
            for name in model_acc
        }

        batch_number = 0

        for arrow_batch in reader:

            batch_number += 1
            batch = arrow_batch.to_pandas()

            X = batch[FEATURES].to_numpy(dtype=np.float32)
            y = batch["target_pm25"].to_numpy(dtype=np.float64)

            predictions = {
                "Persistence": batch["lag_pm25"].to_numpy(
                    dtype=np.float64
                )
            }

            for model_name, model in models.items():
                predictions[model_name] = model.predict(X)

            for model_name, pred in predictions.items():

                update_accumulator(
                    model_acc[model_name],
                    y,
                    pred
                )

                residual = pred - y

                for lower, upper, band_name in BANDS:

                    mask = (
                        (y >= lower) &
                        (y < upper)
                    )

                    if mask.any():
                        update_accumulator(
                            band_acc[(model_name, band_name)],
                            y[mask],
                            pred[mask]
                        )

                # Retain the 20 largest absolute errors
                error_frame = pd.DataFrame({
                    "state_code": batch["state_code"],
                    "county_code": batch["county_code"],
                    "site_num": batch["site_num"],
                    "poc": batch["poc"],
                    "target_timestamp_gmt":
                        batch["target_timestamp_gmt"],
                    "actual": y,
                    "lag_pm25": batch["lag_pm25"],
                    "predicted": pred,
                    "residual": residual,
                    "absolute_error": np.abs(residual),
                })

                combined = pd.concat(
                    [top_errors[model_name], error_frame],
                    ignore_index=True
                )

                top_errors[model_name] = (
                    combined
                    .nlargest(20, "absolute_error")
                    .reset_index(drop=True)
                )

            print(
                f"Processed batch {batch_number}: "
                f"{len(batch):,} rows"
            )

            del batch, X, y, predictions

        # ----------------------------------------------------
        # Overall metrics
        # ----------------------------------------------------

        for model_name, acc in model_acc.items():

            metrics = finalize_accumulator(acc)

            all_summary.append({
                "Dataset": dataset_name,
                "Model": model_name,
                **metrics,
            })

            print("\n", model_name)
            print(metrics)

        # ----------------------------------------------------
        # Concentration-band metrics
        # ----------------------------------------------------

        for (model_name, band_name), acc in band_acc.items():

            if acc["count"] == 0:
                continue

            all_band_results.append({
                "Dataset": dataset_name,
                "Model": model_name,
                "Concentration_Band": band_name,
                **finalize_accumulator(acc),
            })

        # ----------------------------------------------------
        # Save largest errors
        # ----------------------------------------------------

        for model_name, frame in top_errors.items():

            safe_name = model_name.lower().replace(" ", "_")

            output = (
                REPORT_DIR /
                f"{dataset_name}_{safe_name}_largest_errors.csv"
            )

            frame.to_csv(output, index=False)

            print("\nSaved:", output)

finally:
    con.close()


# ============================================================
# SAVE REPORTS
# ============================================================

summary_df = pd.DataFrame(all_summary)
bands_df = pd.DataFrame(all_band_results)

summary_path = REPORT_DIR / "overall_error_diagnostics.csv"
bands_path = REPORT_DIR / "concentration_band_diagnostics.csv"

summary_df.to_csv(summary_path, index=False)
bands_df.to_csv(bands_path, index=False)

print("\n" + "=" * 75)
print("OVERALL DIAGNOSTICS")
print("=" * 75)
print(summary_df.to_string(index=False))

print("\n" + "=" * 75)
print("CONCENTRATION BAND DIAGNOSTICS")
print("=" * 75)
print(bands_df.to_string(index=False))

print("\nReports saved:")
print(summary_path)
print(bands_path)
