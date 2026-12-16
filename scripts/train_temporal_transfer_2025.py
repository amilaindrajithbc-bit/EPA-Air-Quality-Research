
"""
2025 OUT-OF-TIME TEMPORAL TRANSFER EVALUATION
================================================

Training:
    Full eligible 2024 method-consistent dataset.
    Reproducible 300,000-row reservoir sample for ML models.

Evaluation:
    2025 shared physical monitoring sites.
    2025 new physical monitoring sites.

Models:
    1. Persistence
    2. Ridge Regression
    3. HistGradientBoostingRegressor

Target:
    target_pm25

Predictors:
    lag_pm25, hour, day_of_week, month, latitude, longitude

Important:
    This script does not modify the existing 2024 validation
    experiment or its output files.

    This is a temporal-transfer evaluation using 2025 data
    previously explored during the research. It is not an
    untouched test set.
"""

from pathlib import Path
import gc
import json
import time
import warnings

import duckdb
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor


warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "matched_temporal_dataset_method_consistent"
)

TRAIN_PATH = DATA_DIR / "matched_train_2024.parquet"

TEST_DATASETS = {
    "2025_Shared_Sites": (
        DATA_DIR / "matched_test_2025_shared.parquet"
    ),
    "2025_New_Sites": (
        DATA_DIR / "matched_test_2025_new.parquet"
    ),
}

# IMPORTANT: Separate output directory.
# Existing 2024 validation results are not overwritten.

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "temporal_analysis"
    / "temporal_transfer_2025_method_consistent"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_pm25"

FEATURES = [
    "lag_pm25",
    "hour",
    "day_of_week",
    "month",
    "latitude",
    "longitude",
]

CATEGORICAL_FEATURES = [
    "hour",
    "day_of_week",
    "month",
]

NUMERIC_FEATURES = [
    "lag_pm25",
    "latitude",
    "longitude",
]

METHOD_COLUMNS = [
    "target_method_code",
    "lag_method_code",
]

REQUIRED_COLUMNS = (
    FEATURES
    + [
        TARGET,
        "target_timestamp_gmt",
        "lag_timestamp_gmt",
    ]
    + METHOD_COLUMNS
)

MODEL_SAMPLE_SIZE = 300_000
RANDOM_STATE = 42
BATCH_SIZE = 100_000

CONCENTRATION_BINS = [
    -np.inf, 5, 15, 35, 100, 500, np.inf
]

CONCENTRATION_LABELS = [
    "<5",
    "5-15",
    "15-35",
    "35-100",
    "100-500",
    ">=500",
]


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def sql_path(path):
    """Safely format a path for DuckDB SQL."""
    return (
        "'"
        + str(path).replace("\\", "/").replace("'", "''")
        + "'"
    )


def check_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )


def validate_schema(path, required_columns):
    """Check that a Parquet file contains required columns."""

    with duckdb.connect() as con:
        schema = con.execute(
            f"DESCRIBE SELECT * FROM read_parquet({sql_path(path)})"
        ).fetchdf()

    available = set(schema["column_name"])
    missing = set(required_columns) - available

    if missing:
        raise ValueError(
            f"{path.name} is missing columns: {sorted(missing)}"
        )


# ============================================================
# 3. DATASET AUDIT
# ============================================================

def audit_dataset(path, dataset_name):
    """Audit row count, values, dates and method consistency."""

    query = f"""
        SELECT
            COUNT(*) AS rows,

            COUNT(*) FILTER (
                WHERE target_pm25 IS NULL
            ) AS missing_target,

            COUNT(*) FILTER (
                WHERE lag_pm25 IS NULL
            ) AS missing_lag,

            COUNT(*) FILTER (
                WHERE target_pm25 < 0 OR lag_pm25 < 0
            ) AS negative_values,

            COUNT(*) FILTER (
                WHERE
                    target_method_code IS NULL
                    OR lag_method_code IS NULL
                    OR TRIM(target_method_code) = ''
                    OR TRIM(lag_method_code) = ''
                    OR TRIM(target_method_code)
                       <> TRIM(lag_method_code)
            ) AS method_code_errors,

            COUNT(*) FILTER (
                WHERE
                    target_timestamp_gmt IS NULL
                    OR lag_timestamp_gmt IS NULL
            ) AS missing_timestamps,

            COUNT(*) FILTER (
                WHERE
                    target_timestamp_gmt - lag_timestamp_gmt
                    <> INTERVAL '1 hour'
            ) AS invalid_time_pairs,

            MIN(target_timestamp_gmt) AS first_timestamp_gmt,
            MAX(target_timestamp_gmt) AS last_timestamp_gmt

        FROM read_parquet({sql_path(path)})
    """

    with duckdb.connect() as con:
        result = con.execute(query).fetchdf().iloc[0].to_dict()

    print(f"\n{'=' * 65}")
    print(f"{dataset_name} AUDIT")
    print("=" * 65)

    for key, value in result.items():
        print(f"{key}: {value}")

    checks = [
        "missing_target",
        "missing_lag",
        "negative_values",
        "method_code_errors",
        "missing_timestamps",
        "invalid_time_pairs",
    ]

    for column in checks:
        if int(result[column]) != 0:
            raise ValueError(
                f"{dataset_name}: {column} is not zero."
            )

    if int(result["rows"]) == 0:
        raise ValueError(f"{dataset_name} is empty.")

    print(f"{dataset_name}: PASS")

    return result


# ============================================================
# 4. MODEL DEFINITIONS
# ============================================================

def create_ridge_model():

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES,
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                Ridge(
                    alpha=10.0,
                    solver="lsqr",
                ),
            ),
        ]
    )


def create_hgb_model():

    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    learning_rate=0.08,
                    max_iter=100,
                    max_leaf_nodes=31,
                    l2_regularization=1.0,
                    random_state=RANDOM_STATE,
                    early_stopping=True,
                ),
            ),
        ]
    )


# ============================================================
# 5. REPRODUCIBLE TRAINING SAMPLE
# ============================================================

def load_training_sample():

    print(
        f"\nSelecting {MODEL_SAMPLE_SIZE:,} "
        "training observations..."
    )

    columns_sql = ", ".join(
        f'"{column}"'
        for column in FEATURES + [TARGET] + METHOD_COLUMNS
    )

    query = f"""
        SELECT {columns_sql}
        FROM read_parquet({sql_path(TRAIN_PATH)})
        USING SAMPLE reservoir({MODEL_SAMPLE_SIZE} ROWS)
        REPEATABLE ({RANDOM_STATE})
    """

    with duckdb.connect() as con:
        sample = con.execute(query).fetchdf()

    if len(sample) != MODEL_SAMPLE_SIZE:
        raise ValueError(
            f"Expected {MODEL_SAMPLE_SIZE:,} training rows; "
            f"received {len(sample):,}."
        )

    # Method codes are validation fields, not predictors.
    target_method = (
        sample["target_method_code"]
        .astype("string")
        .str.strip()
    )

    lag_method = (
        sample["lag_method_code"]
        .astype("string")
        .str.strip()
    )

    invalid_methods = (
        target_method.isna()
        | lag_method.isna()
        | target_method.eq("")
        | lag_method.eq("")
        | target_method.ne(lag_method)
    )

    if invalid_methods.any():
        raise ValueError(
            "Invalid Method Code pairs found in training sample."
        )

    if sample[FEATURES + [TARGET]].isnull().any().any():
        raise ValueError(
            "Missing predictor or target values in training sample."
        )

    if (
        (sample[TARGET] < 0).any()
        or (sample["lag_pm25"] < 0).any()
    ):
        raise ValueError(
            "Negative PM2.5 values found in training sample."
        )

    y_train = sample[TARGET].to_numpy(dtype=np.float64)
    X_train = sample[FEATURES].copy()

    sample_summary = {
        "sample_rows": int(len(sample)),
        "random_state": RANDOM_STATE,
        "target_mean": float(np.mean(y_train)),
        "target_max": float(np.max(y_train)),
        "target_ge_35": int(np.sum(y_train >= 35)),
        "target_ge_100": int(np.sum(y_train >= 100)),
        "target_ge_500": int(np.sum(y_train >= 500)),
        "target_ge_1000": int(np.sum(y_train >= 1000)),
    }

    print("\nTRAINING SAMPLE SUMMARY")
    for key, value in sample_summary.items():
        print(f"{key}: {value}")

    return X_train, y_train, sample_summary


# ============================================================
# 6. TRAIN MODELS
# ============================================================

def train_models(X_train, y_train):

    models = {}

    print("\nTRAINING RIDGE REGRESSION")
    start = time.time()

    ridge = create_ridge_model()
    ridge.fit(X_train, y_train)

    models["Ridge"] = ridge

    print(
        f"Ridge training completed in "
        f"{time.time() - start:.1f} seconds."
    )

    del ridge
    gc.collect()

    print("\nTRAINING HISTGRADIENTBOOSTING")
    start = time.time()

    hgb = create_hgb_model()
    hgb.fit(X_train, y_train)

    models["HistGradientBoosting"] = hgb

    print(
        f"HistGradientBoosting training completed in "
        f"{time.time() - start:.1f} seconds."
    )

    return models


# ============================================================
# 7. STREAMING METRIC ACCUMULATOR
# ============================================================

class MetricAccumulator:
    """Calculate metrics without retaining all predictions."""

    def __init__(self):

        self.n = 0
        self.sum_actual = 0.0
        self.sum_actual_sq = 0.0
        self.sum_abs_error = 0.0
        self.sum_squared_error = 0.0
        self.sum_error = 0.0
        self.underpredictions = 0

        self.band_stats = {
            label: {
                "n": 0,
                "absolute_error": 0.0,
                "squared_error": 0.0,
            }
            for label in CONCENTRATION_LABELS
        }

    def update(self, actual, predicted):

        actual = np.asarray(actual, dtype=np.float64)
        predicted = np.asarray(predicted, dtype=np.float64)

        errors = predicted - actual
        absolute_errors = np.abs(errors)

        self.n += len(actual)
        self.sum_actual += float(np.sum(actual))
        self.sum_actual_sq += float(np.sum(actual ** 2))
        self.sum_abs_error += float(np.sum(absolute_errors))
        self.sum_squared_error += float(np.sum(errors ** 2))
        self.sum_error += float(np.sum(errors))
        self.underpredictions += int(np.sum(errors < 0))

        band_indices = pd.cut(
            actual,
            bins=CONCENTRATION_BINS,
            labels=CONCENTRATION_LABELS,
            right=False,
        )

        for label in CONCENTRATION_LABELS:

            mask = np.asarray(band_indices == label)

            if not np.any(mask):
                continue

            stats = self.band_stats[label]

            stats["n"] += int(np.sum(mask))
            stats["absolute_error"] += float(
                np.sum(absolute_errors[mask])
            )
            stats["squared_error"] += float(
                np.sum(errors[mask] ** 2)
            )

    def result(self):

        if self.n == 0:
            raise ValueError("No observations evaluated.")

        mae = self.sum_abs_error / self.n
        mse = self.sum_squared_error / self.n
        rmse = float(np.sqrt(mse))
        bias = self.sum_error / self.n

        mean_actual = self.sum_actual / self.n

        total_sum_squares = (
            self.sum_actual_sq
            - self.n * (mean_actual ** 2)
        )

        r2 = (
            1 - self.sum_squared_error / total_sum_squares
            if total_sum_squares > 0
            else np.nan
        )

        return {
            "n": int(self.n),
            "MAE": float(mae),
            "RMSE": float(rmse),
            "R2": float(r2),
            "Bias_pred_minus_actual": float(bias),
            "Underprediction_percent": float(
                100 * self.underpredictions / self.n
            ),
        }

    def concentration_results(self, dataset_name, model_name):

        rows = []

        for band, stats in self.band_stats.items():

            n = stats["n"]

            if n == 0:
                mae = np.nan
                rmse = np.nan
            else:
                mae = stats["absolute_error"] / n
                rmse = np.sqrt(
                    stats["squared_error"] / n
                )

            rows.append({
                "dataset": dataset_name,
                "model": model_name,
                "concentration_band": band,
                "n": n,
                "MAE": mae,
                "RMSE": rmse,
            })

        return rows


# ============================================================
# 8. STREAMING EVALUATION
# ============================================================

def evaluate_dataset(dataset_name, test_path, models):

    print(f"\n{'=' * 65}")
    print(f"EVALUATING: {dataset_name}")
    print("=" * 65)

    selected_columns = (
        FEATURES
        + [TARGET]
        + METHOD_COLUMNS
        + [
            "target_timestamp_gmt",
            "lag_timestamp_gmt",
        ]
    )

    columns_sql = ", ".join(
        f'"{column}"'
        for column in selected_columns
    )

    query = f"""
        SELECT {columns_sql}
        FROM read_parquet({sql_path(test_path)})
    """

    accumulators = {
        "Persistence": MetricAccumulator(),
        "Ridge": MetricAccumulator(),
        "HistGradientBoosting": MetricAccumulator(),
    }

    with duckdb.connect() as con:

        cursor = con.execute(query)

        batch_number = 0

        while True:

            batch = cursor.fetch_df_chunk(BATCH_SIZE)

            if batch is None or batch.empty:
                break

            batch_number += 1

            # ------------------------------------------------
            # Validate method codes in every evaluation batch.
            # ------------------------------------------------

            target_method = (
                batch["target_method_code"]
                .astype("string")
                .str.strip()
            )

            lag_method = (
                batch["lag_method_code"]
                .astype("string")
                .str.strip()
            )

            invalid_methods = (
                target_method.isna()
                | lag_method.isna()
                | target_method.eq("")
                | lag_method.eq("")
                | target_method.ne(lag_method)
            )

            if invalid_methods.any():
                raise ValueError(
                    f"{dataset_name}: invalid method codes "
                    f"in batch {batch_number}."
                )

            # ------------------------------------------------
            # Validate features and target.
            # ------------------------------------------------

            if batch[FEATURES + [TARGET]].isnull().any().any():
                raise ValueError(
                    f"{dataset_name}: missing values in "
                    f"batch {batch_number}."
                )

            actual = batch[TARGET].to_numpy(
                dtype=np.float64
            )

            lag = batch["lag_pm25"].to_numpy(
                dtype=np.float64
            )

            if np.any(actual < 0) or np.any(lag < 0):
                raise ValueError(
                    f"{dataset_name}: negative values in "
                    f"batch {batch_number}."
                )

            # ------------------------------------------------
            # Persistence baseline.
            # ------------------------------------------------

            accumulators["Persistence"].update(
                actual,
                lag,
            )

            # ------------------------------------------------
            # ML model predictions.
            # ------------------------------------------------

            X_batch = batch[FEATURES]

            for model_name, model in models.items():

                predictions = model.predict(X_batch)

                accumulators[model_name].update(
                    actual,
                    predictions,
                )

            if batch_number % 10 == 0:

                print(
                    f"Processed {batch_number:,} batches; "
                    f"{batch_number * BATCH_SIZE:,} rows approximately."
                )

            del batch
            gc.collect()

    # --------------------------------------------------------
    # Collect metrics.
    # --------------------------------------------------------

    metric_rows = []
    concentration_rows = []

    for model_name, accumulator in accumulators.items():

        result = accumulator.result()

        result["dataset"] = dataset_name
        result["model"] = model_name

        metric_rows.append(result)

        concentration_rows.extend(
            accumulator.concentration_results(
                dataset_name,
                model_name,
            )
        )

        print(
            f"\n{model_name}: "
            f"MAE={result['MAE']:.6f}, "
            f"RMSE={result['RMSE']:.6f}, "
            f"R2={result['R2']:.6f}"
        )

    return metric_rows, concentration_rows


# ============================================================
# 9. MAIN
# ============================================================

def main():

    start_time = time.time()

    print("=" * 70)
    print("2025 TEMPORAL TRANSFER EVALUATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Validate all input files.
    # --------------------------------------------------------

    check_file(TRAIN_PATH)

    for path in TEST_DATASETS.values():
        check_file(path)

    for path in [TRAIN_PATH] + list(TEST_DATASETS.values()):
        validate_schema(path, REQUIRED_COLUMNS)

    print("\nAll input files and required columns found.")

    # --------------------------------------------------------
    # Audit training and test datasets.
    # --------------------------------------------------------

    audit_results = {}

    audit_results["2024_Training"] = audit_dataset(
        TRAIN_PATH,
        "2024 Training",
    )

    for dataset_name, path in TEST_DATASETS.items():

        audit_results[dataset_name] = audit_dataset(
            path,
            dataset_name,
        )

    # --------------------------------------------------------
    # Train models using 2024 data.
    # --------------------------------------------------------

    X_train, y_train, sample_summary = load_training_sample()

    models = train_models(X_train, y_train)

    del X_train, y_train
    gc.collect()

    # --------------------------------------------------------
    # Evaluate shared and new 2025 sites independently.
    # --------------------------------------------------------

    all_metric_rows = []
    all_concentration_rows = []

    for dataset_name, path in TEST_DATASETS.items():

        metric_rows, concentration_rows = evaluate_dataset(
            dataset_name,
            path,
            models,
        )

        all_metric_rows.extend(metric_rows)
        all_concentration_rows.extend(concentration_rows)

    # --------------------------------------------------------
    # Save outputs.
    # --------------------------------------------------------

    metrics_df = pd.DataFrame(all_metric_rows)

    concentration_df = pd.DataFrame(
        all_concentration_rows
    )

    metrics_path = (
        OUTPUT_DIR
        / "temporal_transfer_2025_metrics.csv"
    )

    concentration_path = (
        OUTPUT_DIR
        / "temporal_transfer_2025_concentration_bands.csv"
    )

    metrics_df.to_csv(metrics_path, index=False)

    concentration_df.to_csv(
        concentration_path,
        index=False,
    )

    config = {
        "experiment": "2025 temporal transfer",
        "training_dataset": str(TRAIN_PATH),
        "test_datasets": {
            name: str(path)
            for name, path in TEST_DATASETS.items()
        },
        "target": TARGET,
        "features": FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "training_sample_size": MODEL_SAMPLE_SIZE,
        "random_state": RANDOM_STATE,
        "batch_size": BATCH_SIZE,
        "models": [
            "Persistence",
            "Ridge",
            "HistGradientBoosting",
        ],
        "ridge": {
            "alpha": 10.0,
            "solver": "lsqr",
        },
        "hist_gradient_boosting": {
            "learning_rate": 0.08,
            "max_iter": 100,
            "max_leaf_nodes": 31,
            "l2_regularization": 1.0,
            "early_stopping": True,
            "random_state": RANDOM_STATE,
        },
        "training_sample_summary": sample_summary,
        "dataset_audits": audit_results,
        "interpretation": (
            "2025 out-of-time temporal-transfer evaluation. "
            "The 2025 data was previously explored and is not "
            "an untouched test set."
        ),
    }

    config_path = (
        OUTPUT_DIR
        / "temporal_transfer_2025_config.json"
    )

    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(
            config,
            file,
            indent=4,
            default=str,
        )

    # --------------------------------------------------------
    # Final report.
    # --------------------------------------------------------

    summary_path = (
        OUTPUT_DIR
        / "temporal_transfer_2025_summary.txt"
    )

    with open(summary_path, "w", encoding="utf-8") as file:

        file.write(
            "2025 TEMPORAL TRANSFER EVALUATION\n"
            "=================================\n\n"
        )

        file.write(
            "Training: 2024 method-consistent dataset\n"
        )

        file.write(
            "Evaluation: 2025 shared sites and new sites\n\n"
        )

        file.write(
            "Predictors: "
            + ", ".join(FEATURES)
            + "\n\n"
        )

        file.write(
            "Training sample:\n"
            + json.dumps(sample_summary, indent=4)
            + "\n\n"
        )

        file.write(
            "MODEL METRICS\n"
            "-------------\n"
        )

        file.write(
            metrics_df.to_string(index=False)
        )

        file.write("\n\nCONCENTRATION-BAND METRICS\n")
        file.write(
            concentration_df.to_string(index=False)
        )

        file.write(
            "\n\nIMPORTANT INTERPRETATION NOTE\n"
            "------------------------------\n"
            "This is a 2025 out-of-time temporal-transfer "
            "evaluation using data previously explored during "
            "the research. It is not an untouched test set.\n"
        )

    # --------------------------------------------------------
    # Finish.
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETED")
    print("=" * 70)

    print("\nFINAL METRICS")
    print(metrics_df.to_string(index=False))

    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT_DIR)

    print("\nFILES CREATED:")
    print(metrics_path.name)
    print(concentration_path.name)
    print(config_path.name)
    print(summary_path.name)

    print(
        f"\nTotal runtime: "
        f"{(time.time() - start_time) / 60:.2f} minutes"
    )


if __name__ == "__main__":
    main()
