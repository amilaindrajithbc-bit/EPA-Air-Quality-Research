
"""
ADDITIONAL TEMPORAL PREDICTION ERROR ANALYSIS
=============================================

Train: 2024
Test: 2025 shared sites and new sites

Uses the original Ridge and HistGradientBoosting configurations.

Additional metrics:
- MAE
- RMSE
- R2
- Mean prediction bias
- Underprediction rate
- Overprediction rate
- Mean actual PM2.5
- Mean predicted PM2.5

Evaluates six concentration bands.
Uses batch processing and does not save individual predictions.
"""

from pathlib import Path
import gc
import json
import math
import time
import warnings

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import psutil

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

TRAIN_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "temporal_dataset" / "temporal_train_2024.parquet"
)

SHARED_TEST_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "temporal_dataset"
    / "temporal_test_2025_shared_sites.parquet"
)

NEW_SITE_TEST_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "temporal_dataset"
    / "temporal_test_2025_new_sites.parquet"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "reports" / "temporal_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ORIGINAL_METRICS_PATH = (
    OUTPUT_DIR / "temporal_model_metrics.csv"
)

TARGET = "target_pm25"

FEATURES = [
    "hour",
    "day_of_week",
    "month",
    "latitude",
    "longitude",
]

CATEGORICAL = [
    "hour",
    "day_of_week",
    "month",
]

NUMERIC = [
    "latitude",
    "longitude",
]

RANDOM_STATE = 42

HGB_SAMPLE_SIZE = 300_000

BATCH_SIZE = 100_000

MIN_AVAILABLE_RAM_GB = 4.5

# Left-inclusive, right-exclusive intervals.
CONCENTRATION_BANDS = [
    ("<5", -np.inf, 5),
    ("5-15", 5, 15),
    ("15-35", 15, 35),
    ("35-100", 35, 100),
    ("100-500", 100, 500),
    (">=500", 500, np.inf),
]


# ============================================================
# 2. VALIDATION
# ============================================================

def validate_files():

    paths = [
        TRAIN_PATH,
        SHARED_TEST_PATH,
        NEW_SITE_TEST_PATH,
        ORIGINAL_METRICS_PATH,
    ]

    for path in paths:

        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    print("All required datasets and original metrics found.")


def check_memory():

    available_gb = (
        psutil.virtual_memory().available
        / 1024**3
    )

    print(
        f"\nAvailable RAM: {available_gb:.2f} GB"
    )

    if available_gb < MIN_AVAILABLE_RAM_GB:

        raise MemoryError(
            "Insufficient available RAM. "
            f"Required at least {MIN_AVAILABLE_RAM_GB} GB. "
            "Close unnecessary applications and retry."
        )


# ============================================================
# 3. MODEL CONSTRUCTION
# ============================================================

def create_ridge_model():

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            ),
        ]
    )

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
            (
                "scaler",
                StandardScaler()
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL
            ),
            (
                "numeric",
                numeric_pipeline,
                NUMERIC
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
                    solver="lsqr"
                )
            ),
        ]
    )


def create_hgb_model():

    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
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
                )
            ),
        ]
    )


# ============================================================
# 4. TRAINING DATA
# ============================================================

def train_models():

    columns = FEATURES + [TARGET]

    print("\nLoading 2024 training data...")

    train_df = pd.read_parquet(
        TRAIN_PATH,
        columns=columns
    )

    print("Training shape:", train_df.shape)

    if train_df[columns].isnull().any().any():
        raise ValueError(
            "Missing values in training data."
        )

    if (train_df[TARGET] < 0).any():
        raise ValueError(
            "Negative training targets found."
        )

    training_mean = float(
        train_df[TARGET].mean()
    )

    print(
        f"Training mean PM2.5: {training_mean:.6f}"
    )

    # --------------------------------------------------------
    # Ridge: full 2024 dataset
    # --------------------------------------------------------

    print("\nTraining Ridge Regression...")

    ridge_model = create_ridge_model()

    start = time.time()

    ridge_model.fit(
        train_df[FEATURES],
        train_df[TARGET]
    )

    print(
        f"Ridge training time: "
        f"{time.time() - start:.2f} seconds"
    )

    del train_df

    gc.collect()

    # --------------------------------------------------------
    # HGB: original DuckDB reservoir sampling
    # --------------------------------------------------------

    print(
        f"\nSelecting original HGB sample: "
        f"{HGB_SAMPLE_SIZE:,} rows..."
    )

    path_sql = TRAIN_PATH.as_posix().replace(
        "'", "''"
    )

    columns_sql = ", ".join(
        f'"{column}"'
        for column in columns
    )

    query = f"""
        SELECT {columns_sql}
        FROM read_parquet('{path_sql}')
        USING SAMPLE reservoir({HGB_SAMPLE_SIZE} ROWS)
        REPEATABLE ({RANDOM_STATE})
    """

    with duckdb.connect() as con:

        hgb_sample = con.execute(
            query
        ).fetchdf()

    if len(hgb_sample) != HGB_SAMPLE_SIZE:
        raise ValueError(
            "Incorrect HGB sample size."
        )

    print("HGB sample shape:", hgb_sample.shape)

    hgb_model = create_hgb_model()

    print("\nTraining HistGradientBoosting...")

    start = time.time()

    hgb_model.fit(
        hgb_sample[FEATURES],
        hgb_sample[TARGET]
    )

    print(
        f"HGB training time: "
        f"{time.time() - start:.2f} seconds"
    )

    del hgb_sample

    gc.collect()

    return training_mean, ridge_model, hgb_model


# ============================================================
# 5. METRIC ACCUMULATOR
# ============================================================

class MetricAccumulator:

    def __init__(self):

        self.n = 0

        self.sum_abs_error = 0.0
        self.sum_squared_error = 0.0
        self.sum_signed_error = 0.0

        self.sum_actual = 0.0
        self.sum_predicted = 0.0

        self.sum_actual_squared = 0.0

        self.underprediction_count = 0
        self.overprediction_count = 0

    def update(self, actual, predicted):

        actual = np.asarray(
            actual,
            dtype=np.float64
        )

        predicted = np.asarray(
            predicted,
            dtype=np.float64
        )

        # Positive bias = overprediction.
        # Negative bias = underprediction.

        errors = predicted - actual

        self.n += len(actual)

        self.sum_abs_error += np.abs(
            errors
        ).sum()

        self.sum_squared_error += np.square(
            errors
        ).sum()

        self.sum_signed_error += errors.sum()

        self.sum_actual += actual.sum()

        self.sum_predicted += predicted.sum()

        self.sum_actual_squared += np.square(
            actual
        ).sum()

        self.underprediction_count += int(
            np.count_nonzero(errors < 0)
        )

        self.overprediction_count += int(
            np.count_nonzero(errors > 0)
        )

    def results(self):

        if self.n == 0:

            return {
                "observations": 0,
                "MAE": np.nan,
                "RMSE": np.nan,
                "R2": np.nan,
                "mean_bias": np.nan,
                "underprediction_count": 0,
                "underprediction_rate_pct": np.nan,
                "overprediction_rate_pct": np.nan,
                "mean_actual": np.nan,
                "mean_predicted": np.nan,
            }

        mae = (
            self.sum_abs_error / self.n
        )

        rmse = math.sqrt(
            self.sum_squared_error / self.n
        )

        total_sum_squares = (
            self.sum_actual_squared
            - self.sum_actual**2 / self.n
        )

        if total_sum_squares > 0:

            r2 = (
                1
                - self.sum_squared_error
                / total_sum_squares
            )

        else:
            r2 = np.nan

        return {
            "observations": self.n,

            "MAE": mae,

            "RMSE": rmse,

            "R2": r2,

            "mean_bias": (
                self.sum_signed_error / self.n
            ),

            "underprediction_count": (
                self.underprediction_count
            ),

            "underprediction_rate_pct": (
                100
                * self.underprediction_count
                / self.n
            ),

            "overprediction_rate_pct": (
                100
                * self.overprediction_count
                / self.n
            ),

            "mean_actual": (
                self.sum_actual / self.n
            ),

            "mean_predicted": (
                self.sum_predicted / self.n
            ),
        }


# ============================================================
# 6. BATCH EVALUATION
# ============================================================

def evaluate_dataset(
    model,
    model_name,
    dataset_name,
    dataset_path,
    training_mean
):

    print("\n" + "=" * 70)

    print("DATASET:", dataset_name)

    print("MODEL:", model_name)

    print("=" * 70)

    columns = FEATURES + [TARGET]

    parquet_file = pq.ParquetFile(
        dataset_path
    )

    accumulators = {
        "ALL": MetricAccumulator()
    }

    for label, lower, upper in CONCENTRATION_BANDS:

        accumulators[label] = MetricAccumulator()

    processed_rows = 0

    for batch_number, arrow_batch in enumerate(
        parquet_file.iter_batches(
            batch_size=BATCH_SIZE,
            columns=columns
        ),
        start=1
    ):

        batch = arrow_batch.to_pandas()

        if batch.empty:
            continue

        if batch[columns].isnull().any().any():
            raise ValueError(
                f"Missing values in batch {batch_number}."
            )

        actual = batch[TARGET].to_numpy(
            dtype=np.float64
        )

        if (actual < 0).any():
            raise ValueError(
                "Negative PM2.5 values found."
            )

        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        if model is None:

            predicted = np.full(
                len(batch),
                training_mean,
                dtype=np.float64
            )

        else:

            predicted = model.predict(
                batch[FEATURES]
            )

            predicted = np.asarray(
                predicted,
                dtype=np.float64
            )

        # ----------------------------------------------------
        # Overall metrics
        # ----------------------------------------------------

        accumulators["ALL"].update(
            actual,
            predicted
        )

        # ----------------------------------------------------
        # Concentration-band metrics
        # ----------------------------------------------------

        for label, lower, upper in CONCENTRATION_BANDS:

            mask = (
                (actual >= lower)
                & (actual < upper)
            )

            if mask.any():

                accumulators[label].update(
                    actual[mask],
                    predicted[mask]
                )

        processed_rows += len(batch)

        if batch_number % 10 == 0:

            print(
                f"Processed batches: {batch_number} | "
                f"Rows: {processed_rows:,}"
            )

        del batch, actual, predicted

    # --------------------------------------------------------
    # Collect results
    # --------------------------------------------------------

    results = []

    for band, accumulator in accumulators.items():

        result = accumulator.results()

        result.update({
            "dataset": dataset_name,
            "model": model_name,
            "concentration_band": band,
        })

        results.append(result)

    print(
        f"\nCompleted {dataset_name} / {model_name}: "
        f"{processed_rows:,} observations"
    )

    gc.collect()

    return results


# ============================================================
# 7. REPRODUCIBILITY CHECK
# ============================================================

def compare_original_results(results_df):

    print("\nChecking against original model metrics...")

    original = pd.read_csv(
        ORIGINAL_METRICS_PATH
    )

    new_overall = results_df[
        results_df["concentration_band"] == "ALL"
    ].copy()

    comparison = new_overall.merge(
        original,
        on=["dataset", "model"],
        how="left",
        suffixes=("_new", "_original")
    )

    for metric in ["MAE", "RMSE", "R2"]:

        comparison[f"{metric}_difference"] = (
            comparison[f"{metric}_new"]
            - comparison[f"{metric}_original"]
        )

    comparison_path = (
        OUTPUT_DIR
        / "temporal_prediction_reproduction_check.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    print("\nREPRODUCIBILITY COMPARISON:")

    print(
        comparison[
            [
                "dataset",
                "model",
                "MAE_difference",
                "RMSE_difference",
                "R2_difference",
            ]
        ].to_string(index=False)
    )

    print(
        "\nSaved:",
        comparison_path
    )

    return comparison


# ============================================================
# 8. MAIN
# ============================================================

def main():

    print("\n" + "=" * 75)

    print("ADDITIONAL TEMPORAL PREDICTION ERROR ANALYSIS")

    print("=" * 75)

    check_memory()

    validate_files()

    training_mean, ridge_model, hgb_model = (
        train_models()
    )

    models = {
        "TrainingMeanBaseline": None,
        "Ridge": ridge_model,
        "HistGradientBoosting": hgb_model,
    }

    datasets = {
        "2025_shared_sites": SHARED_TEST_PATH,
        "2025_new_sites": NEW_SITE_TEST_PATH,
    }

    all_results = []

    for dataset_name, dataset_path in datasets.items():

        for model_name, model in models.items():

            results = evaluate_dataset(
                model=model,
                model_name=model_name,
                dataset_name=dataset_name,
                dataset_path=dataset_path,
                training_mean=training_mean
            )

            all_results.extend(results)

    # --------------------------------------------------------
    # Save diagnostic results
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        all_results
    )

    metrics_path = (
        OUTPUT_DIR
        / "temporal_prediction_error_metrics.csv"
    )

    results_df.to_csv(
        metrics_path,
        index=False
    )

    # --------------------------------------------------------
    # Reproducibility comparison
    # --------------------------------------------------------

    comparison = compare_original_results(
        results_df
    )

    # --------------------------------------------------------
    # Save configuration
    # --------------------------------------------------------

    config = {
        "experiment": (
            "Additional temporal prediction error analysis"
        ),

        "training_period": 2024,

        "testing_period": 2025,

        "features": FEATURES,

        "target": TARGET,

        "batch_size": BATCH_SIZE,

        "ridge": {
            "alpha": 10.0,
            "solver": "lsqr",
            "training_data": "Full 2024 dataset"
        },

        "hist_gradient_boosting": {
            "learning_rate": 0.08,
            "max_iter": 100,
            "max_leaf_nodes": 31,
            "l2_regularization": 1.0,
            "random_state": RANDOM_STATE,
            "early_stopping": True,
            "sample_size": HGB_SAMPLE_SIZE,
            "sampling": (
                "DuckDB reservoir sampling "
                "with REPEATABLE (42)"
            )
        },

        "concentration_bands": [
            {
                "label": label,
                "lower": (
                    None if lower == -np.inf else lower
                ),
                "upper": (
                    None if upper == np.inf else upper
                ),
            }
            for label, lower, upper in CONCENTRATION_BANDS
        ],

        "bias_definition": (
            "Predicted PM2.5 minus actual PM2.5. "
            "Negative values indicate underprediction."
        ),

        "predictions_saved": False,
    }

    config_path = (
        OUTPUT_DIR
        / "temporal_prediction_error_config.json"
    )

    with open(
        config_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            config,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    summary_path = (
        OUTPUT_DIR
        / "temporal_prediction_error_summary.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "ADDITIONAL TEMPORAL PREDICTION ERROR ANALYSIS\n"
        )

        f.write("=" * 70 + "\n\n")

        f.write(
            "Training period: 2024\n"
        )

        f.write(
            "Testing period: 2025\n\n"
        )

        f.write(
            "Bias = predicted - actual.\n"
        )

        f.write(
            "Negative bias indicates underprediction.\n\n"
        )

        f.write(
            results_df.to_string(index=False)
        )

        f.write("\n\nREPRODUCIBILITY COMPARISON\n")

        f.write(
            comparison.to_string(index=False)
        )

    print("\n" + "=" * 75)

    print("ANALYSIS COMPLETED")

    print("=" * 75)

    print("\nSaved output files:")

    print(metrics_path)

    print(comparison_path)

    print(config_path)

    print(summary_path)

    print("\nFINAL CONCENTRATION-BAND RESULTS:")

    print(
        results_df.to_string(index=False)
    )

    print("\nAvailable RAM:")

    print(
        round(
            psutil.virtual_memory().available / 1024**3,
            2
        ),
        "GB"
    )


if __name__ == "__main__":

    main()
