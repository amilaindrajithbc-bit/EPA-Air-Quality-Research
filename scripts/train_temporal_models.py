
"""
TEMPORAL GENERALISATION MODELLING
=================================

Research:
Evaluating the Robustness of PM2.5 Prediction Across Time
and Monitoring Locations Using U.S. EPA Regulatory Data.

Experiment:
- Train: 2024
- Test 1: 2025 observations from shared physical monitoring sites
- Test 2: 2025 observations from new physical monitoring sites

Models:
- Training Mean Baseline
- Ridge Regression
- HistGradientBoostingRegressor

Memory strategy:
- Load training data for Ridge.
- Use a reproducible 300,000-row sample for HGB.
- Evaluate test datasets in batches of 100,000 rows.
- Accumulate global, site-level and concentration-band metrics.
- Do not save millions of individual predictions.
"""

from pathlib import Path
from collections import defaultdict
import gc
import json
import math
import time
import warnings

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "temporal_dataset"
    / "temporal_train_2024.parquet"
)

SHARED_TEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "temporal_dataset"
    / "temporal_test_2025_shared_sites.parquet"
)

NEW_SITE_TEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "temporal_dataset"
    / "temporal_test_2025_new_sites.parquet"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "temporal_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

SITE_KEYS = [
    "state_key",
    "county_key",
    "site_key",
]

RANDOM_STATE = 42

HGB_SAMPLE_SIZE = 300_000

BATCH_SIZE = 100_000

CONCENTRATION_BINS = [
    -np.inf,
    5,
    15,
    35,
    np.inf,
]

CONCENTRATION_LABELS = [
    "<5",
    "5-15",
    "15-35",
    ">=35",
]


# ============================================================
# 2. VALIDATION
# ============================================================

def validate_files():

    required_files = [
        TRAIN_PATH,
        SHARED_TEST_PATH,
        NEW_SITE_TEST_PATH,
    ]

    for path in required_files:

        if not path.exists():
            raise FileNotFoundError(
                f"Required dataset not found: {path}"
            )

        print(f"FOUND: {path.name}")


def validate_columns(path, required_columns):

    parquet_file = pq.ParquetFile(path)

    available_columns = set(
        parquet_file.schema.names
    )

    missing = (
        set(required_columns)
        - available_columns
    )

    if missing:
        raise ValueError(
            f"Missing columns in {path.name}: {sorted(missing)}"
        )


# ============================================================
# 3. LOAD TRAINING DATA
# ============================================================

def load_training_data():

    columns = FEATURES + [TARGET]

    print("\nLoading 2024 training data...")

    df = pd.read_parquet(
        TRAIN_PATH,
        columns=columns
    )

    print("Training shape:", df.shape)

    if df.empty:
        raise ValueError("Training dataset is empty.")

    if df[columns].isnull().any().any():
        raise ValueError(
            "Training dataset contains missing values."
        )

    if (df[TARGET] < 0).any():
        raise ValueError(
            "Negative PM2.5 targets found in training data."
        )

    return df


# ============================================================
# 4. RIDGE REGRESSION PIPELINE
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

    model = Pipeline(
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

    return model


# ============================================================
# 5. HISTGRADIENTBOOSTING PIPELINE
# ============================================================

def create_hgb_model():

    model = Pipeline(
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

    return model


# ============================================================
# 6. REPRODUCIBLE HGB TRAINING SAMPLE
# ============================================================

def load_hgb_sample():

    print(
        f"\nSelecting {HGB_SAMPLE_SIZE:,} training observations "
        "for HistGradientBoosting..."
    )

    columns = FEATURES + [TARGET]

    path_sql = TRAIN_PATH.as_posix().replace("'", "''")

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

        sample = con.execute(query).fetchdf()

    if len(sample) != HGB_SAMPLE_SIZE:
        raise ValueError(
            "HGB sample size is incorrect. "
            f"Expected {HGB_SAMPLE_SIZE:,}, "
            f"received {len(sample):,}."
        )

    if sample.isnull().any().any():
        raise ValueError(
            "Missing values found in HGB training sample."
        )

    print("HGB sample shape:", sample.shape)

    return sample


# ============================================================
# 7. METRIC ACCUMULATOR
# ============================================================

class MetricAccumulator:

    def __init__(self):

        self.n = 0
        self.sum_abs_error = 0.0
        self.sum_squared_error = 0.0
        self.sum_y = 0.0
        self.sum_y_squared = 0.0

    def update(self, actual, predicted):

        actual = np.asarray(
            actual,
            dtype=np.float64
        )

        predicted = np.asarray(
            predicted,
            dtype=np.float64
        )

        errors = actual - predicted

        self.n += len(actual)

        self.sum_abs_error += np.abs(
            errors
        ).sum()

        self.sum_squared_error += np.square(
            errors
        ).sum()

        self.sum_y += actual.sum()

        self.sum_y_squared += np.square(
            actual
        ).sum()

    def results(self):

        if self.n == 0:
            return {
                "observations": 0,
                "MAE": np.nan,
                "RMSE": np.nan,
                "R2": np.nan,
            }

        mae = (
            self.sum_abs_error
            / self.n
        )

        rmse = math.sqrt(
            self.sum_squared_error
            / self.n
        )

        total_sum_squares = (
            self.sum_y_squared
            - (self.sum_y ** 2 / self.n)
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
        }


# ============================================================
# 8. SITE-LEVEL METRICS
# ============================================================

def update_site_metrics(
    site_accumulators,
    batch,
    actual,
    predicted
):

    temp = batch[SITE_KEYS].copy()

    temp["_actual"] = actual

    temp["_predicted"] = predicted

    temp["_abs_error"] = np.abs(
        actual - predicted
    )

    temp["_squared_error"] = np.square(
        actual - predicted
    )

    grouped = temp.groupby(
        SITE_KEYS,
        sort=False
    ).agg(
        observations=("_actual", "size"),
        sum_abs_error=("_abs_error", "sum"),
        sum_squared_error=("_squared_error", "sum"),
        sum_y=("_actual", "sum"),
        sum_y_squared=(
            "_actual",
            lambda x: np.square(x).sum()
        ),
    )

    for site_key, row in grouped.iterrows():

        accumulator = site_accumulators[
            site_key
        ]

        accumulator["n"] += int(
            row["observations"]
        )

        accumulator["abs"] += float(
            row["sum_abs_error"]
        )

        accumulator["sq"] += float(
            row["sum_squared_error"]
        )

        accumulator["sum_y"] += float(
            row["sum_y"]
        )

        accumulator["sum_y2"] += float(
            row["sum_y_squared"]
        )


def build_site_results(
    dataset_name,
    model_name,
    site_accumulators
):

    rows = []

    for site_key, values in site_accumulators.items():

        n = values["n"]

        mae = values["abs"] / n

        rmse = math.sqrt(
            values["sq"] / n
        )

        total_sum_squares = (
            values["sum_y2"]
            - values["sum_y"] ** 2 / n
        )

        if n > 1 and total_sum_squares > 0:

            r2 = (
                1
                - values["sq"]
                / total_sum_squares
            )

        else:
            r2 = np.nan

        rows.append({

            "dataset": dataset_name,

            "model": model_name,

            "state_key": site_key[0],

            "county_key": site_key[1],

            "site_key": site_key[2],

            "observations": n,

            "MAE": mae,

            "RMSE": rmse,

            "R2": r2,
        })

    return rows


# ============================================================
# 9. CONCENTRATION-BAND METRICS
# ============================================================

def update_band_metrics(
    band_accumulators,
    actual,
    predicted
):

    bands = pd.cut(
        actual,
        bins=CONCENTRATION_BINS,
        labels=CONCENTRATION_LABELS,
        right=False
    )

    for band in CONCENTRATION_LABELS:

        mask = (
            np.asarray(bands == band)
        )

        if mask.any():

            band_accumulators[band].update(
                actual[mask],
                predicted[mask]
            )


# ============================================================
# 10. EVALUATE DATASET IN BATCHES
# ============================================================

def evaluate_dataset(
    model,
    model_name,
    dataset_name,
    dataset_path,
    training_mean
):

    print("\n" + "=" * 70)

    print(
        f"EVALUATING {model_name} ON {dataset_name}"
    )

    print("=" * 70)

    columns = (
        FEATURES
        + [TARGET]
        + SITE_KEYS
    )

    parquet_file = pq.ParquetFile(
        dataset_path
    )

    global_metrics = MetricAccumulator()

    site_accumulators = defaultdict(
        lambda: {
            "n": 0,
            "abs": 0.0,
            "sq": 0.0,
            "sum_y": 0.0,
            "sum_y2": 0.0,
        }
    )

    band_accumulators = {
        band: MetricAccumulator()
        for band in CONCENTRATION_LABELS
    }

    processed_rows = 0

    start_time = time.time()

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
                f"Missing values in {dataset_name}, "
                f"batch {batch_number}."
            )

        if (batch[TARGET] < 0).any():
            raise ValueError(
                f"Negative target found in {dataset_name}."
            )

        X = batch[FEATURES]

        actual = batch[TARGET].to_numpy(
            dtype=np.float64
        )

        # Model prediction
        if model_name == "TrainingMeanBaseline":

            predicted = np.full(
                len(batch),
                training_mean,
                dtype=np.float64
            )

        else:

            predicted = model.predict(X)

        # Global metrics
        global_metrics.update(
            actual,
            predicted
        )

        # Site-level metrics
        update_site_metrics(
            site_accumulators,
            batch,
            actual,
            predicted
        )

        # Concentration-band metrics
        update_band_metrics(
            band_accumulators,
            actual,
            predicted
        )

        processed_rows += len(batch)

        print(
            f"{dataset_name} | "
            f"{model_name} | "
            f"Batch {batch_number} | "
            f"Rows processed: {processed_rows:,}"
        )

        del batch, X, actual, predicted

        gc.collect()

    elapsed = time.time() - start_time

    global_result = global_metrics.results()

    global_result.update({

        "dataset": dataset_name,

        "model": model_name,

        "processing_seconds": round(
            elapsed,
            2
        ),
    })

    site_results = build_site_results(
        dataset_name,
        model_name,
        site_accumulators
    )

    band_results = []

    for band, accumulator in band_accumulators.items():

        result = accumulator.results()

        result.update({

            "dataset": dataset_name,

            "model": model_name,

            "concentration_band": band,
        })

        band_results.append(result)

    print("\nGlobal evaluation results:")

    print(
        pd.DataFrame([global_result]).to_string(
            index=False
        )
    )

    print(
        f"\nCompleted {processed_rows:,} rows "
        f"in {elapsed:.2f} seconds."
    )

    return (
        global_result,
        site_results,
        band_results
    )


# ============================================================
# 11. MAIN EXPERIMENT
# ============================================================

def main():

    print("\n" + "=" * 70)

    print("TEMPORAL GENERALISATION MODELLING")

    print("=" * 70)

    validate_files()

    required_columns = (
        FEATURES
        + [TARGET]
        + SITE_KEYS
    )

    for path in [
        TRAIN_PATH,
        SHARED_TEST_PATH,
        NEW_SITE_TEST_PATH,
    ]:

        validate_columns(
            path,
            required_columns
        )

    # --------------------------------------------------------
    # Load full training data
    # --------------------------------------------------------

    train_df = load_training_data()

    training_mean = float(
        train_df[TARGET].mean()
    )

    print(
        f"\n2024 training mean PM2.5: "
        f"{training_mean:.6f}"
    )

    # --------------------------------------------------------
    # Train Ridge using all 2024 training data
    # --------------------------------------------------------

    print("\nTraining Ridge Regression...")

    ridge_model = create_ridge_model()

    ridge_start = time.time()

    ridge_model.fit(
        train_df[FEATURES],
        train_df[TARGET]
    )

    ridge_training_seconds = (
        time.time() - ridge_start
    )

    print(
        f"Ridge training completed in "
        f"{ridge_training_seconds:.2f} seconds."
    )

    # --------------------------------------------------------
    # Release full training dataframe
    # --------------------------------------------------------

    del train_df

    gc.collect()

    # --------------------------------------------------------
    # Train HGB using reproducible sample
    # --------------------------------------------------------

    hgb_sample = load_hgb_sample()

    hgb_model = create_hgb_model()

    print("\nTraining HistGradientBoosting...")

    hgb_start = time.time()

    hgb_model.fit(
        hgb_sample[FEATURES],
        hgb_sample[TARGET]
    )

    hgb_training_seconds = (
        time.time() - hgb_start
    )

    print(
        f"HGB training completed in "
        f"{hgb_training_seconds:.2f} seconds."
    )

    del hgb_sample

    gc.collect()

    # --------------------------------------------------------
    # Models
    # --------------------------------------------------------

    models = {

        "TrainingMeanBaseline": None,

        "Ridge": ridge_model,

        "HistGradientBoosting": hgb_model,
    }

    datasets = {

        "2025_shared_sites": SHARED_TEST_PATH,

        "2025_new_sites": NEW_SITE_TEST_PATH,
    }

    global_results = []

    all_site_results = []

    all_band_results = []

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    for dataset_name, dataset_path in datasets.items():

        for model_name, model in models.items():

            (
                global_result,
                site_results,
                band_results
            ) = evaluate_dataset(

                model=model,

                model_name=model_name,

                dataset_name=dataset_name,

                dataset_path=dataset_path,

                training_mean=training_mean
            )

            global_results.append(
                global_result
            )

            all_site_results.extend(
                site_results
            )

            all_band_results.extend(
                band_results
            )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    metrics_df = pd.DataFrame(
        global_results
    )

    site_df = pd.DataFrame(
        all_site_results
    )

    band_df = pd.DataFrame(
        all_band_results
    )

    metrics_path = (
        OUTPUT_DIR
        / "temporal_model_metrics.csv"
    )

    site_path = (
        OUTPUT_DIR
        / "temporal_per_site_metrics.csv"
    )

    band_path = (
        OUTPUT_DIR
        / "temporal_concentration_band_metrics.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False
    )

    site_df.to_csv(
        site_path,
        index=False
    )

    band_df.to_csv(
        band_path,
        index=False
    )

    # --------------------------------------------------------
    # Save configuration
    # --------------------------------------------------------

    configuration = {

        "experiment": (
            "Temporal generalisation: train 2024, test 2025"
        ),

        "training_dataset": str(TRAIN_PATH),

        "shared_test_dataset": str(SHARED_TEST_PATH),

        "new_site_test_dataset": str(NEW_SITE_TEST_PATH),

        "target": TARGET,

        "features": FEATURES,

        "site_identifiers": SITE_KEYS,

        "training_mean": training_mean,

        "ridge": {

            "alpha": 10.0,

            "solver": "lsqr",

            "training_data": "Full 2024 dataset",
        },

        "hist_gradient_boosting": {

            "learning_rate": 0.08,

            "max_iter": 100,

            "max_leaf_nodes": 31,

            "l2_regularization": 1.0,

            "random_state": RANDOM_STATE,

            "early_stopping": True,

            "sample_size": HGB_SAMPLE_SIZE,
        },

        "evaluation": {

            "batch_size": BATCH_SIZE,

            "metrics": [
                "MAE",
                "RMSE",
                "R2",
            ],

            "concentration_bands": (
                CONCENTRATION_LABELS
            ),
        },

        "training_seconds": {

            "ridge": ridge_training_seconds,

            "hist_gradient_boosting": (
                hgb_training_seconds
            ),
        },

        "prediction_features_note": (
            "No lagged PM2.5 or meteorological features "
            "are included. This experiment evaluates "
            "future-period generalisation rather than "
            "operational next-hour forecasting."
        ),
    }

    config_path = (
        OUTPUT_DIR
        / "temporal_modeling_config.json"
    )

    with open(
        config_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Summary report
    # --------------------------------------------------------

    summary_path = (
        OUTPUT_DIR
        / "temporal_modeling_summary.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "TEMPORAL GENERALISATION MODELLING SUMMARY\n"
        )

        file.write("=" * 65 + "\n\n")

        file.write(
            "Training period: 2024\n"
        )

        file.write(
            "Testing period: 2025\n\n"
        )

        file.write(
            "Training mean PM2.5: "
            f"{training_mean:.6f}\n\n"
        )

        file.write(
            "MODEL PERFORMANCE\n"
        )

        file.write(
            metrics_df.to_string(index=False)
        )

        file.write("\n\n")

        file.write(
            "CONCENTRATION-BAND PERFORMANCE\n"
        )

        file.write(
            band_df.to_string(index=False)
        )

        file.write("\n\n")

        file.write(
            "IMPORTANT METHODOLOGICAL NOTE\n"
        )

        file.write(
            "This experiment evaluates generalisation "
            "from the 2024 training period to 2025. "
            "The shared-site test uses locations observed "
            "in both years. The new-site test uses 2025 "
            "locations absent from the 2024 training data. "
            "The models do not use lagged PM2.5 or "
            "meteorological predictors.\n"
        )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("TEMPORAL MODELLING COMPLETED")

    print("=" * 70)

    print("\nGlobal model metrics:")

    print(
        metrics_df.to_string(
            index=False
        )
    )

    print("\nSaved files:")

    print(metrics_path)

    print(site_path)

    print(band_path)

    print(config_path)

    print(summary_path)


if __name__ == "__main__":

    main()
