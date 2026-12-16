
"""
MATCHED TEMPORAL PM2.5 VALIDATION MODELLING
============================================

Research:
Evaluating the Robustness of PM2.5 Prediction Across Time
and Monitoring Locations Using U.S. EPA Regulatory Data.

Training:
    January-September 2024

Validation:
    October-December 2024

Experiments:
    1. Primary
    2. Request Exclusion Sensitivity

Models:
    1. Persistence baseline
    2. Ridge Regression
    3. HistGradientBoostingRegressor

Persistence:
    prediction = lag_pm25

Temporal matching:
    GMT

Calendar features:
    Local time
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


warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "temporal_validation_split"
)

PRIMARY_TRAIN_PATH = (
    DATA_DIR / "primary_train_jan_sep.parquet"
)

PRIMARY_VALIDATION_PATH = (
    DATA_DIR / "primary_validation_oct_dec.parquet"
)

SENSITIVITY_TRAIN_PATH = (
    DATA_DIR / "sensitivity_train_jan_sep.parquet"
)

SENSITIVITY_VALIDATION_PATH = (
    DATA_DIR / "sensitivity_validation_oct_dec.parquet"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "temporal_analysis"
    / "matched_temporal_validation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


EXPERIMENTS = {
    "Primary": (
        PRIMARY_TRAIN_PATH,
        PRIMARY_VALIDATION_PATH
    ),

    "RequestExclusionSensitivity": (
        SENSITIVITY_TRAIN_PATH,
        SENSITIVITY_VALIDATION_PATH
    )
}


TARGET = "target_pm25"

FEATURES = [
    "lag_pm25",
    "hour",
    "day_of_week",
    "month",
    "latitude",
    "longitude"
]

CATEGORICAL_FEATURES = [
    "hour",
    "day_of_week",
    "month"
]

NUMERIC_FEATURES = [
    "lag_pm25",
    "latitude",
    "longitude"
]

SITE_KEYS = [
    "state_code",
    "county_code",
    "site_num"
]

REQUIRED_COLUMNS = list(dict.fromkeys(
    FEATURES
    + [
        TARGET,
        "date_local",
        "target_timestamp_gmt"
    ]
    + SITE_KEYS
))


RANDOM_STATE = 42

MODEL_SAMPLE_SIZE = 300_000

BATCH_SIZE = 100_000


CONCENTRATION_BINS = [
    -np.inf,
    5,
    15,
    35,
    100,
    500,
    np.inf
]

CONCENTRATION_LABELS = [
    "<5",
    "5-15",
    "15-35",
    "35-100",
    "100-500",
    ">=500"
]


# ============================================================
# 2. FILE VALIDATION
# ============================================================

def validate_files():

    for experiment_name, paths in EXPERIMENTS.items():

        train_path, validation_path = paths

        for role, path in [
            ("Training", train_path),
            ("Validation", validation_path)
        ]:

            if not path.exists():

                raise FileNotFoundError(
                    f"{experiment_name} {role} dataset not found:\n"
                    f"{path}"
                )

            print(
                f"FOUND [{experiment_name} - {role}]: "
                f"{path.name}"
            )


def validate_columns(path):

    parquet_file = pq.ParquetFile(path)

    available_columns = set(
        parquet_file.schema.names
    )

    missing_columns = (
        set(REQUIRED_COLUMNS)
        - available_columns
    )

    if missing_columns:

        raise ValueError(
            f"Missing columns in {path.name}: "
            f"{sorted(missing_columns)}"
        )


# ============================================================
# 3. DATASET AUDIT
# ============================================================

def audit_dataset(path, dataset_name):

    path_sql = (
        path.as_posix().replace("'", "''")
    )

    query = f"""
        SELECT

            COUNT(*) AS rows,

            COUNT(*) FILTER (
                WHERE "{TARGET}" IS NULL
            ) AS missing_target,

            COUNT(*) FILTER (
                WHERE lag_pm25 IS NULL
            ) AS missing_lag,

            COUNT(*) FILTER (
                WHERE "{TARGET}" < 0
                OR lag_pm25 < 0
            ) AS negative_values,

            MIN(CAST(date_local AS DATE))
                AS min_date,

            MAX(CAST(date_local AS DATE))
                AS max_date,

            COUNT(DISTINCT
                CAST(state_code AS VARCHAR)
                || '-'
                || CAST(county_code AS VARCHAR)
                || '-'
                || CAST(site_num AS VARCHAR)
            ) AS physical_sites

        FROM read_parquet('{path_sql}')
    """

    with duckdb.connect() as con:

        result = con.execute(
            query
        ).fetchdf().iloc[0].to_dict()

    if result["rows"] == 0:

        raise ValueError(
            f"{dataset_name} dataset is empty."
        )

    for column in [
        "missing_target",
        "missing_lag",
        "negative_values"
    ]:

        if int(result[column]) != 0:

            raise ValueError(
                f"{dataset_name}: "
                f"{column} = {result[column]}"
            )

    print("\n" + "-" * 65)

    print(f"{dataset_name} AUDIT")

    print("-" * 65)

    for key, value in result.items():

        print(f"{key}: {value}")

    return result


def validate_chronology(
    training_audit,
    validation_audit
):

    training_end = pd.Timestamp(
        training_audit["max_date"]
    )

    validation_start = pd.Timestamp(
        validation_audit["min_date"]
    )

    if training_end >= validation_start:

        raise ValueError(
            "Training and validation dates overlap."
        )

    if training_end > pd.Timestamp("2024-09-30"):

        raise ValueError(
            "Training data extends beyond September 2024."
        )

    if validation_start < pd.Timestamp("2024-10-01"):

        raise ValueError(
            "Validation data starts before October 2024."
        )


# ============================================================
# 4. RIDGE REGRESSION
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
            )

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
            )

        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[

            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            ),

            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES
            )

        ]
    )

    model = Pipeline(
        steps=[

            (
                "preprocessor",
                preprocessor
            ),

            (
                "regressor",
                Ridge(
                    alpha=10.0,
                    solver="lsqr"
                )
            )

        ]
    )

    return model


# ============================================================
# 5. HISTGRADIENTBOOSTING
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

                    early_stopping=True

                )
            )

        ]
    )

    return model


# ============================================================
# 6. REPRODUCIBLE TRAINING SAMPLE
# ============================================================

def load_training_sample(train_path):

    print(
        f"\nSelecting {MODEL_SAMPLE_SIZE:,} "
        "training observations..."
    )

    columns_sql = ", ".join(
        f'"{column}"'
        for column in FEATURES + [TARGET]
    )

    path_sql = (
        train_path.as_posix().replace("'", "''")
    )

    query = f"""
        SELECT {columns_sql}

        FROM read_parquet('{path_sql}')

        USING SAMPLE reservoir({MODEL_SAMPLE_SIZE} ROWS)

        REPEATABLE ({RANDOM_STATE})
    """

    with duckdb.connect() as con:

        sample = con.execute(
            query
        ).fetchdf()

    if len(sample) != MODEL_SAMPLE_SIZE:

        raise ValueError(
            f"Expected {MODEL_SAMPLE_SIZE:,} rows, "
            f"received {len(sample):,}."
        )

    if sample[
        FEATURES + [TARGET]
    ].isnull().any().any():

        raise ValueError(
            "Missing values found in training sample."
        )

    if (
        (sample[TARGET] < 0).any()
        or (sample["lag_pm25"] < 0).any()
    ):

        raise ValueError(
            "Negative target or lag values found."
        )

    sample_audit = {

        "sample_rows": len(sample),

        "target_mean": float(
            sample[TARGET].mean()
        ),

        "target_max": float(
            sample[TARGET].max()
        ),

        "target_ge_35": int(
            (sample[TARGET] >= 35).sum()
        ),

        "target_ge_100": int(
            (sample[TARGET] >= 100).sum()
        ),

        "target_ge_500": int(
            (sample[TARGET] >= 500).sum()
        ),

        "target_ge_1000": int(
            (sample[TARGET] >= 1000).sum()
        )

    }

    print("\nTRAINING SAMPLE AUDIT")

    for key, value in sample_audit.items():

        print(f"{key}: {value}")

    return sample, sample_audit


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

        self.sum_bias = 0.0

        self.underprediction_count = 0


    def update(self, actual, predicted):

        actual = np.asarray(
            actual,
            dtype=np.float64
        )

        predicted = np.asarray(
            predicted,
            dtype=np.float64
        )

        error = predicted - actual

        self.n += len(actual)

        self.sum_abs_error += np.abs(
            error
        ).sum(dtype=np.float64)

        self.sum_squared_error += np.square(
            error
        ).sum(dtype=np.float64)

        self.sum_y += actual.sum(
            dtype=np.float64
        )

        self.sum_y_squared += np.square(
            actual
        ).sum(dtype=np.float64)

        self.sum_bias += error.sum(
            dtype=np.float64
        )

        self.underprediction_count += int(
            np.count_nonzero(error < 0)
        )


    def results(self):

        if self.n == 0:

            return {}

        mae = (
            self.sum_abs_error / self.n
        )

        rmse = math.sqrt(
            self.sum_squared_error / self.n
        )

        total_sum_squares = (
            self.sum_y_squared
            - self.sum_y ** 2 / self.n
        )

        if total_sum_squares > 0:

            r2 = (
                1.0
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

            "mean_bias_pred_minus_actual": (
                self.sum_bias / self.n
            ),

            "underprediction_rate_pct": (
                100.0
                * self.underprediction_count
                / self.n
            )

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

    error = (
        np.asarray(predicted)
        - np.asarray(actual)
    )

    temp["_actual"] = actual

    temp["_abs_error"] = np.abs(error)

    temp["_squared_error"] = np.square(error)

    temp["_bias"] = error

    grouped = temp.groupby(
        SITE_KEYS,
        sort=False
    ).agg(

        n=("_actual", "size"),

        abs=("_abs_error", "sum"),

        sq=("_squared_error", "sum"),

        y=("_actual", "sum"),

        y2=(
            "_actual",
            lambda x: np.square(x).sum()
        ),

        bias=("_bias", "sum")

    )

    for site_key, row in grouped.iterrows():

        accumulator = site_accumulators[
            site_key
        ]

        for field in [
            "n",
            "abs",
            "sq",
            "y",
            "y2",
            "bias"
        ]:

            accumulator[field] += float(
                row[field]
            )


def build_site_results(
    experiment_name,
    model_name,
    site_accumulators
):

    rows = []

    for site_key, values in site_accumulators.items():

        n = int(values["n"])

        total_sum_squares = (
            values["y2"]
            - values["y"] ** 2 / n
        )

        if n > 1 and total_sum_squares > 0:

            r2 = (
                1.0
                - values["sq"]
                / total_sum_squares
            )

        else:

            r2 = np.nan

        rows.append({

            "experiment": experiment_name,

            "model": model_name,

            "state_code": site_key[0],

            "county_code": site_key[1],

            "site_num": site_key[2],

            "observations": n,

            "MAE": values["abs"] / n,

            "RMSE": math.sqrt(
                values["sq"] / n
            ),

            "R2": r2,

            "mean_bias_pred_minus_actual": (
                values["bias"] / n
            )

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

        mask = np.asarray(
            bands == band
        )

        if mask.any():

            band_accumulators[band].update(

                np.asarray(actual)[mask],

                np.asarray(predicted)[mask]

            )


# ============================================================
# 10. VALIDATION EVALUATION
# ============================================================

def evaluate_model(
    experiment_name,
    model_name,
    model,
    validation_path
):

    print("\n" + "=" * 70)

    print(
        f"EVALUATING {model_name} | {experiment_name}"
    )

    print("=" * 70)

    columns = list(dict.fromkeys(
        FEATURES + [TARGET] + SITE_KEYS
    ))

    parquet_file = pq.ParquetFile(
        validation_path
    )

    global_metrics = MetricAccumulator()

    site_accumulators = defaultdict(
        lambda: {
            "n": 0,
            "abs": 0.0,
            "sq": 0.0,
            "y": 0.0,
            "y2": 0.0,
            "bias": 0.0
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

        if batch[columns].isnull().any().any():

            raise ValueError(
                f"Missing values in validation batch "
                f"{batch_number}."
            )

        actual = batch[TARGET].to_numpy(
            dtype=np.float64
        )

        lag = batch["lag_pm25"].to_numpy(
            dtype=np.float64
        )

        if (
            (actual < 0).any()
            or (lag < 0).any()
        ):

            raise ValueError(
                "Negative target or lag values found."
            )

        # Persistence baseline
        if model_name == "Persistence":

            predicted = lag

        else:

            predicted = model.predict(
                batch[FEATURES]
            )

        if not np.isfinite(predicted).all():

            raise ValueError(
                f"Non-finite predictions from {model_name}."
            )

        global_metrics.update(
            actual,
            predicted
        )

        update_site_metrics(
            site_accumulators,
            batch,
            actual,
            predicted
        )

        update_band_metrics(
            band_accumulators,
            actual,
            predicted
        )

        processed_rows += len(batch)

        print(
            f"{experiment_name} | "
            f"{model_name} | "
            f"Batch {batch_number} | "
            f"{processed_rows:,} rows"
        )

        del batch, actual, lag, predicted

        gc.collect()

    elapsed = (
        time.time() - start_time
    )

    global_result = global_metrics.results()

    global_result.update({

        "experiment": experiment_name,

        "model": model_name,

        "processing_seconds": round(
            elapsed,
            2
        )

    })

    if global_result["observations"] != processed_rows:

        raise RuntimeError(
            "Processed row count does not match metric count."
        )

    site_results = build_site_results(
        experiment_name,
        model_name,
        site_accumulators
    )

    band_results = []

    for band, accumulator in band_accumulators.items():

        result = accumulator.results()

        result.update({

            "experiment": experiment_name,

            "model": model_name,

            "concentration_band": band

        })

        band_results.append(result)

    print("\nGLOBAL METRICS")

    print(
        pd.DataFrame(
            [global_result]
        ).to_string(index=False)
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
# 11. RUN EXPERIMENT
# ============================================================

def run_experiment(
    experiment_name,
    train_path,
    validation_path
):

    print("\n" + "#" * 70)

    print(
        f"STARTING EXPERIMENT: {experiment_name}"
    )

    print("#" * 70)

    train_audit = audit_dataset(
        train_path,
        f"{experiment_name} training"
    )

    validation_audit = audit_dataset(
        validation_path,
        f"{experiment_name} validation"
    )

    validate_chronology(
        train_audit,
        validation_audit
    )

    # Common training sample
    sample, sample_audit = load_training_sample(
        train_path
    )

    # Ridge
    ridge_model = create_ridge_model()

    print("\nTraining Ridge Regression...")

    start = time.time()

    ridge_model.fit(
        sample[FEATURES],
        sample[TARGET]
    )

    ridge_training_seconds = (
        time.time() - start
    )

    print(
        f"Ridge training completed in "
        f"{ridge_training_seconds:.2f} seconds."
    )

    # HGB
    hgb_model = create_hgb_model()

    print("\nTraining HistGradientBoosting...")

    start = time.time()

    hgb_model.fit(
        sample[FEATURES],
        sample[TARGET]
    )

    hgb_training_seconds = (
        time.time() - start
    )

    print(
        f"HGB training completed in "
        f"{hgb_training_seconds:.2f} seconds."
    )

    del sample

    gc.collect()

    global_results = []

    site_results = []

    band_results = []

    models = [

        ("Persistence", None),

        ("Ridge", ridge_model),

        ("HistGradientBoosting", hgb_model)

    ]

    for model_name, model in models:

        global_result, site_result, band_result = evaluate_model(

            experiment_name=experiment_name,

            model_name=model_name,

            model=model,

            validation_path=validation_path

        )

        global_results.append(global_result)

        site_results.extend(site_result)

        band_results.extend(band_result)

    experiment_details = {

        "experiment": experiment_name,

        "training_file": str(train_path),

        "validation_file": str(validation_path),

        "training_rows": int(
            train_audit["rows"]
        ),

        "validation_rows": int(
            validation_audit["rows"]
        ),

        "training_date_range": [

            str(train_audit["min_date"]),

            str(train_audit["max_date"])

        ],

        "validation_date_range": [

            str(validation_audit["min_date"]),

            str(validation_audit["max_date"])

        ],

        "training_physical_sites": int(
            train_audit["physical_sites"]
        ),

        "validation_physical_sites": int(
            validation_audit["physical_sites"]
        ),

        "sample_audit": sample_audit,

        "ridge_training_seconds": round(
            ridge_training_seconds,
            2
        ),

        "hgb_training_seconds": round(
            hgb_training_seconds,
            2
        )

    }

    del ridge_model, hgb_model

    gc.collect()

    return (
        global_results,
        site_results,
        band_results,
        experiment_details
    )


# ============================================================
# 12. MAIN
# ============================================================

def main():

    print("\n" + "=" * 70)

    print("MATCHED TEMPORAL VALIDATION MODELLING")

    print("=" * 70)

    print("\nFeatures:")

    for feature in FEATURES:

        print(f"- {feature}")

    print("\nPersistence baseline:")

    print("prediction = lag_pm25")

    # Validate all files
    validate_files()

    for train_path, validation_path in EXPERIMENTS.values():

        validate_columns(train_path)

        validate_columns(validation_path)

    all_global_results = []

    all_site_results = []

    all_band_results = []

    experiment_details = []

    # Run primary and sensitivity separately
    for experiment_name, paths in EXPERIMENTS.items():

        train_path, validation_path = paths

        (
            global_results,
            site_results,
            band_results,
            details
        ) = run_experiment(

            experiment_name,

            train_path,

            validation_path

        )

        all_global_results.extend(
            global_results
        )

        all_site_results.extend(
            site_results
        )

        all_band_results.extend(
            band_results
        )

        experiment_details.append(
            details
        )

    # Convert results
    metrics_df = pd.DataFrame(
        all_global_results
    )

    site_df = pd.DataFrame(
        all_site_results
    )

    band_df = pd.DataFrame(
        all_band_results
    )

    # Output paths
    metrics_path = (
        OUTPUT_DIR
        / "matched_temporal_validation_metrics.csv"
    )

    site_path = (
        OUTPUT_DIR
        / "matched_temporal_validation_per_site.csv"
    )

    band_path = (
        OUTPUT_DIR
        / "matched_temporal_validation_concentration_bands.csv"
    )

    config_path = (
        OUTPUT_DIR
        / "matched_temporal_validation_config.json"
    )

    summary_path = (
        OUTPUT_DIR
        / "matched_temporal_validation_summary.txt"
    )

    # Save CSV results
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

    # Configuration
    configuration = {

        "experiment": (
            "Matched one-hour temporal prediction "
            "with chronological within-2024 validation"
        ),

        "training_period": (
            "2024-01-01 to 2024-09-30"
        ),

        "validation_period": (
            "2024-10-01 to 2024-12-31"
        ),

        "matching_time_basis": "GMT",

        "calendar_feature_time_basis": "Local time",

        "target": TARGET,

        "features": FEATURES,

        "site_identifiers": SITE_KEYS,

        "persistence_baseline": (
            "prediction = lag_pm25"
        ),

        "sample_size": MODEL_SAMPLE_SIZE,

        "sample_method": (
            "DuckDB reservoir sample, repeatable seed"
        ),

        "random_state": RANDOM_STATE,

        "ridge": {

            "alpha": 10.0,

            "solver": "lsqr"

        },

        "hist_gradient_boosting": {

            "learning_rate": 0.08,

            "max_iter": 100,

            "max_leaf_nodes": 31,

            "l2_regularization": 1.0,

            "early_stopping": True,

            "random_state": RANDOM_STATE

        },

        "batch_size": BATCH_SIZE,

        "concentration_bands": (
            CONCENTRATION_LABELS
        ),

        "bias_definition": (
            "mean(predicted - actual); "
            "negative means underprediction"
        ),

        "experiments": experiment_details,

        "methodological_notes": [

            "Primary and Request Exclusion sensitivity "
            "experiments are trained and evaluated separately.",

            "All models are evaluated on identical validation "
            "observations within each experiment.",

            "Ridge and HGB use the same sampled training observations.",

            "The training sample is not stratified or oversampled.",

            "Rare extreme concentrations may be sparsely represented.",

            "2025 data are not used in this validation run.",

            "The 2025 data were previously inspected and must not "
            "be described as an untouched final test set."

        ]

    }

    with open(
        config_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4,
            default=str
        )

    # Summary report
    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "MATCHED TEMPORAL VALIDATION SUMMARY\n"
        )

        file.write("=" * 70 + "\n\n")

        file.write(
            "Training: January-September 2024\n"
        )

        file.write(
            "Validation: October-December 2024\n"
        )

        file.write(
            "Matching time basis: GMT\n"
        )

        file.write(
            "Calendar features: Local time\n\n"
        )

        file.write(
            "GLOBAL MODEL PERFORMANCE\n"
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
            "EXPERIMENT DETAILS\n"
        )

        file.write(
            json.dumps(
                experiment_details,
                indent=4,
                default=str
            )
        )

        file.write("\n\n")

        file.write(
            "INTERPRETATION NOTES\n"
        )

        file.write(
            "Bias is predicted minus actual. "
            "Negative values indicate underprediction.\n"
        )

        file.write(
            "Concentration bands are defined using "
            "observed target PM2.5 values.\n"
        )

        file.write(
            "Interpret rare high-concentration bands "
            "alongside their observation counts.\n"
        )

        file.write(
            "The 2025 datasets are not included in this validation run.\n"
        )

    # Final results
    print("\n" + "=" * 70)

    print("MODELLING COMPLETED")

    print("=" * 70)

    print("\nGLOBAL MODEL METRICS")

    print(
        metrics_df.to_string(index=False)
    )

    print("\nSAVED OUTPUT FILES")

    print(metrics_path)

    print(site_path)

    print(band_path)

    print(config_path)

    print(summary_path)


if __name__ == "__main__":

    main()
