
"""
EPA PM2.5 - Rare-Event HGB Training Experiments

Experiments:
    HGB-A: Random 300k sample, unweighted.
    HGB-B: Enriched 300k sample, unweighted.
    HGB-C: Same enriched sample, inverse-probability weighted.

Datasets:
    Primary
    RequestExclusionSensitivity

Training:
    January-September 2024

Validation:
    October-December 2024

Features:
    lag_pm25
    hour
    day_of_week
    month
    latitude
    longitude

Target:
    target_pm25

The original validation datasets are read in batches.
The original Parquet datasets are not modified.
"""

import os
import sys
import json
import inspect
import warnings
from collections import defaultdict

import duckdb
import numpy as np
import pandas as pd
import sklearn

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = os.getcwd()

SAMPLE_DIR = os.path.join(
    ROOT,
    "data",
    "processed",
    "rare_event_training_samples"
)

VALIDATION_DIR = os.path.join(
    ROOT,
    "data",
    "processed",
    "temporal_validation_split"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "reports",
    "temporal_analysis",
    "rare_event_hgb_experiments"
)

TEMP_DIR = os.path.join(
    ROOT,
    "temp",
    "duckdb_rare_event_hgb_evaluation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)


DATASETS = {
    "Primary": {
        "sample_dir": "Primary",
        "validation": os.path.join(
            VALIDATION_DIR,
            "primary_validation_oct_dec.parquet"
        )
    },

    "RequestExclusionSensitivity": {
        "sample_dir": "RequestExclusionSensitivity",
        "validation": os.path.join(
            VALIDATION_DIR,
            "sensitivity_validation_oct_dec.parquet"
        )
    }
}


EXPERIMENTS = {
    "HGB-A": {
        "filename": "HGB_A_random_300k.parquet",
        "use_weights": False
    },

    "HGB-B": {
        "filename": "HGB_BC_enriched_300k.parquet",
        "use_weights": False
    },

    "HGB-C": {
        "filename": "HGB_BC_enriched_300k.parquet",
        "use_weights": True
    }
}


FEATURES = [
    "lag_pm25",
    "hour",
    "day_of_week",
    "month",
    "latitude",
    "longitude"
]

TARGET = "target_pm25"

SITE_COLUMNS = [
    "state_code",
    "county_code",
    "site_num"
]

BATCH_SIZE = 100_000

RANDOM_STATE = 42

HGB_PARAMETERS = {
    "learning_rate": 0.08,
    "max_iter": 100,
    "max_leaf_nodes": 31,
    "l2_regularization": 1.0,
    "early_stopping": True,
    "random_state": RANDOM_STATE
}

CONCENTRATION_BANDS = [
    ("<5", 0, 5),
    ("5-15", 5, 15),
    ("15-35", 15, 35),
    ("35-100", 35, 100),
    ("100-500", 100, 500),
    (">=500", 500, float("inf"))
]

# Detailed prediction diagnostics for the previously
# investigated monitoring sites.
DIAGNOSTIC_SITES = {
    (4, 21, 3015),
    (6, 29, 10),
    (25, 9, 2006),
    (80, 26, 6)
}


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def print_section(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def sql_string(value):

    return "'" + str(value).replace("'", "''") + "'"


def check_file(path):

    if not os.path.isfile(path):
        raise FileNotFoundError(path)


def make_model():

    return HistGradientBoostingRegressor(
        **HGB_PARAMETERS
    )


def create_empty_metrics():

    return {
        "count": 0,
        "absolute_error_sum": 0.0,
        "squared_error_sum": 0.0,
        "error_sum": 0.0,
        "actual_sum": 0.0,
        "actual_squared_sum": 0.0,
        "underprediction_count": 0
    }


def update_metrics(accumulator, actual, predicted):

    error = predicted - actual

    accumulator["count"] += len(actual)

    accumulator["absolute_error_sum"] += np.abs(
        error
    ).sum()

    accumulator["squared_error_sum"] += np.square(
        error
    ).sum()

    accumulator["error_sum"] += error.sum()

    accumulator["actual_sum"] += actual.sum()

    accumulator["actual_squared_sum"] += np.square(
        actual
    ).sum()

    accumulator["underprediction_count"] += int(
        np.sum(error < 0)
    )


def calculate_metrics(accumulator):

    n = accumulator["count"]

    if n == 0:
        return {
            "observations": 0,
            "MAE": np.nan,
            "RMSE": np.nan,
            "R2": np.nan,
            "bias": np.nan,
            "underprediction_rate": np.nan
        }

    mae = (
        accumulator["absolute_error_sum"] / n
    )

    rmse = np.sqrt(
        accumulator["squared_error_sum"] / n
    )

    mean_actual = (
        accumulator["actual_sum"] / n
    )

    total_sum_squares = (
        accumulator["actual_squared_sum"]
        - n * mean_actual ** 2
    )

    if total_sum_squares > 0:

        r2 = (
            1
            - accumulator["squared_error_sum"]
            / total_sum_squares
        )

    else:
        r2 = np.nan

    bias = (
        accumulator["error_sum"] / n
    )

    underprediction_rate = (
        100
        * accumulator["underprediction_count"]
        / n
    )

    return {
        "observations": n,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "bias": bias,
        "underprediction_rate": underprediction_rate
    }


def get_band(value):

    for name, lower, upper in CONCENTRATION_BANDS:

        if lower <= value < upper:
            return name

    return None


# ============================================================
# 3. CHECK INPUT FILES AND SKLEARN SUPPORT
# ============================================================

print_section("INPUT VALIDATION")

for dataset_name, config in DATASETS.items():

    sample_directory = os.path.join(
        SAMPLE_DIR,
        config["sample_dir"]
    )

    for experiment, experiment_config in EXPERIMENTS.items():

        sample_path = os.path.join(
            sample_directory,
            experiment_config["filename"]
        )

        check_file(sample_path)

        print(
            f"{dataset_name} {experiment}: SAMPLE FOUND"
        )

    check_file(config["validation"])

    print(
        f"{dataset_name}: VALIDATION FOUND"
    )


fit_parameters = inspect.signature(
    HistGradientBoostingRegressor.fit
).parameters

if "sample_weight" not in fit_parameters:

    raise RuntimeError(
        "This scikit-learn version does not support "
        "sample_weight in HistGradientBoostingRegressor.fit. "
        "Do not silently omit the weights. Check your "
        "scikit-learn version before continuing."
    )


print("\nSoftware versions")
print("scikit-learn:", sklearn.__version__)
print("pandas:", pd.__version__)
print("numpy:", np.__version__)
print("DuckDB:", duckdb.__version__)


# ============================================================
# 4. DUCKDB CONNECTION
# ============================================================

con = duckdb.connect()

con.execute("SET memory_limit = '4GB'")
con.execute("SET threads = 4")

con.execute(
    "SET temp_directory = "
    + sql_string(TEMP_DIR.replace("\\", "/"))
)


# ============================================================
# 5. TRAIN ONE HGB EXPERIMENT
# ============================================================

def train_model(sample_path, use_weights):

    print("\nLoading training sample...")

    train_df = pd.read_parquet(sample_path)

    required = FEATURES + [TARGET]

    if use_weights:
        required.append("sample_weight")

    missing = [
        column for column in required
        if column not in train_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing training columns: {missing}"
        )

    if len(train_df) != 300_000:

        raise ValueError(
            f"Expected 300,000 training rows, "
            f"received {len(train_df):,}"
        )

    X_train = train_df[FEATURES].copy()

    y_train = pd.to_numeric(
        train_df[TARGET],
        errors="raise"
    ).to_numpy(dtype=np.float64)

    if not np.isfinite(y_train).all():

        raise ValueError(
            "Non-finite training target values found."
        )

    if (y_train < 0).any():

        raise ValueError(
            "Negative training targets found."
        )

    sample_weights = None

    if use_weights:

        sample_weights = pd.to_numeric(
            train_df["sample_weight"],
            errors="raise"
        ).to_numpy(dtype=np.float64)

        if not np.isfinite(sample_weights).all():

            raise ValueError(
                "Non-finite sample weights found."
            )

        if (sample_weights <= 0).any():

            raise ValueError(
                "Non-positive sample weights found."
            )

    # --------------------------------------------------------
    # Preprocessing
    # --------------------------------------------------------

    imputer = SimpleImputer(
        strategy="median"
    )

    X_train = imputer.fit_transform(
        X_train
    )

    # --------------------------------------------------------
    # Model training
    # --------------------------------------------------------

    model = make_model()

    print("\nHGB configuration")
    print(json.dumps(HGB_PARAMETERS, indent=4))

    print("\nWeighted training:", use_weights)

    if use_weights:

        model.fit(
            X_train,
            y_train,
            sample_weight=sample_weights
        )

    else:

        model.fit(
            X_train,
            y_train
        )

    return model, imputer, train_df


# ============================================================
# 6. STREAMING VALIDATION
# ============================================================

def evaluate_model(
    dataset_name,
    experiment,
    model,
    imputer,
    validation_path
):

    print("\nStarting streaming validation...")

    validation_sql = sql_string(
        validation_path.replace("\\", "/")
    )

    selected_columns = (
        FEATURES
        + [TARGET]
        + SITE_COLUMNS
    )

    column_sql = ", ".join(
        f'"{column}"'
        for column in selected_columns
    )

    query = f"""
        SELECT {column_sql}

        FROM read_parquet({validation_sql})
    """

    reader = con.execute(
        query
    ).fetch_record_batch(
        rows_per_batch=BATCH_SIZE
    )

    global_metrics = create_empty_metrics()

    band_metrics = {
        name: create_empty_metrics()
        for name, _, _ in CONCENTRATION_BANDS
    }

    site_metrics = defaultdict(
        create_empty_metrics
    )

    diagnostic_rows = []

    processed = 0

    for batch_number, record_batch in enumerate(
        reader,
        start=1
    ):

        batch_df = record_batch.to_pandas()

        # Validate targets.
        if batch_df[TARGET].isna().any():

            raise ValueError(
                "Missing validation targets detected."
            )

        if batch_df[FEATURES].isna().all().all():

            raise ValueError(
                "All validation features are missing."
            )

        y_true = batch_df[TARGET].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(y_true).all():

            raise ValueError(
                "Non-finite validation targets detected."
            )

        if (y_true < 0).any():

            raise ValueError(
                "Negative validation targets detected."
            )

        X_batch = imputer.transform(
            batch_df[FEATURES]
        )

        predictions = model.predict(
            X_batch
        )

        y_pred = np.asarray(
            predictions,
            dtype=np.float64
        )

        update_metrics(
            global_metrics,
            y_true,
            y_pred
        )

        errors = y_pred - y_true
        absolute_errors = np.abs(errors)

        # ----------------------------------------------------
        # Concentration-band metrics
        # ----------------------------------------------------

        for band_name, lower, upper in CONCENTRATION_BANDS:

            mask = (
                (y_true >= lower)
                & (y_true < upper)
            )

            if mask.any():

                update_metrics(
                    band_metrics[band_name],
                    y_true[mask],
                    y_pred[mask]
                )

        # ----------------------------------------------------
        # Site-level metrics
        # ----------------------------------------------------

        site_keys = zip(
            batch_df["state_code"].astype(str),
            batch_df["county_code"].astype(str),
            batch_df["site_num"].astype(str)
        )

        for index, site_key in enumerate(site_keys):

            key = tuple(
                part.zfill(2) if position == 0
                else part.zfill(3) if position == 1
                else part.zfill(4)
                for position, part in enumerate(site_key)
            )

            update_metrics(
                site_metrics[key],
                y_true[index:index + 1],
                y_pred[index:index + 1]
            )

            numeric_key = tuple(
                int(part) for part in key
            )

            if numeric_key in DIAGNOSTIC_SITES:

                diagnostic_rows.append({

                    "dataset": dataset_name,
                    "experiment": experiment,

                    "state_code": key[0],
                    "county_code": key[1],
                    "site_num": key[2],

                    "actual_pm25": y_true[index],

                    "lag_pm25": batch_df[
                        "lag_pm25"
                    ].iloc[index],

                    "predicted_pm25": y_pred[index],

                    "prediction_error": errors[index],

                    "absolute_error": absolute_errors[index]

                })

        processed += len(batch_df)

        print(
            f"Batch {batch_number}: "
            f"{processed:,} validation observations processed."
        )

        del batch_df
        del X_batch
        del y_true
        del y_pred

    # --------------------------------------------------------
    # Global metrics
    # --------------------------------------------------------

    global_result = calculate_metrics(
        global_metrics
    )

    global_result["dataset"] = dataset_name
    global_result["experiment"] = experiment

    # --------------------------------------------------------
    # Concentration-band report
    # --------------------------------------------------------

    band_rows = []

    for band_name, _, _ in CONCENTRATION_BANDS:

        result = calculate_metrics(
            band_metrics[band_name]
        )

        result["dataset"] = dataset_name
        result["experiment"] = experiment
        result["concentration_band"] = band_name

        band_rows.append(result)

    # --------------------------------------------------------
    # Site-level report
    # --------------------------------------------------------

    site_rows = []

    for site_key, accumulator in site_metrics.items():

        result = calculate_metrics(
            accumulator
        )

        result["dataset"] = dataset_name
        result["experiment"] = experiment

        result["state_code"] = site_key[0]
        result["county_code"] = site_key[1]
        result["site_num"] = site_key[2]

        site_rows.append(result)

    site_df = pd.DataFrame(
        site_rows
    )

    diagnostic_df = pd.DataFrame(
        diagnostic_rows
    )

    if processed == 0:

        raise RuntimeError(
            "No validation observations were processed."
        )

    print(
        f"\nTotal validation observations: {processed:,}"
    )

    return (
        global_result,
        pd.DataFrame(band_rows),
        site_df,
        diagnostic_df
    )


# ============================================================
# 7. RUN ALL EXPERIMENTS
# ============================================================

global_results = []
band_results = []
site_results = []
diagnostic_results = []

try:

    for dataset_name, config in DATASETS.items():

        print_section(
            f"DATASET: {dataset_name}"
        )

        sample_directory = os.path.join(
            SAMPLE_DIR,
            config["sample_dir"]
        )

        validation_path = config["validation"]

        for experiment, experiment_config in EXPERIMENTS.items():

            print_section(
                f"{dataset_name} - {experiment}"
            )

            sample_path = os.path.join(
                sample_directory,
                experiment_config["filename"]
            )

            use_weights = experiment_config[
                "use_weights"
            ]

            model, imputer, train_df = train_model(
                sample_path,
                use_weights
            )

            (
                global_result,
                band_df,
                site_df,
                diagnostic_df
            ) = evaluate_model(
                dataset_name,
                experiment,
                model,
                imputer,
                validation_path
            )

            global_results.append(
                global_result
            )

            band_results.append(
                band_df
            )

            site_results.append(
                site_df
            )

            if not diagnostic_df.empty:

                diagnostic_results.append(
                    diagnostic_df
                )

            print("\nGLOBAL PERFORMANCE")

            print(
                pd.DataFrame(
                    [global_result]
                ).to_string(index=False)
            )

            print("\nCONCENTRATION-BAND PERFORMANCE")

            print(
                band_df.to_string(index=False)
            )

            print("\nSITE-LEVEL PERFORMANCE SUMMARY")

            if not site_df.empty:

                print(
                    site_df[
                        ["MAE", "RMSE", "R2", "bias"]
                    ].describe().to_string()
                )

            # Release model and training objects.
            del model
            del imputer
            del train_df

    # ========================================================
    # 8. SAVE COMBINED REPORTS
    # ========================================================

    print_section(
        "SAVING EXPERIMENT RESULTS"
    )

    global_df = pd.DataFrame(
        global_results
    )

    bands_df = pd.concat(
        band_results,
        ignore_index=True
    )

    sites_df = pd.concat(
        site_results,
        ignore_index=True
    )

    global_path = os.path.join(
        OUTPUT_DIR,
        "rare_event_hgb_global_metrics.csv"
    )

    bands_path = os.path.join(
        OUTPUT_DIR,
        "rare_event_hgb_concentration_bands.csv"
    )

    sites_path = os.path.join(
        OUTPUT_DIR,
        "rare_event_hgb_per_site_metrics.csv"
    )

    global_df.to_csv(
        global_path,
        index=False
    )

    bands_df.to_csv(
        bands_path,
        index=False
    )

    sites_df.to_csv(
        sites_path,
        index=False
    )

    if diagnostic_results:

        diagnostics_df = pd.concat(
            diagnostic_results,
            ignore_index=True
        )

        diagnostics_path = os.path.join(
            OUTPUT_DIR,
            "rare_event_hgb_site_diagnostics.csv"
        )

        diagnostics_df.to_csv(
            diagnostics_path,
            index=False
        )

        print(
            "Site diagnostics saved:",
            diagnostics_path
        )

    # ========================================================
    # 9. DISPLAY FINAL COMPARISON
    # ========================================================

    print_section(
        "FINAL GLOBAL PERFORMANCE COMPARISON"
    )

    display_columns = [
        "dataset",
        "experiment",
        "observations",
        "MAE",
        "RMSE",
        "R2",
        "bias",
        "underprediction_rate"
    ]

    print(
        global_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print_section(
        "FINAL CONCENTRATION-BAND COMPARISON"
    )

    print(
        bands_df[
            [
                "dataset",
                "experiment",
                "concentration_band",
                "observations",
                "MAE",
                "RMSE",
                "underprediction_rate"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # ========================================================
    # 10. SAVE EXPERIMENT CONFIGURATION
    # ========================================================

    experiment_config = {

        "training_period": "2024-01-01 to 2024-09-30",

        "validation_period": "2024-10-01 to 2024-12-31",

        "target": TARGET,

        "features": FEATURES,

        "sample_size": 300000,

        "experiments": EXPERIMENTS,

        "hgb_parameters": HGB_PARAMETERS,

        "batch_size": BATCH_SIZE,

        "scikit_learn_version": sklearn.__version__,

        "duckdb_version": duckdb.__version__,

        "validation_data_modified": False,

        "original_training_data_modified": False

    }

    config_path = os.path.join(
        OUTPUT_DIR,
        "rare_event_hgb_experiment_config.json"
    )

    with open(
        config_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            experiment_config,
            file,
            indent=4
        )

    # ========================================================
    # 11. FINAL SUMMARY
    # ========================================================

    print_section(
        "EXPERIMENTS COMPLETED SUCCESSFULLY"
    )

    print("Six HGB model experiments completed.")

    print("\nGlobal metrics:")
    print(global_path)

    print("\nConcentration-band metrics:")
    print(bands_path)

    print("\nSite-level metrics:")
    print(sites_path)

    print("\nConfiguration:")
    print(config_path)

    print("\nOriginal training datasets were not modified.")
    print("Original validation datasets were not modified.")

finally:

    con.close()
