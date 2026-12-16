
"""
EPA PM2.5 REGIONAL GENERALISATION MODELLING

Experiment:
    10-fold Leave-One-EPA-Region-Out

Default:
    Validation and training confirmation required.

Models:
    1. Training-mean baseline
    2. Ridge Regression
    3. HistGradientBoostingRegressor

The original random spatial experiment is not modified.
"""

from pathlib import Path
import sys
import json
import gc
import argparse

import duckdb
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OBSERVATIONS = (
    ROOT / "data/processed/spatial_region_folds/"
    "epa_region_observations_2024.parquet"
)

MANIFEST = (
    ROOT / "data/processed/spatial_region_folds/"
    "epa_region_fold_manifest_2024.csv"
)

OUTPUT = ROOT / "reports/a12_15_regional_modeling"

PREDICTIONS_DIR = OUTPUT / "predictions"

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

EXPECTED_REGIONS = list(range(1, 11))

EXPECTED_OBSERVATIONS = 7_805_654

EXPECTED_SITES = 923


# ============================================================
# 2. PATH HELPER
# ============================================================

def sql_path(path):

    return (
        str(path)
        .replace("\\", "/")
        .replace("'", "''")
    )


# ============================================================
# 3. MODEL FACTORIES
#    EXACT CONFIGURATION FROM VERIFIED LOCAL SCRIPT
# ============================================================

def make_ridge_model():

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore")
        ),
    ])

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        ),
    ])

    preprocessing = ColumnTransformer([
        (
            "time",
            categorical_pipeline,
            CATEGORICAL
        ),
        (
            "coordinates",
            numeric_pipeline,
            NUMERIC
        ),
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", Ridge(alpha=10.0, solver="lsqr")),
    ])


def make_hgb_model():

    preprocessing = ColumnTransformer([
        (
            "features",
            SimpleImputer(strategy="median"),
            FEATURES
        ),
    ])

    model = HistGradientBoostingRegressor(
        learning_rate=0.08,
        max_iter=100,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=RANDOM_STATE,
        early_stopping=True,
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", model),
    ])


# ============================================================
# 4. HGB TRAINING SAMPLE
# ============================================================

def sample_training_data(df, limit):

    if len(df) <= limit:
        return df

    return df.sample(
        n=limit,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)


# ============================================================
# 5. VALIDATION GATE
# ============================================================

def validate_inputs():

    print("=" * 72)
    print("A12.15 REGIONAL MODEL VALIDATION")
    print("=" * 72)

    if not OBSERVATIONS.exists():
        raise FileNotFoundError(
            f"Missing observations: {OBSERVATIONS}"
        )

    if not MANIFEST.exists():
        raise FileNotFoundError(
            f"Missing manifest: {MANIFEST}"
        )

    print("\nInput files exist.")

    # --------------------------------------------------------
    # Manifest validation
    # --------------------------------------------------------

    manifest = pd.read_csv(MANIFEST)

    required_manifest_columns = {
        "state_code",
        "county_code",
        "site_num",
        "epa_region",
        "held_out_region",
        "fold_id",
    }

    missing = (
        required_manifest_columns
        - set(manifest.columns)
    )

    if missing:
        raise ValueError(
            f"Missing manifest columns: {missing}"
        )

    if len(manifest) != EXPECTED_SITES:
        raise ValueError(
            f"Expected {EXPECTED_SITES} manifest sites; "
            f"found {len(manifest)}."
        )

    if manifest.duplicated([
        "state_code",
        "county_code",
        "site_num",
    ]).any():

        raise ValueError(
            "Duplicate physical sites in manifest."
        )

    manifest["epa_region"] = (
        manifest["epa_region"].astype(int)
    )

    manifest["held_out_region"] = (
        manifest["held_out_region"].astype(int)
    )

    if sorted(
        manifest["epa_region"].unique().tolist()
    ) != EXPECTED_REGIONS:

        raise ValueError(
            "Manifest does not contain EPA regions 1-10."
        )

    if not (
        manifest["epa_region"]
        == manifest["held_out_region"]
    ).all():

        raise ValueError(
            "Incorrect held-out region assignments."
        )

    if manifest["fold_id"].nunique() != 10:

        raise ValueError(
            "Expected exactly 10 fold IDs."
        )

    print("Manifest validation: PASS")
    print("Manifest sites:", len(manifest))

    # --------------------------------------------------------
    # DuckDB connection
    # --------------------------------------------------------

    con = duckdb.connect()

    con.execute("SET threads = 4")

    parquet = sql_path(OBSERVATIONS)
    manifest_path = sql_path(MANIFEST)

    # --------------------------------------------------------
    # Schema validation
    # --------------------------------------------------------

    schema = con.execute(
        f"""
        DESCRIBE
        SELECT *
        FROM read_parquet('{parquet}')
        """
    ).df()

    available_columns = set(
        schema["column_name"].tolist()
    )

    required_columns = {
        TARGET,
        *FEATURES,
        *SITE_KEYS,
        "epa_region",
        "held_out_region",
        "fold_id",
    }

    missing_columns = (
        required_columns - available_columns
    )

    if missing_columns:

        con.close()

        raise ValueError(
            f"Missing Parquet columns: {missing_columns}"
        )

    print("Parquet schema validation: PASS")

    # --------------------------------------------------------
    # Data quality audit
    # --------------------------------------------------------

    totals = con.execute(
        f"""
        SELECT

            COUNT(*) AS observations,

            COUNT(
                DISTINCT (
                    state_key,
                    county_key,
                    site_key
                )
            ) AS physical_sites,

            COUNT(DISTINCT epa_region) AS epa_regions,

            SUM(
                CASE WHEN target_pm25 IS NULL
                THEN 1 ELSE 0 END
            ) AS null_target,

            SUM(
                CASE WHEN
                    hour IS NULL
                    OR day_of_week IS NULL
                    OR month IS NULL
                    OR latitude IS NULL
                    OR longitude IS NULL
                THEN 1 ELSE 0 END
            ) AS null_predictors,

            SUM(
                CASE WHEN
                    state_key IS NULL
                    OR county_key IS NULL
                    OR site_key IS NULL
                    OR epa_region IS NULL
                    OR held_out_region IS NULL
                    OR fold_id IS NULL
                THEN 1 ELSE 0 END
            ) AS null_identifiers,

            SUM(
                CASE WHEN target_pm25 < 0
                THEN 1 ELSE 0 END
            ) AS negative_targets,

            SUM(
                CASE WHEN
                    hour NOT BETWEEN 0 AND 23
                    OR day_of_week NOT BETWEEN 0 AND 6
                    OR month NOT BETWEEN 1 AND 12
                    OR latitude NOT BETWEEN -90 AND 90
                    OR longitude NOT BETWEEN -180 AND 180
                THEN 1 ELSE 0 END
            ) AS invalid_predictors,

            SUM(
                CASE WHEN epa_region <> held_out_region
                THEN 1 ELSE 0 END
            ) AS incorrect_fold_assignments

        FROM read_parquet('{parquet}')
        """
    ).fetchone()

    total_names = [
        "observations",
        "physical_sites",
        "epa_regions",
        "null_target",
        "null_predictors",
        "null_identifiers",
        "negative_targets",
        "invalid_predictors",
        "incorrect_fold_assignments",
    ]

    totals_dict = dict(
        zip(total_names, map(int, totals))
    )

    print("\nDATA QUALITY AUDIT")

    for name, value in totals_dict.items():

        print(f"{name}: {value:,}")

    # --------------------------------------------------------
    # Manifest reconciliation
    # --------------------------------------------------------

    reconciliation = con.execute(
        f"""
        WITH parquet_sites AS (

            SELECT DISTINCT

                CAST(state_key AS BIGINT) AS state_code,
                CAST(county_key AS BIGINT) AS county_code,
                CAST(site_key AS BIGINT) AS site_num,
                CAST(epa_region AS INTEGER) AS epa_region,
                CAST(held_out_region AS INTEGER) AS held_out_region,
                CAST(fold_id AS VARCHAR) AS fold_id

            FROM read_parquet('{parquet}')

        ),

        manifest_sites AS (

            SELECT

                CAST(state_code AS BIGINT) AS state_code,
                CAST(county_code AS BIGINT) AS county_code,
                CAST(site_num AS BIGINT) AS site_num,
                CAST(epa_region AS INTEGER) AS epa_region,
                CAST(held_out_region AS INTEGER) AS held_out_region,
                CAST(fold_id AS VARCHAR) AS fold_id

            FROM read_csv_auto(
                '{manifest_path}',
                header=true
            )

        )

        SELECT

            (
                SELECT COUNT(*)
                FROM parquet_sites
            ),

            (
                SELECT COUNT(*)
                FROM manifest_sites
            ),

            (
                SELECT COUNT(*)
                FROM (
                    SELECT * FROM parquet_sites
                    EXCEPT
                    SELECT * FROM manifest_sites
                )
            ),

            (
                SELECT COUNT(*)
                FROM (
                    SELECT * FROM manifest_sites
                    EXCEPT
                    SELECT * FROM parquet_sites
                )
            )
        """
    ).fetchone()

    reconciliation_dict = {
        "parquet_sites": int(reconciliation[0]),
        "manifest_sites": int(reconciliation[1]),
        "parquet_only": int(reconciliation[2]),
        "manifest_only": int(reconciliation[3]),
    }

    print("\nMANIFEST RECONCILIATION")

    for name, value in reconciliation_dict.items():

        print(f"{name}: {value:,}")

    # --------------------------------------------------------
    # Fold verification
    # --------------------------------------------------------

    fold_results = []

    for region in EXPECTED_REGIONS:

        result = con.execute(
            f"""
            WITH sites AS (

                SELECT DISTINCT
                    state_key,
                    county_key,
                    site_key,
                    epa_region

                FROM read_parquet('{parquet}')

            ),

            training AS (

                SELECT *
                FROM sites
                WHERE epa_region <> ?

            ),

            testing AS (

                SELECT *
                FROM sites
                WHERE epa_region = ?

            )

            SELECT

                (
                    SELECT COUNT(*)
                    FROM training
                ),

                (
                    SELECT COUNT(*)
                    FROM testing
                ),

                (
                    SELECT COUNT(*)
                    FROM (
                        SELECT
                            state_key,
                            county_key,
                            site_key
                        FROM training

                        INTERSECT

                        SELECT
                            state_key,
                            county_key,
                            site_key
                        FROM testing
                    )
                ),

                (
                    SELECT COUNT(DISTINCT epa_region)
                    FROM training
                ),

                (
                    SELECT COUNT(DISTINCT epa_region)
                    FROM testing
                )

            """,
            [region, region]
        ).fetchone()

        train_sites = int(result[0])
        test_sites = int(result[1])
        overlap = int(result[2])
        train_regions = int(result[3])
        test_regions = int(result[4])

        passed = (
            train_sites > 0
            and test_sites > 0
            and overlap == 0
            and train_regions == 9
            and test_regions == 1
        )

        fold_results.append({
            "held_out_region": region,
            "training_sites": train_sites,
            "testing_sites": test_sites,
            "site_overlap": overlap,
            "training_regions": train_regions,
            "testing_regions": test_regions,
            "status": "PASS" if passed else "FAIL",
        })

    # --------------------------------------------------------
    # Regional observation summary
    # --------------------------------------------------------

    region_summary = con.execute(
        f"""
        SELECT

            epa_region,
            held_out_region,
            fold_id,

            COUNT(*) AS observations,

            COUNT(
                DISTINCT (
                    state_key,
                    county_key,
                    site_key
                )
            ) AS physical_sites

        FROM read_parquet('{parquet}')

        GROUP BY
            epa_region,
            held_out_region,
            fold_id

        ORDER BY epa_region
        """
    ).df()

    con.close()

    folds = pd.DataFrame(fold_results)

    print("\nFOLD VERIFICATION")
    print(folds.to_string(index=False))

    print("\nREGIONAL OBSERVATION SUMMARY")
    print(region_summary.to_string(index=False))

    # --------------------------------------------------------
    # Final validation decision
    # --------------------------------------------------------

    quality_pass = (
        totals_dict["observations"] == EXPECTED_OBSERVATIONS
        and totals_dict["physical_sites"] == EXPECTED_SITES
        and totals_dict["epa_regions"] == 10
        and totals_dict["null_target"] == 0
        and totals_dict["null_predictors"] == 0
        and totals_dict["null_identifiers"] == 0
        and totals_dict["negative_targets"] == 0
        and totals_dict["invalid_predictors"] == 0
        and totals_dict["incorrect_fold_assignments"] == 0
    )

    reconciliation_pass = (
        reconciliation_dict["parquet_sites"] == EXPECTED_SITES
        and reconciliation_dict["manifest_sites"] == EXPECTED_SITES
        and reconciliation_dict["parquet_only"] == 0
        and reconciliation_dict["manifest_only"] == 0
    )

    folds_pass = (
        len(folds) == 10
        and (folds["status"] == "PASS").all()
    )

    passed = (
        quality_pass
        and reconciliation_pass
        and folds_pass
        and len(region_summary) == 10
    )

    # --------------------------------------------------------
    # Save validation reports
    # --------------------------------------------------------

    OUTPUT.mkdir(parents=True, exist_ok=True)

    region_summary.to_csv(
        OUTPUT / "validation_region_summary.csv",
        index=False,
    )

    folds.to_csv(
        OUTPUT / "validation_fold_checks.csv",
        index=False,
    )

    report = {
        "validation_status": (
            "PASS" if passed else "FAIL"
        ),
        "observations": totals_dict,
        "manifest_reconciliation": reconciliation_dict,
        "fold_checks": fold_results,
        "training_started": False,
    }

    (OUTPUT / "validation_report.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)

    print(
        "VALIDATION STATUS:",
        "PASS" if passed else "FAIL"
    )

    print("MODEL TRAINING STARTED: NO")

    print("=" * 72)

    if not passed:

        raise RuntimeError(
            "Validation failed. Training is blocked."
        )

    return report


# ============================================================
# 6. OBSERVATION-LEVEL METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    y_true = np.asarray(
        y_true,
        dtype=np.float64
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.float64
    )

    return {
        "n": int(len(y_true)),

        "MAE": float(
            mean_absolute_error(y_true, y_pred)
        ),

        "RMSE": float(
            np.sqrt(
                mean_squared_error(y_true, y_pred)
            )
        ),

        "R2": (
            float(r2_score(y_true, y_pred))
            if len(y_true) > 1
            and np.unique(y_true).size > 1
            else float("nan")
        ),

        "Mean_Bias": float(
            np.mean(y_pred - y_true)
        ),
    }


# ============================================================
# 7. SITE-LEVEL METRICS
# ============================================================

def calculate_site_metrics(
    frame,
    model_name,
    fold_id,
    held_out_region,
):

    work = frame[SITE_KEYS].copy()

    actual = frame[TARGET].to_numpy(
        dtype=np.float64
    )

    predicted = frame["_prediction"].to_numpy(
        dtype=np.float64
    )

    error = predicted - actual

    work["actual"] = actual
    work["predicted"] = predicted
    work["abs_error"] = np.abs(error)
    work["sq_error"] = error ** 2
    work["actual_squared"] = actual ** 2

    grouped = work.groupby(
        SITE_KEYS,
        sort=False
    )

    result = grouped.agg(
        observations=("actual", "size"),
        MAE=("abs_error", "mean"),
        mean_squared_error=("sq_error", "mean"),
        mean_actual=("actual", "mean"),
        mean_predicted=("predicted", "mean"),
        sum_actual_squared=("actual_squared", "sum"),
    ).reset_index()

    result["RMSE"] = np.sqrt(
        result["mean_squared_error"]
    )

    result["Mean_Bias"] = (
        result["mean_predicted"]
        - result["mean_actual"]
    )

    # Within-site R2.
    result["total_sum_squares"] = (
        result["sum_actual_squared"]
        - result["observations"]
        * result["mean_actual"] ** 2
    )

    result["residual_sum_squares"] = (
        result["mean_squared_error"]
        * result["observations"]
    )

    result["R2"] = np.where(
        (
            (result["observations"] > 1)
            & (result["total_sum_squares"] > 0)
        ),
        1 - (
            result["residual_sum_squares"]
            / result["total_sum_squares"]
        ),
        np.nan,
    )

    result["model"] = model_name
    result["fold_id"] = fold_id
    result["held_out_region"] = held_out_region

    return result.drop(
        columns=[
            "mean_squared_error",
            "mean_actual",
            "mean_predicted",
            "sum_actual_squared",
            "total_sum_squares",
            "residual_sum_squares",
        ]
    )


# ============================================================
# 8. SAVE PREDICTIONS
# ============================================================

def save_predictions(
    con,
    frame,
    fold_id,
    model_name,
    held_out_region,
):

    output_file = PREDICTIONS_DIR / (
        f"predictions_region_{held_out_region:02d}_"
        f"{model_name}.parquet"
    )

    prediction_frame = frame[
        SITE_KEYS
    ].copy()

    prediction_frame["actual"] = (
        frame[TARGET].to_numpy()
    )

    prediction_frame["predicted"] = (
        frame["_prediction"].to_numpy()
    )

    prediction_frame["residual"] = (
        prediction_frame["actual"]
        - prediction_frame["predicted"]
    )

    prediction_frame["model"] = model_name
    prediction_frame["fold_id"] = fold_id
    prediction_frame["held_out_region"] = held_out_region

    con.register(
        "prediction_frame",
        prediction_frame
    )

    output_sql = sql_path(output_file)

    con.execute(
        f"""
        COPY prediction_frame
        TO '{output_sql}'
        (
            FORMAT PARQUET,
            COMPRESSION ZSTD
        )
        """
    )

    con.unregister("prediction_frame")

    return output_file


# ============================================================
# 9. EVALUATION AND SAVING
# ============================================================

def evaluate_and_save(
    con,
    test_df,
    predictions,
    model_name,
    fold_id,
    held_out_region,
):

    evaluation_frame = test_df.copy()

    evaluation_frame["_prediction"] = np.asarray(
        predictions,
        dtype=np.float64
    )

    metrics = calculate_metrics(
        evaluation_frame[TARGET].to_numpy(),
        evaluation_frame["_prediction"].to_numpy(),
    )

    metrics.update({
        "fold_id": fold_id,
        "held_out_region": held_out_region,
        "model": model_name,
    })

    site_results = calculate_site_metrics(
        evaluation_frame,
        model_name,
        fold_id,
        held_out_region,
    )

    prediction_file = save_predictions(
        con,
        evaluation_frame,
        fold_id,
        model_name,
        held_out_region,
    )

    del evaluation_frame

    return metrics, site_results, prediction_file


# ============================================================
# 10. REGIONAL MODEL TRAINING
# ============================================================

def run_training():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    PREDICTIONS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 72)
    print("A12.15 REGIONAL MODEL TRAINING")
    print("10-FOLD LEAVE-ONE-EPA-REGION-OUT")
    print("=" * 72)

    # Mandatory validation before training.
    validation = validate_inputs()

    if validation["validation_status"] != "PASS":

        raise RuntimeError(
            "Training blocked because validation failed."
        )

    con = duckdb.connect()

    con.execute("SET threads = 4")

    parquet = sql_path(OBSERVATIONS)

    metrics_rows = []
    site_frames = []
    sample_rows = []

    # --------------------------------------------------------
    # Ten regional folds
    # --------------------------------------------------------

    for held_out_region in EXPECTED_REGIONS:

        fold_id = (
            f"EPA_REGION_{held_out_region:02d}"
        )

        print("\n" + "=" * 72)
        print(f"FOLD: {fold_id}")
        print("=" * 72)

        columns = ", ".join([
            TARGET,
            *FEATURES,
            *SITE_KEYS,
        ])

        # ----------------------------------------------------
        # Load nine training regions
        # ----------------------------------------------------

        print("\nLoading training observations...")

        train_df = con.execute(
            f"""
            SELECT {columns}

            FROM read_parquet('{parquet}')

            WHERE epa_region <> ?
            """,
            [held_out_region],
        ).df()

        # ----------------------------------------------------
        # Load one held-out region
        # ----------------------------------------------------

        print("Loading held-out observations...")

        test_df = con.execute(
            f"""
            SELECT {columns}

            FROM read_parquet('{parquet}')

            WHERE epa_region = ?
            """,
            [held_out_region],
        ).df()

        if train_df.empty or test_df.empty:

            raise RuntimeError(
                f"{fold_id}: empty training or testing dataset."
            )

        if train_df[TARGET].isna().any():

            raise ValueError(
                f"{fold_id}: missing training targets."
            )

        if test_df[TARGET].isna().any():

            raise ValueError(
                f"{fold_id}: missing testing targets."
            )

        # Explicit site-overlap check before fitting.
        train_site_keys = train_df[
            SITE_KEYS
        ].drop_duplicates()

        test_site_keys = test_df[
            SITE_KEYS
        ].drop_duplicates()

        overlap = train_site_keys.merge(
            test_site_keys,
            on=SITE_KEYS,
            how="inner",
        )

        if not overlap.empty:

            raise RuntimeError(
                f"{fold_id}: physical-site leakage detected."
            )

        print(
            f"Training observations: {len(train_df):,}"
        )

        print(
            f"Testing observations: {len(test_df):,}"
        )

        print(
            f"Training sites: {len(train_site_keys):,}"
        )

        print(
            f"Testing sites: {len(test_site_keys):,}"
        )

        X_train = train_df[FEATURES]
        y_train = train_df[TARGET].to_numpy(
            dtype=np.float64
        )

        X_test = test_df[FEATURES]

        # ----------------------------------------------------
        # MODEL 1: TRAINING-MEAN BASELINE
        # ----------------------------------------------------

        print("\nMODEL 1: TRAINING-MEAN BASELINE")

        training_mean = float(
            np.mean(y_train)
        )

        pred = np.full(
            len(test_df),
            training_mean,
            dtype=np.float64,
        )

        metric, site_result, _ = evaluate_and_save(
            con,
            test_df,
            pred,
            "TrainingMeanBaseline",
            fold_id,
            held_out_region,
        )

        metrics_rows.append(metric)
        site_frames.append(site_result)

        print(
            "Training mean:",
            f"{training_mean:.6f}"
        )

        print(
            "MAE:",
            f"{metric['MAE']:.6f}"
        )

        del pred, site_result
        gc.collect()

        # ----------------------------------------------------
        # MODEL 2: RIDGE REGRESSION
        # ----------------------------------------------------

        print("\nMODEL 2: RIDGE REGRESSION")

        ridge = make_ridge_model()

        print(
            "Fitting Ridge on complete nine-region "
            "training population..."
        )

        ridge.fit(
            X_train,
            y_train,
        )

        pred = ridge.predict(X_test)

        metric, site_result, _ = evaluate_and_save(
            con,
            test_df,
            pred,
            "Ridge",
            fold_id,
            held_out_region,
        )

        metrics_rows.append(metric)
        site_frames.append(site_result)

        print(
            "Ridge MAE:",
            f"{metric['MAE']:.6f}"
        )

        print(
            "Ridge RMSE:",
            f"{metric['RMSE']:.6f}"
        )

        del ridge, pred, site_result
        gc.collect()

        # ----------------------------------------------------
        # MODEL 3: HISTOGRAM GRADIENT BOOSTING
        # ----------------------------------------------------

        print("\nMODEL 3: HISTOGRAM GRADIENT BOOSTING")

        hgb_source = train_df[
            [*FEATURES, TARGET]
        ]

        hgb_sample = sample_training_data(
            hgb_source,
            HGB_SAMPLE_SIZE,
        )

        sample_target = hgb_sample[
            TARGET
        ].to_numpy(dtype=np.float64)

        sample_record = {
            "fold_id": fold_id,
            "held_out_region": held_out_region,
            "sample_size": len(hgb_sample),
            "above_35": int(
                (sample_target > 35).sum()
            ),
            "above_100": int(
                (sample_target > 100).sum()
            ),
            "above_500": int(
                (sample_target > 500).sum()
            ),
            "above_1000": int(
                (sample_target > 1000).sum()
            ),
            "maximum_target": float(
                sample_target.max()
            ),
            "random_state": RANDOM_STATE,
            "sampling_method": (
                "pandas DataFrame.sample"
            ),
        }

        sample_rows.append(sample_record)

        print(
            f"HGB sample size: {len(hgb_sample):,}"
        )

        print(
            f"Sample values >100: "
            f"{sample_record['above_100']:,}"
        )

        print(
            f"Sample values >500: "
            f"{sample_record['above_500']:,}"
        )

        print(
            f"Sample values >1000: "
            f"{sample_record['above_1000']:,}"
        )

        hgb = make_hgb_model()

        print("Fitting HistGradientBoosting...")

        hgb.fit(
            hgb_sample[FEATURES],
            hgb_sample[TARGET].to_numpy(
                dtype=np.float64
            ),
        )

        pred = hgb.predict(X_test)

        metric, site_result, _ = evaluate_and_save(
            con,
            test_df,
            pred,
            "HistGradientBoosting",
            fold_id,
            held_out_region,
        )

        metrics_rows.append(metric)
        site_frames.append(site_result)

        print(
            "HGB MAE:",
            f"{metric['MAE']:.6f}"
        )

        print(
            "HGB RMSE:",
            f"{metric['RMSE']:.6f}"
        )

        # ----------------------------------------------------
        # Release memory before next fold
        # ----------------------------------------------------

        del (
            hgb,
            pred,
            site_result,
            hgb_source,
            hgb_sample,
            sample_target,
            X_train,
            y_train,
            X_test,
            train_df,
            test_df,
            train_site_keys,
            test_site_keys,
            overlap,
        )

        gc.collect()

        print(f"\nCompleted {fold_id}.")

    con.close()

    # ========================================================
    # 11. SAVE FOLD METRICS
    # ========================================================

    print("\nSaving fold metrics...")

    metrics_df = pd.DataFrame(metrics_rows)

    metrics_df = metrics_df[
        [
            "fold_id",
            "held_out_region",
            "model",
            "n",
            "MAE",
            "RMSE",
            "R2",
            "Mean_Bias",
        ]
    ]

    metrics_df.to_csv(
        OUTPUT / "regional_fold_metrics.csv",
        index=False,
    )

    # ========================================================
    # 12. SAVE SITE-LEVEL METRICS
    # ========================================================

    print("Saving site-level metrics...")

    site_df = pd.concat(
        site_frames,
        ignore_index=True,
    )

    site_df.to_csv(
        OUTPUT / "regional_per_site_metrics.csv",
        index=False,
    )

    # ========================================================
    # 13. SAVE HGB SAMPLE AUDIT
    # ========================================================

    sample_df = pd.DataFrame(sample_rows)

    sample_df.to_csv(
        OUTPUT / "regional_hgb_training_sample_audit.csv",
        index=False,
    )

    # ========================================================
    # 14. POOLED OBSERVATION-LEVEL METRICS
    # ========================================================

    print("\nCalculating pooled metrics...")

    pooled_con = duckdb.connect()

    prediction_glob = sql_path(
        PREDICTIONS_DIR / "predictions_region_*.parquet"
    )

    pooled = pooled_con.execute(
        f"""
        WITH predictions AS (

            SELECT *
            FROM read_parquet('{prediction_glob}')

        ),

        model_means AS (

            SELECT
                model,
                AVG(actual) AS mean_actual
            FROM predictions
            GROUP BY model

        )

        SELECT

            p.model,

            COUNT(*) AS n,

            AVG(
                ABS(p.actual - p.predicted)
            ) AS MAE,

            SQRT(
                AVG(
                    POWER(
                        p.actual - p.predicted,
                        2
                    )
                )
            ) AS RMSE,

            AVG(
                p.predicted - p.actual
            ) AS Mean_Bias,

            CASE

                WHEN SUM(
                    POWER(
                        p.actual - m.mean_actual,
                        2
                    )
                ) > 0

                THEN 1 - (

                    SUM(
                        POWER(
                            p.actual - p.predicted,
                            2
                        )
                    )

                    /

                    SUM(
                        POWER(
                            p.actual - m.mean_actual,
                            2
                        )
                    )

                )

                ELSE NULL

            END AS R2

        FROM predictions p

        INNER JOIN model_means m
            ON p.model = m.model

        GROUP BY p.model

        ORDER BY p.model
        """
    ).df()

    pooled_con.close()

    pooled.to_csv(
        OUTPUT / "regional_pooled_metrics.csv",
        index=False,
    )

    # ========================================================
    # 15. CONFIGURATION RECORD
    # ========================================================

    config = {
        "experiment": (
            "Leave-One-EPA-Region-Out"
        ),

        "year": 2024,

        "regions": EXPECTED_REGIONS,

        "target": TARGET,

        "features": FEATURES,

        "excluded_model_features": [
            *SITE_KEYS,
            "epa_region",
            "held_out_region",
            "fold_id",
        ],

        "random_state": RANDOM_STATE,

        "training_mean_baseline": (
            "Calculated separately from each fold's "
            "nine-region training population."
        ),

        "ridge": {
            "alpha": 10.0,
            "solver": "lsqr",
            "categorical_imputer": "most_frequent",
            "onehot_handle_unknown": "ignore",
            "coordinate_imputer": "median",
            "coordinate_scaler": "StandardScaler",
        },

        "hist_gradient_boosting": {
            "learning_rate": 0.08,
            "max_iter": 100,
            "max_leaf_nodes": 31,
            "l2_regularization": 1.0,
            "random_state": RANDOM_STATE,
            "early_stopping": True,
            "sample_size": HGB_SAMPLE_SIZE,
            "sampling_method": (
                "pandas DataFrame.sample"
            ),
        },

        "evaluation": [
            "MAE",
            "RMSE",
            "R2",
            "Mean_Bias",
            "Site_MAE",
            "Site_RMSE",
            "Site_R2",
        ],

        "prediction_storage": (
            "Separate compressed Parquet file "
            "for each fold and model."
        ),

        "validation": validation,
    }

    (OUTPUT / "regional_modeling_config.json").write_text(
        json.dumps(config, indent=4),
        encoding="utf-8",
    )

    # ========================================================
    # 16. SUMMARY REPORT
    # ========================================================

    report_lines = [
        "EPA PM2.5 REGIONAL GENERALISATION MODELLING",
        "=" * 65,

        "Design: 10-fold Leave-One-EPA-Region-Out",

        "Interpretation: unseen administrative EPA-region evaluation",

        "This is not a uniform fixed-distance spatial buffer.",

        "",

        "FOLD METRICS:",

        metrics_df.to_string(index=False),

        "",

        "POOLED OBSERVATION-LEVEL METRICS:",

        pooled.to_string(index=False),

        "",

        "HGB TRAINING SAMPLE AUDIT:",

        sample_df.to_string(index=False),

        "",

        "Site identifiers were used only for evaluation/grouping.",

        "Preprocessing was fitted separately within each training fold.",

        "HGB samples were drawn only from the nine training regions.",

        "Predictions were evaluated only on the held-out region.",
    ]

    (OUTPUT / "regional_modeling_summary.txt").write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    # ========================================================
    # 17. FINAL OUTPUT
    # ========================================================

    print("\n" + "=" * 72)
    print("REGIONAL MODELLING COMPLETED")
    print("=" * 72)

    print("\nFOLD METRICS")

    print(
        metrics_df.to_string(index=False)
    )

    print("\nPOOLED METRICS")

    print(
        pooled.to_string(index=False)
    )

    print("\nHGB SAMPLE AUDIT")

    print(
        sample_df.to_string(index=False)
    )

    print("\nOUTPUT DIRECTORY:")

    print(OUTPUT)

    print("\nREGIONAL MODELLING RUN COMPLETED.")


# ============================================================
# 18. MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "EPA PM2.5 regional generalisation experiment"
        )
    )

    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Run validation without model training.",
    )

    args = parser.parse_args()

    try:

        if args.validate_only:

            result = validate_inputs()

            print("\nVALIDATION PASSED")

            print(
                json.dumps(
                    result,
                    indent=4
                )
            )

            print("\nNo models were trained.")

            return

        print("\nWARNING: This will train models across")
        print("ten EPA-region folds.")

        confirmation = input(
            "\nType TRAIN to continue: "
        )

        if confirmation != "TRAIN":

            print(
                "\nTraining cancelled. "
                "No models were fitted."
            )

            return

        run_training()

    except Exception as exc:

        print(
            f"\nREGIONAL MODELLING ERROR: {exc}",
            file=sys.stderr,
        )

        raise


if __name__ == "__main__":

    main()
