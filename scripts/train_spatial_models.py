
from pathlib import Path
import sys
import json
import gc

import duckdb
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PRIMARY_TRAIN = ROOT / "data/processed/spatial_dataset/spatial_train_2024.parquet"
PRIMARY_TEST = ROOT / "data/processed/spatial_dataset/spatial_test_2024.parquet"

SENS_TRAIN = ROOT / "data/processed/spatial_sensitivity/spatial_train_2024_sensitivity.parquet"
SENS_TEST = ROOT / "data/processed/spatial_sensitivity/spatial_test_2024_sensitivity.parquet"

OUTPUT = ROOT / "reports/spatial_modeling"
OUTPUT.mkdir(parents=True, exist_ok=True)

TARGET = "target_pm25"
FEATURES = ["hour", "day_of_week", "month", "latitude", "longitude"]
CATEGORICAL = ["hour", "day_of_week", "month"]
NUMERIC = ["latitude", "longitude"]

RANDOM_STATE = 42

# Train the nonlinear model on a sample to limit RAM use.
HGB_SAMPLE_SIZE = 300_000


# ============================================================
# 2. VALIDATE INPUT FILES
# ============================================================

required_files = [
    PRIMARY_TRAIN,
    PRIMARY_TEST,
    SENS_TRAIN,
    SENS_TEST,
]

missing = [str(p) for p in required_files if not p.exists()]

if missing:
    raise FileNotFoundError(
        "Missing required files:\n" + "\n".join(missing)
    )


# ============================================================
# 3. DATA LOADING
# ============================================================

def sql_path(path):
    return str(path).replace("\\", "/").replace("'", "''")


def load_features(con, path, include_site_keys=False):
    """
    Read only permitted predictors and the target.
    Site identifiers are included only for evaluation/reporting.
    They are never model predictors.
    """
    columns = f"""
        CAST(target_pm25 AS DOUBLE) AS target_pm25,
        CAST(hour AS INTEGER) AS hour,
        CAST(day_of_week AS INTEGER) AS day_of_week,
        CAST(month AS INTEGER) AS month,
        CAST(latitude AS DOUBLE) AS latitude,
        CAST(longitude AS DOUBLE) AS longitude
    """

    if include_site_keys:
        columns += """
        , state_key, county_key, site_key, spatial_split
        """

    return con.execute(f"""
        SELECT {columns}
        FROM read_parquet('{sql_path(path)}')
    """).df()


def sample_training_data(df, limit):
    if len(df) <= limit:
        return df
    return df.sample(n=limit, random_state=RANDOM_STATE).reset_index(drop=True)


# ============================================================
# 4. MODEL PIPELINES
# ============================================================

def make_ridge_model():
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    preprocessing = ColumnTransformer([
        ("time", categorical_pipeline, CATEGORICAL),
        ("coordinates", numeric_pipeline, NUMERIC),
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", Ridge(alpha=10.0, solver="lsqr")),
    ])


def make_hgb_model():
    preprocessing = ColumnTransformer([
        ("features", SimpleImputer(strategy="median"), FEATURES),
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
# 5. EVALUATION FUNCTIONS
# ============================================================

def calculate_metrics(y_true, y_pred):
    return {
        "n": len(y_true),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def evaluate_model(
    model_name,
    experiment,
    y_true,
    y_pred,
    test_df,
    metrics_rows,
    site_rows,
    prediction_rows,
):
    scores = calculate_metrics(y_true, y_pred)
    scores["model"] = model_name
    scores["experiment"] = experiment
    metrics_rows.append(scores)

    # Save individual predictions with their site identifiers.
    predictions = test_df[
        ["state_key", "county_key", "site_key"]
    ].copy()

    predictions["actual"] = y_true
    predictions["predicted"] = y_pred
    predictions["residual"] = y_true - y_pred
    predictions["model"] = model_name
    predictions["experiment"] = experiment

    prediction_rows.append(predictions)

    # Calculate metrics separately for each held-out site.
    for site, group in predictions.groupby(
        ["state_key", "county_key", "site_key"],
        sort=False,
    ):
        actual = group["actual"].to_numpy()
        predicted = group["predicted"].to_numpy()

        site_mae = mean_absolute_error(actual, predicted)
        site_rmse = np.sqrt(mean_squared_error(actual, predicted))

        site_r2 = (
            r2_score(actual, predicted)
            if len(actual) > 1 and np.unique(actual).size > 1
            else np.nan
        )

        site_rows.append({
            "state_key": site[0],
            "county_key": site[1],
            "site_key": site[2],
            "model": model_name,
            "experiment": experiment,
            "n": len(group),
            "MAE": site_mae,
            "RMSE": site_rmse,
            "R2": site_r2,
        })


# ============================================================
# 6. MAIN
# ============================================================

def main():
    print("=" * 72)
    print("EPA PM2.5 SPATIAL GENERALISATION MODELLING")
    print("=" * 72)

    print("\nPermitted predictors:", FEATURES)
    print("Target:", TARGET)
    print("Site IDs are excluded from model predictors.")

    con = duckdb.connect()
    con.execute("SET threads = 4")

    print("\nLoading primary training data...")
    primary_train = load_features(con, PRIMARY_TRAIN)
    print(f"Rows: {len(primary_train):,}")

    print("Loading primary test data...")
    primary_test = load_features(con, PRIMARY_TEST, True)
    print(f"Rows: {len(primary_test):,}")

    print("Loading sensitivity training data...")
    sensitivity_train = load_features(con, SENS_TRAIN)
    print(f"Rows: {len(sensitivity_train):,}")

    print("Loading sensitivity test data...")
    sensitivity_test = load_features(con, SENS_TEST, True)
    print(f"Rows: {len(sensitivity_test):,}")

    con.close()

    # Validate targets.
    for name, df in [
        ("primary_train", primary_train),
        ("primary_test", primary_test),
        ("sensitivity_train", sensitivity_train),
        ("sensitivity_test", sensitivity_test),
    ]:
        if df[TARGET].isna().any():
            raise ValueError(f"{name} contains missing target values.")
        if (df[TARGET] < 0).any():
            raise ValueError(f"{name} contains negative target values.")

    X_primary_train = primary_train[FEATURES]
    y_primary_train = primary_train[TARGET].to_numpy()

    X_sens_train = sensitivity_train[FEATURES]
    y_sens_train = sensitivity_train[TARGET].to_numpy()

    X_primary_test = primary_test[FEATURES]
    y_primary_test = primary_test[TARGET].to_numpy()

    X_sens_test = sensitivity_test[FEATURES]
    y_sens_test = sensitivity_test[TARGET].to_numpy()

    metrics_rows = []
    site_rows = []
    prediction_rows = []

    # --------------------------------------------------------
    # MODEL 1: TRAINING-MEAN BASELINE
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("MODEL 1: TRAINING-MEAN BASELINE")
    print("=" * 72)

    primary_mean = float(np.mean(y_primary_train))
    sensitivity_mean = float(np.mean(y_sens_train))

    evaluate_model(
        "TrainingMeanBaseline",
        "primary_model_on_primary_test",
        y_primary_test,
        np.full(len(y_primary_test), primary_mean),
        primary_test,
        metrics_rows, site_rows, prediction_rows,
    )

    evaluate_model(
        "TrainingMeanBaseline",
        "primary_model_on_clean_test",
        y_sens_test,
        np.full(len(y_sens_test), primary_mean),
        sensitivity_test,
        metrics_rows, site_rows, prediction_rows,
    )

    evaluate_model(
        "TrainingMeanBaseline",
        "sensitivity_model_on_clean_test",
        y_sens_test,
        np.full(len(y_sens_test), sensitivity_mean),
        sensitivity_test,
        metrics_rows, site_rows, prediction_rows,
    )

    print(f"Primary training mean: {primary_mean:.4f}")
    print(f"Sensitivity training mean: {sensitivity_mean:.4f}")

    # --------------------------------------------------------
    # MODEL 2: RIDGE REGRESSION
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("MODEL 2: RIDGE REGRESSION")
    print("=" * 72)

    ridge_primary = make_ridge_model()
    print("Fitting Ridge on primary training data...")
    ridge_primary.fit(X_primary_train, y_primary_train)

    pred = ridge_primary.predict(X_primary_test)

    evaluate_model(
        "Ridge",
        "primary_model_on_primary_test",
        y_primary_test,
        pred,
        primary_test,
        metrics_rows, site_rows, prediction_rows,
    )

    pred = ridge_primary.predict(X_sens_test)

    evaluate_model(
        "Ridge",
        "primary_model_on_clean_test",
        y_sens_test,
        pred,
        sensitivity_test,
        metrics_rows, site_rows, prediction_rows,
    )

    del ridge_primary
    gc.collect()

    ridge_sens = make_ridge_model()
    print("Fitting Ridge on sensitivity training data...")
    ridge_sens.fit(X_sens_train, y_sens_train)

    pred = ridge_sens.predict(X_sens_test)

    evaluate_model(
        "Ridge",
        "sensitivity_model_on_clean_test",
        y_sens_test,
        pred,
        sensitivity_test,
        metrics_rows, site_rows, prediction_rows,
    )

    del ridge_sens
    gc.collect()

    # --------------------------------------------------------
    # MODEL 3: HISTOGRAM GRADIENT BOOSTING
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("MODEL 3: HISTOGRAM GRADIENT BOOSTING")
    print("=" * 72)

    hgb_primary_df = sample_training_data(
        primary_train, HGB_SAMPLE_SIZE
    )

    hgb_sens_df = sample_training_data(
        sensitivity_train, HGB_SAMPLE_SIZE
    )

    print(f"Primary nonlinear training sample: {len(hgb_primary_df):,}")

    hgb_primary = make_hgb_model()
    hgb_primary.fit(
        hgb_primary_df[FEATURES],
        hgb_primary_df[TARGET].to_numpy(),
    )

    pred = hgb_primary.predict(X_primary_test)

    evaluate_model(
        "HistGradientBoosting",
        "primary_model_on_primary_test",
        y_primary_test,
        pred,
        primary_test,
        metrics_rows, site_rows, prediction_rows,
    )

    pred = hgb_primary.predict(X_sens_test)

    evaluate_model(
        "HistGradientBoosting",
        "primary_model_on_clean_test",
        y_sens_test,
        pred,
        sensitivity_test,
        metrics_rows, site_rows, prediction_rows,
    )

    del hgb_primary
    gc.collect()

    print(f"Sensitivity nonlinear training sample: {len(hgb_sens_df):,}")

    hgb_sens = make_hgb_model()
    hgb_sens.fit(
        hgb_sens_df[FEATURES],
        hgb_sens_df[TARGET].to_numpy(),
    )

    pred = hgb_sens.predict(X_sens_test)

    evaluate_model(
        "HistGradientBoosting",
        "sensitivity_model_on_clean_test",
        y_sens_test,
        pred,
        sensitivity_test,
        metrics_rows, site_rows, prediction_rows,
    )

    del hgb_sens
    gc.collect()

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("SAVING RESULTS")
    print("=" * 72)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df = metrics_df[
        ["experiment", "model", "n", "MAE", "RMSE", "R2"]
    ]

    site_df = pd.DataFrame(site_rows)
    predictions_df = pd.concat(
        prediction_rows,
        ignore_index=True,
    )

    metrics_file = OUTPUT / "spatial_model_metrics.csv"
    site_file = OUTPUT / "spatial_per_site_metrics.csv"
    predictions_file = OUTPUT / "spatial_predictions.csv"
    config_file = OUTPUT / "spatial_modeling_config.json"
    report_file = OUTPUT / "spatial_modeling_summary.txt"

    metrics_df.to_csv(metrics_file, index=False)
    site_df.to_csv(site_file, index=False)
    predictions_df.to_csv(predictions_file, index=False)

    config = {
        "target": TARGET,
        "features": FEATURES,
        "excluded_model_features": [
            "state_key", "county_key", "site_key", "spatial_split"
        ],
        "random_state": RANDOM_STATE,
        "hist_gradient_boosting_training_sample": HGB_SAMPLE_SIZE,
        "ridge_alpha": 10.0,
        "evaluation_design": [
            "primary_model_on_primary_test",
            "primary_model_on_clean_test",
            "sensitivity_model_on_clean_test",
        ],
    }

    config_file.write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    report_lines = [
        "EPA PM2.5 SPATIAL GENERALISATION MODELLING",
        "=" * 65,
        f"Primary train rows: {len(primary_train):,}",
        f"Primary test rows: {len(primary_test):,}",
        f"Sensitivity train rows: {len(sensitivity_train):,}",
        f"Sensitivity test rows: {len(sensitivity_test):,}",
        f"Predictors: {', '.join(FEATURES)}",
        "",
        "Metrics:",
        metrics_df.to_string(index=False),
        "",
        "Interpretation guide:",
        "A vs B: same primary-trained model on different test populations.",
        "B vs C: different training populations on the same clean test set.",
        "Site identifiers were not used as predictors.",
        "The nonlinear model was trained on a reproducible sample.",
        "This experiment uses 2024 spatial holdout data, not the 2025 temporal test.",
    ]

    report_file.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print("\nOVERALL METRICS")
    print(metrics_df.to_string(index=False))

    print("\nFiles saved:")
    print(metrics_file)
    print(site_file)
    print(predictions_file)
    print(config_file)
    print(report_file)

    print("\nSpatial modelling run completed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nMODELLING ERROR: {exc}", file=sys.stderr)
        raise
