
from pathlib import Path
import json
import time

import duckdb
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\EPA_Air_Quality_Research")

DATA_DIR = ROOT / "data" / "processed" / "matched_temporal_dataset"
REPORT_DIR = ROOT / "reports" / "matched_temporal_models"
ARTIFACT_DIR = ROOT / "artifacts" / "matched_temporal_models"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA_DIR / "matched_train_2024.parquet"

TEST_FILES = {
    "2025_shared_sites":
        DATA_DIR / "matched_test_2025_shared.parquet",

    "2025_new_sites":
        DATA_DIR / "matched_test_2025_new.parquet",
}

FEATURES = [
    "lag_pm25",
    "hour",
    "day_of_week",
    "month",
    "latitude",
    "longitude",
]

TARGET = "target_pm25"

RANDOM_STATE = 42
HGB_SAMPLE_SIZE = 500_000
BATCH_SIZE = 250_000

DUCKDB_MEMORY_LIMIT = "8GB"
DUCKDB_THREADS = 4

# Model settings
RIDGE_ALPHA = 1.0

HGB_PARAMS = {
    "learning_rate": 0.08,
    "max_iter": 150,
    "max_leaf_nodes": 31,
    "l2_regularization": 1.0,
    "early_stopping": True,
    "random_state": RANDOM_STATE,
    "verbose": 0,
}


# ============================================================
# 2. DATABASE CONNECTION
# ============================================================

def create_connection():

    con = duckdb.connect()

    con.execute(
        f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}'"
    )

    con.execute(
        f"SET threads = {DUCKDB_THREADS}"
    )

    return con


# ============================================================
# 3. LOAD FULL TRAINING DATA FOR RIDGE
# ============================================================

def load_training_data(con):

    print("\nLoading 2024 training data for Ridge...")

    query = f"""
        SELECT
            {", ".join(FEATURES)},
            {TARGET}
        FROM read_parquet(?)
    """

    df = con.execute(
        query,
        [str(TRAIN_FILE)]
    ).fetchdf()

    print("Training shape:", df.shape)

    if df.empty:
        raise ValueError("Training dataset is empty.")

    if df.isnull().any().any():
        raise ValueError(
            "Missing values found in training features or target."
        )

    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df[TARGET].to_numpy(dtype=np.float32)

    del df

    return X, y


# ============================================================
# 4. REPRODUCIBLE SAMPLE FOR HISTGRADIENTBOOSTING
# ============================================================

def load_hgb_sample(con):

    print("\nLoading reproducible HGB training sample...")

    query = f"""
        SELECT
            {", ".join(FEATURES)},
            {TARGET}
        FROM read_parquet(?)
        USING SAMPLE reservoir({HGB_SAMPLE_SIZE} ROWS)
        REPEATABLE ({RANDOM_STATE})
    """

    df = con.execute(
        query,
        [str(TRAIN_FILE)]
    ).fetchdf()

    print("HGB sample shape:", df.shape)

    if len(df) != HGB_SAMPLE_SIZE:
        raise ValueError(
            f"Expected {HGB_SAMPLE_SIZE} sample rows, "
            f"but obtained {len(df)}."
        )

    if df.isnull().any().any():
        raise ValueError(
            "Missing values found in HGB training sample."
        )

    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df[TARGET].to_numpy(dtype=np.float32)

    del df

    return X, y


# ============================================================
# 5. METRIC ACCUMULATOR
# ============================================================

class MetricAccumulator:

    def __init__(self):

        self.count = 0
        self.absolute_error = 0.0
        self.squared_error = 0.0
        self.sum_actual = 0.0
        self.sum_actual_squared = 0.0
        self.sum_residual = 0.0

    def update(self, actual, predicted):

        actual = np.asarray(actual, dtype=np.float64)
        predicted = np.asarray(predicted, dtype=np.float64)

        residual = predicted - actual

        self.count += len(actual)

        self.absolute_error += np.abs(residual).sum()
        self.squared_error += np.square(residual).sum()

        self.sum_actual += actual.sum()
        self.sum_actual_squared += np.square(actual).sum()

        self.sum_residual += residual.sum()

    def result(self):

        if self.count == 0:
            raise ValueError("No observations evaluated.")

        mae = self.absolute_error / self.count

        rmse = np.sqrt(
            self.squared_error / self.count
        )

        mean_actual = self.sum_actual / self.count

        total_sum_squares = (
            self.sum_actual_squared
            - self.count * mean_actual ** 2
        )

        if total_sum_squares > 0:
            r2 = (
                1.0
                - self.squared_error / total_sum_squares
            )
        else:
            r2 = float("nan")

        mean_bias = self.sum_residual / self.count

        return {
            "observations": self.count,
            "MAE": float(mae),
            "RMSE": float(rmse),
            "R2": float(r2),
            "Mean_Bias": float(mean_bias),
        }


# ============================================================
# 6. CREATE MODELS
# ============================================================

def create_models():

    ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(
            alpha=RIDGE_ALPHA,
            solver="lsqr"
        )),
    ])

    hgb = HistGradientBoostingRegressor(
        **HGB_PARAMS
    )

    return ridge, hgb


# ============================================================
# 7. BATCHED EVALUATION
# ============================================================

def evaluate_dataset(con, file_path, dataset_name, models):

    print("\n" + "=" * 70)
    print("Evaluating:", dataset_name)
    print("=" * 70)

    accumulators = {
        "Persistence": MetricAccumulator(),
        "Ridge": MetricAccumulator(),
        "HistGradientBoosting": MetricAccumulator(),
    }

    query = f"""
        SELECT
            {", ".join(FEATURES)},
            {TARGET}
        FROM read_parquet(?)
    """

    result = con.execute(
        query,
        [str(file_path)]
    )

    batch_number = 0

    while True:

        batch = result.fetch_df_chunk(BATCH_SIZE)

        if batch is None or batch.empty:
            break

        batch_number += 1

        X = batch[FEATURES].to_numpy(dtype=np.float32)
        y = batch[TARGET].to_numpy(dtype=np.float32)

        if not np.isfinite(X).all():
            raise ValueError(
                f"Invalid feature values in batch {batch_number}."
            )

        if not np.isfinite(y).all():
            raise ValueError(
                f"Invalid target values in batch {batch_number}."
            )

        # Persistence prediction
        persistence_prediction = batch[
            "lag_pm25"
        ].to_numpy(dtype=np.float32)

        accumulators["Persistence"].update(
            y,
            persistence_prediction
        )

        # Ridge prediction
        ridge_prediction = models["Ridge"].predict(X)

        accumulators["Ridge"].update(
            y,
            ridge_prediction
        )

        # HistGradientBoosting prediction
        hgb_prediction = models[
            "HistGradientBoosting"
        ].predict(X)

        accumulators["HistGradientBoosting"].update(
            y,
            hgb_prediction
        )

        print(
            f"Processed batch {batch_number}: "
            f"{len(batch):,} observations"
        )

        del batch, X, y
        del persistence_prediction
        del ridge_prediction, hgb_prediction

    results = []

    for model_name, accumulator in accumulators.items():

        metrics = accumulator.result()

        row = {
            "Dataset": dataset_name,
            "Model": model_name,
            **metrics,
        }

        results.append(row)

        print("\n", model_name)
        print(metrics)

    return results


# ============================================================
# 8. MAIN TRAINING PIPELINE
# ============================================================

def main():

    start_time = time.time()

    print("=" * 70)
    print("MATCHED TEMPORAL PM2.5 MODEL EXPERIMENT")
    print("=" * 70)

    con = create_connection()

    try:

        # ----------------------------------------------------
        # Load data
        # ----------------------------------------------------

        X_train, y_train = load_training_data(con)

        # ----------------------------------------------------
        # Train Ridge using full 2024 training data
        # ----------------------------------------------------

        ridge, hgb = create_models()

        print("\nTraining Ridge Regression...")

        ridge_start = time.time()

        ridge.fit(X_train, y_train)

        print(
            "Ridge training completed in",
            round(time.time() - ridge_start, 2),
            "seconds"
        )

        del X_train, y_train

        # ----------------------------------------------------
        # Train HGB using reproducible sample
        # ----------------------------------------------------

        X_hgb, y_hgb = load_hgb_sample(con)

        print("\nTraining HistGradientBoosting...")

        hgb_start = time.time()

        hgb.fit(X_hgb, y_hgb)

        print(
            "HGB training completed in",
            round(time.time() - hgb_start, 2),
            "seconds"
        )

        del X_hgb, y_hgb

        models = {
            "Ridge": ridge,
            "HistGradientBoosting": hgb,
        }

        # ----------------------------------------------------
        # Save trained models
        # ----------------------------------------------------

        import joblib

        joblib.dump(
            ridge,
            ARTIFACT_DIR / "ridge_model.pkl"
        )

        joblib.dump(
            hgb,
            ARTIFACT_DIR / "hgb_model.pkl"
        )

        print("\nModels saved successfully.")

        # ----------------------------------------------------
        # Evaluate 2025 datasets
        # ----------------------------------------------------

        all_results = []

        for dataset_name, file_path in TEST_FILES.items():

            if not file_path.exists():
                raise FileNotFoundError(file_path)

            dataset_results = evaluate_dataset(
                con,
                file_path,
                dataset_name,
                models
            )

            all_results.extend(dataset_results)

        # ----------------------------------------------------
        # Save results
        # ----------------------------------------------------

        results_df = pd.DataFrame(all_results)

        csv_path = REPORT_DIR / "matched_temporal_results.csv"

        json_path = REPORT_DIR / "matched_temporal_results.json"

        results_df.to_csv(
            csv_path,
            index=False
        )

        results_df.to_json(
            json_path,
            orient="records",
            indent=4
        )

        print("\n" + "=" * 70)
        print("FINAL RESULTS")
        print("=" * 70)

        print(
            results_df.to_string(index=False)
        )

        print("\nResults saved:")
        print(csv_path)
        print(json_path)

        print(
            "\nTotal execution time:",
            round(time.time() - start_time, 2),
            "seconds"
        )

    finally:
        con.close()


if __name__ == "__main__":
    main()
