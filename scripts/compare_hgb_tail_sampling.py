
from pathlib import Path
import gc
import duckdb
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]

TRAIN = ROOT / "data/processed/spatial_dataset/spatial_train_2024.parquet"
TEST = ROOT / "data/processed/spatial_dataset/spatial_test_2024.parquet"

SAMPLE_SIZE = 300_000
RANDOM_STATE = 42
TAIL_THRESHOLD = 100.0

FEATURES = ["hour", "day_of_week", "month", "latitude", "longitude"]
TARGET = "target_pm25"

def load_data(path, include_keys=False):
    con = duckdb.connect()
    con.execute("SET threads = 4")
    p = str(path).replace("\\", "/").replace("'", "''")

    keys = ", state_key, county_key, site_key" if include_keys else ""

    df = con.execute(f"""
        SELECT
            CAST(target_pm25 AS DOUBLE) AS target_pm25,
            CAST(hour AS INTEGER) AS hour,
            CAST(day_of_week AS INTEGER) AS day_of_week,
            CAST(month AS INTEGER) AS month,
            CAST(latitude AS DOUBLE) AS latitude,
            CAST(longitude AS DOUBLE) AS longitude
            {keys}
        FROM read_parquet('{p}')
    """).df()

    con.close()
    return df

def make_model():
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

def report(name, actual, predicted):
    print(f"\n{name}")
    print("Observations:", len(actual))

    if len(actual) == 0:
        print("No observations in this group.")
        return

    print("MAE:", round(mean_absolute_error(actual, predicted), 4))
    print("RMSE:", round(np.sqrt(mean_squared_error(actual, predicted)), 4))
    print("Mean actual:", round(float(np.mean(actual)), 4))
    print("Mean predicted:", round(float(np.mean(predicted)), 4))
    print(
        "Underprediction rate:",
        round(float(np.mean(predicted < actual)), 4)
    )

def evaluate(name, model, test):
    actual = test[TARGET].to_numpy()
    predicted = model.predict(test[FEATURES])

    print(f"\n{'=' * 60}\n{name}")
    report("All test observations", actual, predicted)

    for threshold in [35, 100, 500]:
        mask = actual >= threshold
        report(
            f"Test observations with actual PM2.5 >= {threshold}",
            actual[mask],
            predicted[mask],
        )

    extreme = test.loc[actual >= 100, [
        "state_key", "county_key", "site_key", TARGET
    ]].copy()

    extreme["predicted"] = predicted[actual >= 100]
    extreme["error_prediction_minus_actual"] = (
        extreme["predicted"] - extreme[TARGET]
    )

    print("\nPredictions for test observations >= 100:")
    print(extreme.to_string(index=False))

    return predicted

def main():
    print("Loading primary training data...", flush=True)
    train = load_data(TRAIN)
    print("Training rows:", len(train))

    print("Loading primary test data...", flush=True)
    test = load_data(TEST, include_keys=True)
    print("Test rows:", len(test))

    if len(train) < SAMPLE_SIZE:
        raise ValueError("Training data is smaller than the requested sample.")

    # Experiment A: reproduce the original random sampling method.
    random_sample = train.sample(
        n=SAMPLE_SIZE, random_state=RANDOM_STATE
    ).reset_index(drop=True)

    # Experiment B: retain all >=100 observations, then sample below 100.
    tail = train.loc[train[TARGET] >= TAIL_THRESHOLD]
    ordinary = train.loc[train[TARGET] < TAIL_THRESHOLD]

    if len(tail) > SAMPLE_SIZE:
        raise ValueError("Tail observations exceed the sample-size limit.")

    ordinary_sample = ordinary.sample(
        n=SAMPLE_SIZE - len(tail),
        random_state=RANDOM_STATE,
    )

    tail_sample = pd.concat(
        [tail, ordinary_sample], ignore_index=True
    )

    print("\nTraining sample comparison:")
    for name, sample in [
        ("Random sample", random_sample),
        ("Tail-preserving sample", tail_sample),
    ]:
        print(f"\n{name}: {len(sample):,} rows")
        for threshold in [35, 100, 500, 900]:
            count = int((sample[TARGET] >= threshold).sum())
            print(f"PM2.5 >= {threshold}: {count}")

    print("\nFitting original random-sample model...", flush=True)
    random_model = make_model()
    random_model.fit(
        random_sample[FEATURES],
        random_sample[TARGET].to_numpy(),
    )

    random_predictions = evaluate(
        "EXPERIMENT A: RANDOM SAMPLE", random_model, test
    )

    del random_model, random_sample
    gc.collect()

    print("\nFitting tail-preserving model...", flush=True)
    tail_model = make_model()
    tail_model.fit(
        tail_sample[FEATURES],
        tail_sample[TARGET].to_numpy(),
    )

    tail_predictions = evaluate(
        "EXPERIMENT B: TAIL-PRESERVING SAMPLE", tail_model, test
    )

    comparison = test[[
        "state_key", "county_key", "site_key", TARGET
    ]].copy()

    comparison["random_sample_prediction"] = random_predictions
    comparison["tail_preserving_prediction"] = tail_predictions

    output = ROOT / "reports/spatial_modeling/tail_sampling_comparison.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output, index=False)

    print("\nSaved row-level comparison to:", output)
    print("Original training and test files were not modified.")

if __name__ == "__main__":
    main()
