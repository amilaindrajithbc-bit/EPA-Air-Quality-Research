
"""
EXTREME TEMPORAL PREDICTION ERROR INVESTIGATION
================================================

Training: 2024 EPA PM2.5 data
Testing: 2025 shared-site and new-site datasets

Investigates prediction errors by:
1. Physical monitoring site
2. State
3. County
4. Month
5. Hour
6. Measurement method
7. Qualifier

Reports metrics for:
- All observations
- Actual PM2.5 >= 35

Retains only the top 100 largest absolute-error observations
per dataset/model among observations >= 35.

Does not save all individual predictions.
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

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed" / "temporal_dataset"

OUT = ROOT / "reports" / "temporal_analysis"

OUT.mkdir(parents=True, exist_ok=True)

TRAIN = DATA / "temporal_train_2024.parquet"

TESTS = {
    "2025_shared_sites":
        DATA / "temporal_test_2025_shared_sites.parquet",

    "2025_new_sites":
        DATA / "temporal_test_2025_new_sites.parquet",
}

FEATURES = [
    "hour",
    "day_of_week",
    "month",
    "latitude",
    "longitude"
]

CAT = [
    "hour",
    "day_of_week",
    "month"
]

NUM = [
    "latitude",
    "longitude"
]

TARGET = "target_pm25"

SEED = 42

HGB_N = 300_000

BATCH_SIZE = 100_000

MIN_RAM_GB = 4.5

HIGH_CUTOFF = 35.0

TOP_N = 100


# Metadata columns required for diagnostic analysis.

META = [
    "date_local",
    "time_local",
    "timestamp_local",
    "hour",
    "month",
    "latitude",
    "longitude",
    "state_key",
    "county_key",
    "site_key",
    "state_code",
    "county_code",
    "site_num",
    "poc",
    "method_code",
    "method_name",
    "qualifier",
]


# Physical monitoring sites must use all three keys.

GROUPS = {

    "site": [
        "state_key",
        "county_key",
        "site_key"
    ],

    "state": [
        "state_key"
    ],

    "county": [
        "state_key",
        "county_key"
    ],

    "month": [
        "month"
    ],

    "hour": [
        "hour"
    ],

    "method": [
        "method_code",
        "method_name"
    ],

    "qualifier": [
        "qualifier"
    ],
}


# ============================================================
# 2. VALIDATION AND MEMORY
# ============================================================

def check_inputs():

    ram = (
        psutil.virtual_memory().available / 1024**3
    )

    print(f"Available RAM: {ram:.2f} GB")

    if ram < MIN_RAM_GB:

        raise MemoryError(
            f"Need at least {MIN_RAM_GB:.1f} GB available RAM. "
            "Close unused applications and retry."
        )

    for path in [TRAIN, *TESTS.values()]:

        if not path.exists():

            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    required = set(FEATURES + [TARGET] + META)

    for name, path in TESTS.items():

        available = set(
            pq.ParquetFile(path).schema.names
        )

        missing = required - available

        if missing:

            raise ValueError(
                f"{name} missing columns: {sorted(missing)}"
            )

    print("Input files and diagnostic columns verified.")


# ============================================================
# 3. ORIGINAL MODEL CONFIGURATIONS
# ============================================================

def ridge_pipeline():

    cat_pipe = Pipeline(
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

    num_pipe = Pipeline(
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

    prep = ColumnTransformer(
        transformers=[

            (
                "categorical",
                cat_pipe,
                CAT
            ),

            (
                "numeric",
                num_pipe,
                NUM
            ),

        ]
    )

    return Pipeline(
        steps=[

            (
                "preprocessor",
                prep
            ),

            (
                "regressor",
                Ridge(
                    alpha=10.0,
                    solver="lsqr"
                )
            ),

        ]
    )


def hgb_pipeline():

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

                    random_state=SEED,

                    early_stopping=True,

                )
            ),

        ]
    )


# ============================================================
# 4. TRAIN MODELS
# ============================================================

def train():

    cols = FEATURES + [TARGET]

    print("\nLoading full 2024 training data for Ridge...")

    df = pd.read_parquet(
        TRAIN,
        columns=cols
    )

    if df[cols].isnull().any().any():

        raise ValueError(
            "Missing values found in training data."
        )

    if (df[TARGET] < 0).any():

        raise ValueError(
            "Negative training targets found."
        )

    train_mean = float(
        df[TARGET].mean()
    )

    print(
        f"Training rows: {len(df):,}; "
        f"training mean: {train_mean:.6f}"
    )

    # --------------------------------------------------------
    # Ridge Regression
    # --------------------------------------------------------

    print("\nTraining Ridge Regression...")

    ridge = ridge_pipeline()

    start = time.time()

    ridge.fit(
        df[FEATURES],
        df[TARGET]
    )

    print(
        f"Ridge trained in {time.time()-start:.2f}s"
    )

    del df

    gc.collect()

    # --------------------------------------------------------
    # HistGradientBoosting
    # Original DuckDB reservoir sampling
    # --------------------------------------------------------

    print(
        f"\nSelecting original HGB sample ({HGB_N:,})..."
    )

    path_sql = TRAIN.as_posix().replace(
        "'",
        "''"
    )

    cols_sql = ", ".join(
        f'"{c}"'
        for c in cols
    )

    query = f"""
        SELECT {cols_sql}
        FROM read_parquet('{path_sql}')
        USING SAMPLE reservoir({HGB_N} ROWS)
        REPEATABLE ({SEED})
    """

    with duckdb.connect() as con:

        sample = con.execute(
            query
        ).fetchdf()

    if len(sample) != HGB_N:

        raise ValueError(
            f"Expected {HGB_N} sample rows, "
            f"got {len(sample)}"
        )

    hgb = hgb_pipeline()

    print("\nTraining HistGradientBoosting...")

    start = time.time()

    hgb.fit(
        sample[FEATURES],
        sample[TARGET]
    )

    print(
        f"HGB trained in {time.time()-start:.2f}s"
    )

    del sample

    gc.collect()

    return train_mean, ridge, hgb


# ============================================================
# 5. METRIC ACCUMULATOR
# ============================================================

class Acc:

    def __init__(self):

        self.n = 0

        self.abs = 0.0

        self.sq = 0.0

        self.bias = 0.0

        self.actual = 0.0

        self.pred = 0.0

        self.actual_sq = 0.0

        self.under = 0

        self.over = 0


    def add(self, y, pred):

        y = np.asarray(
            y,
            dtype=np.float64
        )

        pred = np.asarray(
            pred,
            dtype=np.float64
        )

        errors = pred - y

        self.n += len(y)

        self.abs += np.abs(errors).sum()

        self.sq += np.square(errors).sum()

        self.bias += errors.sum()

        self.actual += y.sum()

        self.pred += pred.sum()

        self.actual_sq += np.square(y).sum()

        self.under += int(
            np.count_nonzero(errors < 0)
        )

        self.over += int(
            np.count_nonzero(errors > 0)
        )


    def result(self):

        if not self.n:

            return {
                "observations": 0
            }

        tss = (
            self.actual_sq
            - self.actual**2 / self.n
        )

        r2 = (
            1 - self.sq / tss
            if tss > 0
            else np.nan
        )

        return {

            "observations": self.n,

            "MAE":
                self.abs / self.n,

            "RMSE":
                math.sqrt(self.sq / self.n),

            "R2":
                r2,

            "mean_bias":
                self.bias / self.n,

            "underprediction_count":
                self.under,

            "underprediction_rate_pct":
                100 * self.under / self.n,

            "overprediction_rate_pct":
                100 * self.over / self.n,

            "mean_actual":
                self.actual / self.n,

            "mean_predicted":
                self.pred / self.n,

        }


# ============================================================
# 6. GROUP ACCUMULATION
# ============================================================

def key_tuple(key, ncols):

    if ncols == 1:

        return (key,)

    return tuple(key)


def add_groups(
    batch,
    y,
    pred,
    dataset,
    model,
    accs
):

    scopes = {

        "all_observations":
            np.ones(len(batch), dtype=bool),

        "pm25_ge_35":
            y >= HIGH_CUTOFF,

    }

    for gname, gcols in GROUPS.items():

        for scope, mask in scopes.items():

            if not mask.any():

                continue

            temp = batch.loc[
                mask,
                gcols
            ].copy()

            # Stable handling of missing metadata.

            for column in gcols:

                temp[column] = (
                    temp[column]
                    .astype("object")
                    .where(
                        temp[column].notna(),
                        "<MISSING>"
                    )
                )

            temp["_y"] = y[mask]

            temp["_pred"] = pred[mask]

            grouped = temp.groupby(
                gcols,
                dropna=False,
                sort=False,
                observed=True
            )

            for key, part in grouped:

                k = (
                    dataset,
                    model,
                    gname,
                    scope,
                    key_tuple(key, len(gcols))
                )

                accs.setdefault(
                    k,
                    Acc()
                ).add(
                    part["_y"].to_numpy(),
                    part["_pred"].to_numpy()
                )


# ============================================================
# 7. TOP 100 EXTREME-ERROR OBSERVATIONS
# ============================================================

def add_top(
    batch,
    y,
    pred,
    dataset,
    model,
    current
):

    mask = y >= HIGH_CUTOFF

    if not mask.any():

        return current

    part = batch.loc[mask].copy()

    errors = pred[mask] - y[mask]

    part["dataset"] = dataset

    part["model"] = model

    part["actual_pm25"] = y[mask]

    part["predicted_pm25"] = pred[mask]

    part["prediction_bias"] = errors

    part["absolute_error"] = np.abs(errors)

    cols = [

        "dataset",
        "model",

        "date_local",
        "time_local",
        "timestamp_local",

        "state_key",
        "county_key",
        "site_key",

        "state_code",
        "county_code",
        "site_num",

        "poc",

        "latitude",
        "longitude",

        "method_code",
        "method_name",

        "qualifier",

        "actual_pm25",
        "predicted_pm25",

        "prediction_bias",
        "absolute_error",

    ]

    part = part[cols]

    if current is None:

        combined = part

    else:

        combined = pd.concat(
            [current, part],
            ignore_index=True
        )

    return (
        combined
        .nlargest(
            TOP_N,
            "absolute_error"
        )
        .reset_index(drop=True)
    )


# ============================================================
# 8. EVALUATE DATASET IN BATCHES
# ============================================================

def evaluate(
    path,
    dataset,
    model_name,
    model,
    train_mean,
    accs
):

    cols = FEATURES + [TARGET] + META

    pf = pq.ParquetFile(path)

    top = None

    nrows = 0

    print(
        f"\nEvaluating {dataset} | {model_name}"
    )

    for i, arrow_batch in enumerate(

        pf.iter_batches(
            batch_size=BATCH_SIZE,
            columns=cols
        ),

        start=1

    ):

        batch = arrow_batch.to_pandas()

        if batch[FEATURES + [TARGET]].isnull().any().any():

            raise ValueError(
                f"Missing features/target in batch {i}"
            )

        y = batch[TARGET].to_numpy(
            dtype=np.float64
        )

        if (y < 0).any():

            raise ValueError(
                "Negative PM2.5 target found."
            )

        # ----------------------------------------------------
        # Predictions
        # ----------------------------------------------------

        if model is None:

            pred = np.full(
                len(batch),
                train_mean,
                dtype=np.float64
            )

        else:

            pred = np.asarray(
                model.predict(
                    batch[FEATURES]
                ),
                dtype=np.float64
            )

        if not np.isfinite(pred).all():

            raise ValueError(
                "Non-finite predictions found."
            )

        # ----------------------------------------------------
        # Grouped analysis
        # ----------------------------------------------------

        add_groups(
            batch,
            y,
            pred,
            dataset,
            model_name,
            accs
        )

        # ----------------------------------------------------
        # Top extreme errors
        # ----------------------------------------------------

        top = add_top(
            batch,
            y,
            pred,
            dataset,
            model_name,
            top
        )

        nrows += len(batch)

        if i % 10 == 0:

            ram = (
                psutil.virtual_memory().available
                / 1024**3
            )

            print(
                f"  batches={i}, "
                f"rows={nrows:,}, "
                f"available RAM={ram:.2f} GB"
            )

        del batch, y, pred

        gc.collect()

    print(
        f"Completed {dataset}/{model_name}: "
        f"{nrows:,} rows"
    )

    return top


# ============================================================
# 9. SAVE RESULTS
# ============================================================

def save_results(accs, top_frames):

    rows = {
        name: []
        for name in GROUPS
    }

    for (
        dataset,
        model,
        group,
        scope,
        values
    ), accumulator in accs.items():

        row = {

            "dataset": dataset,

            "model": model,

            "concentration_scope": scope,

        }

        row.update(
            dict(
                zip(
                    GROUPS[group],
                    values
                )
            )
        )

        row.update(
            accumulator.result()
        )

        rows[group].append(row)

    filenames = {

        "site":
            "extreme_error_by_site.csv",

        "state":
            "extreme_error_by_state.csv",

        "county":
            "extreme_error_by_county.csv",

        "month":
            "extreme_error_by_month.csv",

        "hour":
            "extreme_error_by_hour.csv",

        "method":
            "extreme_error_by_method.csv",

        "qualifier":
            "extreme_error_by_qualifier.csv",

    }

    print("\nSaving grouped diagnostic reports...")

    for group, filename in filenames.items():

        frame = pd.DataFrame(
            rows[group]
        )

        if not frame.empty:

            frame = frame.sort_values(

                [
                    "dataset",
                    "model",
                    "concentration_scope",
                    "MAE"
                ],

                ascending=[
                    True,
                    True,
                    True,
                    False
                ],

                na_position="last"

            )

        path = OUT / filename

        frame.to_csv(
            path,
            index=False
        )

        print(
            f"Saved {filename}: {len(frame):,} rows"
        )

    # --------------------------------------------------------
    # Top extreme observations
    # --------------------------------------------------------

    top_path = (
        OUT / "extreme_observations_top100.csv"
    )

    if top_frames:

        top_all = pd.concat(
            top_frames,
            ignore_index=True
        )

    else:

        top_all = pd.DataFrame()

    if not top_all.empty:

        top_all = top_all.sort_values(

            [
                "dataset",
                "model",
                "absolute_error"
            ],

            ascending=[
                True,
                True,
                False
            ]

        )

    top_all.to_csv(
        top_path,
        index=False
    )

    print(
        f"Saved {top_path.name}: "
        f"{len(top_all):,} rows"
    )

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    config = {

        "analysis":
            "Extreme temporal prediction error investigation",

        "training_year": 2024,

        "testing_year": 2025,

        "features": FEATURES,

        "target": TARGET,

        "ridge": {

            "alpha": 10.0,

            "solver": "lsqr",

            "training": "Full 2024 dataset"

        },

        "hgb": {

            "learning_rate": 0.08,

            "max_iter": 100,

            "max_leaf_nodes": 31,

            "l2_regularization": 1.0,

            "random_state": SEED,

            "early_stopping": True,

            "sample_size": HGB_N,

            "sampling":
                "DuckDB reservoir, REPEATABLE (42)"

        },

        "batch_size": BATCH_SIZE,

        "high_concentration_cutoff": HIGH_CUTOFF,

        "top_n_per_dataset_model": TOP_N,

        "site_key": [
            "state_key",
            "county_key",
            "site_key"
        ],

        "bias":
            "Predicted minus actual; negative means underprediction",

        "groupings": GROUPS,

    }

    config_path = (
        OUT / "extreme_error_investigation_config.json"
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
    # Summary report
    # --------------------------------------------------------

    summary_path = (
        OUT / "extreme_error_investigation_summary.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "EXTREME TEMPORAL PREDICTION ERROR INVESTIGATION\n"
        )

        f.write(
            "Training: 2024; testing: 2025\n"
        )

        f.write(
            f"High-concentration cutoff: "
            f"actual PM2.5 >= {HIGH_CUTOFF}\n"
        )

        f.write(
            "Bias = predicted - actual; "
            "negative means underprediction.\n"
        )

        for group in GROUPS:

            f.write(
                f"\n\n{group.upper()}\n"
            )

            f.write(
                pd.DataFrame(
                    rows[group]
                ).to_string(index=False)
            )

        f.write(
            "\n\nTOP EXTREME-ERROR OBSERVATIONS\n"
        )

        f.write(
            top_all.to_string(index=False)
        )

    print(
        f"Saved {config_path}"
    )

    print(
        f"Saved {summary_path}"
    )


# ============================================================
# 10. MAIN
# ============================================================

def main():

    print("\n" + "=" * 75)

    print(
        "EXTREME TEMPORAL PREDICTION ERROR INVESTIGATION"
    )

    print("=" * 75)

    check_inputs()

    # --------------------------------------------------------
    # Train original models
    # --------------------------------------------------------

    train_mean, ridge, hgb = train()

    models = {

        "TrainingMeanBaseline": None,

        "Ridge": ridge,

        "HistGradientBoosting": hgb,

    }

    accs = {}

    top_frames = []

    # --------------------------------------------------------
    # Evaluate both 2025 datasets
    # --------------------------------------------------------

    for dataset, path in TESTS.items():

        for model_name, model in models.items():

            top = evaluate(

                path=path,

                dataset=dataset,

                model_name=model_name,

                model=model,

                train_mean=train_mean,

                accs=accs

            )

            if top is not None and not top.empty:

                top_frames.append(top)

    # --------------------------------------------------------
    # Save all reports
    # --------------------------------------------------------

    save_results(
        accs,
        top_frames
    )

    print("\n" + "=" * 75)

    print(
        "EXTREME ERROR INVESTIGATION COMPLETED"
    )

    print("=" * 75)

    print(
        "\nOutput directory:"
    )

    print(OUT)

    print(
        "\nAvailable RAM:"
    )

    print(
        round(
            psutil.virtual_memory().available / 1024**3,
            2
        ),
        "GB"
    )

    del ridge, hgb

    gc.collect()


if __name__ == "__main__":

    main()
