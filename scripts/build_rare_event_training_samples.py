
"""
EPA PM2.5 - Rare-Event Training Sample Builder

Experiments:
    HGB-A: Reproducible random 300,000-row baseline.
    HGB-B: All observations >= 100 + random observations < 100.
    HGB-C: Same enriched observations as HGB-B,
           with inverse-probability sampling weights.

Datasets:
    1. Primary January-September 2024 training data.
    2. Request Exclusion sensitivity January-September 2024 data.

IMPORTANT:
    - Original Parquet datasets are read-only.
    - Validation data are never accessed.
    - No synthetic observations are created.
    - No model training is performed.
    - HGB-B and HGB-C use identical observations.
    - HGB-B ignores sample_weight.
    - HGB-C uses sample_weight during model fitting.
"""

import os
import sys
import json
import math
import duckdb
from datetime import datetime, timezone


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = os.getcwd()

DATA_DIR = os.path.join(
    ROOT,
    "data",
    "processed",
    "temporal_validation_split"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "data",
    "processed",
    "rare_event_training_samples"
)

REPORT_DIR = os.path.join(
    ROOT,
    "reports",
    "temporal_analysis",
    "rare_event_training_samples"
)

TEMP_DIR = os.path.join(
    ROOT,
    "temp",
    "duckdb_rare_event_sampling"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)


DATASETS = {
    "Primary": os.path.join(
        DATA_DIR,
        "primary_train_jan_sep.parquet"
    ),

    "RequestExclusionSensitivity": os.path.join(
        DATA_DIR,
        "sensitivity_train_jan_sep.parquet"
    )
}


TARGET = "target_pm25"

EXTREME_THRESHOLD = 100.0

SAMPLE_SIZE = 300_000

# Fixed seeds for reproducibility within the recorded
# DuckDB version and execution environment.
BASELINE_SEED = 0.42
ENRICHED_SEED = 0.43

DUCKDB_MEMORY_LIMIT = "4GB"
DUCKDB_THREADS = 4


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def print_section(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def sql_string(value):

    """Safely quote a string for a DuckDB SQL literal."""

    return "'" + str(value).replace("'", "''") + "'"


def check_file(path):

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Required input file not found: {path}"
        )


def query_one(con, query):

    return con.execute(query).fetchone()


def get_sample_statistics(con, sample_path):

    path_sql = sql_string(
        sample_path.replace("\\", "/")
    )

    query = f"""
        SELECT

            COUNT(*) AS observations,

            MIN({TARGET}) AS minimum_pm25,

            MAX({TARGET}) AS maximum_pm25,

            AVG({TARGET}) AS mean_pm25,

            COUNT(*) FILTER (
                WHERE {TARGET} >= 35
            ) AS ge_35,

            COUNT(*) FILTER (
                WHERE {TARGET} >= 100
            ) AS ge_100,

            COUNT(*) FILTER (
                WHERE {TARGET} >= 200
            ) AS ge_200,

            COUNT(*) FILTER (
                WHERE {TARGET} >= 500
            ) AS ge_500,

            COUNT(*) FILTER (
                WHERE {TARGET} >= 700
            ) AS ge_700,

            COUNT(*) FILTER (
                WHERE {TARGET} >= 1000
            ) AS ge_1000,

            MIN(sample_weight) AS minimum_weight,

            MAX(sample_weight) AS maximum_weight,

            AVG(sample_weight) AS mean_weight,

            COUNT(*) FILTER (
                WHERE sample_weight IS NULL
                   OR NOT isfinite(sample_weight)
                   OR sample_weight <= 0
            ) AS invalid_weights

        FROM read_parquet({path_sql})
    """

    return con.execute(query).fetchdf()


# ============================================================
# 3. INPUT VALIDATION
# ============================================================

print_section("INPUT VALIDATION")

for dataset_name, path in DATASETS.items():

    check_file(path)

    print(f"{dataset_name}: FOUND")


# ============================================================
# 4. DUCKDB CONNECTION
# ============================================================

con = duckdb.connect()

con.execute(
    f"SET memory_limit = {sql_string(DUCKDB_MEMORY_LIMIT)}"
)

con.execute(
    f"SET threads = {DUCKDB_THREADS}"
)

con.execute(
    "SET temp_directory = "
    + sql_string(TEMP_DIR.replace("\\", "/"))
)


# ============================================================
# 5. PROCESS ONE DATASET
# ============================================================

def build_samples(dataset_name, input_path):

    print_section(
        f"BUILDING SAMPLES: {dataset_name}"
    )

    input_sql = sql_string(
        input_path.replace("\\", "/")
    )

    dataset_output_dir = os.path.join(
        OUTPUT_DIR,
        dataset_name
    )

    os.makedirs(
        dataset_output_dir,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 5.1 Inspect source data
    # --------------------------------------------------------

    print("\nInspecting source dataset...")

    source_query = f"""
        SELECT

            COUNT(*) AS total_rows,

            COUNT(*) FILTER (
                WHERE {TARGET} IS NULL
            ) AS missing_targets,

            COUNT(*) FILTER (
                WHERE {TARGET} < 0
            ) AS negative_targets,

            COUNT(*) FILTER (
                WHERE {TARGET} >= {EXTREME_THRESHOLD}
            ) AS extreme_rows,

            COUNT(*) FILTER (
                WHERE {TARGET} < {EXTREME_THRESHOLD}
            ) AS ordinary_rows,

            MIN({TARGET}) AS minimum_target,

            MAX({TARGET}) AS maximum_target

        FROM read_parquet({input_sql})
    """

    source = con.execute(
        source_query
    ).fetchdf().iloc[0]

    total_rows = int(source["total_rows"])
    extreme_rows = int(source["extreme_rows"])
    ordinary_rows = int(source["ordinary_rows"])

    print("\nSOURCE DATASET STATISTICS")
    print(source.to_string())

    # --------------------------------------------------------
    # 5.2 Validate source
    # --------------------------------------------------------

    if total_rows < SAMPLE_SIZE:

        raise ValueError(
            f"{dataset_name}: Dataset has fewer rows than "
            f"the requested sample size."
        )

    if int(source["missing_targets"]) != 0:

        raise ValueError(
            f"{dataset_name}: Missing target values detected."
        )

    if int(source["negative_targets"]) != 0:

        raise ValueError(
            f"{dataset_name}: Negative target values detected."
        )

    if extreme_rows >= SAMPLE_SIZE:

        raise ValueError(
            "The number of extreme observations is greater "
            "than or equal to the requested sample size."
        )

    low_sample_size = SAMPLE_SIZE - extreme_rows

    if ordinary_rows < low_sample_size:

        raise ValueError(
            "Insufficient ordinary observations to construct "
            "the enriched sample."
        )

    inclusion_probability_low = (
        low_sample_size / ordinary_rows
    )

    if not (
        0 < inclusion_probability_low <= 1
    ):

        raise ValueError(
            "Invalid inclusion probability."
        )

    # Inverse inclusion probability for observations <100.
    raw_low_weight = (
        1.0 / inclusion_probability_low
    )

    # Extreme observations are included with probability 1.
    raw_extreme_weight = 1.0

    # The mean raw weight is total population / sample size.
    # Normalising to mean 1 keeps weights numerically convenient
    # without changing their relative importance.
    normalisation_factor = (
        total_rows / SAMPLE_SIZE
    )

    normalised_low_weight = (
        raw_low_weight / normalisation_factor
    )

    normalised_extreme_weight = (
        raw_extreme_weight / normalisation_factor
    )

    print("\nSAMPLING DESIGN")

    print(f"Population rows: {total_rows:,}")
    print(f"Observations >=100: {extreme_rows:,}")
    print(f"Observations <100: {ordinary_rows:,}")
    print(f"Requested sample size: {SAMPLE_SIZE:,}")
    print(f"Low-concentration sample size: {low_sample_size:,}")

    print(
        "Low-concentration inclusion probability: "
        f"{inclusion_probability_low:.10f}"
    )

    print(
        "Normalised weight for observations >=100: "
        f"{normalised_extreme_weight:.10f}"
    )

    print(
        "Normalised weight for observations <100: "
        f"{normalised_low_weight:.10f}"
    )

    # --------------------------------------------------------
    # 5.3 HGB-A: Random baseline
    # --------------------------------------------------------

    print_section(
        f"{dataset_name}: HGB-A RANDOM BASELINE"
    )

    baseline_path = os.path.join(
        dataset_output_dir,
        "HGB_A_random_300k.parquet"
    )

    baseline_path_sql = sql_string(
        baseline_path.replace("\\", "/")
    )

    # Reset the random generator before sampling.
    con.execute(
        f"SELECT setseed({BASELINE_SEED})"
    )

    baseline_query = f"""
        COPY (

            SELECT

                *,

                CAST(1.0 AS DOUBLE) AS sample_weight

            FROM read_parquet({input_sql})

            ORDER BY random()

            LIMIT {SAMPLE_SIZE}

        )

        TO {baseline_path_sql}

        (
            FORMAT PARQUET,
            COMPRESSION ZSTD
        )
    """

    con.execute(baseline_query)

    print(
        f"HGB-A sample saved: {baseline_path}"
    )

    # --------------------------------------------------------
    # 5.4 HGB-B and HGB-C: Enriched sample
    # --------------------------------------------------------

    print_section(
        f"{dataset_name}: HGB-B / HGB-C ENRICHED SAMPLE"
    )

    enriched_path = os.path.join(
        dataset_output_dir,
        "HGB_BC_enriched_300k.parquet"
    )

    enriched_path_sql = sql_string(
        enriched_path.replace("\\", "/")
    )

    # Reset random generator for enriched low-value sampling.
    con.execute(
        f"SELECT setseed({ENRICHED_SEED})"
    )

    enriched_query = f"""
        COPY (

            WITH population AS (

                SELECT *

                FROM read_parquet({input_sql})

            ),

            extreme_population AS (

                SELECT *

                FROM population

                WHERE {TARGET} >= {EXTREME_THRESHOLD}

            ),

            ordinary_sample AS (

                SELECT *

                FROM population

                WHERE {TARGET} < {EXTREME_THRESHOLD}

                ORDER BY random()

                LIMIT {low_sample_size}

            ),

            combined_sample AS (

                SELECT

                    *,

                    CAST(
                        {normalised_extreme_weight}
                        AS DOUBLE
                    ) AS sample_weight

                FROM extreme_population

                UNION ALL

                SELECT

                    *,

                    CAST(
                        {normalised_low_weight}
                        AS DOUBLE
                    ) AS sample_weight

                FROM ordinary_sample

            )

            SELECT *

            FROM combined_sample

        )

        TO {enriched_path_sql}

        (
            FORMAT PARQUET,
            COMPRESSION ZSTD
        )
    """

    con.execute(enriched_query)

    print(
        f"Enriched sample saved: {enriched_path}"
    )

    # HGB-B ignores sample_weight.
    # HGB-C uses sample_weight during model fitting.
    # Both use exactly the same rows.

    # --------------------------------------------------------
    # 5.5 Verify sample sizes and weights
    # --------------------------------------------------------

    print_section(
        f"{dataset_name}: SAMPLE VERIFICATION"
    )

    baseline_stats = get_sample_statistics(
        con,
        baseline_path
    )

    enriched_stats = get_sample_statistics(
        con,
        enriched_path
    )

    print("\nHGB-A RANDOM BASELINE")
    print(
        baseline_stats.to_string(index=False)
    )

    print("\nHGB-B / HGB-C ENRICHED SAMPLE")
    print(
        enriched_stats.to_string(index=False)
    )

    baseline_count = int(
        baseline_stats.iloc[0]["observations"]
    )

    enriched_count = int(
        enriched_stats.iloc[0]["observations"]
    )

    enriched_high_count = int(
        enriched_stats.iloc[0]["ge_100"]
    )

    enriched_invalid_weights = int(
        enriched_stats.iloc[0]["invalid_weights"]
    )

    enriched_mean_weight = float(
        enriched_stats.iloc[0]["mean_weight"]
    )

    # --------------------------------------------------------
    # 5.6 Validation checks
    # --------------------------------------------------------

    checks = {
        "Baseline sample has exactly 300,000 rows":
            baseline_count == SAMPLE_SIZE,

        "Enriched sample has exactly 300,000 rows":
            enriched_count == SAMPLE_SIZE,

        "All source observations >=100 are included":
            enriched_high_count == extreme_rows,

        "No invalid enriched sample weights":
            enriched_invalid_weights == 0,

        "Mean enriched sample weight is approximately 1":
            math.isclose(
                enriched_mean_weight,
                1.0,
                rel_tol=1e-6,
                abs_tol=1e-6
            ),

        "Low inclusion probability is valid":
            0 < inclusion_probability_low <= 1
    }

    print("\nVERIFICATION CHECKS")

    for check_name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'}: {check_name}"
        )

    if not all(checks.values()):

        raise RuntimeError(
            f"Sample verification failed for {dataset_name}."
        )

    # --------------------------------------------------------
    # 5.7 Save dataset manifest
    # --------------------------------------------------------

    manifest = {

        "dataset": dataset_name,

        "source_file": input_path,

        "target_column": TARGET,

        "extreme_threshold": EXTREME_THRESHOLD,

        "sample_size": SAMPLE_SIZE,

        "population_rows": total_rows,

        "extreme_population_rows": extreme_rows,

        "ordinary_population_rows": ordinary_rows,

        "ordinary_sample_rows": low_sample_size,

        "low_inclusion_probability":
            inclusion_probability_low,

        "normalised_extreme_weight":
            normalised_extreme_weight,

        "normalised_ordinary_weight":
            normalised_low_weight,

        "baseline_seed": BASELINE_SEED,

        "enriched_seed": ENRICHED_SEED,

        "duckdb_version": duckdb.__version__,

        "generated_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "samples": {

            "HGB_A": baseline_path,

            "HGB_B": enriched_path,

            "HGB_C": enriched_path

        },

        "HGB_B_uses_sample_weight": False,

        "HGB_C_uses_sample_weight": True,

        "HGB_B_and_HGB_C_same_rows": True,

        "validation_data_used": False,

        "original_data_modified": False,

        "checks": checks

    }

    manifest_path = os.path.join(
        dataset_output_dir,
        "sampling_manifest.json"
    )

    with open(
        manifest_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # 5.8 Save summary
    # --------------------------------------------------------

    summary_rows = []

    for experiment, stats in [
        ("HGB-A", baseline_stats),
        ("HGB-B", enriched_stats),
        ("HGB-C", enriched_stats)
    ]:

        row = stats.iloc[0].to_dict()

        row["dataset"] = dataset_name
        row["experiment"] = experiment

        summary_rows.append(row)

    return {
        "dataset": dataset_name,
        "baseline_path": baseline_path,
        "enriched_path": enriched_path,
        "summary": summary_rows,
        "manifest_path": manifest_path,
        "checks": checks
    }


# ============================================================
# 6. BUILD PRIMARY AND SENSITIVITY SAMPLES
# ============================================================

all_results = []

try:

    for dataset_name, input_path in DATASETS.items():

        result = build_samples(
            dataset_name,
            input_path
        )

        all_results.append(result)

    # --------------------------------------------------------
    # 6.1 Combined experiment summary
    # --------------------------------------------------------

    print_section(
        "FINAL EXPERIMENT SAMPLE SUMMARY"
    )

    summary_rows = []

    for result in all_results:

        summary_rows.extend(
            result["summary"]
        )

    import pandas as pd

    summary_df = pd.DataFrame(
        summary_rows
    )

    display_columns = [
        "dataset",
        "experiment",
        "observations",
        "ge_100",
        "ge_200",
        "ge_500",
        "ge_700",
        "ge_1000",
        "minimum_weight",
        "maximum_weight",
        "mean_weight"
    ]

    print(
        summary_df[display_columns].to_string(
            index=False
        )
    )

    summary_path = os.path.join(
        REPORT_DIR,
        "rare_event_training_sample_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # --------------------------------------------------------
    # 6.2 Final report
    # --------------------------------------------------------

    print_section(
        "ALL SAMPLE-BUILDING CHECKS"
    )

    all_checks_passed = True

    for result in all_results:

        print(f"\n{result['dataset']}")

        for name, passed in result["checks"].items():

            print(
                f"{'PASS' if passed else 'FAIL'}: {name}"
            )

            if not passed:
                all_checks_passed = False

    if not all_checks_passed:

        raise RuntimeError(
            "At least one final verification check failed."
        )

    print_section(
        "SAMPLE GENERATION COMPLETED SUCCESSFULLY"
    )

    print("Primary samples: CREATED")
    print("Sensitivity samples: CREATED")

    print("\nOriginal training datasets were not modified.")
    print("Validation datasets were not accessed.")
    print("No synthetic observations were generated.")
    print("No models were trained.")

    print("\nSample output directory:")
    print(OUTPUT_DIR)

    print("\nReport directory:")
    print(REPORT_DIR)

    print("\nSummary:")
    print(summary_path)

finally:

    con.close()
