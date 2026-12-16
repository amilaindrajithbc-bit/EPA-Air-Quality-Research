
"""
BUILD STRICT UTC TRAINING DATASET FOR 2025 EVALUATION
======================================================

Original dataset:
    matched_train_2024.parquet

UTC cutoff:
    2025-01-01 06:00:00

Rule:
    Keep target observations strictly BEFORE the cutoff.

Expected:
    Original rows: 7,650,989
    Excluded rows: 528
    Output rows:   7,650,461

The original dataset is never modified.
"""

from pathlib import Path
import duckdb


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "matched_temporal_dataset_method_consistent"
    / "matched_train_2024.parquet"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "temporal_transfer_2025_utc_strict"
)

OUTPUT_PATH = (
    OUTPUT_DIR
    / "train_2024_before_2025_utc_cutoff.parquet"
)

UTC_CUTOFF = "2025-01-01 06:00:00"

EXPECTED_SOURCE_ROWS = 7_650_989
EXPECTED_OUTPUT_ROWS = 7_650_461
EXPECTED_EXCLUDED_ROWS = 528


# ============================================================
# 2. SQL PATH HELPER
# ============================================================

def sql_path(path):

    value = str(path.resolve()).replace("\\", "/")

    return "'" + value.replace("'", "''") + "'"


# ============================================================
# 3. CHECK INPUT
# ============================================================

def check_input():

    if not SOURCE_PATH.exists():

        raise FileNotFoundError(
            f"Source dataset not found:\n{SOURCE_PATH}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("SOURCE DATASET:")
    print(SOURCE_PATH)

    print("\nOUTPUT DATASET:")
    print(OUTPUT_PATH)

    print("\nUTC CUTOFF:")
    print(UTC_CUTOFF)


# ============================================================
# 4. BUILD FILTERED DATASET
# ============================================================

def build_dataset(con):

    print("\n" + "=" * 65)
    print("BUILDING STRICT UTC TRAINING DATASET")
    print("=" * 65)

    source = sql_path(SOURCE_PATH)
    output = sql_path(OUTPUT_PATH)

    # Create a new file only.
    # Do not overwrite an existing result.

    if OUTPUT_PATH.exists():

        raise FileExistsError(
            "Output file already exists. "
            "Rename or move it before rebuilding:\n"
            f"{OUTPUT_PATH}"
        )

    source_rows = con.execute(
        f"""
        SELECT COUNT(*)
        FROM read_parquet({source})
        """
    ).fetchone()[0]

    print(f"\nOriginal rows: {source_rows:,}")

    if source_rows != EXPECTED_SOURCE_ROWS:

        raise ValueError(
            f"Unexpected source row count: {source_rows:,}"
        )

    # Retain only target observations before the UTC cutoff.

    con.execute(
        f"""
        COPY (

            SELECT *

            FROM read_parquet({source})

            WHERE target_timestamp_gmt <
                TIMESTAMP '{UTC_CUTOFF}'

        )

        TO {output}

        (
            FORMAT PARQUET,
            COMPRESSION ZSTD
        )
        """
    )

    print("\nFiltered Parquet dataset created.")


# ============================================================
# 5. VERIFY OUTPUT
# ============================================================

def verify_dataset(con):

    print("\n" + "=" * 65)
    print("VERIFYING STRICT UTC DATASET")
    print("=" * 65)

    output = sql_path(OUTPUT_PATH)

    query = f"""
        SELECT

            COUNT(*) AS total_rows,

            MIN(target_timestamp_gmt)
                AS first_timestamp_gmt,

            MAX(target_timestamp_gmt)
                AS last_timestamp_gmt,

            COUNT(*) FILTER (

                WHERE target_timestamp_gmt >=
                    TIMESTAMP '{UTC_CUTOFF}'

            ) AS rows_at_or_after_cutoff,

            COUNT(*) FILTER (

                WHERE target_pm25 IS NULL
                    OR lag_pm25 IS NULL

            ) AS missing_values,

            COUNT(*) FILTER (

                WHERE target_pm25 < 0
                    OR lag_pm25 < 0

            ) AS negative_values,

            COUNT(*) FILTER (

                WHERE

                    target_method_code IS NULL

                    OR lag_method_code IS NULL

                    OR TRIM(target_method_code) = ''

                    OR TRIM(lag_method_code) = ''

                    OR TRIM(target_method_code)
                       <> TRIM(lag_method_code)

            ) AS method_code_errors,

            COUNT(*) FILTER (

                WHERE target_timestamp_gmt - lag_timestamp_gmt
                    <> INTERVAL '1 hour'

            ) AS invalid_time_pairs

        FROM read_parquet({output})
    """

    result = con.execute(query).fetchdf()

    print(result.to_string(index=False))

    values = result.iloc[0]

    actual_rows = int(values["total_rows"])

    excluded_rows = (
        EXPECTED_SOURCE_ROWS - actual_rows
    )

    checks = {

        "Output row count": (
            actual_rows == EXPECTED_OUTPUT_ROWS
        ),

        "Excluded row count": (
            excluded_rows == EXPECTED_EXCLUDED_ROWS
        ),

        "No rows at or after UTC cutoff": (
            int(values["rows_at_or_after_cutoff"]) == 0
        ),

        "No missing target or lag values": (
            int(values["missing_values"]) == 0
        ),

        "No negative PM2.5 values": (
            int(values["negative_values"]) == 0
        ),

        "Method codes consistent": (
            int(values["method_code_errors"]) == 0
        ),

        "One-hour pairs valid": (
            int(values["invalid_time_pairs"]) == 0
        ),

    }

    print("\nVERIFICATION CHECKS")
    print("-" * 65)

    for name, passed in checks.items():

        print(
            f"{name}: {'PASS' if passed else 'FAIL'}"
        )

    if not all(checks.values()):

        raise RuntimeError(
            "Strict UTC dataset verification failed."
        )

    print("\nALL VERIFICATION CHECKS PASSED.")


# ============================================================
# 6. MAIN
# ============================================================

def main():

    print("=" * 65)
    print("STRICT UTC TRAINING DATASET BUILDER")
    print("=" * 65)

    check_input()

    with duckdb.connect() as con:

        build_dataset(con)

        verify_dataset(con)

    print("\n" + "=" * 65)
    print("BUILD COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("\nOriginal dataset remains unchanged.")

    print("\nNew dataset:")
    print(OUTPUT_PATH)


if __name__ == "__main__":

    main()
