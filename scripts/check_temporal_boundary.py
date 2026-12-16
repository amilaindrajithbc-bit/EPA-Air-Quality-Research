
"""
TEMPORAL DATASET BOUNDARY AND OVERLAP AUDIT
================================================

Purpose:
    1. Inspect local-date and GMT timestamp boundaries.
    2. Check exact observation overlap between 2024 training
       and 2025 shared/new-site test datasets.
    3. Count training records before and at/after the earliest
       2025 test timestamp.

Strict UTC cutoff:
    2025-01-01 06:00:00 GMT

This script is read-only.
It does not modify any Parquet datasets or model outputs.
"""

from pathlib import Path
import duckdb


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "matched_temporal_dataset_method_consistent"
)

FILES = {
    "TRAIN_2024": (
        DATA_DIR / "matched_train_2024.parquet"
    ),

    "TEST_2025_SHARED": (
        DATA_DIR / "matched_test_2025_shared.parquet"
    ),

    "TEST_2025_NEW": (
        DATA_DIR / "matched_test_2025_new.parquet"
    ),
}

# Earliest target timestamp in the 2025 test datasets.
UTC_CUTOFF = "2025-01-01 06:00:00"


# ============================================================
# 2. HELPER FUNCTION
# ============================================================

def sql_path(path):
    """
    Safely quote a file path for DuckDB SQL.
    """

    value = str(path.resolve()).replace("\\", "/")

    return "'" + value.replace("'", "''") + "'"


def check_files():
    """
    Confirm all required Parquet files exist.
    """

    print("\nCHECKING INPUT FILES")
    print("-" * 65)

    for name, path in FILES.items():

        if not path.exists():

            raise FileNotFoundError(
                f"Required file not found:\n{path}"
            )

        print(f"FOUND: {name}")
        print(f"      {path}")


# ============================================================
# 3. DATASET DATE AND TIMESTAMP AUDIT
# ============================================================

def inspect_dataset_boundaries(con):

    print("\n")
    print("=" * 70)
    print("1. LOCAL DATE AND GMT TIMESTAMP BOUNDARIES")
    print("=" * 70)

    results = {}

    for name, path in FILES.items():

        print("\n" + "-" * 65)
        print(name)
        print("-" * 65)

        query = f"""
            SELECT

                COUNT(*) AS total_rows,

                MIN(date_local)
                    AS first_local_date,

                MAX(date_local)
                    AS last_local_date,

                MIN(target_timestamp_gmt)
                    AS first_gmt,

                MAX(target_timestamp_gmt)
                    AS last_gmt,

                COUNT(*) FILTER (

                    WHERE target_timestamp_gmt
                        >= TIMESTAMP '2025-01-01 00:00:00'

                ) AS rows_from_2025_gmt

            FROM read_parquet({sql_path(path)})
        """

        result = con.execute(query).fetchdf()

        results[name] = result

        print(result.to_string(index=False))

    return results


# ============================================================
# 4. EXACT OBSERVATION OVERLAP
# ============================================================

def inspect_exact_overlap(con):

    print("\n")
    print("=" * 70)
    print("2. EXACT OBSERVATION OVERLAP CHECK")
    print("=" * 70)

    train_path = sql_path(FILES["TRAIN_2024"])

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW train AS

        SELECT *

        FROM read_parquet({train_path})
        """
    )

    results = {}

    for test_name in [
        "TEST_2025_SHARED",
        "TEST_2025_NEW",
    ]:

        test_path = sql_path(FILES[test_name])

        print("\n" + "-" * 65)
        print(f"TRAIN_2024 vs {test_name}")
        print("-" * 65)

        query = f"""

            SELECT

                COUNT(*) AS overlapping_observations

            FROM train t

            INNER JOIN read_parquet({test_path}) s

                ON t.state_code = s.state_code

                AND t.county_code = s.county_code

                AND t.site_num = s.site_num

                AND t.poc = s.poc

                AND t.target_timestamp_gmt =
                    s.target_timestamp_gmt

        """

        overlap = con.execute(
            query
        ).fetchone()[0]

        results[test_name] = int(overlap)

        print(
            "Exact overlapping observations:",
            f"{overlap:,}"
        )

        if overlap == 0:

            print("RESULT: PASS - No exact observation overlap.")

        else:

            print(
                "RESULT: WARNING - Exact observation overlap found."
            )

    return results


# ============================================================
# 5. STRICT UTC CUTOFF ANALYSIS
# ============================================================

def inspect_strict_utc_cutoff(con):

    print("\n")
    print("=" * 70)
    print("3. STRICT UTC TRAINING CUTOFF ANALYSIS")
    print("=" * 70)

    print("\nCutoff timestamp (GMT):", UTC_CUTOFF)

    query = """

        SELECT

            COUNT(*) AS total_training_rows,

            COUNT(*) FILTER (

                WHERE target_timestamp_gmt
                    < CAST(? AS TIMESTAMP)

            ) AS rows_before_cutoff,

            COUNT(*) FILTER (

                WHERE target_timestamp_gmt
                    >= CAST(? AS TIMESTAMP)

            ) AS rows_at_or_after_cutoff,

            MIN(target_timestamp_gmt)
                AS first_training_timestamp,

            MAX(target_timestamp_gmt)
                AS last_training_timestamp,

            MAX(target_timestamp_gmt) FILTER (

                WHERE target_timestamp_gmt
                    < CAST(? AS TIMESTAMP)

            ) AS last_timestamp_before_cutoff,

            MIN(target_timestamp_gmt) FILTER (

                WHERE target_timestamp_gmt
                    >= CAST(? AS TIMESTAMP)

            ) AS first_timestamp_at_or_after_cutoff

        FROM train

    """

    result = con.execute(
        query,
        [
            UTC_CUTOFF,
            UTC_CUTOFF,
            UTC_CUTOFF,
            UTC_CUTOFF,
        ]
    ).fetchdf()

    print("\nTRAINING DATASET CUTOFF RESULTS")
    print("-" * 65)

    print(result.to_string(index=False))

    values = result.iloc[0]

    total_rows = int(values["total_training_rows"])

    before_rows = int(values["rows_before_cutoff"])

    after_rows = int(values["rows_at_or_after_cutoff"])

    print("\nRECONCILIATION")
    print("-" * 65)

    print(f"Total training rows:       {total_rows:,}")
    print(f"Rows before cutoff:        {before_rows:,}")
    print(f"Rows at/after cutoff:      {after_rows:,}")

    print(
        "Reconciliation:",
        "PASS" if total_rows == before_rows + after_rows
        else "FAIL"
    )

    return result


# ============================================================
# 6. FINAL AUDIT SUMMARY
# ============================================================

def print_final_summary(overlap_results, cutoff_result):

    print("\n")
    print("=" * 70)
    print("4. FINAL AUDIT SUMMARY")
    print("=" * 70)

    print("\nExact observation overlap:")

    for name, count in overlap_results.items():

        status = "PASS" if count == 0 else "WARNING"

        print(
            f"{name}: {count:,} overlapping rows - {status}"
        )

    cutoff_values = cutoff_result.iloc[0]

    rows_at_or_after = int(
        cutoff_values["rows_at_or_after_cutoff"]
    )

    print("\nStrict UTC cutoff:")

    print(
        f"Training rows at or after cutoff: "
        f"{rows_at_or_after:,}"
    )

    if rows_at_or_after == 0:

        print(
            "UTC boundary: PASS - Training data ends "
            "before the test cutoff."
        )

    else:

        print(
            "UTC boundary: REQUIRES REVIEW - "
            "Some training rows occur at or after "
            "the earliest test timestamp."
        )

    print("\nNo source Parquet files were modified.")

    print("\nBOUNDARY AUDIT COMPLETED.")


# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("TEMPORAL DATASET BOUNDARY AND OVERLAP AUDIT")
    print("=" * 70)

    check_files()

    con = duckdb.connect()

    try:

        inspect_dataset_boundaries(con)

        overlap_results = inspect_exact_overlap(con)

        cutoff_result = inspect_strict_utc_cutoff(con)

        print_final_summary(
            overlap_results,
            cutoff_result,
        )

    finally:

        con.close()


if __name__ == "__main__":

    main()
