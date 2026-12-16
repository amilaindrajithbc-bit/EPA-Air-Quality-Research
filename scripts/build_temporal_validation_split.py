
"""
BUILD CHRONOLOGICAL TEMPORAL VALIDATION DATASETS
================================================

Project:
    EPA PM2.5 Prediction Research

Training:
    01 January 2024 - 30 September 2024

Validation:
    01 October 2024 - 31 December 2024

Inputs:
    Primary:
        data/processed/matched_temporal_dataset/
        matched_train_2024.parquet

    Request Exclusion sensitivity:
        data/processed/request_exclusion_sensitivity/
        2024_request_exclusion_filtered.parquet

Outputs:
    data/processed/temporal_validation_split/

This script does not modify the original datasets.
"""

from pathlib import Path

import duckdb


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PRIMARY_INPUT = (
    ROOT
    / "data"
    / "processed"
    / "matched_temporal_dataset"
    / "matched_train_2024.parquet"
)

SENSITIVITY_INPUT = (
    ROOT
    / "data"
    / "processed"
    / "request_exclusion_sensitivity"
    / "2024_request_exclusion_filtered.parquet"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "temporal_validation_split"
)

REPORT_DIR = (
    ROOT
    / "reports"
    / "matched_temporal_analysis"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_PATH = (
    REPORT_DIR
    / "temporal_validation_split_build_report.txt"
)

SPLIT_DATE = "2024-10-01"

MEMORY_LIMIT = "4GB"
THREADS = 4


# ============================================================
# 2. OUTPUT FILES
# ============================================================

OUTPUTS = {
    "primary_train": (
        OUTPUT_DIR
        / "primary_train_jan_sep.parquet"
    ),

    "primary_validation": (
        OUTPUT_DIR
        / "primary_validation_oct_dec.parquet"
    ),

    "sensitivity_train": (
        OUTPUT_DIR
        / "sensitivity_train_jan_sep.parquet"
    ),

    "sensitivity_validation": (
        OUTPUT_DIR
        / "sensitivity_validation_oct_dec.parquet"
    ),
}


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def sql_path(path):
    """
    Convert a Windows path into an SQL-safe path.
    """

    return (
        path
        .resolve()
        .as_posix()
        .replace("'", "''")
    )


def check_input(path, description):
    """
    Check whether an input file exists.
    """

    print(f"\nChecking {description}...")

    if not path.exists():
        raise FileNotFoundError(
            f"{description} not found:\n{path}"
        )

    print(f"Found: {path}")


def count_rows(con, path):
    """
    Return the number of rows in a Parquet file.
    """

    return con.execute(
        f"""
        SELECT COUNT(*)
        FROM read_parquet('{sql_path(path)}')
        """
    ).fetchone()[0]


def build_split(
    con,
    input_path,
    train_output,
    validation_output,
    dataset_name
):
    """
    Build training and validation Parquet files.
    """

    print("\n" + "=" * 70)
    print(f"BUILDING {dataset_name.upper()} DATASETS")
    print("=" * 70)

    source = sql_path(input_path)

    train_path = sql_path(train_output)

    validation_path = sql_path(
        validation_output
    )

    # --------------------------------------------------------
    # Create training dataset
    # --------------------------------------------------------

    train_query = f"""
    COPY (
        SELECT *
        FROM read_parquet('{source}')
        WHERE CAST(date_local AS DATE)
              < DATE '{SPLIT_DATE}'
    )
    TO '{train_path}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
    """

    print("\nCreating training dataset...")

    con.execute(train_query)

    # --------------------------------------------------------
    # Create validation dataset
    # --------------------------------------------------------

    validation_query = f"""
    COPY (
        SELECT *
        FROM read_parquet('{source}')
        WHERE CAST(date_local AS DATE)
              >= DATE '{SPLIT_DATE}'
    )
    TO '{validation_path}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
    """

    print("Creating validation dataset...")

    con.execute(validation_query)

    # --------------------------------------------------------
    # Verify output files
    # --------------------------------------------------------

    train_count = count_rows(
        con,
        train_output
    )

    validation_count = count_rows(
        con,
        validation_output
    )

    source_count = count_rows(
        con,
        input_path
    )

    output_count = (
        train_count
        + validation_count
    )

    print("\nDataset counts:")

    print(f"Source observations     : {source_count:,}")
    print(f"Training observations   : {train_count:,}")
    print(f"Validation observations : {validation_count:,}")
    print(f"Combined output         : {output_count:,}")

    if source_count != output_count:
        raise RuntimeError(
            f"{dataset_name}: row reconciliation failed."
        )

    if train_count == 0 or validation_count == 0:
        raise RuntimeError(
            f"{dataset_name}: one of the output datasets is empty."
        )

    # --------------------------------------------------------
    # Check date ranges
    # --------------------------------------------------------

    date_query = f"""
    SELECT
        'TRAIN' AS period,
        MIN(CAST(date_local AS DATE)) AS first_date,
        MAX(CAST(date_local AS DATE)) AS last_date,
        COUNT(*) AS observations
    FROM read_parquet('{train_path}')

    UNION ALL

    SELECT
        'VALIDATION' AS period,
        MIN(CAST(date_local AS DATE)) AS first_date,
        MAX(CAST(date_local AS DATE)) AS last_date,
        COUNT(*) AS observations
    FROM read_parquet('{validation_path}')
    """

    date_results = con.execute(
        date_query
    ).fetchdf()

    print("\nDate range verification:")
    print(date_results.to_string(index=False))

    train_dates = date_results.iloc[0]

    validation_dates = date_results.iloc[1]

    if str(train_dates["last_date"]) >= SPLIT_DATE:
        raise RuntimeError(
            f"{dataset_name}: training contains dates on or after split."
        )

    if str(validation_dates["first_date"]) < SPLIT_DATE:
        raise RuntimeError(
            f"{dataset_name}: validation contains dates before split."
        )

    # --------------------------------------------------------
    # Check monitoring-site overlap
    # --------------------------------------------------------

    overlap_query = f"""
    WITH train_sites AS (

        SELECT DISTINCT

            CAST(state_code AS VARCHAR) || '-' ||
            CAST(county_code AS VARCHAR) || '-' ||
            CAST(site_num AS VARCHAR) AS site_id

        FROM read_parquet('{train_path}')

    ),

    validation_sites AS (

        SELECT DISTINCT

            CAST(state_code AS VARCHAR) || '-' ||
            CAST(county_code AS VARCHAR) || '-' ||
            CAST(site_num AS VARCHAR) AS site_id

        FROM read_parquet('{validation_path}')

    )

    SELECT

        (
            SELECT COUNT(*)
            FROM train_sites
        ) AS train_sites,

        (
            SELECT COUNT(*)
            FROM validation_sites
        ) AS validation_sites,

        (
            SELECT COUNT(*)
            FROM train_sites t
            INNER JOIN validation_sites v
                ON t.site_id = v.site_id
        ) AS shared_sites

    """

    overlap_results = con.execute(
        overlap_query
    ).fetchdf()

    print("\nMonitoring-site overlap:")
    print(overlap_results.to_string(index=False))

    print(f"\n{dataset_name} verification: PASS")

    return {
        "dataset": dataset_name,
        "source_rows": source_count,
        "training_rows": train_count,
        "validation_rows": validation_count,
        "combined_rows": output_count,
        "date_results": date_results,
        "site_results": overlap_results,
    }


# ============================================================
# 4. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)
    print("CHRONOLOGICAL VALIDATION DATASET BUILDER")
    print("=" * 70)

    # --------------------------------------------------------
    # Check input files
    # --------------------------------------------------------

    check_input(
        PRIMARY_INPUT,
        "Primary matched dataset"
    )

    check_input(
        SENSITIVITY_INPUT,
        "Request Exclusion sensitivity dataset"
    )

    # --------------------------------------------------------
    # DuckDB configuration
    # --------------------------------------------------------

    con = duckdb.connect()

    con.execute(
        f"SET memory_limit = '{MEMORY_LIMIT}'"
    )

    con.execute(
        f"SET threads = {THREADS}"
    )

    results = []

    try:

        # ----------------------------------------------------
        # Build primary datasets
        # ----------------------------------------------------

        primary_result = build_split(
            con=con,
            input_path=PRIMARY_INPUT,
            train_output=OUTPUTS["primary_train"],
            validation_output=OUTPUTS["primary_validation"],
            dataset_name="Primary"
        )

        results.append(primary_result)

        # ----------------------------------------------------
        # Build sensitivity datasets
        # ----------------------------------------------------

        sensitivity_result = build_split(
            con=con,
            input_path=SENSITIVITY_INPUT,
            train_output=OUTPUTS["sensitivity_train"],
            validation_output=OUTPUTS["sensitivity_validation"],
            dataset_name="Request Exclusion Sensitivity"
        )

        results.append(sensitivity_result)

        # ----------------------------------------------------
        # Final reconciliation
        # ----------------------------------------------------

        print("\n" + "=" * 70)
        print("FINAL RECONCILIATION")
        print("=" * 70)

        all_passed = True

        for result in results:

            passed = (
                result["source_rows"]
                == result["combined_rows"]
            )

            status = (
                "PASS"
                if passed
                else "FAIL"
            )

            print(
                f"{status}: {result['dataset']} row reconciliation"
            )

            if not passed:
                all_passed = False

        if not all_passed:
            raise RuntimeError(
                "One or more dataset reconciliation checks failed."
            )

        # ----------------------------------------------------
        # Write report
        # ----------------------------------------------------

        with open(
            REPORT_PATH,
            "w",
            encoding="utf-8"
        ) as report:

            report.write(
                "CHRONOLOGICAL VALIDATION DATASET BUILD REPORT\n"
            )

            report.write("=" * 70 + "\n\n")

            report.write(
                "TRAINING PERIOD: 2024-01-01 to 2024-09-30\n"
            )

            report.write(
                "VALIDATION PERIOD: 2024-10-01 to 2024-12-31\n\n"
            )

            for result in results:

                report.write(
                    f"\nDATASET: {result['dataset']}\n"
                )

                report.write("-" * 70 + "\n")

                report.write(
                    f"Source rows: {result['source_rows']:,}\n"
                )

                report.write(
                    f"Training rows: {result['training_rows']:,}\n"
                )

                report.write(
                    f"Validation rows: {result['validation_rows']:,}\n"
                )

                report.write(
                    f"Combined rows: {result['combined_rows']:,}\n"
                )

                report.write("\nDate ranges:\n")

                report.write(
                    result["date_results"].to_string(index=False)
                )

                report.write("\n\nSite overlap:\n")

                report.write(
                    result["site_results"].to_string(index=False)
                )

                report.write("\n\n")

            report.write(
                "\nFINAL STATUS: ALL CHECKS PASSED\n"
            )

        # ----------------------------------------------------
        # Final output
        # ----------------------------------------------------

        print("\n" + "=" * 70)
        print("DATASET BUILD COMPLETED SUCCESSFULLY")
        print("=" * 70)

        print("\nOutput directory:")
        print(OUTPUT_DIR)

        print("\nReport:")
        print(REPORT_PATH)

        print("\nOriginal datasets were not modified.")

    finally:

        con.close()


if __name__ == "__main__":
    main()
