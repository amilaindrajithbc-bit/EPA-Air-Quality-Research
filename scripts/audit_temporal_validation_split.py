
"""
TEMPORAL VALIDATION SPLIT AUDIT
================================

Project:
    EPA PM2.5 Prediction Research

Purpose:
    Evaluate whether the proposed chronological split is
    suitable for model training and validation.

Proposed split:
    Training   : January - September 2024
    Validation : October - December 2024

Audits:
    1. Dataset integrity
    2. Training and validation observation counts
    3. Monitoring-site coverage
    4. Monthly observation coverage
    5. Monitoring-site overlap
    6. Daily coverage
    7. PM2.5 concentration distribution
    8. High-concentration observations

Input:
    data/processed/matched_temporal_dataset/
    matched_train_2024.parquet

Output:
    reports/matched_temporal_analysis/
    temporal_validation_split_audit.txt
"""

from pathlib import Path

import duckdb


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "matched_temporal_dataset"
    / "matched_train_2024.parquet"
)

REPORT_DIR = (
    ROOT
    / "reports"
    / "matched_temporal_analysis"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_PATH = (
    REPORT_DIR
    / "temporal_validation_split_audit.txt"
)

TRAIN_END_DATE = "2024-10-01"

MEMORY_LIMIT = "4GB"
THREADS = 4


# ============================================================
# 2. HELPER FUNCTION
# ============================================================

def print_section(title):
    """Print a formatted section heading."""

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# 3. VALIDATE INPUT DATASET
# ============================================================

print_section("TEMPORAL VALIDATION SPLIT AUDIT")

print("\nChecking input dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found:\n{DATA_PATH}"
    )

print(f"Dataset found: {DATA_PATH}")


# ============================================================
# 4. CREATE DUCKDB CONNECTION
# ============================================================

con = duckdb.connect()

con.execute(
    f"SET memory_limit = '{MEMORY_LIMIT}'"
)

con.execute(
    f"SET threads = {THREADS}"
)


try:

    # ========================================================
    # 5. LOAD PARQUET DATASET
    # ========================================================

    print("\nLoading Parquet dataset...")

    # Escape the path for SQL.
    parquet_path = (
        DATA_PATH
        .as_posix()
        .replace("'", "''")
    )

    con.execute(
        f"""
        CREATE VIEW matched_data AS
        SELECT *
        FROM read_parquet('{parquet_path}')
        """
    )

    print("Parquet dataset loaded successfully.")

    # Verify required columns.

    available_columns = {
        row[0]
        for row in con.execute(
            "DESCRIBE matched_data"
        ).fetchall()
    }

    required_columns = {
        "date_local",
        "target_pm25",
        "lag_pm25",
        "state_code",
        "county_code",
        "site_num"
    }

    missing_columns = (
        required_columns - available_columns
    )

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    # ========================================================
    # 6. BASIC DATASET AUDIT
    # ========================================================

    print("\nRunning basic dataset audit...")

    basic_query = """
    SELECT

        COUNT(*) AS total_observations,

        COUNT(*) FILTER (
            WHERE target_pm25 IS NULL
        ) AS missing_target,

        COUNT(*) FILTER (
            WHERE lag_pm25 IS NULL
        ) AS missing_lag,

        COUNT(*) FILTER (
            WHERE date_local IS NULL
        ) AS missing_local_date,

        MIN(CAST(date_local AS DATE))
            AS first_local_date,

        MAX(CAST(date_local AS DATE))
            AS last_local_date,

        ROUND(MIN(target_pm25), 4)
            AS minimum_target,

        ROUND(MAX(target_pm25), 4)
            AS maximum_target

    FROM matched_data
    """

    basic_results = con.execute(
        basic_query
    ).fetchdf()

    # ========================================================
    # 7. TRAINING AND VALIDATION SUMMARY
    # ========================================================

    print("\nCalculating training and validation statistics...")

    period_query = f"""
    WITH classified AS (

        SELECT

            CASE
                WHEN CAST(date_local AS DATE)
                     < DATE '{TRAIN_END_DATE}'
                THEN 'TRAIN_JAN_SEP'

                ELSE 'VALIDATION_OCT_DEC'
            END AS period,

            CAST(state_code AS VARCHAR) || '-' ||
            CAST(county_code AS VARCHAR) || '-' ||
            CAST(site_num AS VARCHAR) AS physical_site_id,

            target_pm25

        FROM matched_data
    )

    SELECT

        period,

        COUNT(*) AS observations,

        COUNT(DISTINCT physical_site_id)
            AS physical_sites,

        ROUND(AVG(target_pm25), 4)
            AS mean_pm25,

        ROUND(MEDIAN(target_pm25), 4)
            AS median_pm25,

        ROUND(STDDEV_POP(target_pm25), 4)
            AS std_pm25,

        ROUND(MIN(target_pm25), 4)
            AS minimum_pm25,

        ROUND(MAX(target_pm25), 4)
            AS maximum_pm25,

        COUNT(*) FILTER (
            WHERE target_pm25 >= 35
        ) AS observations_ge_35,

        COUNT(*) FILTER (
            WHERE target_pm25 >= 100
        ) AS observations_ge_100,

        COUNT(*) FILTER (
            WHERE target_pm25 >= 500
        ) AS observations_ge_500,

        COUNT(*) FILTER (
            WHERE target_pm25 >= 1000
        ) AS observations_ge_1000

    FROM classified

    GROUP BY period

    ORDER BY period
    """

    period_results = con.execute(
        period_query
    ).fetchdf()

    # ========================================================
    # 8. MONTHLY OBSERVATION COVERAGE
    # ========================================================

    print("\nCalculating monthly coverage...")

    monthly_query = """
    WITH monthly_data AS (

        SELECT

            STRFTIME(
                CAST(date_local AS DATE),
                '%Y-%m'
            ) AS month,

            CAST(state_code AS VARCHAR) || '-' ||
            CAST(county_code AS VARCHAR) || '-' ||
            CAST(site_num AS VARCHAR) AS physical_site_id,

            target_pm25

        FROM matched_data
    )

    SELECT

        month,

        COUNT(*) AS observations,

        COUNT(DISTINCT physical_site_id)
            AS physical_sites,

        ROUND(AVG(target_pm25), 4)
            AS mean_pm25,

        ROUND(MEDIAN(target_pm25), 4)
            AS median_pm25,

        ROUND(STDDEV_POP(target_pm25), 4)
            AS std_pm25,

        COUNT(*) FILTER (
            WHERE target_pm25 >= 35
        ) AS observations_ge_35,

        COUNT(*) FILTER (
            WHERE target_pm25 >= 100
        ) AS observations_ge_100,

        COUNT(*) FILTER (
            WHERE target_pm25 >= 500
        ) AS observations_ge_500

    FROM monthly_data

    GROUP BY month

    ORDER BY month
    """

    monthly_results = con.execute(
        monthly_query
    ).fetchdf()

    # ========================================================
    # 9. PHYSICAL MONITORING SITE OVERLAP
    # ========================================================

    print("\nChecking monitoring-site overlap...")

    site_query = f"""
    WITH site_periods AS (

        SELECT DISTINCT

            CAST(state_code AS VARCHAR) || '-' ||
            CAST(county_code AS VARCHAR) || '-' ||
            CAST(site_num AS VARCHAR) AS site_id,

            CASE
                WHEN CAST(date_local AS DATE)
                     < DATE '{TRAIN_END_DATE}'
                THEN 'TRAIN'

                ELSE 'VALIDATION'
            END AS period

        FROM matched_data
    ),

    train_sites AS (

        SELECT site_id
        FROM site_periods
        WHERE period = 'TRAIN'

    ),

    validation_sites AS (

        SELECT site_id
        FROM site_periods
        WHERE period = 'VALIDATION'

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
        ) AS shared_sites,

        (
            SELECT COUNT(*)
            FROM train_sites t
            LEFT JOIN validation_sites v
                ON t.site_id = v.site_id
            WHERE v.site_id IS NULL
        ) AS train_only_sites,

        (
            SELECT COUNT(*)
            FROM validation_sites v
            LEFT JOIN train_sites t
                ON t.site_id = v.site_id
            WHERE t.site_id IS NULL
        ) AS validation_only_sites
    """

    site_results = con.execute(
        site_query
    ).fetchdf()

    # ========================================================
    # 10. DAILY COVERAGE
    # ========================================================

    print("\nChecking daily coverage...")

    daily_query = f"""
    WITH daily_data AS (

        SELECT

            CAST(date_local AS DATE) AS observation_date,

            CASE
                WHEN CAST(date_local AS DATE)
                     < DATE '{TRAIN_END_DATE}'
                THEN 'TRAIN_JAN_SEP'

                ELSE 'VALIDATION_OCT_DEC'
            END AS period

        FROM matched_data
    )

    SELECT

        period,

        COUNT(DISTINCT observation_date)
            AS observed_days,

        COUNT(DISTINCT STRFTIME(
            observation_date,
            '%Y-%m'
        )) AS observed_months,

        MIN(observation_date) AS first_date,

        MAX(observation_date) AS last_date

    FROM daily_data

    GROUP BY period

    ORDER BY period
    """

    daily_results = con.execute(
        daily_query
    ).fetchdf()

    # ========================================================
    # 11. VALIDATION CHECKS
    # ========================================================

    print("\nRunning validation checks...")

    checks = []

    total_observations = int(
        basic_results.loc[
            0, "total_observations"
        ]
    )

    missing_target = int(
        basic_results.loc[
            0, "missing_target"
        ]
    )

    missing_lag = int(
        basic_results.loc[
            0, "missing_lag"
        ]
    )

    missing_date = int(
        basic_results.loc[
            0, "missing_local_date"
        ]
    )

    checks.append(
        (
            "Dataset contains observations",
            total_observations > 0
        )
    )

    checks.append(
        (
            "No missing target values",
            missing_target == 0
        )
    )

    checks.append(
        (
            "No missing lag values",
            missing_lag == 0
        )
    )

    checks.append(
        (
            "No missing local dates",
            missing_date == 0
        )
    )

    period_names = set(
        period_results["period"].tolist()
    )

    checks.append(
        (
            "Both training and validation periods exist",
            period_names == {
                "TRAIN_JAN_SEP",
                "VALIDATION_OCT_DEC"
            }
        )
    )

    site_row = site_results.iloc[0]

    checks.append(
        (
            "Training and validation sites are identified",
            (
                int(site_row["train_sites"]) > 0
                and int(site_row["validation_sites"]) > 0
            )
        )
    )

    print_section("VALIDATION CHECK RESULTS")

    for check_name, passed in checks:

        status = "PASS" if passed else "FAIL"

        print(f"{status}: {check_name}")

    # ========================================================
    # 12. WRITE REPORT
    # ========================================================

    print("\nWriting audit report...")

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as report:

        report.write(
            "TEMPORAL VALIDATION SPLIT AUDIT\n"
        )

        report.write("=" * 70 + "\n\n")

        report.write("PROPOSED CHRONOLOGICAL SPLIT\n")
        report.write("-" * 70 + "\n")

        report.write(
            "Training   : January-September 2024\n"
        )

        report.write(
            "Validation : October-December 2024\n\n"
        )

        report.write("1. BASIC DATASET AUDIT\n")
        report.write("-" * 70 + "\n")

        report.write(
            basic_results.to_string(index=False)
        )

        report.write("\n\n")

        report.write(
            "2. TRAINING AND VALIDATION SUMMARY\n"
        )

        report.write("-" * 70 + "\n")

        report.write(
            period_results.to_string(index=False)
        )

        report.write("\n\n")

        report.write(
            "3. MONTHLY OBSERVATION COVERAGE\n"
        )

        report.write("-" * 70 + "\n")

        report.write(
            monthly_results.to_string(index=False)
        )

        report.write("\n\n")

        report.write(
            "4. PHYSICAL MONITORING SITE OVERLAP\n"
        )

        report.write("-" * 70 + "\n")

        report.write(
            site_results.to_string(index=False)
        )

        report.write("\n\n")

        report.write("5. DAILY COVERAGE\n")
        report.write("-" * 70 + "\n")

        report.write(
            daily_results.to_string(index=False)
        )

        report.write("\n\n")

        report.write("6. VALIDATION CHECKS\n")
        report.write("-" * 70 + "\n")

        for check_name, passed in checks:

            status = "PASS" if passed else "FAIL"

            report.write(
                f"{status}: {check_name}\n"
            )

        report.write("\n")

    # ========================================================
    # 13. DISPLAY ALL RESULTS
    # ========================================================

    print_section("BASIC DATASET AUDIT")

    print(
        basic_results.to_string(index=False)
    )

    print_section(
        "TRAINING AND VALIDATION SUMMARY"
    )

    print(
        period_results.to_string(index=False)
    )

    print_section(
        "MONTHLY OBSERVATION COVERAGE"
    )

    print(
        monthly_results.to_string(index=False)
    )

    print_section(
        "PHYSICAL MONITORING SITE OVERLAP"
    )

    print(
        site_results.to_string(index=False)
    )

    print_section("DAILY COVERAGE")

    print(
        daily_results.to_string(index=False)
    )

    print_section("AUDIT COMPLETED")

    print(
        f"\nReport saved to:\n{REPORT_PATH}"
    )

finally:

    # Always close the DuckDB connection,
    # even if an error occurs.

    con.close()
