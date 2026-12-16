
"""
EPA PM2.5 - Full Training Data Extreme-Value Audit

Purpose:
    1. Audit January-September 2024 primary training data.
    2. Audit Request Exclusion sensitivity training data.
    3. Calculate overall PM2.5 statistics.
    4. Count extreme observations at multiple thresholds.
    5. Examine concentration-band distribution.
    6. Examine monthly extreme-event distribution.
    7. Identify physical monitoring sites containing extreme values.
    8. Compare primary and sensitivity datasets.

IMPORTANT:
    - This script does not modify original Parquet datasets.
    - This script does not train any machine-learning models.
    - This script does not use validation data.
"""

import os
import sys
import duckdb
import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = os.getcwd()

DATA_DIR = os.path.join(
    ROOT,
    "data",
    "processed",
    "temporal_validation_split"
)

REPORT_DIR = os.path.join(
    ROOT,
    "reports",
    "temporal_analysis",
    "extreme_training_audit"
)

TEMP_DIR = os.path.join(
    ROOT,
    "temp",
    "duckdb_extreme_training_audit"
)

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

THRESHOLDS = [
    35,
    100,
    200,
    500,
    700,
    1000
]


# ============================================================
# 2. DISPLAY FUNCTIONS
# ============================================================

def print_section(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def print_table(title, dataframe):

    print(f"\n{title}")

    if dataframe.empty:
        print("No records found.")
    else:
        print(dataframe.to_string(index=False))


# ============================================================
# 3. CHECK INPUT FILES
# ============================================================

print_section("INPUT DATASET VALIDATION")

for dataset_name, path in DATASETS.items():

    if not os.path.isfile(path):

        print(f"ERROR: Dataset not found: {path}")
        sys.exit(1)

    print(f"{dataset_name}: FOUND")


# ============================================================
# 4. CREATE DUCKDB CONNECTION
# ============================================================

con = duckdb.connect()

con.execute("SET memory_limit = '4GB'")
con.execute("SET threads = 4")

temp_dir_sql = TEMP_DIR.replace("\\", "/")

con.execute(
    f"SET temp_directory = '{temp_dir_sql}'"
)


# ============================================================
# 5. DATASET AUDIT FUNCTION
# ============================================================

def audit_dataset(dataset_name, parquet_path):

    print_section(
        f"{dataset_name.upper()} TRAINING DATA AUDIT"
    )

    parquet_path_sql = parquet_path.replace("\\", "/")

    # --------------------------------------------------------
    # 5.1 OVERALL STATISTICS
    # --------------------------------------------------------

    overall_query = f"""
        SELECT

            COUNT(*) AS total_observations,

            COUNT(*) FILTER (
                WHERE {TARGET} IS NULL
            ) AS missing_targets,

            MIN({TARGET}) AS minimum_pm25,

            MAX({TARGET}) AS maximum_pm25,

            AVG({TARGET}) AS mean_pm25,

            MEDIAN({TARGET}) AS median_pm25,

            STDDEV_POP({TARGET}) AS standard_deviation,

            QUANTILE_CONT(
                {TARGET}, 0.90
            ) AS percentile_90,

            QUANTILE_CONT(
                {TARGET}, 0.95
            ) AS percentile_95,

            QUANTILE_CONT(
                {TARGET}, 0.99
            ) AS percentile_99,

            COUNT(*) FILTER (
                WHERE {TARGET} < 0
            ) AS negative_values,

            COUNT(*) FILTER (
                WHERE {TARGET} >= 35
            ) AS observations_ge_35,

            COUNT(*) FILTER (
                WHERE {TARGET} >= 100
            ) AS observations_ge_100,

            COUNT(*) FILTER (
                WHERE {TARGET} >= 200
            ) AS observations_ge_200,

            COUNT(*) FILTER (
                WHERE {TARGET} >= 500
            ) AS observations_ge_500,

            COUNT(*) FILTER (
                WHERE {TARGET} >= 700
            ) AS observations_ge_700,

            COUNT(*) FILTER (
                WHERE {TARGET} >= 1000
            ) AS observations_ge_1000

        FROM read_parquet('{parquet_path_sql}')
    """

    overall = con.execute(
        overall_query
    ).df()

    print_table(
        "OVERALL STATISTICS",
        overall
    )

    # --------------------------------------------------------
    # 5.2 CONCENTRATION-BAND DISTRIBUTION
    # --------------------------------------------------------

    band_query = f"""
        WITH classified AS (

            SELECT

                CASE
                    WHEN {TARGET} < 5 THEN '<5'
                    WHEN {TARGET} < 15 THEN '5-15'
                    WHEN {TARGET} < 35 THEN '15-35'
                    WHEN {TARGET} < 100 THEN '35-100'
                    WHEN {TARGET} < 200 THEN '100-200'
                    WHEN {TARGET} < 500 THEN '200-500'
                    WHEN {TARGET} < 700 THEN '500-700'
                    WHEN {TARGET} < 1000 THEN '700-1000'
                    ELSE '1000+'
                END AS concentration_band,

                {TARGET}

            FROM read_parquet('{parquet_path_sql}')
        )

        SELECT

            concentration_band,

            COUNT(*) AS observations,

            ROUND(
                100.0 * COUNT(*) /
                SUM(COUNT(*)) OVER (),
                6
            ) AS percentage

        FROM classified

        GROUP BY concentration_band

        ORDER BY
            CASE concentration_band
                WHEN '<5' THEN 1
                WHEN '5-15' THEN 2
                WHEN '15-35' THEN 3
                WHEN '35-100' THEN 4
                WHEN '100-200' THEN 5
                WHEN '200-500' THEN 6
                WHEN '500-700' THEN 7
                WHEN '700-1000' THEN 8
                ELSE 9
            END
    """

    bands = con.execute(
        band_query
    ).df()

    print_table(
        "CONCENTRATION-BAND DISTRIBUTION",
        bands
    )

    # --------------------------------------------------------
    # 5.3 MONTHLY EXTREME-VALUE DISTRIBUTION
    # --------------------------------------------------------

    # First derive the month in a CTE.
    # Then aggregate using the derived month column.

    monthly_query = f"""
        WITH prepared AS (

            SELECT

                STRFTIME(
                    CAST(date_local AS DATE),
                    '%Y-%m'
                ) AS month,

                {TARGET}

            FROM read_parquet('{parquet_path_sql}')
        )

        SELECT

            month,

            COUNT(*) AS total_observations,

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

            MAX({TARGET}) AS monthly_maximum

        FROM prepared

        GROUP BY month

        ORDER BY month
    """

    monthly = con.execute(
        monthly_query
    ).df()

    print_table(
        "MONTHLY EXTREME-VALUE DISTRIBUTION",
        monthly
    )

    # --------------------------------------------------------
    # 5.4 PHYSICAL MONITORING SITE DISTRIBUTION
    # --------------------------------------------------------

    site_query = f"""
        SELECT

            state_code,

            county_code,

            site_num,

            COUNT(*) AS total_observations,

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

            MAX({TARGET}) AS maximum_pm25

        FROM read_parquet('{parquet_path_sql}')

        GROUP BY

            state_code,

            county_code,

            site_num

        HAVING COUNT(*) FILTER (
            WHERE {TARGET} >= 100
        ) > 0

        ORDER BY

            ge_500 DESC,

            ge_200 DESC,

            maximum_pm25 DESC
    """

    sites = con.execute(
        site_query
    ).df()

    print(
        "\nMONITORING SITES WITH PM2.5 >= 100"
    )

    print(
        f"Number of sites: {len(sites):,}"
    )

    print(
        sites.head(30).to_string(index=False)
        if not sites.empty
        else "No sites found."
    )

    # --------------------------------------------------------
    # 5.5 DATA QUALITY CHECKS
    # --------------------------------------------------------

    total = int(
        overall.loc[0, "total_observations"]
    )

    missing = int(
        overall.loc[0, "missing_targets"]
    )

    negative = int(
        overall.loc[0, "negative_values"]
    )

    checks = pd.DataFrame([
        {
            "check": "Dataset contains observations",
            "result": total > 0
        },
        {
            "check": "No missing target values",
            "result": missing == 0
        },
        {
            "check": "No negative target values",
            "result": negative == 0
        },
        {
            "check": "Monthly totals reconcile",
            "result": int(monthly["total_observations"].sum()) == total
        },
        {
            "check": "Concentration bands reconcile",
            "result": int(bands["observations"].sum()) == total
        }
    ])

    print_table(
        "DATA QUALITY CHECKS",
        checks
    )

    if not checks["result"].all():

        raise RuntimeError(
            f"One or more audit checks failed for {dataset_name}"
        )

    # --------------------------------------------------------
    # 5.6 SAVE CSV REPORTS
    # --------------------------------------------------------

    reports = {
        "overall": overall,
        "concentration_bands": bands,
        "monthly": monthly,
        "extreme_sites": sites,
        "quality_checks": checks
    }

    for report_name, dataframe in reports.items():

        filename = (
            f"{dataset_name}_{report_name}.csv"
        )

        output_path = os.path.join(
            REPORT_DIR,
            filename
        )

        dataframe.to_csv(
            output_path,
            index=False
        )

    print(
        f"\nReports saved for {dataset_name}."
    )

    return reports


# ============================================================
# 6. RUN AUDITS
# ============================================================

results = {}

try:

    for dataset_name, parquet_path in DATASETS.items():

        results[dataset_name] = audit_dataset(
            dataset_name,
            parquet_path
        )

    # --------------------------------------------------------
    # 6.1 PRIMARY VS SENSITIVITY COMPARISON
    # --------------------------------------------------------

    print_section(
        "PRIMARY VS REQUEST EXCLUSION SENSITIVITY"
    )

    comparison_rows = []

    for dataset_name, report in results.items():

        overall = report["overall"].iloc[0]

        comparison_rows.append({

            "dataset": dataset_name,

            "total_observations":
                int(overall["total_observations"]),

            "ge_35":
                int(overall["observations_ge_35"]),

            "ge_100":
                int(overall["observations_ge_100"]),

            "ge_200":
                int(overall["observations_ge_200"]),

            "ge_500":
                int(overall["observations_ge_500"]),

            "ge_700":
                int(overall["observations_ge_700"]),

            "ge_1000":
                int(overall["observations_ge_1000"]),

            "maximum_pm25":
                float(overall["maximum_pm25"])

        })

    comparison = pd.DataFrame(
        comparison_rows
    )

    print_table(
        "DATASET COMPARISON",
        comparison
    )

    comparison.to_csv(
        os.path.join(
            REPORT_DIR,
            "primary_vs_sensitivity_comparison.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # 6.2 FINAL SUMMARY
    # --------------------------------------------------------

    print_section(
        "AUDIT COMPLETED SUCCESSFULLY"
    )

    print(
        "Primary training dataset: AUDITED"
    )

    print(
        "Request Exclusion sensitivity dataset: AUDITED"
    )

    print(
        "\nOriginal Parquet datasets were not modified."
    )

    print(
        "\nNo model training was performed."
    )

    print(
        "\nOutput directory:"
    )

    print(REPORT_DIR)

except Exception as error:

    print_section("AUDIT FAILED")

    print(type(error).__name__)
    print(str(error))

    raise

finally:

    con.close()
