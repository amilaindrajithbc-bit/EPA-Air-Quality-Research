"""
Audit EPA request-exclusion qualifiers in the 2024 spatial modelling population.

Run from the project root:
    python scripts\audit_spatial_request_exclusion.py

Outputs:
    reports\data_quality_audit\spatial_request_exclusion_summary.csv
    reports\data_quality_audit\spatial_request_exclusion_by_code.csv

This script audits data only. It does not delete or modify your datasets.
"""

from pathlib import Path
import re
import sys

import duckdb
import pandas as pd


# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_PARQUET = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "method_filtered"
    / "pm25_2024_method_filtered.parquet"
)

MANIFEST_CSV = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "spatial_split"
    / "site_split_2024.csv"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "data_quality_audit"
)


# EPA AQS Request Exclusion qualifier codes.
REQUEST_EXCLUSION_CODES = [
    "RA", "RB", "RC", "RD", "RE",
    "RF", "RG", "RH", "RI", "RJ",
    "RK", "RL", "RM", "RN", "RO",
    "RP", "RQ", "RR", "RS", "RT",
]


# ---------------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------------

def quote_ident(name):
    """Safely quote a DuckDB column name."""
    return '"' + name.replace('"', '""') + '"'


def normalize_name(name):
    """Normalize a column name for flexible matching."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_column(columns, candidates, description):
    """Find an actual column name from possible alternatives."""

    lookup = {
        normalize_name(column): column
        for column in columns
    }

    for candidate in candidates:
        key = normalize_name(candidate)

        if key in lookup:
            return lookup[key]

    raise ValueError(
        f"Cannot identify {description}.\n"
        f"Available columns: {list(columns)}\n"
        f"Expected one of: {candidates}"
    )


def numeric_key_sql(column_sql):
    """
    Normalize site identifiers such as 01, 001 and 1
    into the same numeric key for joining.
    """

    return (
        "TRY_CAST("
        f"TRIM(CAST({column_sql} AS VARCHAR)) "
        "AS BIGINT)"
    )


# ---------------------------------------------------------
# 3. MAIN AUDIT
# ---------------------------------------------------------

def main():

    print("=" * 75)
    print("EPA 2024 SPATIAL REQUEST-EXCLUSION AUDIT")
    print("=" * 75)

    # Check that input files exist.
    if not SOURCE_PARQUET.exists():
        raise FileNotFoundError(
            f"Source Parquet file not found:\n{SOURCE_PARQUET}"
        )

    if not MANIFEST_CSV.exists():
        raise FileNotFoundError(
            f"Site split manifest not found:\n{MANIFEST_CSV}"
        )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print(f"\nProject root: {PROJECT_ROOT}")
    print(f"Source file: {SOURCE_PARQUET}")
    print(f"Manifest: {MANIFEST_CSV}")

    # Connect to DuckDB.
    con = duckdb.connect()
    con.execute("SET threads = 4")

    source_path = (
        str(SOURCE_PARQUET)
        .replace("\\", "/")
        .replace("'", "''")
    )

    manifest_path = (
        str(MANIFEST_CSV)
        .replace("\\", "/")
        .replace("'", "''")
    )

    # Register files as views instead of loading everything into RAM.
    con.execute(f"""
        CREATE VIEW source_data AS
        SELECT *
        FROM read_parquet('{source_path}')
    """)

    con.execute(f"""
        CREATE VIEW split_manifest AS
        SELECT *
        FROM read_csv_auto(
            '{manifest_path}',
            header = true,
            all_varchar = true
        )
    """)

    source_columns = [
        row[0]
        for row in con.execute(
            "DESCRIBE source_data"
        ).fetchall()
    ]

    manifest_columns = [
        row[0]
        for row in con.execute(
            "DESCRIBE split_manifest"
        ).fetchall()
    ]

    # -----------------------------------------------------
    # 4. IDENTIFY SOURCE COLUMNS
    # -----------------------------------------------------

    state_col = find_column(
        source_columns,
        ["State Code", "State_Code", "state"],
        "source state code"
    )

    county_col = find_column(
        source_columns,
        ["County Code", "County_Code", "county"],
        "source county code"
    )

    site_col = find_column(
        source_columns,
        ["Site Num", "Site Number", "Site_Num", "site"],
        "source site number"
    )

    measurement_col = find_column(
        source_columns,
        [
            "Sample Measurement",
            "Arithmetic Mean",
            "sample_measurement"
        ],
        "PM2.5 measurement"
    )

    qualifier_col = find_column(
        source_columns,
        ["Qualifier", "Qualifiers", "Qualifier Code"],
        "qualifier"
    )

    latitude_col = find_column(
        source_columns,
        ["Latitude", "Latitude Measure", "latitude"],
        "latitude"
    )

    longitude_col = find_column(
        source_columns,
        ["Longitude", "Longitude Measure", "longitude"],
        "longitude"
    )

    date_col = find_column(
        source_columns,
        ["Date Local", "Date_Local", "date_local"],
        "local date"
    )

    time_col = find_column(
        source_columns,
        ["Time Local", "Time_Local", "time_local"],
        "local time"
    )

    # -----------------------------------------------------
    # 5. IDENTIFY MANIFEST COLUMNS
    # -----------------------------------------------------

    manifest_state_col = find_column(
        manifest_columns,
        ["State Code", "State_Code", "state_code", "state"],
        "manifest state code"
    )

    manifest_county_col = find_column(
        manifest_columns,
        ["County Code", "County_Code", "county_code", "county"],
        "manifest county code"
    )

    manifest_site_col = find_column(
        manifest_columns,
        [
            "Site Num",
            "Site Number",
            "Site_Num",
            "site_num",
            "site"
        ],
        "manifest site number"
    )

    split_col = find_column(
        manifest_columns,
        [
            "spatial_split",
            "split",
            "dataset",
            "partition",
            "set"
        ],
        "manifest train/test split"
    )

    # -----------------------------------------------------
    # 6. NORMALIZE SITE KEYS
    # -----------------------------------------------------

    con.execute(f"""
        CREATE TEMP VIEW manifest_normalized AS

        SELECT
            {numeric_key_sql(quote_ident(manifest_state_col))}
                AS state_key,

            {numeric_key_sql(quote_ident(manifest_county_col))}
                AS county_key,

            {numeric_key_sql(quote_ident(manifest_site_col))}
                AS site_key,

            LOWER(
                TRIM(
                    CAST(
                        {quote_ident(split_col)}
                        AS VARCHAR
                    )
                )
            ) AS split_raw

        FROM split_manifest
    """)

    print("\nSplit labels in manifest:")

    split_labels = con.execute("""
        SELECT
            split_raw,
            COUNT(*) AS rows
        FROM manifest_normalized
        GROUP BY split_raw
        ORDER BY split_raw
    """).df()

    print(split_labels.to_string(index=False))

    # -----------------------------------------------------
    # 7. NORMALIZE SOURCE FIELDS
    # -----------------------------------------------------

    con.execute(f"""
        CREATE TEMP VIEW source_normalized AS

        SELECT
            *,

            {numeric_key_sql(quote_ident(state_col))}
                AS state_key,

            {numeric_key_sql(quote_ident(county_col))}
                AS county_key,

            {numeric_key_sql(quote_ident(site_col))}
                AS site_key,

            TRY_CAST(
                {quote_ident(measurement_col)}
                AS DOUBLE
            ) AS pm25_numeric,

            TRY_CAST(
                {quote_ident(latitude_col)}
                AS DOUBLE
            ) AS latitude_numeric,

            TRY_CAST(
                {quote_ident(longitude_col)}
                AS DOUBLE
            ) AS longitude_numeric,

            TRIM(
                CAST({quote_ident(date_col)} AS VARCHAR)
            ) AS date_local_text,

            TRIM(
                CAST({quote_ident(time_col)} AS VARCHAR)
            ) AS time_local_text,

            UPPER(
                TRIM(
                    COALESCE(
                        CAST({quote_ident(qualifier_col)} AS VARCHAR),
                        ''
                    )
                )
            ) AS qualifier_text

        FROM source_data
    """)

    # -----------------------------------------------------
    # 8. ASSIGN TRAIN/TEST SPLIT
    # -----------------------------------------------------

    con.execute("""
        CREATE TEMP VIEW joined_population AS

        SELECT
            s.*,

            CASE
                WHEN m.split_raw IN ('train', 'training')
                    THEN 'train'

                WHEN m.split_raw IN (
                    'test',
                    'testing',
                    'holdout',
                    'heldout'
                )
                    THEN 'test'

                ELSE NULL
            END AS spatial_split

        FROM source_normalized s

        LEFT JOIN manifest_normalized m
          ON s.state_key = m.state_key
         AND s.county_key = m.county_key
         AND s.site_key = m.site_key
    """)

    # -----------------------------------------------------
    # 9. DEFINE THE ELIGIBLE SPATIAL POPULATION
    # -----------------------------------------------------

    # The same basic population rules used for the spatial
    # dataset: nonnegative target, valid local date/time,
    # valid coordinates, and an assigned train/test split.

    con.execute(r"""
        CREATE TEMP VIEW population_flags AS

        SELECT
            *,

            regexp_split_to_array(
                regexp_replace(
                    qualifier_text,
                    '[,;|]+',
                    ' ',
                    'g'
                ),
                '\s+'
            ) AS qualifier_tokens,

            (
                pm25_numeric IS NOT NULL
                AND pm25_numeric >= 0

                AND TRY_CAST(
                    date_local_text AS DATE
                ) IS NOT NULL

                AND TRY_CAST(
                    time_local_text AS TIME
                ) IS NOT NULL

                AND latitude_numeric BETWEEN -90 AND 90
                AND longitude_numeric BETWEEN -180 AND 180

                AND spatial_split IS NOT NULL
            ) AS spatial_eligible

        FROM joined_population
    """)

    code_list_sql = (
        "["
        + ", ".join(
            f"'{code}'"
            for code in REQUEST_EXCLUSION_CODES
        )
        + "]"
    )

    con.execute(f"""
        CREATE TEMP VIEW audited_population AS

        SELECT
            *,

            list_has_any(
                qualifier_tokens,
                {code_list_sql}
            ) AS has_request_exclusion

        FROM population_flags

        WHERE spatial_eligible
    """)

    # -----------------------------------------------------
    # 10. CALCULATE POPULATION COUNTS
    # -----------------------------------------------------

    source_total = con.execute("""
        SELECT COUNT(*)
        FROM source_data
    """).fetchone()[0]

    joined_total = con.execute("""
        SELECT COUNT(*)
        FROM joined_population
    """).fetchone()[0]

    eligible_total = con.execute("""
        SELECT COUNT(*)
        FROM audited_population
    """).fetchone()[0]

    unassigned_total = con.execute("""
        SELECT COUNT(*)
        FROM joined_population
        WHERE spatial_split IS NULL
    """).fetchone()[0]

    # Overall, train and test counts.
    split_summary = con.execute("""
        SELECT
            spatial_split,

            COUNT(*) AS eligible_rows,

            COUNT(*) FILTER (
                WHERE has_request_exclusion
            ) AS rows_with_request_exclusion,

            ROUND(
                100.0 *
                COUNT(*) FILTER (
                    WHERE has_request_exclusion
                )
                / NULLIF(COUNT(*), 0),
                4
            ) AS percent_with_request_exclusion,

            COUNT(*) FILTER (
                WHERE qualifier_text = ''
            ) AS rows_without_qualifier

        FROM audited_population

        GROUP BY spatial_split

        ORDER BY
            CASE spatial_split
                WHEN 'train' THEN 1
                WHEN 'test' THEN 2
                ELSE 3
            END
    """).df()

    overall_summary = con.execute("""
        SELECT
            'overall' AS spatial_split,

            COUNT(*) AS eligible_rows,

            COUNT(*) FILTER (
                WHERE has_request_exclusion
            ) AS rows_with_request_exclusion,

            ROUND(
                100.0 *
                COUNT(*) FILTER (
                    WHERE has_request_exclusion
                )
                / NULLIF(COUNT(*), 0),
                4
            ) AS percent_with_request_exclusion,

            COUNT(*) FILTER (
                WHERE qualifier_text = ''
            ) AS rows_without_qualifier

        FROM audited_population
    """).df()

    summary = pd.concat(
        [overall_summary, split_summary],
        ignore_index=True
    )

    summary.insert(0, "source_rows", source_total)
    summary.insert(1, "joined_rows_before_eligibility", joined_total)
    summary.insert(2, "rows_without_recognized_split", unassigned_total)

    summary_path = (
        REPORT_DIR
        / "spatial_request_exclusion_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    # -----------------------------------------------------
    # 11. COUNT EACH REQUEST-EXCLUSION CODE
    # -----------------------------------------------------

    code_results = []

    for code in REQUEST_EXCLUSION_CODES:

        counts = con.execute(f"""
            SELECT
                spatial_split,

                COUNT(*) FILTER (
                    WHERE list_contains(
                        qualifier_tokens,
                        '{code}'
                    )
                ) AS rows_with_code

            FROM audited_population

            GROUP BY spatial_split
        """).df()

        counts_by_split = {
            str(row["spatial_split"]): int(row["rows_with_code"])
            for _, row in counts.iterrows()
        }

        overall_count = con.execute(f"""
            SELECT COUNT(*)

            FROM audited_population

            WHERE list_contains(
                qualifier_tokens,
                '{code}'
            )
        """).fetchone()[0]

        code_results.append({
            "qualifier_code": code,
            "overall_rows": int(overall_count),
            "train_rows": counts_by_split.get("train", 0),
            "test_rows": counts_by_split.get("test", 0),
        })

    code_df = pd.DataFrame(code_results)

    code_path = (
        REPORT_DIR
        / "spatial_request_exclusion_by_code.csv"
    )

    code_df.to_csv(
        code_path,
        index=False
    )

    # -----------------------------------------------------
    # 12. CHECK FOR SITES ASSIGNED TO BOTH SPLITS
    # -----------------------------------------------------

    overlap_count = con.execute("""
        SELECT COUNT(*)

        FROM (
            SELECT
                state_key,
                county_key,
                site_key

            FROM manifest_normalized

            GROUP BY
                state_key,
                county_key,
                site_key

            HAVING COUNT(
                DISTINCT split_raw
            ) > 1
        )
    """).fetchone()[0]

    # -----------------------------------------------------
    # 13. PRINT RESULTS
    # -----------------------------------------------------

    print("\n" + "=" * 75)
    print("AUDIT SUMMARY")
    print("=" * 75)

    print(f"Source rows: {source_total:,}")
    print(f"Rows after site-manifest join: {joined_total:,}")
    print(f"Rows without recognized split: {unassigned_total:,}")
    print(f"Eligible spatial rows: {eligible_total:,}")
    print(f"Sites assigned to multiple split labels: {overlap_count:,}")

    print("\nOverall and train/test summary:")

    print(
        summary.to_string(index=False)
    )

    print("\nRequest-exclusion counts by code:")
    print(
        code_df.to_string(index=False)
    )

    print("\nReports saved:")
    print(summary_path)
    print(code_path)

    # -----------------------------------------------------
    # 14. WARNINGS
    # -----------------------------------------------------

    if unassigned_total > 0:
        print(
            "\nWARNING: Some rows did not receive a train/test split. "
            "Check site identifiers, manifest columns and split labels."
        )

    if overlap_count > 0:
        print(
            "\nWARNING: Some sites appear in multiple split labels. "
            "Resolve this before using the spatial split."
        )

    print("\nAudit completed. No source data was modified.")

    con.close()


# ---------------------------------------------------------
# 15. RUN SCRIPT
# ---------------------------------------------------------

if __name__ == "__main__":

    try:
        main()

    except Exception as error:
        print(
            f"\nAUDIT FAILED: {error}",
            file=sys.stderr
        )

        print(
            "\nPlease copy the complete error message. "
            "Do not delete or modify the original Parquet files.",
            file=sys.stderr
        )

        sys.exit(1)
