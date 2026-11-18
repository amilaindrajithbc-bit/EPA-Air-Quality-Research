
"""
EPA PM2.5 Data Quality Audit
Years: 2024 and 2025

Reads existing Parquet files without modifying them.
Creates audit reports in reports/data_quality_audit/.
"""

from pathlib import Path
import sys
import duckdb


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "data_quality_audit"
)

YEARS = [2024, 2025]


# --------------------------------------------------
# 2. FIND PARQUET FILES
# --------------------------------------------------

def get_parquet_path(year):
    folder = PROCESSED_DIR / f"parquet_{year}"

    if not folder.exists():
        raise FileNotFoundError(
            f"Folder not found: {folder}"
        )

    files = list(folder.glob("part-*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in {folder}"
        )

    return str(
        folder / "part-*.parquet"
    ).replace("\\", "/")


# --------------------------------------------------
# 3. AUDIT ONE YEAR
# --------------------------------------------------

def audit_year(connection, year):

    print("\n" + "=" * 60)
    print(f"DATA QUALITY AUDIT: {year}")
    print("=" * 60)

    parquet_path = get_parquet_path(year)
    parquet_path = parquet_path.replace("'", "''")

    view_name = f"data_{year}"

    connection.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW {view_name} AS
        SELECT *
        FROM read_parquet(
            '{parquet_path}',
            union_by_name = true
        )
        """
    )

    # Convert text fields into numeric/timestamp values.
    measurement = (
        'TRY_CAST("Sample Measurement" AS DOUBLE)'
    )

    latitude = 'TRY_CAST("Latitude" AS DOUBLE)'
    longitude = 'TRY_CAST("Longitude" AS DOUBLE)'

    timestamp = """
        TRY_CAST(
            CONCAT("Date GMT", ' ', "Time GMT")
            AS TIMESTAMP
        )
    """

    # --------------------------------------------------
    # A. OVERALL DATA QUALITY
    # --------------------------------------------------

    summary = connection.execute(
        f"""
        SELECT
            COUNT(*) AS total_rows,

            COUNT({measurement})
                AS numeric_measurements,

            COUNT(*) - COUNT({measurement})
                AS missing_or_unparseable_measurements,

            COUNT(*) FILTER (
                WHERE "Sample Measurement" IS NULL
                   OR TRIM("Sample Measurement") = ''
            ) AS blank_measurements,

            COUNT(*) FILTER (
                WHERE {measurement} < 0
            ) AS negative_measurements,

            MIN({measurement})
                AS minimum_measurement,

            MAX({measurement})
                AS maximum_measurement,

            COUNT(*) FILTER (
                WHERE {timestamp} IS NULL
            ) AS invalid_gmt_timestamps,

            COUNT(*) FILTER (
                WHERE {latitude} IS NULL
                   OR {longitude} IS NULL
            ) AS missing_or_invalid_coordinates,

            COUNT(*) FILTER (
                WHERE "Qualifier" IS NOT NULL
                  AND TRIM("Qualifier") <> ''
                  AND LOWER(TRIM("Qualifier")) <> 'none'
            ) AS qualified_rows,

            COUNT(*) FILTER (
                WHERE "Method Code" IS NULL
                   OR TRIM("Method Code") = ''
                   OR LOWER(TRIM("Method Code")) = 'none'
            ) AS missing_method_codes,

            COUNT(DISTINCT "Units of Measure")
                AS distinct_measurement_units

        FROM {view_name}
        """
    ).df()

    summary.to_csv(
        OUTPUT_DIR / f"summary_{year}.csv",
        index=False
    )

    print(summary.to_string(index=False))

    # --------------------------------------------------
    # B. QUALIFIER FREQUENCIES
    # --------------------------------------------------

    qualifiers = connection.execute(
        f"""
        SELECT
            CASE
                WHEN "Qualifier" IS NULL
                  OR TRIM("Qualifier") = ''
                  OR LOWER(TRIM("Qualifier")) = 'none'
                THEN '(blank / none)'
                ELSE TRIM("Qualifier")
            END AS qualifier,

            COUNT(*) AS records

        FROM {view_name}

        GROUP BY 1

        ORDER BY records DESC
        """
    ).df()

    qualifiers.to_csv(
        OUTPUT_DIR / f"qualifier_counts_{year}.csv",
        index=False
    )

    # --------------------------------------------------
    # C. MEASUREMENT METHOD SUMMARY
    # --------------------------------------------------

    methods = connection.execute(
        f"""
        SELECT
            COALESCE(
                NULLIF(TRIM("Method Type"), ''),
                '(blank)'
            ) AS method_type,

            COALESCE(
                NULLIF(TRIM("Method Code"), ''),
                '(blank)'
            ) AS method_code,

            COUNT(*) AS records,

            COUNT(*) FILTER (
                WHERE {measurement} < 0
            ) AS negative_records,

            MIN({measurement}) AS minimum_measurement,

            MAX({measurement}) AS maximum_measurement

        FROM {view_name}

        GROUP BY 1, 2

        ORDER BY records DESC
        """
    ).df()

    methods.to_csv(
        OUTPUT_DIR / f"method_summary_{year}.csv",
        index=False
    )

    # --------------------------------------------------
    # D. EXTREME VALUES
    # Flag values >= 100; do not delete them.
    # --------------------------------------------------

    extremes = connection.execute(
        f"""
        SELECT
            "State Code",
            "County Code",
            "Site Num",
            "POC",
            "Date GMT",
            "Time GMT",
            "Sample Measurement",
            "Qualifier",
            "Method Type",
            "Method Code",
            "Method Name"

        FROM {view_name}

        WHERE {measurement} >= 100

        ORDER BY {measurement} DESC
        """
    ).df()

    extremes.to_csv(
        OUTPUT_DIR / f"extreme_values_ge_100_{year}.csv",
        index=False
    )

    print(
        f"Extreme-value records (>= 100): "
        f"{len(extremes):,}"
    )

    # --------------------------------------------------
    # E. DUPLICATE SERIES/TIMESTAMP CHECK
    # --------------------------------------------------

    duplicate_check = connection.execute(
        f"""
        WITH parsed AS (
            SELECT
                "State Code",
                "County Code",
                "Site Num",
                "Parameter Code",
                "POC",
                {timestamp} AS ts

            FROM {view_name}
        )

        SELECT
            COUNT(*) FILTER (
                WHERE ts IS NOT NULL
            ) AS valid_timestamp_rows,

            COUNT(*) FILTER (
                WHERE ts IS NULL
            ) AS invalid_timestamp_rows,

            COUNT(*) - COUNT(
                DISTINCT CONCAT_WS(
                    '|',
                    COALESCE("State Code", ''),
                    COALESCE("County Code", ''),
                    COALESCE("Site Num", ''),
                    COALESCE("Parameter Code", ''),
                    COALESCE("POC", ''),
                    COALESCE(CAST(ts AS VARCHAR), '')
                )
            ) AS additional_rows_in_repeated_keys

        FROM parsed
        """
    ).df()

    duplicate_check.to_csv(
        OUTPUT_DIR / f"timestamp_key_check_{year}.csv",
        index=False
    )

    print("\nTimestamp key check:")
    print(duplicate_check.to_string(index=False))

    # --------------------------------------------------
    # F. EXACT ONE-HOUR PAIRS
    #
    # A previous observation must be exactly one hour
    # before the current observation in the same series.
    # Negative measurements are retained for this audit.
    # --------------------------------------------------

    pairs = connection.execute(
        f"""
        WITH parsed AS (
            SELECT
                "State Code" AS state_code,
                "County Code" AS county_code,
                "Site Num" AS site_num,
                "Parameter Code" AS parameter_code,
                "POC" AS poc,

                {timestamp} AS ts,

                {measurement} AS measurement

            FROM {view_name}
        ),

        valid AS (
            SELECT *
            FROM parsed
            WHERE ts IS NOT NULL
              AND measurement IS NOT NULL
        )

        SELECT
            COUNT(*) AS exact_one_hour_numeric_pairs

        FROM valid current

        INNER JOIN valid previous

            ON current.state_code =
               previous.state_code

           AND current.county_code =
               previous.county_code

           AND current.site_num =
               previous.site_num

           AND current.parameter_code =
               previous.parameter_code

           AND current.poc =
               previous.poc

           AND current.ts =
               previous.ts + INTERVAL '1 hour'
        """
    ).df()

    pairs.to_csv(
        OUTPUT_DIR / f"exact_hour_pairs_{year}.csv",
        index=False
    )

    print("\nExact one-hour numeric pairs:")
    print(pairs.to_string(index=False))

    # --------------------------------------------------
    # G. SAVE TEXT SUMMARY
    # --------------------------------------------------

    s = summary.iloc[0]
    d = duplicate_check.iloc[0]

    pair_count = int(
        pairs.iloc[0]["exact_one_hour_numeric_pairs"]
    )

    report = f"""
EPA PM2.5 DATA QUALITY AUDIT — {year}
==================================================

Total rows: {int(s['total_rows']):,}

Numeric measurements:
{int(s['numeric_measurements']):,}

Missing/unparseable measurements:
{int(s['missing_or_unparseable_measurements']):,}

Blank measurement strings:
{int(s['blank_measurements']):,}

Negative measurements:
{int(s['negative_measurements']):,}

Minimum measurement:
{s['minimum_measurement']}

Maximum measurement:
{s['maximum_measurement']}

Invalid GMT timestamps:
{int(s['invalid_gmt_timestamps']):,}

Missing/invalid coordinates:
{int(s['missing_or_invalid_coordinates']):,}

Rows with qualifiers:
{int(s['qualified_rows']):,}

Rows with missing method codes:
{int(s['missing_method_codes']):,}

Distinct measurement units:
{int(s['distinct_measurement_units']):,}

Valid timestamp rows:
{int(d['valid_timestamp_rows']):,}

Invalid timestamp rows:
{int(d['invalid_timestamp_rows']):,}

Additional rows in repeated series/time keys:
{int(d['additional_rows_in_repeated_keys']):,}

Exact one-hour numeric pairs:
{pair_count:,}

Note:
Extreme values are flagged for investigation,
not automatically removed.

Negative measurements are retained in this initial audit.
Final inclusion rules will be decided after reviewing results.
"""

    report_path = (
        OUTPUT_DIR / f"audit_summary_{year}.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    print("\nAudit summary saved.")


# --------------------------------------------------
# 4. MAIN FUNCTION
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("EPA PM2.5 DATA QUALITY AUDIT")
    print(f"Project: {PROJECT_ROOT}")
    print(f"Output:  {OUTPUT_DIR}")

    connection = duckdb.connect(
        database=":memory:"
    )

    try:
        for year in YEARS:
            audit_year(connection, year)

    except Exception as error:
        print("\nAUDIT FAILED")
        print(f"Error: {error}")
        print(
            "Your original Parquet files were not modified."
        )
        return 1

    finally:
        connection.close()

    print("\n" + "=" * 60)
    print("AUDIT COMPLETED")
    print(f"Reports saved in: {OUTPUT_DIR}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
