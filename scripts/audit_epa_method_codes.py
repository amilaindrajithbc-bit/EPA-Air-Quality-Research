
from pathlib import Path

import duckdb
import pandas as pd


# --------------------------------------------------
# 1. Paths and settings
# --------------------------------------------------

ROOT = Path(r"D:\EPA_Air_Quality_Research")

PARQUET_DIRS = {
    2024: ROOT / "data" / "processed" / "parquet_2024",
    2025: ROOT / "data" / "processed" / "parquet_2025",
}

OUTPUT_DIR = (
    ROOT / "reports" / "data_quality_audit" / "method_code_audit"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS_OF_INTEREST = ["236", "238", "636", "638", "736", "738"]


# --------------------------------------------------
# 2. Audit one year
# --------------------------------------------------

def audit_year(year: int) -> None:
    parquet_files = sorted(
        PARQUET_DIRS[year].glob("part-*.parquet")
    )

    if not parquet_files:
        raise FileNotFoundError(
            f"No Parquet files found in {PARQUET_DIRS[year]}"
        )

    file_list = "[" + ", ".join(
        "'" + str(path).replace("\\", "/") + "'"
        for path in parquet_files
    ) + "]"

    con = duckdb.connect()

    try:
        # Keep only records whose GMT timestamp falls in the
        # target calendar year. Preserve source data unchanged.
        base_query = f"""
        WITH parsed AS (
            SELECT
                TRIM(CAST("State Code" AS VARCHAR)) AS state_code,
                TRIM(CAST("County Code" AS VARCHAR)) AS county_code,
                TRIM(CAST("Site Num" AS VARCHAR)) AS site_num,
                TRIM(CAST("Parameter Code" AS VARCHAR)) AS parameter_code,
                TRIM(CAST("POC" AS VARCHAR)) AS poc,
                TRIM(CAST("Method Code" AS VARCHAR)) AS method_code,
                TRIM(CAST("Method Name" AS VARCHAR)) AS method_name,

                TRY_CAST(
                    CONCAT(
                        TRIM(CAST("Date GMT" AS VARCHAR)),
                        ' ',
                        TRIM(CAST("Time GMT" AS VARCHAR))
                    ) AS TIMESTAMP
                ) AS timestamp_gmt

            FROM read_parquet({file_list})
        )

        SELECT *
        FROM parsed
        WHERE timestamp_gmt IS NOT NULL
          AND EXTRACT(YEAR FROM timestamp_gmt) = {year}
        """

        con.execute(
            f"CREATE TEMP VIEW annual_data AS {base_query}"
        )

        # A. Counts by method code.
        method_query = """
        SELECT
            method_code,
            method_name,
            COUNT(*) AS records,
            COUNT(DISTINCT state_code || '-' || county_code
                || '-' || site_num) AS physical_sites,
            COUNT(DISTINCT state_code || '-' || county_code
                || '-' || site_num || '-' || parameter_code
                || '-' || poc) AS monitoring_series,
            COUNT(DISTINCT timestamp_gmt) AS distinct_timestamps

        FROM annual_data
        GROUP BY method_code, method_name
        ORDER BY records DESC
        """

        method_summary = con.execute(method_query).df()

        method_path = (
            OUTPUT_DIR / f"method_code_summary_{year}.csv"
        )
        method_summary.to_csv(method_path, index=False)

        # B. Detailed counts for the six methods of interest.
        selected = method_summary[
            method_summary["method_code"].isin(
                METHODS_OF_INTEREST
            )
        ].copy()

        selected_path = (
            OUTPUT_DIR / f"selected_method_codes_{year}.csv"
        )
        selected.to_csv(selected_path, index=False)

        # C. Count distinct site/timestamp combinations where
        # original and corrected methods both occur.
        #
        # This is a site-level timestamp overlap, not proof that
        # each pair represents the same instrument or sample.
        overlap_query = """
        WITH method_events AS (
            SELECT DISTINCT
                state_code,
                county_code,
                site_num,
                parameter_code,
                timestamp_gmt,
                method_code
            FROM annual_data
            WHERE method_code IN ('236', '238', '636',
                                  '638', '736', '738')
        ),

        site_time AS (
            SELECT
                state_code,
                county_code,
                site_num,
                parameter_code,
                timestamp_gmt,

                MAX(CASE WHEN method_code = '236' THEN 1 ELSE 0 END)
                    AS has_236,
                MAX(CASE WHEN method_code = '238' THEN 1 ELSE 0 END)
                    AS has_238,
                MAX(CASE WHEN method_code = '636' THEN 1 ELSE 0 END)
                    AS has_636,
                MAX(CASE WHEN method_code = '638' THEN 1 ELSE 0 END)
                    AS has_638,
                MAX(CASE WHEN method_code = '736' THEN 1 ELSE 0 END)
                    AS has_736,
                MAX(CASE WHEN method_code = '738' THEN 1 ELSE 0 END)
                    AS has_738

            FROM method_events
            GROUP BY
                state_code,
                county_code,
                site_num,
                parameter_code,
                timestamp_gmt
        )

        SELECT
            '236_vs_736' AS method_pair,
            SUM(has_236) AS timestamps_with_original,
            SUM(has_736) AS timestamps_with_corrected,
            SUM(CASE WHEN has_236 = 1 AND has_736 = 1
                     THEN 1 ELSE 0 END) AS overlapping_site_timestamps
        FROM site_time

        UNION ALL

        SELECT
            '238_vs_738',
            SUM(has_238),
            SUM(has_738),
            SUM(CASE WHEN has_238 = 1 AND has_738 = 1
                     THEN 1 ELSE 0 END)
        FROM site_time

        UNION ALL

        SELECT
            '236_vs_636',
            SUM(has_236),
            SUM(has_636),
            SUM(CASE WHEN has_236 = 1 AND has_636 = 1
                     THEN 1 ELSE 0 END)
        FROM site_time

        UNION ALL

        SELECT
            '238_vs_638',
            SUM(has_238),
            SUM(has_638),
            SUM(CASE WHEN has_238 = 1 AND has_638 = 1
                     THEN 1 ELSE 0 END)
        FROM site_time
        """

        overlap_summary = con.execute(overlap_query).df()

        overlap_path = (
            OUTPUT_DIR / f"method_overlap_summary_{year}.csv"
        )
        overlap_summary.to_csv(overlap_path, index=False)

        print(f"\n{'=' * 60}")
        print(f"EPA METHOD-CODE AUDIT: {year}")
        print("=" * 60)

        print("\nAll method codes, highest counts first:")
        print(method_summary.head(15).to_string(index=False))

        print("\nMethods of interest:")
        if selected.empty:
            print("No records found for the six selected method codes.")
        else:
            print(selected.to_string(index=False))

        print("\nOriginal/corrected method overlap:")
        print(overlap_summary.to_string(index=False))

        print(f"\nSaved: {method_path}")
        print(f"Saved: {selected_path}")
        print(f"Saved: {overlap_path}")

    finally:
        con.close()


# --------------------------------------------------
# 3. Run both years
# --------------------------------------------------

if __name__ == "__main__":
    for year in [2024, 2025]:
        audit_year(year)

    print("\nEPA method-code audit completed.")


