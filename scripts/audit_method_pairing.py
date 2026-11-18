
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")

PARQUET_DIRS = {
    2024: ROOT / "data" / "processed" / "parquet_2024",
    2025: ROOT / "data" / "processed" / "parquet_2025",
}

OUTPUT_DIR = (
    ROOT / "reports" / "data_quality_audit" / "method_code_audit"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def audit_year(year):
    files = sorted(PARQUET_DIRS[year].glob("part-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files for {year}")

    file_list = "[" + ", ".join(
        "'" + str(p).replace("\\", "/") + "'" for p in files
    ) + "]"

    con = duckdb.connect()

    try:
        con.execute(f"""
            CREATE TEMP VIEW annual AS
            SELECT
                TRIM(CAST("State Code" AS VARCHAR)) AS state_code,
                TRIM(CAST("County Code" AS VARCHAR)) AS county_code,
                TRIM(CAST("Site Num" AS VARCHAR)) AS site_num,
                TRIM(CAST("Parameter Code" AS VARCHAR)) AS parameter_code,
                TRIM(CAST("POC" AS VARCHAR)) AS poc,
                TRIM(CAST("Method Code" AS VARCHAR)) AS method_code,
                TRY_CAST(
                    CONCAT(
                        TRIM(CAST("Date GMT" AS VARCHAR)),
                        ' ',
                        TRIM(CAST("Time GMT" AS VARCHAR))
                    ) AS TIMESTAMP
                ) AS timestamp_gmt,
                TRY_CAST(
                    TRIM(CAST("Sample Measurement" AS VARCHAR))
                    AS DOUBLE
                ) AS measurement
            FROM read_parquet({file_list})
            WHERE TRY_CAST(
                CONCAT(
                    TRIM(CAST("Date GMT" AS VARCHAR)),
                    ' ',
                    TRIM(CAST("Time GMT" AS VARCHAR))
                ) AS TIMESTAMP
            ) IS NOT NULL
              AND EXTRACT(YEAR FROM TRY_CAST(
                CONCAT(
                    TRIM(CAST("Date GMT" AS VARCHAR)),
                    ' ',
                    TRIM(CAST("Time GMT" AS VARCHAR))
                ) AS TIMESTAMP
              )) = {year}
              AND TRIM(CAST("Method Code" AS VARCHAR))
                    IN ('236', '238', '636', '638', '736', '738')
        """)

        # Site/timestamp pairing: deliberately excludes POC because
        # original and corrected series can have different POC values.
        con.execute("""
            CREATE TEMP VIEW site_time_methods AS
            SELECT
                state_code,
                county_code,
                site_num,
                parameter_code,
                timestamp_gmt,
                MAX(CASE WHEN method_code = '236' THEN 1 ELSE 0 END)
                    AS has_236,
                MAX(CASE WHEN method_code = '736' THEN 1 ELSE 0 END)
                    AS has_736,
                MAX(CASE WHEN method_code = '238' THEN 1 ELSE 0 END)
                    AS has_238,
                MAX(CASE WHEN method_code = '738' THEN 1 ELSE 0 END)
                    AS has_738
            FROM annual
            GROUP BY
                state_code, county_code, site_num,
                parameter_code, timestamp_gmt
        """)

        pair_summary = con.execute("""
            SELECT
                '236_vs_736' AS method_pair,
                COUNT(*) FILTER (WHERE has_236 = 1)
                    AS site_timestamps_with_original,
                COUNT(*) FILTER (WHERE has_736 = 1)
                    AS site_timestamps_with_corrected,
                COUNT(*) FILTER (
                    WHERE has_236 = 1 AND has_736 = 1
                ) AS overlapping_site_timestamps,
                COUNT(*) FILTER (
                    WHERE has_236 = 1 AND has_736 = 0
                ) AS original_only_site_timestamps,
                COUNT(*) FILTER (
                    WHERE has_236 = 0 AND has_736 = 1
                ) AS corrected_only_site_timestamps
            FROM site_time_methods

            UNION ALL

            SELECT
                '238_vs_738',
                COUNT(*) FILTER (WHERE has_238 = 1),
                COUNT(*) FILTER (WHERE has_738 = 1),
                COUNT(*) FILTER (
                    WHERE has_238 = 1 AND has_738 = 1
                ),
                COUNT(*) FILTER (
                    WHERE has_238 = 1 AND has_738 = 0
                ),
                COUNT(*) FILTER (
                    WHERE has_238 = 0 AND has_738 = 1
                )
            FROM site_time_methods
        """).df()

        pair_path = OUTPUT_DIR / f"method_pairing_summary_{year}.csv"
        pair_summary.to_csv(pair_path, index=False)

        # Show counts by site, method, and POC.
        site_summary = con.execute("""
            SELECT
                state_code,
                county_code,
                site_num,
                parameter_code,
                method_code,
                poc,
                COUNT(*) AS records,
                COUNT(DISTINCT timestamp_gmt) AS distinct_timestamps,
                MIN(timestamp_gmt) AS first_timestamp_gmt,
                MAX(timestamp_gmt) AS last_timestamp_gmt
            FROM annual
            GROUP BY
                state_code, county_code, site_num,
                parameter_code, method_code, poc
            ORDER BY state_code, county_code, site_num,
                     method_code, poc
        """).df()

        site_path = OUTPUT_DIR / f"method_pairing_by_site_{year}.csv"
        site_summary.to_csv(site_path, index=False)

        print(f"\n{'=' * 55}")
        print(f"METHOD PAIRING AUDIT: {year}")
        print("=" * 55)
        print(pair_summary.to_string(index=False))
        print("\nSite/method/POC counts saved to:")
        print(site_path)
        print("Pairing summary saved to:")
        print(pair_path)

    finally:
        con.close()


if __name__ == "__main__":
    for year in [2024, 2025]:
        audit_year(year)

    print("\nMethod pairing audit completed.")
