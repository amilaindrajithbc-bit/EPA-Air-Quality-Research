
from pathlib import Path

import duckdb
import pandas as pd


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(r"D:\EPA_Air_Quality_Research")

FILTERED_DIR = (
    ROOT / "data" / "processed" / "method_filtered"
)

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "data_quality_audit"
    / "method_code_audit"
    / "filtered_temporal_checks"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

YEARS = [2024, 2025]


# --------------------------------------------------
# 2. Analyse one GMT calendar year
# --------------------------------------------------

def check_year(year: int) -> dict:
    parquet_file = (
        FILTERED_DIR
        / f"pm25_{year}_method_filtered.parquet"
    )

    if not parquet_file.exists():
        raise FileNotFoundError(
            f"Filtered Parquet file not found: {parquet_file}"
        )

    parquet_path = str(parquet_file).replace("\\", "/")

    con = duckdb.connect()

    try:
        # --------------------------------------------------
        # A. Read records belonging to the intended GMT year
        # --------------------------------------------------

        con.execute(f"""
            CREATE TEMP VIEW filtered AS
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
                ) AS timestamp_gmt

            FROM read_parquet('{parquet_path}')

            WHERE TRY_CAST(
                CONCAT(
                    TRIM(CAST("Date GMT" AS VARCHAR)),
                    ' ',
                    TRIM(CAST("Time GMT" AS VARCHAR))
                ) AS TIMESTAMP
            ) IS NOT NULL

              AND EXTRACT(
                    YEAR FROM TRY_CAST(
                        CONCAT(
                            TRIM(CAST("Date GMT" AS VARCHAR)),
                            ' ',
                            TRIM(CAST("Time GMT" AS VARCHAR))
                        ) AS TIMESTAMP
                    )
                  ) = {year}
        """)

        # --------------------------------------------------
        # B. Basic counts
        # --------------------------------------------------

        total_records = con.execute("""
            SELECT COUNT(*)
            FROM filtered
        """).fetchone()[0]

        series_count = con.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT DISTINCT
                    state_code,
                    county_code,
                    site_num,
                    parameter_code,
                    poc
                FROM filtered
            )
        """).fetchone()[0]

        invalid_timestamp_count = con.execute(f"""
            SELECT COUNT(*)
            FROM read_parquet('{parquet_path}')
            WHERE TRY_CAST(
                CONCAT(
                    TRIM(CAST("Date GMT" AS VARCHAR)),
                    ' ',
                    TRIM(CAST("Time GMT" AS VARCHAR))
                ) AS TIMESTAMP
            ) IS NULL
        """).fetchone()[0]

        # --------------------------------------------------
        # C. Duplicate series/timestamp keys
        # --------------------------------------------------

        duplicate_rows = con.execute("""
            SELECT COALESCE(SUM(n - 1), 0)
            FROM (
                SELECT COUNT(*) AS n
                FROM filtered
                GROUP BY
                    state_code,
                    county_code,
                    site_num,
                    parameter_code,
                    poc,
                    timestamp_gmt
                HAVING COUNT(*) > 1
            )
        """).fetchone()[0]

        # --------------------------------------------------
        # D. Exact one-hour pairs
        # --------------------------------------------------

        # A pair is eligible when the previous observation in
        # the same series is exactly one GMT hour earlier.
        con.execute("""
            CREATE TEMP VIEW ordered AS
            SELECT
                *,
                LAG(timestamp_gmt) OVER (
                    PARTITION BY
                        state_code,
                        county_code,
                        site_num,
                        parameter_code,
                        poc
                    ORDER BY timestamp_gmt
                ) AS previous_timestamp_gmt

            FROM filtered
        """)

        exact_pairs = con.execute("""
            SELECT COUNT(*)
            FROM ordered
            WHERE previous_timestamp_gmt =
                  timestamp_gmt - INTERVAL 1 HOUR
        """).fetchone()[0]

        eligible_series = con.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT
                    state_code,
                    county_code,
                    site_num,
                    parameter_code,
                    poc
                FROM ordered
                WHERE previous_timestamp_gmt =
                      timestamp_gmt - INTERVAL 1 HOUR
                GROUP BY
                    state_code,
                    county_code,
                    site_num,
                    parameter_code,
                    poc
            )
        """).fetchone()[0]

        # --------------------------------------------------
        # E. Per-series pair report
        # --------------------------------------------------

        per_series = con.execute("""
            SELECT
                state_code,
                county_code,
                site_num,
                parameter_code,
                poc,

                COUNT(*) AS observed_records,

                COUNT(*) FILTER (
                    WHERE previous_timestamp_gmt =
                          timestamp_gmt - INTERVAL 1 HOUR
                ) AS exact_one_hour_pairs,

                MIN(timestamp_gmt) AS first_timestamp_gmt,
                MAX(timestamp_gmt) AS last_timestamp_gmt

            FROM ordered

            GROUP BY
                state_code,
                county_code,
                site_num,
                parameter_code,
                poc

            ORDER BY
                exact_one_hour_pairs DESC
        """).df()

        series_path = (
            OUTPUT_DIR
            / f"filtered_pairs_by_series_{year}.csv"
        )

        per_series.to_csv(series_path, index=False)

        # --------------------------------------------------
        # F. Method-code counts within the GMT year
        # --------------------------------------------------

        method_counts = con.execute("""
            SELECT
                method_code,
                COUNT(*) AS records
            FROM filtered
            GROUP BY method_code
            ORDER BY records DESC
        """).df()

        method_path = (
            OUTPUT_DIR
            / f"filtered_methods_{year}.csv"
        )

        method_counts.to_csv(method_path, index=False)

        # --------------------------------------------------
        # G. Summary
        # --------------------------------------------------

        summary = {
            "year": year,
            "total_records": int(total_records),
            "monitoring_series": int(series_count),
            "invalid_timestamps_in_source_file": int(
                invalid_timestamp_count
            ),
            "duplicate_series_timestamp_rows": int(
                duplicate_rows
            ),
            "exact_one_hour_pairs": int(exact_pairs),
            "series_with_exact_pairs": int(eligible_series),
        }

        print("\n" + "=" * 60)
        print(f"FILTERED TEMPORAL CHECK: {year}")
        print("=" * 60)

        for key, value in summary.items():
            print(f"{key}: {value:,}")

        print("\nMethod-code counts:")
        print(method_counts.to_string(index=False))

        print(f"\nPer-series report saved:\n{series_path}")
        print(f"Method report saved:\n{method_path}")

        return summary

    finally:
        con.close()


# --------------------------------------------------
# 3. Run both years and save combined summary
# --------------------------------------------------

if __name__ == "__main__":
    summaries = []

    for year in YEARS:
        summaries.append(check_year(year))

    summary_df = pd.DataFrame(summaries)

    summary_path = (
        OUTPUT_DIR / "filtered_temporal_summary.csv"
    )

    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(summary_df.to_string(index=False))

    print(f"\nSummary saved to:\n{summary_path}")
    print("\nFiltered temporal checks completed.")
