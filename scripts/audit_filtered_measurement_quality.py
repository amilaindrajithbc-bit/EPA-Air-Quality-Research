
from pathlib import Path

import duckdb
import pandas as pd


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

ROOT = Path(r"D:\EPA_Air_Quality_Research")

FILTERED_DIR = ROOT / "data" / "processed" / "method_filtered"

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "data_quality_audit"
    / "filtered_measurement_quality"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

YEARS = [2024, 2025]


# --------------------------------------------------
# 2. Audit one year
# --------------------------------------------------

def audit_year(year: int) -> dict:
    parquet_file = (
        FILTERED_DIR / f"pm25_{year}_method_filtered.parquet"
    )

    if not parquet_file.exists():
        raise FileNotFoundError(
            f"Filtered dataset not found: {parquet_file}"
        )

    parquet_path = str(parquet_file).replace("\\", "/")
    con = duckdb.connect()

    try:
        # Keep only the intended GMT calendar year.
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
                ) AS measurement,

                NULLIF(
                    TRIM(CAST("Qualifier" AS VARCHAR)),
                    ''
                ) AS qualifier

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

              AND TRIM(CAST("Parameter Code" AS VARCHAR)) = '88101'
        """)

        # --------------------------------------------------
        # A. Overall measurement-quality summary
        # --------------------------------------------------

        summary = con.execute("""
            SELECT
                COUNT(*) AS total_records,

                COUNT(*) FILTER (
                    WHERE measurement IS NULL
                ) AS missing_or_unparseable_measurements,

                COUNT(*) FILTER (
                    WHERE measurement < 0
                ) AS negative_measurements,

                COUNT(*) FILTER (
                    WHERE measurement = 0
                ) AS zero_measurements,

                COUNT(*) FILTER (
                    WHERE measurement >= 100
                ) AS measurements_ge_100,

                COUNT(*) FILTER (
                    WHERE measurement >= 500
                ) AS measurements_ge_500,

                COUNT(*) FILTER (
                    WHERE measurement >= 1000
                ) AS measurements_ge_1000,

                COUNT(*) FILTER (
                    WHERE qualifier IS NOT NULL
                ) AS records_with_qualifiers,

                MIN(measurement) AS minimum_measurement,
                MAX(measurement) AS maximum_measurement,
                AVG(measurement) AS mean_measurement,
                MEDIAN(measurement) AS median_measurement

            FROM annual
        """).df()

        summary.insert(0, "year", year)

        summary_path = OUTPUT_DIR / f"quality_summary_{year}.csv"
        summary.to_csv(summary_path, index=False)

        # --------------------------------------------------
        # B. Qualifier frequency
        # --------------------------------------------------

        qualifier_counts = con.execute("""
            SELECT
                qualifier,
                COUNT(*) AS records,
                COUNT(*) FILTER (
                    WHERE measurement < 0
                ) AS negative_measurements,
                COUNT(*) FILTER (
                    WHERE measurement >= 100
                ) AS measurements_ge_100,
                COUNT(*) FILTER (
                    WHERE measurement >= 500
                ) AS measurements_ge_500,
                COUNT(*) FILTER (
                    WHERE measurement >= 1000
                ) AS measurements_ge_1000

            FROM annual
            WHERE qualifier IS NOT NULL

            GROUP BY qualifier
            ORDER BY records DESC
        """).df()

        qualifier_path = (
            OUTPUT_DIR / f"qualifier_counts_{year}.csv"
        )
        qualifier_counts.to_csv(qualifier_path, index=False)

        # --------------------------------------------------
        # C. Quality summary by method code
        # --------------------------------------------------

        method_quality = con.execute("""
            SELECT
                method_code,
                COUNT(*) AS records,

                COUNT(*) FILTER (
                    WHERE measurement IS NULL
                ) AS missing_or_unparseable_measurements,

                COUNT(*) FILTER (
                    WHERE measurement < 0
                ) AS negative_measurements,

                COUNT(*) FILTER (
                    WHERE measurement >= 100
                ) AS measurements_ge_100,

                COUNT(*) FILTER (
                    WHERE measurement >= 500
                ) AS measurements_ge_500,

                COUNT(*) FILTER (
                    WHERE measurement >= 1000
                ) AS measurements_ge_1000,

                COUNT(*) FILTER (
                    WHERE qualifier IS NOT NULL
                ) AS records_with_qualifiers

            FROM annual
            GROUP BY method_code
            ORDER BY records DESC
        """).df()

        method_path = (
            OUTPUT_DIR / f"quality_by_method_{year}.csv"
        )
        method_quality.to_csv(method_path, index=False)

        # --------------------------------------------------
        # D. Save extreme records for investigation
        # --------------------------------------------------

        extremes = con.execute("""
            SELECT
                state_code,
                county_code,
                site_num,
                parameter_code,
                poc,
                method_code,
                timestamp_gmt,
                measurement,
                qualifier

            FROM annual

            WHERE measurement >= 100
               OR measurement < 0

            ORDER BY measurement DESC
        """).df()

        extremes_path = (
            OUTPUT_DIR / f"negative_and_extreme_records_{year}.csv"
        )
        extremes.to_csv(extremes_path, index=False)

        # --------------------------------------------------
        # E. Print results
        # --------------------------------------------------

        print(f"\n{'=' * 60}")
        print(f"FILTERED MEASUREMENT QUALITY: {year}")
        print("=" * 60)

        print(summary.to_string(index=False))

        print("\nQuality counts by method:")
        print(method_quality.to_string(index=False))

        print("\nTop 10 qualifier values:")
        if qualifier_counts.empty:
            print("No qualified records found.")
        else:
            print(qualifier_counts.head(10).to_string(index=False))

        print(f"\nSaved summary: {summary_path}")
        print(f"Saved qualifier report: {qualifier_path}")
        print(f"Saved method report: {method_path}")
        print(f"Saved negative/extreme records: {extremes_path}")

        return summary.iloc[0].to_dict()

    finally:
        con.close()


# --------------------------------------------------
# 3. Run both years
# --------------------------------------------------

if __name__ == "__main__":
    summaries = []

    for year in YEARS:
        summaries.append(audit_year(year))

    combined = pd.DataFrame(summaries)

    combined_path = OUTPUT_DIR / "quality_summary_both_years.csv"
    combined.to_csv(combined_path, index=False)

    print(f"\nCombined summary saved to: {combined_path}")
    print("\nFiltered measurement-quality audit completed.")
