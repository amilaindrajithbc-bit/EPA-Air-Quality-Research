
from pathlib import Path

import duckdb
import pandas as pd


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(r"D:\EPA_Air_Quality_Research")

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "data_quality_audit"
    / "hourly_completeness"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

YEARS = [2024, 2025]

PARQUET_DIRS = {
    2024: PROJECT_ROOT / "data" / "processed" / "parquet_2024",
    2025: PROJECT_ROOT / "data" / "processed" / "parquet_2025",
}


# --------------------------------------------------
# 2. Main analysis
# --------------------------------------------------

def analyse_year(year: int) -> None:
    parquet_dir = PARQUET_DIRS[year]
    parquet_files = sorted(parquet_dir.glob("part-*.parquet"))

    if not parquet_files:
        raise FileNotFoundError(
            f"No Parquet files found in: {parquet_dir}"
        )

    # Use an explicit list of files rather than loading the
    # complete dataset into a pandas DataFrame.
    file_list = "[" + ", ".join(
        "'" + str(path).replace("\\", "/") + "'"
        for path in parquet_files
    ) + "]"

    con = duckdb.connect()

    try:
        # The series key includes POC, so separate monitors
        # at the same physical site remain separate series.
        query = f"""
        WITH parsed AS (
            SELECT
                TRIM(CAST("State Code" AS VARCHAR)) AS state_code,
                TRIM(CAST("County Code" AS VARCHAR)) AS county_code,
                TRIM(CAST("Site Num" AS VARCHAR)) AS site_num,
                TRIM(CAST("Parameter Code" AS VARCHAR)) AS parameter_code,
                TRIM(CAST("POC" AS VARCHAR)) AS poc,

                TRY_CAST(
                    CONCAT(
                        TRIM(CAST("Date GMT" AS VARCHAR)),
                        ' ',
                        TRIM(CAST("Time GMT" AS VARCHAR))
                    ) AS TIMESTAMP
                ) AS timestamp_gmt

            FROM read_parquet({file_list})
        ),

        year_rows AS (
            SELECT *
            FROM parsed
            WHERE timestamp_gmt IS NOT NULL
              AND EXTRACT(YEAR FROM timestamp_gmt) = {year}
        ),

        series_bounds AS (
            SELECT
                state_code,
                county_code,
                site_num,
                parameter_code,
                poc,

                COUNT(*) AS observed_records,
                COUNT(DISTINCT timestamp_gmt) AS distinct_hours,
                MIN(timestamp_gmt) AS first_timestamp_gmt,
                MAX(timestamp_gmt) AS last_timestamp_gmt

            FROM year_rows

            GROUP BY
                state_code,
                county_code,
                site_num,
                parameter_code,
                poc
        ),

        completeness AS (
            SELECT
                *,
                DATE_DIFF(
                    'hour',
                    first_timestamp_gmt,
                    last_timestamp_gmt
                ) + 1 AS expected_hours_between_bounds

            FROM series_bounds
        )

        SELECT
            *,
            expected_hours_between_bounds - distinct_hours
                AS missing_hours_between_bounds,

            ROUND(
                100.0 * distinct_hours
                / NULLIF(expected_hours_between_bounds, 0),
                2
            ) AS observed_hour_percentage

        FROM completeness

        ORDER BY
            missing_hours_between_bounds DESC,
            observed_records DESC
        """

        print(f"\nAnalysing {year}...")
        results = con.execute(query).df()

        output_csv = (
            OUTPUT_DIR
            / f"hourly_completeness_by_series_{year}.csv"
        )

        results.to_csv(output_csv, index=False)

        # Summary statistics across monitoring series.
        summary = {
            "year": year,
            "number_of_series": len(results),
            "total_observed_records": int(
                results["observed_records"].sum()
            ),
            "total_distinct_series_hours": int(
                results["distinct_hours"].sum()
            ),
            "total_expected_hours_between_series_bounds": int(
                results["expected_hours_between_bounds"].sum()
            ),
            "total_missing_hours_between_series_bounds": int(
                results["missing_hours_between_bounds"].sum()
            ),
            "median_observed_hour_percentage": round(
                results["observed_hour_percentage"].median(), 2
            ),
            "minimum_observed_hour_percentage": round(
                results["observed_hour_percentage"].min(), 2
            ),
        }

        summary_df = pd.DataFrame([summary])

        summary_csv = OUTPUT_DIR / f"hourly_completeness_summary_{year}.csv"
        summary_df.to_csv(summary_csv, index=False)

        print(f"Series analysed: {len(results):,}")
        print(
            "Missing hours between each series' first and last "
            "observation: "
            f"{summary['total_missing_hours_between_series_bounds']:,}"
        )
        print(
            "Median observed-hour percentage: "
            f"{summary['median_observed_hour_percentage']}%"
        )
        print(f"Saved detailed results: {output_csv}")
        print(f"Saved summary: {summary_csv}")

        print("\nTen series with the most missing hours:")
        print(
            results[
                [
                    "state_code",
                    "county_code",
                    "site_num",
                    "parameter_code",
                    "poc",
                    "observed_records",
                    "expected_hours_between_bounds",
                    "missing_hours_between_bounds",
                    "observed_hour_percentage",
                    "first_timestamp_gmt",
                    "last_timestamp_gmt",
                ]
            ].head(10).to_string(index=False)
        )

    finally:
        con.close()


# --------------------------------------------------
# 3. Run both years
# --------------------------------------------------

if __name__ == "__main__":
    for year in YEARS:
        analyse_year(year)

    print("\nHourly completeness analysis completed.")
