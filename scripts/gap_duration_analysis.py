
from pathlib import Path

import duckdb
import pandas as pd


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

PROJECT_ROOT = Path(r"D:\EPA_Air_Quality_Research")

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "data_quality_audit"
    / "gap_duration"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PARQUET_DIRS = {
    2024: PROJECT_ROOT / "data" / "processed" / "parquet_2024",
    2025: PROJECT_ROOT / "data" / "processed" / "parquet_2025",
}


# --------------------------------------------------
# 2. Analyse gaps for one year
# --------------------------------------------------

def analyse_year(year: int) -> None:
    parquet_files = sorted(
        PARQUET_DIRS[year].glob("part-*.parquet")
    )

    if not parquet_files:
        raise FileNotFoundError(
            f"No Parquet files found for {year}: "
            f"{PARQUET_DIRS[year]}"
        )

    file_list = "[" + ", ".join(
        "'" + str(path).replace("\\", "/") + "'"
        for path in parquet_files
    ) + "]"

    con = duckdb.connect()

    try:
        # Use GMT to avoid ambiguity caused by daylight-saving
        # clock changes in local timestamps.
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

        filtered AS (
            SELECT *
            FROM parsed
            WHERE timestamp_gmt IS NOT NULL
              AND EXTRACT(YEAR FROM timestamp_gmt) = {year}
        ),

        ordered AS (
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
        ),

        gaps AS (
            SELECT
                state_code,
                county_code,
                site_num,
                parameter_code,
                poc,
                previous_timestamp_gmt,
                timestamp_gmt,
                DATE_DIFF(
                    'hour',
                    previous_timestamp_gmt,
                    timestamp_gmt
                ) - 1 AS missing_hours

            FROM ordered
            WHERE previous_timestamp_gmt IS NOT NULL
              AND DATE_DIFF(
                    'hour',
                    previous_timestamp_gmt,
                    timestamp_gmt
                  ) > 1
        ),

        gap_summary AS (
            SELECT
                state_code,
                county_code,
                site_num,
                parameter_code,
                poc,

                COUNT(*) AS number_of_gaps,
                SUM(missing_hours) AS total_missing_hours,
                MAX(missing_hours) AS longest_gap_hours,

                COUNT(*) FILTER (
                    WHERE missing_hours >= 6
                ) AS gaps_at_least_6_hours,

                COUNT(*) FILTER (
                    WHERE missing_hours >= 24
                ) AS gaps_at_least_24_hours,

                COUNT(*) FILTER (
                    WHERE missing_hours >= 72
                ) AS gaps_at_least_72_hours,

                COUNT(*) FILTER (
                    WHERE missing_hours >= 168
                ) AS gaps_at_least_168_hours

            FROM gaps
            GROUP BY
                state_code,
                county_code,
                site_num,
                parameter_code,
                poc
        ),

        series_bounds AS (
            SELECT
                state_code,
                county_code,
                site_num,
                parameter_code,
                poc,
                COUNT(*) AS observed_records,
                MIN(timestamp_gmt) AS first_timestamp_gmt,
                MAX(timestamp_gmt) AS last_timestamp_gmt

            FROM filtered
            GROUP BY
                state_code,
                county_code,
                site_num,
                parameter_code,
                poc
        )

        SELECT
            b.state_code,
            b.county_code,
            b.site_num,
            b.parameter_code,
            b.poc,
            b.observed_records,
            b.first_timestamp_gmt,
            b.last_timestamp_gmt,

            COALESCE(g.number_of_gaps, 0) AS number_of_gaps,
            COALESCE(g.total_missing_hours, 0)
                AS total_missing_hours,

            COALESCE(g.longest_gap_hours, 0)
                AS longest_gap_hours,

            COALESCE(g.gaps_at_least_6_hours, 0)
                AS gaps_at_least_6_hours,

            COALESCE(g.gaps_at_least_24_hours, 0)
                AS gaps_at_least_24_hours,

            COALESCE(g.gaps_at_least_72_hours, 0)
                AS gaps_at_least_72_hours,

            COALESCE(g.gaps_at_least_168_hours, 0)
                AS gaps_at_least_168_hours

        FROM series_bounds b

        LEFT JOIN gap_summary g
          ON b.state_code = g.state_code
         AND b.county_code = g.county_code
         AND b.site_num = g.site_num
         AND b.parameter_code = g.parameter_code
         AND b.poc = g.poc

        ORDER BY
            longest_gap_hours DESC,
            total_missing_hours DESC
        """

        print(f"\nAnalysing gaps for {year}...")
        results = con.execute(query).df()

        detail_path = (
            OUTPUT_DIR / f"gap_duration_by_series_{year}.csv"
        )
        results.to_csv(detail_path, index=False)

        # Summarise gap duration across monitoring series.
        summary = {
            "year": year,
            "number_of_series": len(results),
            "series_with_gaps": int(
                (results["number_of_gaps"] > 0).sum()
            ),
            "total_gaps": int(results["number_of_gaps"].sum()),
            "total_missing_hours": int(
                results["total_missing_hours"].sum()
            ),
            "maximum_gap_hours": int(
                results["longest_gap_hours"].max()
            ),
            "gaps_at_least_6_hours": int(
                results["gaps_at_least_6_hours"].sum()
            ),
            "gaps_at_least_24_hours": int(
                results["gaps_at_least_24_hours"].sum()
            ),
            "gaps_at_least_72_hours": int(
                results["gaps_at_least_72_hours"].sum()
            ),
            "gaps_at_least_168_hours": int(
                results["gaps_at_least_168_hours"].sum()
            ),
        }

        summary_path = (
            OUTPUT_DIR / f"gap_duration_summary_{year}.csv"
        )
        pd.DataFrame([summary]).to_csv(
            summary_path, index=False
        )

        print(f"Monitoring series: {summary['number_of_series']:,}")
        print(f"Series with gaps: {summary['series_with_gaps']:,}")
        print(f"Total gaps: {summary['total_gaps']:,}")
        print(
            "Total missing hours: "
            f"{summary['total_missing_hours']:,}"
        )
        print(
            "Longest gap: "
            f"{summary['maximum_gap_hours']:,} hours"
        )
        print(
            "Gaps >= 24 hours: "
            f"{summary['gaps_at_least_24_hours']:,}"
        )
        print(
            "Gaps >= 168 hours: "
            f"{summary['gaps_at_least_168_hours']:,}"
        )

        print("\nTen series with the longest gaps:")
        print(
            results[
                [
                    "state_code",
                    "county_code",
                    "site_num",
                    "parameter_code",
                    "poc",
                    "number_of_gaps",
                    "total_missing_hours",
                    "longest_gap_hours",
                    "gaps_at_least_24_hours",
                    "gaps_at_least_168_hours",
                ]
            ].head(10).to_string(index=False)
        )

        print(f"\nSaved details: {detail_path}")
        print(f"Saved summary: {summary_path}")

    finally:
        con.close()


# --------------------------------------------------
# 3. Run both years
# --------------------------------------------------

if __name__ == "__main__":
    for year in [2024, 2025]:
        analyse_year(year)

    print("\nGap-duration analysis completed.")
