
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    2024: ROOT / "data" / "processed" / "parquet_2024" / "*.parquet",
    2025: ROOT / "data" / "processed" / "parquet_2025" / "*.parquet",
}

con = duckdb.connect()

def main():
    report_path = REPORT_DIR / "gmt_continuity_check.txt"

    with open(report_path, "w", encoding="utf-8") as report:
        for year, file_path in FILES.items():
            if not list(file_path.parent.glob("*.parquet")):
                raise FileNotFoundError(
                    f"Parquet files not found: {file_path.parent}"
                )

            source = str(file_path).replace("\\", "/")

            con.execute(f"""
                CREATE OR REPLACE TEMP VIEW observations AS
                SELECT
                    "State Code" AS state_code,
                    "County Code" AS county_code,
                    "Site Num" AS site_num,
                    "Parameter Code" AS parameter_code,
                    "POC" AS poc,
                    TRY_CAST("Date GMT" AS DATE) AS obs_date,
                    TRY_CAST("Time GMT" AS TIME) AS obs_time,
                    TRY_CAST(
                        "Sample Measurement" AS DOUBLE
                    ) AS measurement
                FROM read_parquet('{source}')
                WHERE "Parameter Code" = '88101'
            """)

            summary = con.execute("""
                SELECT
                    COUNT(*) AS records,
                    COUNT(*) FILTER (
                        WHERE obs_date IS NULL OR obs_time IS NULL
                    ) AS invalid_gmt_timestamps,
                    COUNT(DISTINCT (
                        state_code || '-' || county_code || '-'
                        || site_num || '-' || parameter_code || '-'
                        || poc
                    )) AS series_count
                FROM observations
            """).fetchdf()

            gaps = con.execute("""
                WITH ordered AS (
                    SELECT
                        state_code, county_code, site_num,
                        parameter_code, poc,
                        CAST(obs_date AS TIMESTAMP)
                            + (EPOCH(obs_time) * INTERVAL '1 second')
                            AS ts,
                        LAG(
                            CAST(obs_date AS TIMESTAMP)
                            + (EPOCH(obs_time) * INTERVAL '1 second')
                        ) OVER (
                            PARTITION BY
                                state_code, county_code, site_num,
                                parameter_code, poc
                            ORDER BY obs_date, obs_time
                        ) AS previous_ts
                    FROM observations
                    WHERE obs_date IS NOT NULL
                      AND obs_time IS NOT NULL
                ),
                intervals AS (
                    SELECT
                        EPOCH(ts - previous_ts) / 3600.0 AS gap_hours
                    FROM ordered
                    WHERE previous_ts IS NOT NULL
                )
                SELECT
                    COUNT(*) AS consecutive_pairs,
                    COUNT(*) FILTER (
                        WHERE gap_hours = 1
                    ) AS one_hour_intervals,
                    COUNT(*) FILTER (
                        WHERE gap_hours > 1
                    ) AS intervals_over_one_hour,
                    COUNT(*) FILTER (
                        WHERE gap_hours < 1
                    ) AS intervals_under_one_hour,
                    MAX(gap_hours) AS maximum_gap_hours
                FROM intervals
            """).fetchdf()

            output = (
                f"\n{'=' * 60}\nYEAR {year} — GMT CHECK\n"
                f"{'=' * 60}\n"
                f"{summary.to_string(index=False)}\n\n"
                f"{gaps.to_string(index=False)}\n"
            )

            print(output)
            report.write(output)

    print(f"\nSaved report: {report_path}")

if __name__ == "__main__":
    main()

