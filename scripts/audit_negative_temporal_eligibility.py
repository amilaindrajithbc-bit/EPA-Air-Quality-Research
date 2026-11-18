
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")

INPUTS = {
    2024: ROOT / "data/processed/method_filtered/pm25_2024_method_filtered.parquet",
    2025: ROOT / "data/processed/method_filtered/pm25_2025_method_filtered.parquet",
}

OUT_DIR = ROOT / "reports/data_quality_audit/negative_measurement_investigation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
results = []

for year, path in INPUTS.items():
    print(f"\n{'=' * 60}")
    print(f"TEMPORAL ELIGIBILITY AUDIT: {year}")
    print(f"{'=' * 60}")

    source = str(path).replace("\\", "/").replace("'", "''")

    query = f"""
        WITH data AS (
            SELECT
                TRIM(CAST("State Code" AS VARCHAR)) AS state_code,
                TRIM(CAST("County Code" AS VARCHAR)) AS county_code,
                TRIM(CAST("Site Num" AS VARCHAR)) AS site_num,
                TRY_CAST("Parameter Code" AS INTEGER) AS parameter_code,
                TRIM(CAST("POC" AS VARCHAR)) AS poc,

                TRY_CAST(
                    CONCAT(
                        TRIM(CAST("Date GMT" AS VARCHAR)),
                        ' ',
                        TRIM(CAST("Time GMT" AS VARCHAR))
                    ) AS TIMESTAMP
                ) AS timestamp_gmt,

                TRY_CAST("Sample Measurement" AS DOUBLE) AS measurement

            FROM read_parquet('{source}')
            WHERE TRY_CAST("Parameter Code" AS INTEGER) = 88101
        ),
        year_data AS (
            SELECT *
            FROM data
            WHERE timestamp_gmt >= TIMESTAMP '{year}-01-01 00:00:00'
              AND timestamp_gmt < TIMESTAMP '{year + 1}-01-01 00:00:00'
        ),
        lagged AS (
            SELECT
                *,
                LAG(timestamp_gmt) OVER (
                    PARTITION BY
                        state_code, county_code, site_num,
                        parameter_code, poc
                    ORDER BY timestamp_gmt
                ) AS previous_time,
                LAG(measurement) OVER (
                    PARTITION BY
                        state_code, county_code, site_num,
                        parameter_code, poc
                    ORDER BY timestamp_gmt
                ) AS lag_value
            FROM year_data
        ),
        pairs AS (
            SELECT
                measurement AS target_value,
                lag_value
            FROM lagged
            WHERE timestamp_gmt = previous_time + INTERVAL '1 hour'
        )
        SELECT
            (SELECT COUNT(*) FROM year_data) AS total_records,
            (SELECT COUNT(*) FROM year_data
             WHERE timestamp_gmt IS NULL) AS invalid_timestamps,
            COUNT(*) AS exact_hour_pairs,
            COUNT(*) FILTER (WHERE target_value < 0)
                AS pairs_with_negative_target,
            COUNT(*) FILTER (WHERE lag_value < 0)
                AS pairs_with_negative_lag,
            COUNT(*) FILTER (
                WHERE target_value < 0 OR lag_value < 0
            ) AS pairs_with_either_negative,
            COUNT(*) FILTER (
                WHERE target_value >= 0 AND lag_value >= 0
            ) AS pairs_with_nonnegative_target_and_lag,
            COUNT(*) FILTER (
                WHERE target_value < 0 AND lag_value < 0
            ) AS pairs_with_both_negative
        FROM pairs
    """

    result = con.execute(query).fetchdf()
    result.insert(0, "year", year)
    results.append(result)
    print(result.to_string(index=False))

summary = pd.concat(results, ignore_index=True)
output_path = OUT_DIR / "negative_temporal_eligibility.csv"
summary.to_csv(output_path, index=False)

print(f"\nSaved: {output_path}")
con.close()


