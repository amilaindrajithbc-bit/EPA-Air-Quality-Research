
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")
path = ROOT / "data/processed/method_filtered/pm25_2024_method_filtered.parquet"
source = str(path).replace("\\", "/").replace("'", "''")

con = duckdb.connect()

query = f"""
WITH data AS (
    SELECT
        TRIM(CAST("State Code" AS VARCHAR)) AS state_code,
        TRIM(CAST("County Code" AS VARCHAR)) AS county_code,
        TRIM(CAST("Site Num" AS VARCHAR)) AS site_num,
        TRY_CAST("Parameter Code" AS INTEGER) AS parameter_code,
        TRIM(CAST("POC" AS VARCHAR)) AS poc,
        TRY_CAST("Date GMT" AS TIMESTAMP) AS timestamp_gmt,
        TRY_CAST("Sample Measurement" AS DOUBLE) AS measurement
    FROM read_parquet('{source}')
    WHERE TRY_CAST("Parameter Code" AS INTEGER) = 88101
      AND TRY_CAST("Date GMT" AS TIMESTAMP) >= TIMESTAMP '2024-01-01'
      AND TRY_CAST("Date GMT" AS TIMESTAMP) < TIMESTAMP '2025-01-01'
),
lagged AS (
    SELECT *,
        LAG(timestamp_gmt) OVER (
            PARTITION BY state_code, county_code, site_num,
                         parameter_code, poc
            ORDER BY timestamp_gmt
        ) AS previous_time
    FROM data
)
SELECT
    COUNT(*) AS total_records,
    COUNT(timestamp_gmt) AS valid_timestamps,
    COUNT(previous_time) AS records_with_previous_timestamp,
    COUNT(*) FILTER (
        WHERE timestamp_gmt = previous_time + INTERVAL '1 hour'
    ) AS pairs_using_timestamp_addition,
    COUNT(*) FILTER (
        WHERE timestamp_gmt - previous_time = INTERVAL '1 hour'
    ) AS pairs_using_timestamp_difference,
    MIN(timestamp_gmt) AS earliest_timestamp,
    MAX(timestamp_gmt) AS latest_timestamp,
    MIN(timestamp_gmt - previous_time) AS smallest_observed_gap,
    MAX(timestamp_gmt - previous_time) AS largest_observed_gap
FROM lagged
"""

print(con.execute(query).fetchdf().to_string(index=False))

print("\nSample timestamps and previous timestamps:")
sample_query = f"""
WITH data AS (
    SELECT
        TRIM(CAST("State Code" AS VARCHAR)) AS state_code,
        TRIM(CAST("County Code" AS VARCHAR)) AS county_code,
        TRIM(CAST("Site Num" AS VARCHAR)) AS site_num,
        TRY_CAST("Parameter Code" AS INTEGER) AS parameter_code,
        TRIM(CAST("POC" AS VARCHAR)) AS poc,
        TRY_CAST("Date GMT" AS TIMESTAMP) AS timestamp_gmt
    FROM read_parquet('{source}')
    WHERE TRY_CAST("Parameter Code" AS INTEGER) = 88101
      AND TRY_CAST("Date GMT" AS TIMESTAMP) >= TIMESTAMP '2024-01-01'
      AND TRY_CAST("Date GMT" AS TIMESTAMP) < TIMESTAMP '2025-01-01'
),
lagged AS (
    SELECT *,
        LAG(timestamp_gmt) OVER (
            PARTITION BY state_code, county_code, site_num,
                         parameter_code, poc
            ORDER BY timestamp_gmt
        ) AS previous_time
    FROM data
)
SELECT state_code, county_code, site_num, poc,
       previous_time, timestamp_gmt,
       timestamp_gmt - previous_time AS time_gap
FROM lagged
WHERE previous_time IS NOT NULL
LIMIT 10
"""

print(con.execute(sample_query).fetchdf().to_string(index=False))
con.close()
