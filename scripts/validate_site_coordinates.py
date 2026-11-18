
import duckdb

parquet_path = "data/processed/parquet_2024/*.parquet"

query = """
WITH sites AS (
    SELECT
        "State Code" AS state_code,
        "County Code" AS county_code,
        "Site Num" AS site_num,
        TRY_CAST(latitude AS DOUBLE) AS lat,
        TRY_CAST(longitude AS DOUBLE) AS lon,
        COUNT(*) AS records
    FROM read_parquet(?)
    GROUP BY 1, 2, 3, 4, 5
),
physical_sites AS (
    SELECT
        state_code,
        county_code,
        site_num,
        lat,
        lon,
        SUM(records) AS records
    FROM sites
    GROUP BY 1, 2, 3, 4, 5
)
SELECT
    COUNT(*) AS site_coordinate_groups,
    COUNT(DISTINCT CONCAT(
        state_code, '-', county_code, '-', site_num
    )) AS physical_sites,
    COUNT(*) FILTER (
        WHERE lat IS NULL OR lon IS NULL
           OR lat < -90 OR lat > 90
           OR lon < -180 OR lon > 180
    ) AS invalid_coordinate_groups,
    COUNT(*) FILTER (
        WHERE lat < 24 OR lat > 50
           OR lon < -126 OR lon > -66
    ) AS outside_approximate_us_bounds
FROM physical_sites
"""

connection = duckdb.connect()
result = connection.execute(query, [parquet_path]).df()
print(result.to_string(index=False))
connection.close()
