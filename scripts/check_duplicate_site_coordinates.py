import duckdb

parquet_path = "data/processed/parquet_2024/*.parquet"

query = """
WITH sites AS (
    SELECT
        "State Code" AS state_code,
        "County Code" AS county_code,
        "Site Num" AS site_num,
        TRY_CAST(latitude AS DOUBLE) AS latitude,
        TRY_CAST(longitude AS DOUBLE) AS longitude
    FROM read_parquet(?)
    GROUP BY 1, 2, 3, 4, 5
)
SELECT
    latitude,
    longitude,
    COUNT(*) AS number_of_sites,
    STRING_AGG(
        CONCAT(state_code, '-', county_code, '-', site_num),
        ', '
    ) AS site_identifiers
FROM sites
GROUP BY latitude, longitude
HAVING COUNT(*) > 1
ORDER BY number_of_sites DESC, latitude, longitude
"""

connection = duckdb.connect()
results = connection.execute(query, [parquet_path]).df()

if results.empty:
    print("PASS: No different physical sites share exact coordinates.")
else:
    print("Coordinate pairs shared by multiple physical sites:")
    print(results.to_string(index=False))

connection.close()