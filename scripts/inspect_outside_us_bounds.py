import duckdb

parquet_path = "data/processed/parquet_2024/*.parquet"

query = """
SELECT
    "State Code" AS state_code,
    "County Code" AS county_code,
    "Site Num" AS site_num,
    TRY_CAST(latitude AS DOUBLE) AS latitude,
    TRY_CAST(longitude AS DOUBLE) AS longitude,
    COUNT(*) AS records
FROM read_parquet(?)
GROUP BY 1, 2, 3, 4, 5
HAVING
       TRY_CAST(latitude AS DOUBLE) < 24
    OR TRY_CAST(latitude AS DOUBLE) > 50
    OR TRY_CAST(longitude AS DOUBLE) < -126
    OR TRY_CAST(longitude AS DOUBLE) > -66
ORDER BY state_code, county_code, site_num
"""

connection = duckdb.connect()
results = connection.execute(query, [parquet_path]).df()

print(f"Sites outside approximate mainland-US bounds: {len(results)}")
print(results.to_string(index=False))

connection.close()