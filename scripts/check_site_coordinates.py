
import duckdb

parquet_path = "data/processed/parquet_2024/*.parquet"

query = """
SELECT
    "State Code",
    "County Code",
    "Site Num",
    COUNT(
        DISTINCT CONCAT(
            TRIM(latitude),
            '|',
            TRIM(longitude)
        )
    ) AS coordinate_pairs,
    COUNT(*) AS records
FROM read_parquet(?)
GROUP BY
    "State Code",
    "County Code",
    "Site Num"
HAVING COUNT(
    DISTINCT CONCAT(
        TRIM(latitude),
        '|',
        TRIM(longitude)
    )
) > 1
ORDER BY coordinate_pairs DESC, records DESC
"""

connection = duckdb.connect()
results = connection.execute(query, [parquet_path]).df()

if results.empty:
    print("PASS: No physical sites have multiple coordinate pairs.")
else:
    print("Physical sites with multiple coordinate pairs:")
    print(results.to_string(index=False))

connection.close()
