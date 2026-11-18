from pathlib import Path
import duckdb

project = Path(__file__).resolve().parents[1]

parquet_file = (
    project
    / "data"
    / "processed"
    / "method_filtered"
    / "pm25_2024_method_filtered.parquet"
)

print("Starting qualifier inspection...", flush=True)

con = duckdb.connect()

query = """
SELECT
    Qualifier,
    COUNT(*) AS record_count
FROM read_parquet(?)
WHERE Qualifier IS NOT NULL
  AND TRIM(CAST(Qualifier AS VARCHAR)) <> ''
GROUP BY Qualifier
ORDER BY record_count DESC
LIMIT 25
"""

result = con.execute(
    query,
    [str(parquet_file)]
).fetchdf()

print("\nTop 25 qualifier values:", flush=True)
print(result.to_string(index=False), flush=True)

con.close()

print("\nInspection completed.", flush=True)