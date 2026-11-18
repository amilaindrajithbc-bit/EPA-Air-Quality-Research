
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")
path = ROOT / "data/processed/method_filtered/pm25_2024_method_filtered.parquet"
source = str(path).replace("\\", "/").replace("'", "''")

con = duckdb.connect()

query = f"""
SELECT
    "Date GMT" AS original_timestamp,
    LENGTH(CAST("Date GMT" AS VARCHAR)) AS string_length,
    TRY_CAST("Date GMT" AS TIMESTAMP) AS parsed_timestamp,
    STRFTIME(
        TRY_CAST("Date GMT" AS TIMESTAMP),
        '%Y-%m-%d %H:%M:%S'
    ) AS formatted_timestamp,
    "State Code",
    "County Code",
    "Site Num",
    "POC",
    "Method Code",
    "Sample Measurement"
FROM read_parquet('{source}')
WHERE TRY_CAST("Parameter Code" AS INTEGER) = 88101
LIMIT 20
"""

print(con.execute(query).fetchdf().to_string(index=False))

print("\nTimestamp string examples and frequencies:")
query2 = f"""
SELECT
    CAST("Date GMT" AS VARCHAR) AS timestamp_text,
    COUNT(*) AS records
FROM read_parquet('{source}')
WHERE TRY_CAST("Parameter Code" AS INTEGER) = 88101
GROUP BY 1
ORDER BY 1
LIMIT 20
"""

print(con.execute(query2).fetchdf().to_string(index=False))
con.close()
