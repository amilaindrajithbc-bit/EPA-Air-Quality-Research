
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")

FILES = {
    2024: ROOT / "data" / "processed" / "method_filtered"
          / "pm25_2024_method_filtered.parquet",
    2025: ROOT / "data" / "processed" / "method_filtered"
          / "pm25_2025_method_filtered.parquet",
}

OUTPUT_DIR = ROOT / "reports" / "data_quality_audit" / "final_key_checks"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
results = []

try:
    for year, file_path in FILES.items():
        if not file_path.exists():
            raise FileNotFoundError(f"Missing file: {file_path}")

        path_sql = str(file_path).replace("\\", "/").replace("'", "''")

        query = f"""
        WITH source AS (
            SELECT
                TRY_CAST("Parameter Code" AS INTEGER) AS parameter_code,
                TRIM(CAST("State Code" AS VARCHAR)) AS state_code,
                TRIM(CAST("County Code" AS VARCHAR)) AS county_code,
                TRIM(CAST("Site Num" AS VARCHAR)) AS site_num,
                TRIM(CAST("POC" AS VARCHAR)) AS poc,
                TRY_CAST(
                    CONCAT(
                        TRIM(CAST("Date GMT" AS VARCHAR)),
                        ' ',
                        TRIM(CAST("Time GMT" AS VARCHAR))
                    ) AS TIMESTAMP
                ) AS timestamp_gmt
            FROM read_parquet('{path_sql}')
        ),
        filtered AS (
            SELECT *
            FROM source
            WHERE parameter_code = 88101
              AND timestamp_gmt >= TIMESTAMP '{year}-01-01 00:00:00'
              AND timestamp_gmt < TIMESTAMP '{year + 1}-01-01 00:00:00'
        ),
        duplicate_groups AS (
            SELECT
                state_code,
                county_code,
                site_num,
                parameter_code,
                poc,
                timestamp_gmt,
                COUNT(*) AS rows_per_key
            FROM filtered
            WHERE timestamp_gmt IS NOT NULL
              AND state_code IS NOT NULL AND state_code <> ''
              AND county_code IS NOT NULL AND county_code <> ''
              AND site_num IS NOT NULL AND site_num <> ''
              AND poc IS NOT NULL AND poc <> ''
            GROUP BY
                state_code, county_code, site_num,
                parameter_code, poc, timestamp_gmt
            HAVING COUNT(*) > 1
        )
        SELECT
            (SELECT COUNT(*) FROM filtered) AS total_records,
            (SELECT COUNT(*) FROM filtered
             WHERE timestamp_gmt IS NULL) AS invalid_timestamps,
            (SELECT COUNT(*) FROM filtered
             WHERE state_code IS NULL OR state_code = ''
                OR county_code IS NULL OR county_code = ''
                OR site_num IS NULL OR site_num = ''
                OR poc IS NULL OR poc = '') AS records_missing_series_key,
            (SELECT COUNT(*) FROM duplicate_groups) AS duplicate_key_groups,
            (SELECT COALESCE(SUM(rows_per_key), 0)
             FROM duplicate_groups) AS rows_in_duplicate_groups,
            (SELECT COALESCE(SUM(rows_per_key - 1), 0)
             FROM duplicate_groups) AS excess_duplicate_rows
        """

        row = con.execute(query).fetchone()

        results.append({
            "year": year,
            "total_records": row[0],
            "invalid_timestamps": row[1],
            "records_missing_series_key": row[2],
            "duplicate_key_groups": row[3],
            "rows_in_duplicate_groups": row[4],
            "excess_duplicate_rows": row[5],
        })

finally:
    con.close()

df = pd.DataFrame(results)

output_path = OUTPUT_DIR / "observation_key_verification.csv"
df.to_csv(output_path, index=False)

print("\nFINAL OBSERVATION-KEY VERIFICATION")
print("=" * 65)
print(df.to_string(index=False))
print(f"\nSaved: {output_path}")
