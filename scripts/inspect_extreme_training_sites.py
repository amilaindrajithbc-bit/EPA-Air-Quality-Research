
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")

TRAIN_FILE = (
    ROOT / "data/processed/matched_temporal_dataset/"
    "matched_train_2024.parquet"
)

con = duckdb.connect()
con.execute("SET memory_limit = '8GB'")
con.execute("SET threads = 4")

try:
    path = TRAIN_FILE.as_posix().replace("'", "''")

    print("\nEXTREME OBSERVATIONS BY CONCENTRATION")

    result = con.execute(f"""
        SELECT
            state_code,
            county_code,
            site_num,
            poc,
            COUNT(*) AS extreme_observations,
            MIN(target_timestamp_gmt) AS first_observation,
            MAX(target_timestamp_gmt) AS last_observation,
            MAX(target_pm25) AS maximum_pm25,
            AVG(target_pm25) AS mean_pm25,
            AVG(lag_pm25) AS mean_previous_pm25

        FROM read_parquet('{path}')

        WHERE target_pm25 >= 100

        GROUP BY
            state_code,
            county_code,
            site_num,
            poc

        ORDER BY maximum_pm25 DESC

    """).fetchdf()

    print(result.to_string(index=False))

    print("\nEXTREME OBSERVATIONS AND PREVIOUS-HOUR VALUES")

    result = con.execute(f"""
        SELECT
            state_code,
            county_code,
            site_num,
            poc,
            target_timestamp_gmt,
            lag_timestamp_gmt,
            target_pm25,
            lag_pm25,
            target_method_code,
            lag_method_code

        FROM read_parquet('{path}')

        WHERE target_pm25 >= 500

        ORDER BY target_pm25 DESC

    """).fetchdf()

    print(result.to_string(index=False))

finally:
    con.close()
