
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

    print("\nFULL 2024 TRAINING DATA")

    result = con.execute(f"""
        SELECT
            COUNT(*) AS total_observations,

            COUNT(*) FILTER (
                WHERE target_pm25 >= 100
            ) AS above_100,

            COUNT(*) FILTER (
                WHERE target_pm25 >= 500
            ) AS above_500,

            COUNT(*) FILTER (
                WHERE target_pm25 >= 700
            ) AS above_700,

            COUNT(*) FILTER (
                WHERE target_pm25 >= 1000
            ) AS above_1000,

            MAX(target_pm25) AS maximum_target,

            MAX(lag_pm25) AS maximum_lag

        FROM read_parquet('{path}')
    """).fetchdf()

    print(result.to_string(index=False))

    print("\nEXTREME CONCENTRATION DISTRIBUTION")

    result = con.execute(f"""
        SELECT
            CASE
                WHEN target_pm25 >= 1000 THEN '1000+'
                WHEN target_pm25 >= 700 THEN '700-999.99'
                WHEN target_pm25 >= 500 THEN '500-699.99'
                WHEN target_pm25 >= 100 THEN '100-499.99'
                ELSE 'Below 100'
            END AS concentration_band,

            COUNT(*) AS observations

        FROM read_parquet('{path}')

        GROUP BY 1

        ORDER BY
            CASE concentration_band
                WHEN 'Below 100' THEN 1
                WHEN '100-499.99' THEN 2
                WHEN '500-699.99' THEN 3
                WHEN '700-999.99' THEN 4
                ELSE 5
            END
    """).fetchdf()

    print(result.to_string(index=False))

finally:
    con.close()
