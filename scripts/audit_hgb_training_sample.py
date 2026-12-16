
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")

TRAIN_FILE = (
    ROOT / "data/processed/matched_temporal_dataset/"
    "matched_train_2024.parquet"
)

SAMPLE_SIZE = 500_000
RANDOM_STATE = 42

con = duckdb.connect()
con.execute("SET memory_limit = '8GB'")
con.execute("SET threads = 4")

try:
    parquet_path = TRAIN_FILE.as_posix().replace("'", "''")

    for label, source in [
        ("FULL_2024_TRAINING", "full"),
        ("HGB_500K_SAMPLE", "sample"),
    ]:

        print("\n" + "=" * 70)
        print(label)
        print("=" * 70)

        if source == "full":
            query = f"""
                SELECT target_pm25
                FROM read_parquet('{parquet_path}')
            """
        else:
            query = f"""
                SELECT target_pm25
                FROM read_parquet('{parquet_path}')
                USING SAMPLE reservoir({SAMPLE_SIZE} ROWS)
                REPEATABLE ({RANDOM_STATE})
            """

        summary = con.execute(f"""
            SELECT
                COUNT(*) AS observations,
                MIN(target_pm25) AS minimum,
                MAX(target_pm25) AS maximum,
                AVG(target_pm25) AS mean,
                APPROX_QUANTILE(
                    target_pm25, 0.50
                ) AS median,
                APPROX_QUANTILE(
                    target_pm25, 0.95
                ) AS percentile_95,
                APPROX_QUANTILE(
                    target_pm25, 0.99
                ) AS percentile_99
            FROM ({query}) AS audit_data
        """).fetchdf()

        print("\nDistribution summary:")
        print(summary.to_string(index=False))

        bands = con.execute(f"""
            SELECT
                CASE
                    WHEN target_pm25 < 5 THEN '0-5'
                    WHEN target_pm25 < 12 THEN '5-12'
                    WHEN target_pm25 < 35 THEN '12-35'
                    WHEN target_pm25 < 100 THEN '35-100'
                    ELSE '100+'
                END AS concentration_band,

                COUNT(*) AS observations,

                ROUND(
                    100.0 * COUNT(*) /
                    SUM(COUNT(*)) OVER (), 4
                ) AS percentage

            FROM ({query}) AS audit_data

            GROUP BY 1

            ORDER BY
                CASE concentration_band
                    WHEN '0-5' THEN 1
                    WHEN '5-12' THEN 2
                    WHEN '12-35' THEN 3
                    WHEN '35-100' THEN 4
                    ELSE 5
                END
        """).fetchdf()

        print("\nConcentration distribution:")
        print(bands.to_string(index=False))

finally:
    con.close()
