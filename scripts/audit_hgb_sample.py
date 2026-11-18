
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_SIZE = 300_000
RANDOM_STATE = 42

datasets = {
    "Primary training": ROOT / "data/processed/spatial_dataset/spatial_train_2024.parquet",
    "Sensitivity training": ROOT / "data/processed/spatial_sensitivity/spatial_train_2024_sensitivity.parquet",
}

con = duckdb.connect()
con.execute("SET threads = 4")

for name, path in datasets.items():
    print(f"\n{'=' * 65}\n{name}", flush=True)

    sql_path = str(path).replace("\\", "/").replace("'", "''")

    df = con.execute(f"""
        SELECT
            CAST(target_pm25 AS DOUBLE) AS target_pm25,
            CAST(hour AS INTEGER) AS hour,
            CAST(day_of_week AS INTEGER) AS day_of_week,
            CAST(month AS INTEGER) AS month,
            CAST(latitude AS DOUBLE) AS latitude,
            CAST(longitude AS DOUBLE) AS longitude
        FROM read_parquet('{sql_path}')
    """).df()

    print("Full training rows:", len(df))

    if len(df) > SAMPLE_SIZE:
        sample = df.sample(
            n=SAMPLE_SIZE,
            random_state=RANDOM_STATE
        ).reset_index(drop=True)
    else:
        sample = df

    print("Sample rows:", len(sample))
    print("Extreme counts in actual model sample:")

    for threshold in [35, 100, 500, 900]:
        count = int((sample["target_pm25"] >= threshold).sum())
        print(f"PM2.5 >= {threshold}: {count}")

    print("Sample maximum:", sample["target_pm25"].max())

    del df, sample

con.close()
