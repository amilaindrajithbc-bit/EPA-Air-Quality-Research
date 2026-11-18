
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]

FILES = {
    "TRAIN": ROOT / "data/processed/spatial_dataset/spatial_train_2024.parquet",
    "TEST": ROOT / "data/processed/spatial_dataset/spatial_test_2024.parquet",
}

con = duckdb.connect()

for name, path in FILES.items():
    print("\n" + "=" * 60)
    print(name, "DATASET")
    print("=" * 60)

    file_path = str(path).replace("\\", "/").replace("'", "''")

    print("\nColumns and data types:")
    schema = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{file_path}')"
    ).df()
    print(schema.to_string(index=False))

    print("\nDataset summary:")
    summary = con.execute(f"""
        SELECT
            COUNT(*) AS total_rows,
            MIN(target_pm25) AS min_pm25,
            MAX(target_pm25) AS max_pm25,
            AVG(target_pm25) AS mean_pm25,
            COUNT(DISTINCT site_key) AS distinct_sites,
            COUNT(DISTINCT state_key) AS distinct_states
        FROM read_parquet('{file_path}')
    """).df()
    print(summary.to_string(index=False))

con.close()
