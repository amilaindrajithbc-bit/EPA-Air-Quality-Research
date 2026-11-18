
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]

files = {
    "Primary training": ROOT / "data/processed/spatial_dataset/spatial_train_2024.parquet",
    "Primary test": ROOT / "data/processed/spatial_dataset/spatial_test_2024.parquet",
    "Sensitivity training": ROOT / "data/processed/spatial_sensitivity/spatial_train_2024_sensitivity.parquet",
    "Sensitivity test": ROOT / "data/processed/spatial_sensitivity/spatial_test_2024_sensitivity.parquet",
}

con = duckdb.connect()

for label, path in files.items():
    print(f"\n{'=' * 65}\n{label}")
    print("File:", path)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    sql_path = str(path).replace("\\", "/").replace("'", "''")

    query = f"""
        SELECT
            COUNT(*) AS total_rows,
            SUM(CASE WHEN target_pm25 >= 35 THEN 1 ELSE 0 END) AS ge_35,
            SUM(CASE WHEN target_pm25 >= 100 THEN 1 ELSE 0 END) AS ge_100,
            SUM(CASE WHEN target_pm25 >= 500 THEN 1 ELSE 0 END) AS ge_500,
            SUM(CASE WHEN target_pm25 >= 900 THEN 1 ELSE 0 END) AS ge_900,
            MAX(target_pm25) AS maximum,
            AVG(target_pm25) AS mean
        FROM read_parquet('{sql_path}')
    """

    result = con.execute(query).fetchone()
    names = [
        "Total rows", "PM2.5 >= 35", "PM2.5 >= 100",
        "PM2.5 >= 500", "PM2.5 >= 900",
        "Maximum PM2.5", "Mean PM2.5"
    ]

    for name, value in zip(names, result):
        print(f"{name}: {value}")

con.close()
