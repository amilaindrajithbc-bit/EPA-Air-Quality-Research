
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]

TRAIN = ROOT / "data/processed/spatial_dataset/spatial_train_2024.parquet"
TEST = ROOT / "data/processed/spatial_dataset/spatial_test_2024.parquet"
MANIFEST = ROOT / "data/processed/spatial_split/site_split_2024.csv"

con = duckdb.connect()

for name, path in [("TRAIN", TRAIN), ("TEST", TEST)]:
    p = str(path).replace("\\", "/")

    result = con.execute(f"""
        SELECT
            COUNT(DISTINCT (
                state_code || '-' || county_code || '-' || site_num
            )) AS physical_sites,
            COUNT(DISTINCT site_key) AS site_key_values,
            COUNT(*) AS observations
        FROM read_parquet('{p}')
    """).df()

    print(f"\n{name} DATASET")
    print(result.to_string(index=False))

manifest = str(MANIFEST).replace("\\", "/")

print("\nORIGINAL SPLIT MANIFEST")
print(con.execute(f"""
    SELECT split, COUNT(*) AS physical_sites
    FROM read_csv_auto('{manifest}')
    GROUP BY split
    ORDER BY split
""").df().to_string(index=False))

con.close()
