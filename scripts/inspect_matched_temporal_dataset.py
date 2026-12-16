
from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")

FILES = [
    ROOT / "data/processed/matched_temporal_dataset/matched_train_2024.parquet",
    ROOT / "data/processed/matched_temporal_dataset/matched_test_2025_shared.parquet",
    ROOT / "data/processed/matched_temporal_dataset/matched_test_2025_new.parquet",
]

con = duckdb.connect()

for file in FILES:

    print("\n" + "=" * 75)
    print(file.name)
    print("=" * 75)

    schema = con.execute(
        "DESCRIBE SELECT * FROM read_parquet(?)",
        [str(file)]
    ).fetchdf()

    print(schema.to_string(index=False))

    print("\nSample records:")

    sample = con.execute(
        "SELECT * FROM read_parquet(?) LIMIT 5",
        [str(file)]
    ).fetchdf()

    print(sample.to_string(index=False))

con.close()
