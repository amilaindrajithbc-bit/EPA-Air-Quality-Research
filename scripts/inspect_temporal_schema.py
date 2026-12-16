from pathlib import Path
import duckdb

ROOT = Path(r"D:\EPA_Air_Quality_Research")

FILES = [
    ROOT / "data/processed/method_filtered/pm25_2024_method_filtered.parquet",
    ROOT / "data/processed/method_filtered/pm25_2025_method_filtered.parquet",
]

con = duckdb.connect()

for file in FILES:
    print("\n" + "=" * 70)
    print(f"FILE: {file.name}")
    print("=" * 70)

    if not file.exists():
        print("FILE NOT FOUND:", file)
        continue

    schema = con.execute(
        "DESCRIBE SELECT * FROM read_parquet(?)",
        [str(file)]
    ).fetchdf()

    print(schema.to_string(index=False))

con.close()