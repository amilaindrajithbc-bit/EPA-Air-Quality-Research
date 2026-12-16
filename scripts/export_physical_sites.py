
import csv
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "method_filtered"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

DATASETS = {
    "2024": DATA_DIR / "pm25_2024_method_filtered.parquet",
    "2025": DATA_DIR / "pm25_2025_method_filtered.parquet",
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

connection = duckdb.connect(database=":memory:")

try:
    for year, parquet_path in DATASETS.items():

        if not parquet_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {parquet_path}"
            )

        safe_path = str(parquet_path).replace("\\", "/").replace("'", "''")

        query = f"""
            SELECT DISTINCT
                CAST("State Code" AS VARCHAR) AS "State Code",
                CAST("County Code" AS VARCHAR) AS "County Code",
                CAST("Site Num" AS VARCHAR) AS "Site Num"
            FROM read_parquet('{safe_path}')
            WHERE
                "State Code" IS NOT NULL
                AND "County Code" IS NOT NULL
                AND "Site Num" IS NOT NULL
            ORDER BY
                "State Code",
                "County Code",
                "Site Num"
        """

        rows = connection.execute(query).fetchall()

        output_path = OUTPUT_DIR / f"{year}_physical_sites.csv"

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as csv_file:

            writer = csv.writer(csv_file)

            writer.writerow([
                "State Code",
                "County Code",
                "Site Num"
            ])

            writer.writerows(rows)

        print(f"\n{year} dataset")
        print(f"Unique physical sites: {len(rows):,}")
        print(f"Output: {output_path}")

        if rows:
            print(f"Example first site: {rows[0]}")

finally:
    connection.close()

print("\nPhysical-site extraction completed.")
