
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]

FILES = {
    "PRIMARY_TRAIN": ROOT / "data/processed/spatial_dataset/spatial_train_2024.parquet",
    "PRIMARY_TEST": ROOT / "data/processed/spatial_dataset/spatial_test_2024.parquet",
    "SENSITIVITY_TRAIN": ROOT / "data/processed/spatial_sensitivity/spatial_train_2024_sensitivity.parquet",
    "SENSITIVITY_TEST": ROOT / "data/processed/spatial_sensitivity/spatial_test_2024_sensitivity.parquet",
}

con = duckdb.connect()

try:
    for label, path in FILES.items():
        print(f"\n{'=' * 65}")
        print(label)
        print(f"File: {path}")
        print("=" * 65)

        if not path.exists():
            print("MISSING FILE")
            continue

        query = """
            SELECT
                state_key,
                COUNT(*) AS observations,
                COUNT(
                    DISTINCT (state_key, county_key, site_key)
                ) AS physical_sites
            FROM read_parquet(?)
            GROUP BY state_key
            ORDER BY observations DESC
        """

        result = con.execute(query, [str(path)]).df()
        print(result.to_string(index=False))

        print("\nTotal observations:", result["observations"].sum())
        print("Total physical sites:", result["physical_sites"].sum())

finally:
    con.close()
