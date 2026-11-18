
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path.cwd()

PARQUET_FILES = [
    ROOT / "data/processed/temporal_dataset/temporal_train_2024.parquet",
    ROOT / "data/processed/temporal_dataset/temporal_test_2025_shared_sites.parquet",
    ROOT / "data/processed/temporal_dataset/temporal_test_2025_new_sites.parquet",
    ROOT / "data/processed/method_filtered/pm25_2024_method_filtered.parquet",
    ROOT / "data/processed/method_filtered/pm25_2025_method_filtered.parquet",
]

CSV_FILES = [
    ROOT / "reports/temporal_analysis/temporal_model_metrics.csv",
    ROOT / "reports/temporal_analysis/temporal_prediction_error_metrics.csv",
    ROOT / "reports/temporal_analysis/temporal_per_site_metrics.csv",
    ROOT / "reports/temporal_analysis/temporal_concentration_band_metrics.csv",
]

con = duckdb.connect()

print("=" * 75)
print("EPA PM2.5 APPLICATION - INPUT DATA INSPECTION")
print("=" * 75)

# ------------------------------------------------------------
# PARQUET FILES
# ------------------------------------------------------------

for path in PARQUET_FILES:

    print("\n" + "=" * 75)
    print("PARQUET:", path.name)
    print("=" * 75)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    escaped_path = str(path).replace("\\", "/").replace("'", "''")

    schema = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{escaped_path}')"
    ).df()

    print("\nCOLUMNS AND DATA TYPES:")
    print(schema.to_string(index=False))

    count = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{escaped_path}')"
    ).fetchone()[0]

    print("\nTOTAL ROWS:", f"{count:,}")


# ------------------------------------------------------------
# CSV FILES
# ------------------------------------------------------------

for path in CSV_FILES:

    print("\n" + "=" * 75)
    print("CSV:", path.name)
    print("=" * 75)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    df = pd.read_csv(path, nrows=5)

    print("\nCOLUMNS:")
    print(df.columns.tolist())

    print("\nSAMPLE DATA:")
    print(df.to_string(index=False))


con.close()

print("\n" + "=" * 75)
print("INPUT INSPECTION COMPLETED")
print("=" * 75)
