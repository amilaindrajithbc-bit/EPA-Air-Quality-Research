
from pathlib import Path
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")

FILE = (
    ROOT
    / "data"
    / "processed"
    / "era5_site_mapping"
    / "epa_era5_site_grid_mapping.csv"
)

print("=" * 75)
print("EPA SITE AND ENVIRONMENTAL GRID MAPPING INSPECTION")
print("=" * 75)

if not FILE.exists():
    raise FileNotFoundError(f"Mapping file not found: {FILE}")

df = pd.read_csv(FILE)

print("\n1. DATASET INFORMATION")
print("-" * 50)
print("Shape:", df.shape)
print("Rows:", len(df))
print("Columns:", df.columns.tolist())

print("\n2. DATA TYPES")
print("-" * 50)
print(df.dtypes)

print("\n3. FIRST 10 RECORDS")
print("-" * 50)
print(df.head(10).to_string(index=False))

print("\n4. MISSING VALUES")
print("-" * 50)
print(df.isna().sum())

print("\n5. UNIQUE VALUE COUNTS")
print("-" * 50)

for column in df.columns:
    if df[column].nunique(dropna=True) < 100:
        print(f"\n{column}:")
        print(df[column].value_counts(dropna=False).head(15))

print("\n6. POSSIBLE COORDINATE COLUMNS")
print("-" * 50)

for column in df.columns:

    name = column.lower()

    if any(term in name for term in [
        "lat", "lon", "longitude", "latitude"
    ]):
        print(
            f"{column}: "
            f"minimum={df[column].min()}, "
            f"maximum={df[column].max()}, "
            f"unique={df[column].nunique()}"
        )

print("\n7. POSSIBLE SITE IDENTIFIER COLUMNS")
print("-" * 50)

for column in df.columns:

    name = column.lower()

    if any(term in name for term in [
        "state", "county", "site", "grid", "era5"
    ]):
        print(
            f"{column}: "
            f"unique values={df[column].nunique()}"
        )

print("\n8. DUPLICATE RECORD CHECK")
print("-" * 50)
print("Duplicate complete rows:", df.duplicated().sum())

print("\n9. OUTPUT")
print("-" * 50)
print("Source file:", FILE)
print("Original mapping file was not modified.")

print("\nINSPECTION COMPLETED")
print("=" * 75)
