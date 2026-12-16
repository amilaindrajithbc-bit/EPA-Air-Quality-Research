
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(r"D:\EPA_Air_Quality_Research")

EPA_FILES = {
    2024: ROOT / "data/processed/method_filtered/pm25_2024_method_filtered.parquet",
    2025: ROOT / "data/processed/method_filtered/pm25_2025_method_filtered.parquet"
}

NASA_FILES = {
    2024: ROOT / "data/raw/nasa_power/full_year_10_sites/2024/nasa_power_10_sites_2024.csv",
    2025: ROOT / "data/raw/nasa_power/full_year_10_sites/2025/nasa_power_10_sites_2025.csv"
}

OUTPUT_DIR = (
    ROOT / "reports/environmental_data_audit"
    / "epa_nasa_timestamp_alignment"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SITE_IDS = [
    "02-170-0010",
    "06-029-0018",
    "13-069-0002",
    "15-001-2021",
    "18-035-0006",
    "27-013-5510",
    "34-041-0007",
    "48-349-1051",
    "53-077-0005",
    "56-037-0007"
]

con = duckdb.connect()

# ------------------------------------------------------------
# 1. Inspect EPA schemas and sample records
# ------------------------------------------------------------

for year, path in EPA_FILES.items():

    print("\n" + "=" * 75)
    print(f"EPA SCHEMA: {year}")
    print("=" * 75)

    if not path.exists():
        raise FileNotFoundError(path)

    schema = con.execute(
        "DESCRIBE SELECT * FROM read_parquet(?)",
        [str(path)]
    ).df()

    print(schema.to_string(index=False))

    schema.to_csv(
        OUTPUT_DIR / f"epa_schema_{year}.csv",
        index=False
    )

    print("\nSample records:")

    sample = con.execute(
        """
        SELECT *
        FROM read_parquet(?)
        LIMIT 5
        """,
        [str(path)]
    ).df()

    print(sample.to_string(index=False))

# ------------------------------------------------------------
# 2. Inspect NASA schemas
# ------------------------------------------------------------

for year, path in NASA_FILES.items():

    print("\n" + "=" * 75)
    print(f"NASA SCHEMA: {year}")
    print("=" * 75)

    if not path.exists():
        raise FileNotFoundError(path)

    nasa = pd.read_csv(path, nrows=5)

    print("Columns:")
    print(nasa.columns.tolist())

    print("\nSample:")
    print(nasa.to_string(index=False))

# ------------------------------------------------------------
# 3. EPA records for the selected physical sites
# ------------------------------------------------------------

for year, path in EPA_FILES.items():

    print("\n" + "=" * 75)
    print(f"EPA SELECTED-SITE AUDIT: {year}")
    print("=" * 75)

    # Build site identifier from EPA numeric codes.
    # No measurement rows are aggregated here.

    query = """
    WITH selected AS (
        SELECT
            *,
            lpad(CAST("State Code" AS VARCHAR), 2, '0')
            || '-'
            || lpad(CAST("County Code" AS VARCHAR), 3, '0')
            || '-'
            || lpad(CAST("Site Num" AS VARCHAR), 4, '0')
            AS epa_site_id
        FROM read_parquet(?)
    )
    SELECT *
    FROM selected
    WHERE epa_site_id IN (
        SELECT unnest(?)
    )
    """

    selected = con.execute(
        query,
        [str(path), SITE_IDS]
    ).df()

    print("Selected EPA rows:", len(selected))

    if selected.empty:
        print("WARNING: No EPA records found for selected sites.")
        continue

    print(
        "Selected physical sites:",
        selected["epa_site_id"].nunique()
    )

    print("\nRecords per site:")

    site_counts = (
        selected.groupby("epa_site_id")
        .size()
        .rename("records")
        .reset_index()
    )

    print(site_counts.to_string(index=False))

    site_counts.to_csv(
        OUTPUT_DIR / f"epa_site_counts_{year}.csv",
        index=False
    )

    print("\nAvailable measurement methods:")

    if "Method Code" in selected.columns:

        print(
            selected["Method Code"]
            .value_counts(dropna=False)
            .head(20)
            .to_string()
        )

    print("\nAvailable POC values:")

    if "POC" in selected.columns:

        print(
            selected["POC"]
            .value_counts(dropna=False)
            .to_string()
        )

    print("\nAvailable qualifier values:")

    if "Qualifier" in selected.columns:

        print(
            selected["Qualifier"]
            .value_counts(dropna=False)
            .head(30)
            .to_string()
        )

    # Save a small selected-site sample for inspection.
    selected.head(100).to_csv(
        OUTPUT_DIR / f"epa_selected_sample_{year}.csv",
        index=False
    )

print("\n" + "=" * 75)
print("EPA/NASA PRE-MERGE AUDIT COMPLETED")
print("=" * 75)

print("Reports:", OUTPUT_DIR)
print("No original datasets were modified.")
