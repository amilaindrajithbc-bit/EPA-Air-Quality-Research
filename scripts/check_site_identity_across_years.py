
import duckdb

parquet_2024 = "data/processed/parquet_2024/*.parquet"
parquet_2025 = "data/processed/parquet_2025/*.parquet"

connection = duckdb.connect()


def load_sites(parquet_path, year):
    query = """
    SELECT
        TRIM(CAST("State Code" AS VARCHAR)) AS state_code,
        TRIM(CAST("County Code" AS VARCHAR)) AS county_code,
        TRIM(CAST("Site Num" AS VARCHAR)) AS site_num,
        TRIM(CAST("Parameter Code" AS VARCHAR)) AS parameter_code,
        TRIM(CAST("POC" AS VARCHAR)) AS poc,
        TRY_CAST(latitude AS DOUBLE) AS latitude,
        TRY_CAST(longitude AS DOUBLE) AS longitude,
        COUNT(*) AS records
    FROM read_parquet(?)
    GROUP BY 1, 2, 3, 4, 5, 6, 7
    """

    result = connection.execute(query, [parquet_path]).df()
    result["year"] = year
    return result


sites_2024 = load_sites(parquet_2024, 2024)
sites_2025 = load_sites(parquet_2025, 2025)

# Physical site identity: state + county + site number.
site_keys = ["state_code", "county_code", "site_num"]

physical_2024 = sites_2024[
    site_keys + ["latitude", "longitude"]
].drop_duplicates()

physical_2025 = sites_2025[
    site_keys + ["latitude", "longitude"]
].drop_duplicates()

# Identify physical sites present in both years.
merged_sites = physical_2024.merge(
    physical_2025,
    on=site_keys,
    how="outer",
    suffixes=("_2024", "_2025"),
    indicator=True,
)

both_years = merged_sites[merged_sites["_merge"] == "both"].copy()
only_2024 = merged_sites[merged_sites["_merge"] == "left_only"]
only_2025 = merged_sites[merged_sites["_merge"] == "right_only"]

coordinate_changes = both_years[
    (
        both_years["latitude_2024"]
        != both_years["latitude_2025"]
    )
    |
    (
        both_years["longitude_2024"]
        != both_years["longitude_2025"]
    )
]

print("\n========== PHYSICAL SITE COVERAGE ==========")
print(f"Physical sites in 2024: {len(physical_2024)}")
print(f"Physical sites in 2025: {len(physical_2025)}")
print(f"Sites present in both years: {len(both_years)}")
print(f"Sites found only in 2024: {len(only_2024)}")
print(f"Sites found only in 2025: {len(only_2025)}")
print(f"Shared sites with coordinate differences: {len(coordinate_changes)}")

if not coordinate_changes.empty:
    print("\nCoordinate differences:")
    print(coordinate_changes.to_string(index=False))

# A measurement series is defined by physical site + parameter + POC.
series_keys = site_keys + ["parameter_code", "poc"]

series_2024 = sites_2024[series_keys].drop_duplicates()
series_2025 = sites_2025[series_keys].drop_duplicates()

merged_series = series_2024.merge(
    series_2025,
    on=series_keys,
    how="outer",
    indicator=True,
)

print("\n========== MONITORING SERIES COVERAGE ==========")
print(f"Distinct series in 2024: {len(series_2024)}")
print(f"Distinct series in 2025: {len(series_2025)}")
print(
    "Series present in both years:",
    int((merged_series["_merge"] == "both").sum()),
)
print(
    "Series found only in 2024:",
    int((merged_series["_merge"] == "left_only").sum()),
)
print(
    "Series found only in 2025:",
    int((merged_series["_merge"] == "right_only").sum()),
)

# Save detailed results for the audit.
output_dir = "reports/data_quality_audit"
import os
os.makedirs(output_dir, exist_ok=True)

merged_sites.to_csv(
    f"{output_dir}/physical_site_comparison_2024_2025.csv",
    index=False,
)

coordinate_changes.to_csv(
    f"{output_dir}/site_coordinate_changes_2024_2025.csv",
    index=False,
)

merged_series.to_csv(
    f"{output_dir}/monitoring_series_comparison_2024_2025.csv",
    index=False,
)

print(f"\nDetailed comparison files saved to: {output_dir}")

connection.close()
