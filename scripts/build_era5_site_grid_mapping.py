
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(r"D:\EPA_Air_Quality_Research")

INPUT_2024 = ROOT / (
    "reports/environmental_data_audit/"
    "numeric_site_coordinates_2024.csv"
)

INPUT_2025 = ROOT / (
    "reports/environmental_data_audit/"
    "numeric_site_coordinates_2025.csv"
)

OUT = ROOT / "data/processed/era5_site_mapping"
OUT.mkdir(parents=True, exist_ok=True)

KEYS = ["state_code", "county_code", "site_num"]

def load_sites(path, year):
    df = pd.read_csv(path, dtype={
        "state_code": str,
        "county_code": str,
        "site_num": str
    })

    df = df[KEYS + ["latitude", "longitude"]].copy()
    df["year"] = year

    return df.drop_duplicates()


sites_2024 = load_sites(INPUT_2024, 2024)
sites_2025 = load_sites(INPUT_2025, 2025)

# Combine site inventories.
all_sites = pd.concat(
    [sites_2024, sites_2025],
    ignore_index=True
)

# A physical site should have one consistent coordinate pair.
coord_counts = (
    all_sites.groupby(KEYS)[["latitude", "longitude"]]
    .nunique()
)

conflicts = coord_counts[
    (coord_counts["latitude"] > 1)
    | (coord_counts["longitude"] > 1)
]

if len(conflicts):
    raise ValueError(
        "Some physical sites have conflicting coordinates. "
        "Inspect the input coordinate files before proceeding."
    )

# One row per physical site.
sites = (
    all_sites.groupby(KEYS, as_index=False)
    .agg(
        latitude=("latitude", "first"),
        longitude=("longitude", "first"),
        years_present=("year", lambda x: ",".join(
            map(str, sorted(set(x)))
        ))
    )
)

sites["present_2024"] = sites["years_present"].str.contains("2024")
sites["present_2025"] = sites["years_present"].str.contains("2025")

sites["site_category"] = np.select(
    [
        sites["present_2024"] & sites["present_2025"],
        sites["present_2024"],
        sites["present_2025"]
    ],
    [
        "shared_2024_2025",
        "2024_only",
        "2025_only"
    ],
    default="unknown"
)

# ERA5 atmospheric grid: 0.25-degree spacing.
# Select nearest grid coordinate.
sites["era5_latitude"] = (
    np.round(sites["latitude"] / 0.25) * 0.25
)

sites["era5_longitude"] = (
    np.round(sites["longitude"] / 0.25) * 0.25
)

# Haversine distance from EPA site to selected grid point.
earth_radius_km = 6371.0088

lat1 = np.radians(sites["latitude"])
lon1 = np.radians(sites["longitude"])
lat2 = np.radians(sites["era5_latitude"])
lon2 = np.radians(sites["era5_longitude"])

dlat = lat2 - lat1
dlon = lon2 - lon1

a = (
    np.sin(dlat / 2) ** 2
    + np.cos(lat1) * np.cos(lat2)
    * np.sin(dlon / 2) ** 2
)

sites["grid_distance_km"] = (
    2 * earth_radius_km
    * np.arcsin(np.sqrt(a))
)

# One unique ERA5 grid cell may serve multiple EPA sites.
sites["era5_grid_id"] = (
    sites["era5_latitude"].map(lambda x: f"{x:.2f}")
    + "_"
    + sites["era5_longitude"].map(lambda x: f"{x:.2f}")
)

sites = sites.sort_values(KEYS)

output = OUT / "epa_era5_site_grid_mapping.csv"
sites.to_csv(output, index=False)

# Summary report.
summary = []

summary.append(f"2024 physical sites: {len(sites_2024)}")
summary.append(f"2025 physical sites: {len(sites_2025)}")
summary.append(f"Combined unique physical sites: {len(sites)}")

for category, count in sites["site_category"].value_counts().items():
    summary.append(f"{category}: {count}")

summary.append(
    f"Unique ERA5 grid cells: {sites['era5_grid_id'].nunique()}"
)

summary.append(
    f"Mean grid distance (km): {sites['grid_distance_km'].mean():.3f}"
)

summary.append(
    f"Maximum grid distance (km): {sites['grid_distance_km'].max():.3f}"
)

summary.append("\nGRID DISTANCE DISTRIBUTION:")
summary.append(
    sites["grid_distance_km"].describe().to_string()
)

summary_path = OUT / "era5_site_grid_mapping_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")

print("\n".join(summary))
print(f"\nMapping saved: {output}")
print(f"Summary saved: {summary_path}")
