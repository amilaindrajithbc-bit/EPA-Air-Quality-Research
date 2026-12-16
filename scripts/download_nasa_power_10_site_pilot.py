
import json
import time
import math
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.cluster import KMeans


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(r"D:\EPA_Air_Quality_Research")

MAPPING_FILE = (
    ROOT
    / "data"
    / "processed"
    / "era5_site_mapping"
    / "epa_era5_site_grid_mapping.csv"
)

# Pilot period: 1-7 January 2024
START_DATE = "20240101"
END_DATE = "20240107"

EXPECTED_START = "2024-01-01 00:00:00"
EXPECTED_END = "2024-01-07 23:00:00"

PARAMETERS = [
    "T2M",
    "RH2M",
    "WS10M",
    "WD10M",
    "PRECTOTCORR"
]

API_URL = (
    "https://power.larc.nasa.gov/api/temporal/hourly/point"
)

NUMBER_OF_SITES = 10
RANDOM_STATE = 42

# New output folders: original v1 results remain untouched.
OUTPUT_ROOT = (
    ROOT
    / "data"
    / "raw"
    / "nasa_power"
    / "spatial_pilot_2024_2025_v2"
)

REPORT_ROOT = (
    ROOT
    / "reports"
    / "environmental_data_audit"
    / "spatial_pilot_2024_2025_v2"
)


# ============================================================
# 2. OUTPUT FOLDER PROTECTION
# ============================================================

if OUTPUT_ROOT.exists():
    raise FileExistsError(
        f"Output folder already exists: {OUTPUT_ROOT}\n"
        "Rename or archive it before running this script."
    )

if REPORT_ROOT.exists():
    raise FileExistsError(
        f"Report folder already exists: {REPORT_ROOT}\n"
        "Rename or archive it before running this script."
    )

OUTPUT_ROOT.mkdir(parents=True)
REPORT_ROOT.mkdir(parents=True)


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def make_site_id(row):
    """Create a unique readable EPA physical-site identifier."""

    return (
        f"{int(row['state_code']):02d}-"
        f"{int(row['county_code']):03d}-"
        f"{int(row['site_num']):04d}"
    )


def coordinates_to_xyz(latitude, longitude):
    """
    Convert latitude/longitude to 3D unit-sphere coordinates.

    This avoids treating longitude and latitude as ordinary
    Cartesian coordinates during geographic clustering.
    """

    lat_rad = np.radians(latitude)
    lon_rad = np.radians(longitude)

    x = np.cos(lat_rad) * np.cos(lon_rad)
    y = np.cos(lat_rad) * np.sin(lon_rad)
    z = np.sin(lat_rad)

    return np.column_stack([x, y, z])


def haversine_km(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance in kilometres."""

    earth_radius_km = 6371.0088

    lat1 = math.radians(float(lat1))
    lon1 = math.radians(float(lon1))

    lat2 = math.radians(float(lat2))
    lon2 = math.radians(float(lon2))

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    return (
        2
        * earth_radius_km
        * math.asin(math.sqrt(a))
    )


# ============================================================
# 4. LOAD EPA SITE MAPPING
# ============================================================

print("=" * 75)
print("NASA POWER - SHARED EPA SITE SPATIAL PILOT")
print("=" * 75)

if not MAPPING_FILE.exists():
    raise FileNotFoundError(
        f"EPA mapping file not found: {MAPPING_FILE}"
    )

df = pd.read_csv(MAPPING_FILE)

required_columns = [
    "state_code",
    "county_code",
    "site_num",
    "latitude",
    "longitude",
    "present_2024",
    "present_2025"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing: {missing_columns}"
    )

print("\n1. ORIGINAL EPA MAPPING")
print("-" * 55)

print("Total physical sites:", len(df))

print("\nMissing values:")
print(df[required_columns].isna().sum())

if df[required_columns].isna().any().any():
    raise ValueError(
        "Missing values found in required EPA mapping columns."
    )

duplicate_sites = df.duplicated(
    subset=["state_code", "county_code", "site_num"]
).sum()

print("\nDuplicate physical sites:", duplicate_sites)

if duplicate_sites > 0:
    raise ValueError(
        "Duplicate physical EPA site identifiers detected."
    )


# ============================================================
# 5. FILTER SITES PRESENT IN BOTH YEARS
# ============================================================

print("\n2. FILTERING SHARED 2024-2025 SITES")
print("-" * 55)

df["present_2024"] = (
    df["present_2024"]
    .astype(str)
    .str.lower()
    .map({"true": True, "false": False})
)

df["present_2025"] = (
    df["present_2025"]
    .astype(str)
    .str.lower()
    .map({"true": True, "false": False})
)

if df["present_2024"].isna().any():
    raise ValueError("Invalid present_2024 values.")

if df["present_2025"].isna().any():
    raise ValueError("Invalid present_2025 values.")

shared_df = df[
    (df["present_2024"] == True)
    & (df["present_2025"] == True)
].copy()

# IMPORTANT:
# Reset the index after filtering.
# This ensures that cluster labels and coordinate arrays
# use the same row positions.
shared_df = shared_df.reset_index(drop=True)

print("Original physical sites:", len(df))
print("Sites present in 2024:", int(df["present_2024"].sum()))
print("Sites present in 2025:", int(df["present_2025"].sum()))
print("Sites shared by both years:", len(shared_df))

if len(shared_df) != 890:
    print(
        "WARNING: The shared-site count differs from "
        "the previously audited count of 890."
    )

if len(shared_df) < NUMBER_OF_SITES:
    raise ValueError(
        "Not enough shared sites for the requested sample."
    )


# ============================================================
# 6. SELECT 10 GEOGRAPHICALLY DISTRIBUTED SITES
# ============================================================

print("\n3. GEOGRAPHICALLY DISTRIBUTED SITE SELECTION")
print("-" * 55)

coordinates = shared_df[
    ["latitude", "longitude"]
].to_numpy(dtype=float)

if not np.isfinite(coordinates).all():
    raise ValueError(
        "Invalid numeric coordinates found."
    )

if (
    (coordinates[:, 0] < -90)
    | (coordinates[:, 0] > 90)
).any():
    raise ValueError("Latitude outside valid range.")

if (
    (coordinates[:, 1] < -180)
    | (coordinates[:, 1] > 180)
).any():
    raise ValueError("Longitude outside valid range.")

xyz = coordinates_to_xyz(
    coordinates[:, 0],
    coordinates[:, 1]
)

kmeans = KMeans(
    n_clusters=NUMBER_OF_SITES,
    random_state=RANDOM_STATE,
    n_init=20
)

cluster_labels = kmeans.fit_predict(xyz)

shared_df["cluster"] = cluster_labels

selected_rows = []

for cluster_id in range(NUMBER_OF_SITES):

    cluster_positions = np.where(
        cluster_labels == cluster_id
    )[0]

    if len(cluster_positions) == 0:
        raise ValueError(
            f"Cluster {cluster_id} is empty."
        )

    cluster_coordinates = xyz[cluster_positions]

    centroid = kmeans.cluster_centers_[cluster_id]

    distances = np.linalg.norm(
        cluster_coordinates - centroid,
        axis=1
    )

    nearest_position = int(np.argmin(distances))

    selected_position = cluster_positions[
        nearest_position
    ]

    selected_rows.append(
        shared_df.iloc[selected_position].copy()
    )

selected = pd.DataFrame(
    selected_rows
).reset_index(drop=True)

selected["epa_site_id"] = selected.apply(
    make_site_id,
    axis=1
)

selected = selected.sort_values(
    ["latitude", "longitude"]
).reset_index(drop=True)

if len(selected) != NUMBER_OF_SITES:
    raise ValueError(
        "Selection did not produce exactly 10 sites."
    )

if selected["epa_site_id"].nunique() != NUMBER_OF_SITES:
    raise ValueError(
        "Duplicate EPA sites found in selected sample."
    )

if not (
    selected["present_2024"].all()
    and selected["present_2025"].all()
):
    raise ValueError(
        "A selected site is not present in both years."
    )

selection_columns = [
    "epa_site_id",
    "state_code",
    "county_code",
    "site_num",
    "latitude",
    "longitude",
    "present_2024",
    "present_2025",
    "site_category",
    "era5_latitude",
    "era5_longitude",
    "grid_distance_km",
    "era5_grid_id",
    "cluster"
]

selection_columns = [
    col for col in selection_columns
    if col in selected.columns
]

print("Selection method: K-means on 3D unit-sphere coordinates")
print("Number of clusters:", NUMBER_OF_SITES)
print("Random state:", RANDOM_STATE)

print("\nSelected EPA monitoring sites:")

print(
    selected[selection_columns].to_string(index=False)
)

selection_file = (
    REPORT_ROOT
    / "selected_10_shared_epa_sites.csv"
)

selected[selection_columns].to_csv(
    selection_file,
    index=False
)

print("\nSaved site selection:")
print(selection_file)


# ============================================================
# 7. EXPECTED TIMESTAMP INDEX
# ============================================================

expected_index = pd.date_range(
    start=EXPECTED_START,
    end=EXPECTED_END,
    freq="h",
    tz="UTC"
)

if len(expected_index) != 168:
    raise ValueError(
        "Expected pilot timestamp count should be 168."
    )


# ============================================================
# 8. NASA POWER DOWNLOAD FUNCTION
# ============================================================

def download_site_data(row):

    site_id = row["epa_site_id"]

    latitude = float(row["latitude"])
    longitude = float(row["longitude"])

    print("\n" + "=" * 65)
    print("Downloading site:", site_id)
    print("EPA latitude:", latitude)
    print("EPA longitude:", longitude)

    params = {
        "parameters": ",".join(PARAMETERS),
        "community": "RE",
        "longitude": longitude,
        "latitude": latitude,
        "start": START_DATE,
        "end": END_DATE,
        "format": "JSON",
        "time-standard": "UTC"
    }

    response = requests.get(
        API_URL,
        params=params,
        timeout=120
    )

    print("HTTP status:", response.status_code)

    response.raise_for_status()

    result = response.json()

    # --------------------------------------------------------
    # Save original API response
    # --------------------------------------------------------

    json_file = (
        OUTPUT_ROOT
        / f"{site_id}.json"
    )

    with open(
        json_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=2
        )

    # --------------------------------------------------------
    # Read returned coordinates
    # --------------------------------------------------------

    geometry = result.get("geometry", {})

    returned_coordinates = geometry.get(
        "coordinates"
    )

    if (
        not returned_coordinates
        or len(returned_coordinates) < 2
    ):
        raise ValueError(
            f"Returned coordinates missing for {site_id}."
        )

    power_longitude = float(
        returned_coordinates[0]
    )

    power_latitude = float(
        returned_coordinates[1]
    )

    coordinate_distance = haversine_km(
        latitude,
        longitude,
        power_latitude,
        power_longitude
    )

    # --------------------------------------------------------
    # Extract parameter data
    # --------------------------------------------------------

    parameter_data = (
        result.get("properties", {})
        .get("parameter", {})
    )

    missing_parameters = [
        name
        for name in PARAMETERS
        if name not in parameter_data
    ]

    if missing_parameters:
        raise ValueError(
            f"{site_id}: Missing parameters "
            f"{missing_parameters}"
        )

    series_list = []

    for parameter in PARAMETERS:

        values = parameter_data[parameter]

        series = pd.Series(
            values,
            name=parameter,
            dtype="float64"
        )

        series.index = pd.to_datetime(
            series.index,
            format="%Y%m%d%H",
            utc=True
        )

        series_list.append(series)

    site_df = pd.concat(
        series_list,
        axis=1
    ).sort_index()

    # --------------------------------------------------------
    # Timestamp validation
    # --------------------------------------------------------

    if not site_df.index.equals(expected_index):
        raise ValueError(
            f"{site_id}: Incorrect timestamp sequence."
        )

    if site_df.index.duplicated().any():
        raise ValueError(
            f"{site_id}: Duplicate timestamps detected."
        )

    # --------------------------------------------------------
    # Missing and fill-value validation
    # --------------------------------------------------------

    if site_df.isna().any().any():
        raise ValueError(
            f"{site_id}: Missing environmental values."
        )

    if (site_df == -999).any().any():
        raise ValueError(
            f"{site_id}: NASA POWER fill values detected."
        )

    # --------------------------------------------------------
    # Add EPA and NASA location information
    # --------------------------------------------------------

    site_df = site_df.reset_index()

    site_df = site_df.rename(
        columns={
            "index": "timestamp_utc"
        }
    )

    site_df.insert(
        0,
        "epa_site_id",
        site_id
    )

    site_df["epa_state_code"] = int(
        row["state_code"]
    )

    site_df["epa_county_code"] = int(
        row["county_code"]
    )

    site_df["epa_site_num"] = int(
        row["site_num"]
    )

    site_df["epa_latitude"] = latitude
    site_df["epa_longitude"] = longitude

    site_df["power_latitude"] = power_latitude
    site_df["power_longitude"] = power_longitude

    site_df["epa_to_power_coordinate_distance_km"] = (
        coordinate_distance
    )

    print("NASA POWER latitude:", power_latitude)
    print("NASA POWER longitude:", power_longitude)

    print(
        "EPA-to-returned-coordinate distance km:",
        round(coordinate_distance, 4)
    )

    print("Hourly records:", len(site_df))

    print(
        "Missing cells:",
        int(site_df[PARAMETERS].isna().sum().sum())
    )

    manifest_record = {
        "epa_site_id": site_id,
        "http_status": response.status_code,
        "epa_latitude": latitude,
        "epa_longitude": longitude,
        "power_latitude": power_latitude,
        "power_longitude": power_longitude,
        "epa_to_power_coordinate_distance_km": (
            coordinate_distance
        ),
        "hourly_records": len(site_df),
        "missing_cells": int(
            site_df[PARAMETERS].isna().sum().sum()
        ),
        "fill_value_cells": int(
            (site_df[PARAMETERS] == -999).sum().sum()
        ),
        "json_file": str(json_file),
        "status": "SUCCESS"
    }

    return site_df, manifest_record


# ============================================================
# 9. DOWNLOAD ALL 10 SELECTED SITES
# ============================================================

print("\n4. NASA POWER API DOWNLOAD")
print("-" * 55)

all_site_data = []
manifest = []
failed_sites = []

for position, row in selected.iterrows():

    try:

        site_df, manifest_record = download_site_data(
            row
        )

        all_site_data.append(site_df)

        manifest.append(manifest_record)

    except Exception as error:

        print("\nDOWNLOAD FAILED")
        print("Site:", row["epa_site_id"])
        print("Error:", str(error))

        failed_sites.append({
            "epa_site_id": row["epa_site_id"],
            "error": str(error)
        })

    # Avoid sending requests too quickly.
    if position < len(selected) - 1:
        time.sleep(1.5)


# ============================================================
# 10. SAVE COMBINED DATASET
# ============================================================

print("\n5. SAVING COMBINED DATASET")
print("-" * 55)

combined = None

if all_site_data:

    combined = pd.concat(
        all_site_data,
        ignore_index=True
    )

    combined_file = (
        OUTPUT_ROOT
        / "nasa_power_10_shared_site_pilot_2024.csv"
    )

    combined.to_csv(
        combined_file,
        index=False
    )

    print("Combined dataset shape:", combined.shape)
    print("Saved:", combined_file)

else:

    print("No successful downloads.")


# ============================================================
# 11. SAVE DOWNLOAD MANIFEST
# ============================================================

manifest_df = pd.DataFrame(manifest)

manifest_file = (
    REPORT_ROOT
    / "download_manifest.csv"
)

manifest_df.to_csv(
    manifest_file,
    index=False
)

print("\nSaved manifest:")
print(manifest_file)


# ============================================================
# 12. SAVE FAILED SITE REPORT
# ============================================================

failed_df = pd.DataFrame(failed_sites)

failed_file = (
    REPORT_ROOT
    / "failed_sites.csv"
)

failed_df.to_csv(
    failed_file,
    index=False
)

print("\nSaved failed-site report:")
print(failed_file)


# ============================================================
# 13. FINAL DATA VALIDATION
# ============================================================

print("\n6. FINAL DATA VALIDATION")
print("-" * 55)

if combined is not None:

    print("Total records:", len(combined))

    print(
        "Unique EPA sites:",
        combined["epa_site_id"].nunique()
    )

    print(
        "Unique UTC timestamps:",
        combined["timestamp_utc"].nunique()
    )

    print(
        "Missing environmental cells:",
        int(combined[PARAMETERS].isna().sum().sum())
    )

    print(
        "Fill-value cells:",
        int((combined[PARAMETERS] == -999).sum().sum())
    )

    print("\nRecords per site:")

    print(
        combined.groupby("epa_site_id")
        .size()
        .to_string()
    )

    # Check every successful site has 168 observations.
    records_per_site = (
        combined.groupby("epa_site_id")
        .size()
    )

    invalid_sites = records_per_site[
        records_per_site != 168
    ]

    print(
        "\nSites with incorrect record counts:",
        len(invalid_sites)
    )

    if len(invalid_sites) > 0:
        print(invalid_sites)


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("FINAL NASA POWER SHARED-SITE PILOT SUMMARY")
print("=" * 75)

print("Original EPA sites:", len(df))
print("Shared 2024-2025 sites:", len(shared_df))
print("Selected sites:", len(selected))
print("Successful downloads:", len(manifest))
print("Failed downloads:", len(failed_sites))

if combined is not None:

    print(
        "Total downloaded hourly records:",
        len(combined)
    )

    print(
        "Unique downloaded EPA sites:",
        combined["epa_site_id"].nunique()
    )

    print(
        "Missing environmental cells:",
        int(combined[PARAMETERS].isna().sum().sum())
    )

    print(
        "Fill-value cells:",
        int((combined[PARAMETERS] == -999).sum().sum())
    )

    all_record_counts_valid = (
        combined.groupby("epa_site_id")
        .size()
        .eq(168)
        .all()
    )

    all_shared = (
        selected["present_2024"].all()
        and selected["present_2025"].all()
    )

    if (
        len(manifest) == NUMBER_OF_SITES
        and len(failed_sites) == 0
        and len(combined) == NUMBER_OF_SITES * 168
        and combined[PARAMETERS].isna().sum().sum() == 0
        and (combined[PARAMETERS] == -999).sum().sum() == 0
        and all_record_counts_valid
        and all_shared
    ):

        print("\nSTATUS: ALL VALIDATION CHECKS PASSED")

    else:

        print("\nSTATUS: VALIDATION INCOMPLETE")

else:

    print("\nSTATUS: NO DATA DOWNLOADED")

print("\nRaw output directory:")
print(OUTPUT_ROOT)

print("\nReport directory:")
print(REPORT_ROOT)

print("\nOriginal EPA datasets were not modified.")
print("Original v1 pilot outputs were not modified.")

print("=" * 75)
