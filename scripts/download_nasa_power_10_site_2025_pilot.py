
import json
import time
from pathlib import Path

import pandas as pd
import requests


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\EPA_Air_Quality_Research")

SITE_FILE = (
    ROOT
    / "reports"
    / "environmental_data_audit"
    / "spatial_pilot_2024_2025_v2"
    / "selected_10_shared_epa_sites.csv"
)

START_DATE = "20250101"
END_DATE = "20250107"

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

OUTPUT_DIR = (
    ROOT
    / "data"
    / "raw"
    / "nasa_power"
    / "spatial_pilot_2025_v1"
)

REPORT_DIR = (
    ROOT
    / "reports"
    / "environmental_data_audit"
    / "spatial_pilot_2025_v1"
)


# ============================================================
# 2. PROTECT EXISTING RESULTS
# ============================================================

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"Output directory already exists: {OUTPUT_DIR}"
    )

if REPORT_DIR.exists():
    raise FileExistsError(
        f"Report directory already exists: {REPORT_DIR}"
    )

if not SITE_FILE.exists():
    raise FileNotFoundError(
        f"Selected site file not found: {SITE_FILE}"
    )

OUTPUT_DIR.mkdir(parents=True)
REPORT_DIR.mkdir(parents=True)


# ============================================================
# 3. LOAD THE SAME 10 SHARED EPA SITES
# ============================================================

print("=" * 70)
print("NASA POWER - 2025 ENVIRONMENTAL PILOT")
print("=" * 70)

sites = pd.read_csv(SITE_FILE)

required_columns = [
    "epa_site_id",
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
    if col not in sites.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in selected site file: {missing_columns}"
    )

if len(sites) != 10:
    raise ValueError(
        f"Expected 10 sites, found {len(sites)}"
    )

if sites["epa_site_id"].nunique() != 10:
    raise ValueError("Duplicate EPA site identifiers found.")

if not sites["present_2024"].all():
    raise ValueError("A selected site is not present in 2024.")

if not sites["present_2025"].all():
    raise ValueError("A selected site is not present in 2025.")

print("\nSelected EPA sites:", len(sites))
print("All sites are shared between 2024 and 2025.")

print(
    sites[
        ["epa_site_id", "latitude", "longitude"]
    ].to_string(index=False)
)


# ============================================================
# 4. EXPECTED HOURLY TIMESTAMPS
# ============================================================

expected_index = pd.date_range(
    start="2025-01-01 00:00:00",
    end="2025-01-07 23:00:00",
    freq="h",
    tz="UTC"
)

if len(expected_index) != 168:
    raise ValueError("Expected timestamp count is not 168.")


# ============================================================
# 5. DOWNLOAD ONE SITE
# ============================================================

def download_site(row):

    site_id = row["epa_site_id"]

    latitude = float(row["latitude"])
    longitude = float(row["longitude"])

    print("\n" + "=" * 60)
    print("Downloading:", site_id)
    print("Latitude:", latitude)
    print("Longitude:", longitude)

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

    # Save the original API response.
    json_file = OUTPUT_DIR / f"{site_id}_2025.json"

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
    # Returned coordinate information
    # --------------------------------------------------------

    geometry = result.get("geometry", {})

    coordinates = geometry.get("coordinates")

    if not coordinates or len(coordinates) < 2:
        raise ValueError(
            f"Missing returned coordinates for {site_id}"
        )

    power_longitude = float(coordinates[0])
    power_latitude = float(coordinates[1])

    # --------------------------------------------------------
    # Extract environmental variables
    # --------------------------------------------------------

    parameter_data = (
        result.get("properties", {})
        .get("parameter", {})
    )

    missing_parameters = [
        parameter
        for parameter in PARAMETERS
        if parameter not in parameter_data
    ]

    if missing_parameters:
        raise ValueError(
            f"{site_id}: Missing parameters {missing_parameters}"
        )

    series_list = []

    for parameter in PARAMETERS:

        series = pd.Series(
            parameter_data[parameter],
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
    # Validate timestamps
    # --------------------------------------------------------

    if not site_df.index.equals(expected_index):
        raise ValueError(
            f"{site_id}: Incorrect timestamp sequence."
        )

    if site_df.index.duplicated().any():
        raise ValueError(
            f"{site_id}: Duplicate timestamps."
        )

    # --------------------------------------------------------
    # Validate data quality
    # --------------------------------------------------------

    if site_df.isna().any().any():
        raise ValueError(
            f"{site_id}: Missing values detected."
        )

    if (site_df == -999).any().any():
        raise ValueError(
            f"{site_id}: Fill values detected."
        )

    # --------------------------------------------------------
    # Create final site dataset
    # --------------------------------------------------------

    site_df = site_df.reset_index()

    site_df = site_df.rename(
        columns={"index": "timestamp_utc"}
    )

    site_df.insert(
        0,
        "epa_site_id",
        site_id
    )

    site_df["epa_state_code"] = int(row["state_code"])
    site_df["epa_county_code"] = int(row["county_code"])
    site_df["epa_site_num"] = int(row["site_num"])

    site_df["epa_latitude"] = latitude
    site_df["epa_longitude"] = longitude

    site_df["power_latitude"] = power_latitude
    site_df["power_longitude"] = power_longitude

    print("NASA POWER latitude:", power_latitude)
    print("NASA POWER longitude:", power_longitude)
    print("Hourly records:", len(site_df))
    print(
        "Missing cells:",
        int(site_df[PARAMETERS].isna().sum().sum())
    )

    manifest = {
        "epa_site_id": site_id,
        "http_status": response.status_code,
        "epa_latitude": latitude,
        "epa_longitude": longitude,
        "power_latitude": power_latitude,
        "power_longitude": power_longitude,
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

    return site_df, manifest


# ============================================================
# 6. DOWNLOAD ALL 10 SITES
# ============================================================

print("\n1. NASA POWER DOWNLOAD")
print("-" * 50)

all_site_data = []
manifest_records = []
failed_sites = []

for position, row in sites.iterrows():

    try:

        site_df, manifest = download_site(row)

        all_site_data.append(site_df)

        manifest_records.append(manifest)

    except Exception as error:

        print("\nFAILED:", row["epa_site_id"])
        print("Error:", str(error))

        failed_sites.append({
            "epa_site_id": row["epa_site_id"],
            "error": str(error)
        })

    if position < len(sites) - 1:
        time.sleep(1.5)


# ============================================================
# 7. SAVE COMBINED DATASET
# ============================================================

print("\n2. SAVING DATA")
print("-" * 50)

combined = None

if all_site_data:

    combined = pd.concat(
        all_site_data,
        ignore_index=True
    )

    output_file = (
        OUTPUT_DIR
        / "nasa_power_10_shared_site_pilot_2025.csv"
    )

    combined.to_csv(
        output_file,
        index=False
    )

    print("Combined dataset shape:", combined.shape)
    print("Saved:", output_file)

else:

    print("No successful downloads.")


# ============================================================
# 8. SAVE MANIFEST AND FAILURES
# ============================================================

manifest_df = pd.DataFrame(manifest_records)

manifest_file = REPORT_DIR / "download_manifest_2025.csv"

manifest_df.to_csv(
    manifest_file,
    index=False
)

failed_df = pd.DataFrame(failed_sites)

failed_file = REPORT_DIR / "failed_sites_2025.csv"

failed_df.to_csv(
    failed_file,
    index=False
)

print("\nManifest saved:", manifest_file)
print("Failed-site report saved:", failed_file)


# ============================================================
# 9. FINAL VALIDATION
# ============================================================

print("\n3. FINAL VALIDATION")
print("-" * 50)

if combined is not None:

    records_per_site = (
        combined.groupby("epa_site_id")
        .size()
    )

    missing_cells = int(
        combined[PARAMETERS].isna().sum().sum()
    )

    fill_cells = int(
        (combined[PARAMETERS] == -999).sum().sum()
    )

    print("Total records:", len(combined))
    print("Unique sites:", combined["epa_site_id"].nunique())
    print("Unique timestamps:", combined["timestamp_utc"].nunique())
    print("Missing cells:", missing_cells)
    print("Fill cells:", fill_cells)

    print("\nRecords per site:")
    print(records_per_site.to_string())

    checks = {
        "10 successful downloads": len(manifest_records) == 10,
        "No failed downloads": len(failed_sites) == 0,
        "1,680 total records": len(combined) == 1680,
        "10 unique sites": combined["epa_site_id"].nunique() == 10,
        "168 observations per site": records_per_site.eq(168).all(),
        "No missing values": missing_cells == 0,
        "No fill values": fill_cells == 0,
        "All selected sites shared": (
            sites["present_2024"].all()
            and sites["present_2025"].all()
        )
    }

    print("\nVALIDATION CHECKS")

    for name, passed in checks.items():
        print(
            f"{'PASS' if passed else 'FAIL'}: {name}"
        )

    if all(checks.values()):
        print("\nSTATUS: ALL CHECKS PASSED")
    else:
        print("\nSTATUS: VALIDATION INCOMPLETE")

else:

    print("STATUS: NO DATA DOWNLOADED")

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nReport directory:")
print(REPORT_DIR)

print("\nOriginal EPA datasets remain unchanged.")

print("=" * 70)
print("2025 NASA POWER PILOT COMPLETED")
print("=" * 70)
