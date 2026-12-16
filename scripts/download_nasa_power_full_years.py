
from pathlib import Path
from datetime import datetime, timezone
import json
import time
import requests
import pandas as pd

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\EPA_Air_Quality_Research")

PILOT_FILE = (
    ROOT / "data" / "raw" / "nasa_power"
    / "spatial_pilot_2024_2025_v2"
    / "nasa_power_10_shared_site_pilot_2024.csv"
)

OUTPUT_ROOT = ROOT / "data" / "raw" / "nasa_power" / "full_year_10_sites"

REPORT_ROOT = (
    ROOT / "reports" / "environmental_data_audit"
    / "full_year_10_sites"
)

API_URL = (
    "https://power.larc.nasa.gov/api/temporal/hourly/point"
)

PARAMETERS = [
    "T2M",
    "RH2M",
    "WS10M",
    "WD10M",
    "PRECTOTCORR"
]

YEARS = {
    2024: {
        "start": "20240101",
        "end": "20241231",
        "expected_hours": 8784
    },
    2025: {
        "start": "20250101",
        "end": "20251231",
        "expected_hours": 8760
    }
}

MAX_RETRIES = 5
REQUEST_DELAY_SECONDS = 1.0
REQUEST_TIMEOUT_SECONDS = 180


# ============================================================
# 2. DIRECTORIES
# ============================================================

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
REPORT_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. LOAD THE TEN SHARED EPA SITES
# ============================================================

def load_sites():

    if not PILOT_FILE.exists():
        raise FileNotFoundError(
            f"Pilot file not found: {PILOT_FILE}"
        )

    df = pd.read_csv(PILOT_FILE)

    required = [
        "epa_site_id",
        "epa_latitude",
        "epa_longitude"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing pilot columns: {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    sites = (
        df[required]
        .drop_duplicates(subset=["epa_site_id"])
        .sort_values("epa_site_id")
        .reset_index(drop=True)
    )

    if len(sites) != 10:
        raise ValueError(
            f"Expected 10 shared sites, found {len(sites)}"
        )

    if sites.isna().any().any():
        raise ValueError("Missing site identifiers or coordinates.")

    print("\nSELECTED EPA SITES")
    print("-" * 65)
    print(sites.to_string(index=False))

    return sites


# ============================================================
# 4. NASA POWER API REQUEST
# ============================================================

def request_nasa_power(site, year):

    year_config = YEARS[year]

    params = {
        "parameters": ",".join(PARAMETERS),
        "community": "RE",
        "longitude": float(site["epa_longitude"]),
        "latitude": float(site["epa_latitude"]),
        "start": year_config["start"],
        "end": year_config["end"],
        "format": "JSON",
        "time-standard": "UTC"
    }

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            response = requests.get(
                API_URL,
                params=params,
                timeout=REQUEST_TIMEOUT_SECONDS
            )

            response.raise_for_status()

            result = response.json()

            if "properties" not in result:
                raise ValueError(
                    "API response does not contain properties."
                )

            if "parameter" not in result["properties"]:
                raise ValueError(
                    "API response does not contain parameter data."
                )

            return result

        except Exception as exc:

            last_error = str(exc)

            print(
                f"Attempt {attempt}/{MAX_RETRIES} failed: "
                f"{last_error}"
            )

            if attempt < MAX_RETRIES:
                time.sleep(5 * attempt)

    raise RuntimeError(
        f"NASA POWER request failed after {MAX_RETRIES} attempts: "
        f"{last_error}"
    )


# ============================================================
# 5. CONVERT API RESPONSE TO DATAFRAME
# ============================================================

def response_to_dataframe(result, site, year):

    parameter_data = result["properties"]["parameter"]

    available_parameters = list(parameter_data.keys())

    missing_parameters = [
        p for p in PARAMETERS
        if p not in available_parameters
    ]

    if missing_parameters:
        raise ValueError(
            f"Missing API parameters: {missing_parameters}"
        )

    first_parameter = parameter_data[PARAMETERS[0]]

    timestamps = sorted(first_parameter.keys())

    if not timestamps:
        raise ValueError("API returned no hourly timestamps.")

    data = []

    for timestamp in timestamps:

        row = {
            "epa_site_id": site["epa_site_id"],
            "epa_latitude": float(site["epa_latitude"]),
            "epa_longitude": float(site["epa_longitude"]),
            "timestamp_utc": pd.to_datetime(
                timestamp,
                format="%Y%m%d%H",
                utc=True
            ),
            "year": year
        }

        for parameter in PARAMETERS:

            parameter_values = parameter_data[parameter]

            value = parameter_values.get(timestamp)

            if value is None:
                row[parameter] = None
            else:
                row[parameter] = float(value)

        data.append(row)

    return pd.DataFrame(data)


# ============================================================
# 6. VALIDATE SITE DATA
# ============================================================

def validate_site_data(df, site, year):

    expected_hours = YEARS[year]["expected_hours"]

    expected_timestamps = pd.date_range(
        start=f"{year}-01-01 00:00:00",
        end=f"{year}-12-31 23:00:00",
        freq="h",
        tz="UTC"
    )

    actual_timestamps = pd.DatetimeIndex(
        df["timestamp_utc"].sort_values()
    )

    duplicate_count = int(
        df["timestamp_utc"].duplicated().sum()
    )

    missing_timestamps = len(
        expected_timestamps.difference(actual_timestamps)
    )

    unexpected_timestamps = len(
        actual_timestamps.difference(expected_timestamps)
    )

    missing_values = int(
        df[PARAMETERS].isna().sum().sum()
    )

    fill_values = int(
        (df[PARAMETERS] == -999).sum().sum()
    )

    result = {
        "year": year,
        "epa_site_id": site["epa_site_id"],
        "records": len(df),
        "expected_records": expected_hours,
        "record_count_pass": len(df) == expected_hours,
        "duplicate_timestamps": duplicate_count,
        "missing_timestamps": missing_timestamps,
        "unexpected_timestamps": unexpected_timestamps,
        "missing_environmental_cells": missing_values,
        "nasa_fill_value_cells": fill_values,
        "timestamp_coverage_pass": (
            missing_timestamps == 0
            and unexpected_timestamps == 0
            and duplicate_count == 0
        )
    }

    return result


# ============================================================
# 7. DOWNLOAD ONE SITE FOR ONE YEAR
# ============================================================

def download_site(site, year):

    site_id = site["epa_site_id"]

    year_dir = OUTPUT_ROOT / str(year)

    site_dir = year_dir / "sites"

    json_dir = year_dir / "json"

    site_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    csv_file = site_dir / f"{site_id}_{year}.csv"
    json_file = json_dir / f"{site_id}_{year}.json"

    print("\n" + "=" * 70)
    print(f"Downloading {year}: {site_id}")
    print("=" * 70)

    if csv_file.exists():
        raise FileExistsError(
            f"Output already exists: {csv_file}\n"
            "Move or rename the existing file before rerunning."
        )

    result = request_nasa_power(site, year)

    # Preserve original API response separately.
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(result, f)

    df = response_to_dataframe(
        result,
        site,
        year
    )

    validation = validate_site_data(
        df,
        site,
        year
    )

    df.to_csv(
        csv_file,
        index=False
    )

    print("Records:", validation["records"])
    print(
        "Expected records:",
        validation["expected_records"]
    )
    print(
        "Missing timestamps:",
        validation["missing_timestamps"]
    )
    print(
        "Duplicate timestamps:",
        validation["duplicate_timestamps"]
    )
    print(
        "Missing environmental cells:",
        validation["missing_environmental_cells"]
    )
    print(
        "NASA fill values:",
        validation["nasa_fill_value_cells"]
    )

    validation["csv_file"] = str(csv_file)
    validation["json_file"] = str(json_file)

    validation["status"] = (
        "PASS"
        if (
            validation["record_count_pass"]
            and validation["timestamp_coverage_pass"]
        )
        else "CHECK_REQUIRED"
    )

    return df, validation


# ============================================================
# 8. MAIN DOWNLOAD PROCESS
# ============================================================

def main():

    sites = load_sites()

    all_manifests = []

    for year in YEARS:

        print("\n\n")
        print("#" * 75)
        print(f"STARTING FULL-YEAR DOWNLOAD: {year}")
        print("#" * 75)

        year_dir = OUTPUT_ROOT / str(year)
        year_dir.mkdir(parents=True, exist_ok=True)

        year_data = []

        for _, site in sites.iterrows():

            try:

                df, validation = download_site(
                    site,
                    year
                )

                year_data.append(df)
                all_manifests.append(validation)

            except Exception as exc:

                print(
                    f"\nFAILED: {site['epa_site_id']} "
                    f"for {year}: {exc}"
                )

                all_manifests.append({
                    "year": year,
                    "epa_site_id": site["epa_site_id"],
                    "status": "FAILED",
                    "error": str(exc)
                })

            time.sleep(REQUEST_DELAY_SECONDS)

        if len(year_data) > 0:

            combined = pd.concat(
                year_data,
                ignore_index=True
            )

            combined_file = (
                year_dir
                / f"nasa_power_10_sites_{year}.csv"
            )

            combined.to_csv(
                combined_file,
                index=False
            )

            print("\nYEAR SUMMARY")
            print("-" * 65)
            print("Year:", year)
            print("Successful sites:", len(year_data))
            print("Combined records:", len(combined))
            print("Combined file:", combined_file)

        else:

            print(f"No successful downloads for {year}.")

        # Save manifest after each year.
        manifest_df = pd.DataFrame(all_manifests)

        manifest_df.to_csv(
            REPORT_ROOT / "download_manifest.csv",
            index=False
        )

    # ========================================================
    # 9. FINAL MANIFEST AND SUMMARY
    # ========================================================

    manifest_df = pd.DataFrame(all_manifests)

    manifest_file = (
        REPORT_ROOT / "download_manifest.csv"
    )

    manifest_df.to_csv(
        manifest_file,
        index=False
    )

    print("\n" + "=" * 75)
    print("FULL-YEAR NASA POWER DOWNLOAD SUMMARY")
    print("=" * 75)

    if "status" in manifest_df.columns:

        print(
            manifest_df.groupby(
                ["year", "status"]
            ).size()
        )

    print("\nManifest:", manifest_file)

    print("\nOriginal EPA and pilot files were not modified.")

    print("\nDOWNLOAD PROCESS FINISHED")


if __name__ == "__main__":
    main()
