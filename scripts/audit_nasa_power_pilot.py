
import json
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(r"D:\EPA_Air_Quality_Research")

INPUT_FILE = (
    ROOT
    / "data"
    / "raw"
    / "nasa_power"
    / "nasa_power_pilot_2024.json"
)

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "environmental_data_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "nasa_power_pilot_2024.csv"


# ============================================================
# 2. LOAD JSON DATA
# ============================================================

print("=" * 70)
print("NASA POWER PILOT DATA QUALITY AUDIT")
print("=" * 70)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"NASA POWER JSON file not found: {INPUT_FILE}"
    )

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    data = json.load(file)

print("\nJSON file loaded successfully.")


# ============================================================
# 3. RESPONSE METADATA
# ============================================================

header = data.get("header", {})
parameters = data.get("parameters", {})
properties = data.get("properties", {})
parameter_data = properties.get("parameter", {})

print("\n1. RESPONSE METADATA")
print("-" * 50)

print("Title:", header.get("title"))
print("API version:", header.get("api"))
print("Time standard:", header.get("time_standard"))

# NASA POWER location information
geometry = data.get("geometry", {})
coordinates = geometry.get("coordinates")

print("Geometry:", geometry)
print("Coordinates:", coordinates)

if coordinates and len(coordinates) >= 2:
    longitude = coordinates[0]
    latitude = coordinates[1]

    print("Longitude:", longitude)
    print("Latitude:", latitude)
else:
    print("WARNING: Coordinates not found in geometry.")

# Additional metadata
print("Header metadata:", header)


# ============================================================
# 4. PARAMETER AUDIT
# ============================================================

print("\n2. PARAMETER AUDIT")
print("-" * 50)

expected_parameters = [
    "T2M",
    "RH2M",
    "WS10M",
    "WD10M",
    "PRECTOTCORR"
]

frames = []
parameter_summary = []

for name in expected_parameters:

    if name not in parameter_data:
        print(f"\nERROR: Parameter {name} not found.")
        continue

    values = parameter_data[name]

    series = pd.Series(values, name=name)

    series.index = pd.to_datetime(
        series.index,
        format="%Y%m%d%H",
        utc=True
    )

    frames.append(series)

    metadata = parameters.get(name, {})

    missing_count = int(series.isna().sum())
    fill_count = int((series == -999).sum())

    valid_values = series[
        series.notna() & (series != -999)
    ]

    minimum = (
        valid_values.min()
        if not valid_values.empty
        else None
    )

    maximum = (
        valid_values.max()
        if not valid_values.empty
        else None
    )

    mean = (
        valid_values.mean()
        if not valid_values.empty
        else None
    )

    print(f"\nParameter: {name}")
    print("Description:", metadata.get("longname"))
    print("Units:", metadata.get("units"))
    print("Observations:", len(series))
    print("Missing values:", missing_count)
    print("-999 values:", fill_count)
    print("Minimum:", minimum)
    print("Maximum:", maximum)
    print("Mean:", mean)

    parameter_summary.append({
        "parameter": name,
        "description": metadata.get("longname"),
        "units": metadata.get("units"),
        "observations": len(series),
        "missing_values": missing_count,
        "fill_values": fill_count,
        "minimum": minimum,
        "maximum": maximum,
        "mean": mean
    })


# ============================================================
# 5. CHECK MISSING PARAMETERS
# ============================================================

print("\n3. EXPECTED PARAMETER CHECK")
print("-" * 50)

missing_parameters = [
    name
    for name in expected_parameters
    if name not in parameter_data
]

if missing_parameters:
    print("Missing parameters:", missing_parameters)
else:
    print("All expected parameters are available.")


# ============================================================
# 6. COMBINE ALL PARAMETERS
# ============================================================

if not frames:
    raise ValueError("No valid parameter data found in JSON.")

df = pd.concat(frames, axis=1).sort_index()

print("\n4. COMBINED DATASET")
print("-" * 50)

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

print("\nFirst five records:")
print(df.head())

print("\nLast five records:")
print(df.tail())


# ============================================================
# 7. TIMESTAMP QUALITY CHECK
# ============================================================

print("\n5. TIME COVERAGE")
print("-" * 50)

print("First timestamp:", df.index.min())
print("Last timestamp:", df.index.max())
print("Total timestamps:", len(df))

duplicate_count = int(df.index.duplicated().sum())

print("Duplicate timestamps:", duplicate_count)

# Pilot period: 1 January 2024 to 7 January 2024
expected_hours = pd.date_range(
    start="2024-01-01 00:00:00",
    end="2024-01-07 23:00:00",
    freq="h",
    tz="UTC"
)

missing_hours = expected_hours.difference(df.index)

unexpected_hours = df.index.difference(expected_hours)

print("Expected hours:", len(expected_hours))
print("Missing hours:", len(missing_hours))
print("Unexpected timestamps:", len(unexpected_hours))

if len(missing_hours) > 0:
    print("\nMissing timestamps:")
    print(missing_hours.tolist())

if len(unexpected_hours) > 0:
    print("\nUnexpected timestamps:")
    print(unexpected_hours.tolist())


# ============================================================
# 8. OVERALL DATA QUALITY
# ============================================================

print("\n6. OVERALL DATA QUALITY")
print("-" * 50)

missing_cells = int(df.isna().sum().sum())

fill_cells = int((df == -999).sum().sum())

rows_with_missing = int(df.isna().any(axis=1).sum())

rows_with_fill = int((df == -999).any(axis=1).sum())

print("Missing cells:", missing_cells)
print("Fill-value cells:", fill_cells)
print("Rows with missing values:", rows_with_missing)
print("Rows with -999 values:", rows_with_fill)


# ============================================================
# 9. PHYSICAL RANGE CHECKS
# ============================================================

print("\n7. PHYSICAL RANGE CHECKS")
print("-" * 50)

range_checks = {
    "T2M": (-90, 65),
    "RH2M": (0, 100),
    "WS10M": (0, None),
    "WD10M": (0, 360),
    "PRECTOTCORR": (0, None)
}

for column, limits in range_checks.items():

    if column not in df.columns:
        continue

    minimum_allowed, maximum_allowed = limits

    valid = df[column].dropna()
    valid = valid[valid != -999]

    invalid = pd.Series(False, index=valid.index)

    if minimum_allowed is not None:
        invalid |= valid < minimum_allowed

    if maximum_allowed is not None:
        invalid |= valid > maximum_allowed

    print(
        f"{column}: "
        f"{int(invalid.sum())} values outside configured "
        f"screening range"
    )


# ============================================================
# 10. SAVE AUDIT DATASET
# ============================================================

print("\n8. SAVE AUDIT OUTPUT")
print("-" * 50)

df.to_csv(
    OUTPUT_CSV,
    index_label="timestamp_utc"
)

print("Saved CSV:")
print(OUTPUT_CSV)

summary_df = pd.DataFrame(parameter_summary)

summary_file = OUTPUT_DIR / "nasa_power_pilot_parameter_summary.csv"

summary_df.to_csv(
    summary_file,
    index=False
)

print("Saved parameter summary:")
print(summary_file)


# ============================================================
# 11. FINAL AUDIT STATUS
# ============================================================

print("\n9. FINAL AUDIT STATUS")
print("-" * 50)

checks = {
    "All expected parameters present": len(missing_parameters) == 0,
    "Expected 168 timestamps": len(df) == 168,
    "No missing timestamps": len(missing_hours) == 0,
    "No duplicate timestamps": duplicate_count == 0,
    "No missing cells": missing_cells == 0,
    "No fill values": fill_cells == 0,
    "Correct UTC timestamps": str(df.index.tz) == "UTC",
    "Coordinates available": (
        coordinates is not None and len(coordinates) >= 2
    )
}

for check, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'}: {check}")

print("\n" + "=" * 70)
print("AUDIT COMPLETED")
print("=" * 70)
