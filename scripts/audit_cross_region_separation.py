
"""
A12.10 - Cross-Region Geographical Separation Audit

Purpose:
    Measure the distance from each physical monitoring site
    to its nearest physical monitoring site in a different
    EPA administrative region.

Distance:
    Great-circle distance using the Haversine formula.

Input:
    2024 method-filtered Parquet dataset.

Outputs:
    reports/a12_10_cross_region_separation/
        cross_region_site_distances.csv
        cross_region_region_summary.csv
        cross_region_distance_thresholds.csv
        cross_region_separation_report.txt

No model training or dataset modification is performed.
"""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


# ============================================================
# 1. CONFIGURATION
# ============================================================

PARQUET = Path(
    "data/processed/method_filtered/pm25_2024_method_filtered.parquet"
)

OUTPUT_DIR = Path(
    "reports/a12_10_cross_region_separation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EARTH_RADIUS_KM = 6371.0088

DISTANCE_THRESHOLDS_KM = [10, 25, 50, 100]


# ============================================================
# 2. CORRECT EPA STATE-TO-REGION MAPPING
# ============================================================

EPA_REGIONS = {
    # Region 1 - New England
    9: 1, 23: 1, 25: 1, 33: 1, 44: 1, 50: 1,

    # Region 2 - New York / Caribbean
    34: 2, 36: 2, 72: 2, 78: 2,

    # Region 3 - Mid-Atlantic
    10: 3, 11: 3, 24: 3, 42: 3, 51: 3, 54: 3,

    # Region 4 - Southeast
    1: 4, 12: 4, 13: 4, 21: 4,
    28: 4, 37: 4, 45: 4, 47: 4,

    # Region 5 - Great Lakes
    17: 5, 18: 5, 26: 5, 27: 5, 39: 5, 55: 5,

    # Region 6 - South Central
    5: 6, 22: 6, 35: 6, 40: 6, 48: 6,

    # Region 7 - Central Plains
    19: 7, 20: 7, 29: 7, 31: 7,

    # Region 8 - Mountain / Northern Plains
    8: 8, 30: 8, 38: 8, 46: 8, 49: 8, 56: 8,

    # Region 9 - Pacific / Southwest
    4: 9, 6: 9, 15: 9, 32: 9,

    # Region 10 - Pacific Northwest / Alaska
    2: 10, 16: 10, 41: 10, 53: 10,
}


REGION_NAMES = {
    1: "New England",
    2: "New York / Caribbean",
    3: "Mid-Atlantic",
    4: "Southeast",
    5: "Great Lakes",
    6: "South Central",
    7: "Central Plains",
    8: "Mountain / Northern Plains",
    9: "Pacific / Southwest",
    10: "Pacific Northwest / Alaska",
}


# ============================================================
# 3. CHECK INPUT
# ============================================================

if not PARQUET.exists():
    raise FileNotFoundError(
        f"Parquet file not found: {PARQUET}"
    )

print("=" * 70)
print("A12.10 - CROSS-REGION GEOGRAPHICAL SEPARATION AUDIT")
print("=" * 70)

print("Input:", PARQUET)
print("Output:", OUTPUT_DIR)


# ============================================================
# 4. AGGREGATE PHYSICAL MONITORING SITES
# ============================================================

print("\nReading physical-site coordinates...")

con = duckdb.connect()

query = """
SELECT
    TRY_CAST(
        TRIM(CAST("State Code" AS VARCHAR))
        AS INTEGER
    ) AS state_code,

    TRIM(CAST("County Code" AS VARCHAR))
        AS county_code,

    TRIM(CAST("Site Num" AS VARCHAR))
        AS site_num,

    MIN(TRY_CAST("Latitude" AS DOUBLE))
        AS latitude_min,

    MAX(TRY_CAST("Latitude" AS DOUBLE))
        AS latitude_max,

    MIN(TRY_CAST("Longitude" AS DOUBLE))
        AS longitude_min,

    MAX(TRY_CAST("Longitude" AS DOUBLE))
        AS longitude_max,

    COUNT(*) AS observations

FROM read_parquet(?)

GROUP BY 1, 2, 3

ORDER BY 1, 2, 3
"""

try:
    sites = con.execute(
        query,
        [str(PARQUET)]
    ).fetchdf()

finally:
    con.close()


# ============================================================
# 5. VALIDATE SITE IDENTIFIERS AND COORDINATES
# ============================================================

sites["state_code"] = pd.to_numeric(
    sites["state_code"],
    errors="coerce"
).astype("Int64")

sites["observations"] = sites[
    "observations"
].astype("int64")

if sites[
    ["state_code", "county_code", "site_num"]
].isna().any().any():
    raise ValueError(
        "Missing physical-site identifiers detected."
    )

coordinate_columns = [
    "latitude_min",
    "latitude_max",
    "longitude_min",
    "longitude_max",
]

if sites[coordinate_columns].isna().any().any():
    raise ValueError(
        "Missing coordinates detected. Resolve before distance analysis."
    )

if not np.allclose(
    sites["latitude_min"],
    sites["latitude_max"],
    atol=1e-8,
):
    raise ValueError(
        "Inconsistent latitude values detected within physical sites."
    )

if not np.allclose(
    sites["longitude_min"],
    sites["longitude_max"],
    atol=1e-8,
):
    raise ValueError(
        "Inconsistent longitude values detected within physical sites."
    )

sites["latitude"] = sites["latitude_min"]
sites["longitude"] = sites["longitude_min"]

if not sites["latitude"].between(-90, 90).all():
    raise ValueError("Invalid latitude values detected.")

if not sites["longitude"].between(-180, 180).all():
    raise ValueError("Invalid longitude values detected.")

print("Physical sites:", len(sites))
print("Coordinate consistency: PASS")


# ============================================================
# 6. ASSIGN EPA REGIONS
# ============================================================

sites["epa_region"] = sites["state_code"].map(
    EPA_REGIONS
)

sites["region_name"] = sites["epa_region"].map(
    REGION_NAMES
)

unmapped = sites[
    sites["epa_region"].isna()
].copy()

mapped = sites[
    sites["epa_region"].notna()
].copy()

mapped["epa_region"] = mapped[
    "epa_region"
].astype(int)

print("\nUnmapped physical sites:")
print(unmapped.to_string(index=False))

print("\nUS regional physical sites:", len(mapped))

if mapped["epa_region"].nunique() != 10:
    raise ValueError(
        "Not all ten EPA regions are represented."
    )


# ============================================================
# 7. BUILD SPHERICAL BALLTREE
# ============================================================

print("\nBuilding Haversine BallTree...")

coordinates_radians = np.radians(
    mapped[["latitude", "longitude"]].to_numpy()
)

tree = BallTree(
    coordinates_radians,
    metric="haversine",
)

# Query all sites in distance order.
# With only 923 sites, this is computationally manageable.
distances_radians, indices = tree.query(
    coordinates_radians,
    k=len(mapped),
    return_distance=True,
)

print("BallTree constructed.")
print("Distance metric: Haversine")
print("Earth radius (km):", EARTH_RADIUS_KM)


# ============================================================
# 8. FIND NEAREST SITE IN A DIFFERENT EPA REGION
# ============================================================

print("\nFinding nearest different-region monitoring sites...")

region_values = mapped[
    "epa_region"
].to_numpy()

nearest_distances = []
nearest_indices = []

for i in range(len(mapped)):

    different_region = (
        region_values[indices[i]]
        != region_values[i]
    )

    candidate_positions = np.flatnonzero(
        different_region
    )

    if len(candidate_positions) == 0:
        raise ValueError(
            f"No different-region site found for row {i}."
        )

    nearest_position = candidate_positions[0]

    nearest_index = indices[i, nearest_position]

    nearest_distance_km = (
        distances_radians[i, nearest_position]
        * EARTH_RADIUS_KM
    )

    nearest_distances.append(
        nearest_distance_km
    )

    nearest_indices.append(
        nearest_index
    )


# ============================================================
# 9. BUILD SITE-LEVEL RESULTS
# ============================================================

results = mapped.reset_index(drop=True).copy()

results["nearest_external_region_distance_km"] = (
    nearest_distances
)

nearest_sites = mapped.iloc[
    nearest_indices
].reset_index(drop=True)

results["nearest_other_region_state"] = (
    nearest_sites["state_code"].to_numpy()
)

results["nearest_other_region_county"] = (
    nearest_sites["county_code"].to_numpy()
)

results["nearest_other_region_site"] = (
    nearest_sites["site_num"].to_numpy()
)

results["nearest_other_region"] = (
    nearest_sites["epa_region"].to_numpy()
)

results["nearest_other_region_name"] = (
    nearest_sites["region_name"].to_numpy()
)

# Defensive validation: nearest neighbour must belong
# to a different EPA region.
if (
    results["epa_region"]
    == results["nearest_other_region"]
).any():
    raise ValueError(
        "Nearest external-region validation failed."
    )

print("Nearest different-region sites identified:", len(results))


# ============================================================
# 10. OVERALL DISTANCE DISTRIBUTION
# ============================================================

distance_values = results[
    "nearest_external_region_distance_km"
].to_numpy()

percentiles = [0, 5, 10, 25, 50, 75, 90, 95, 99, 100]

overall_summary = pd.DataFrame({
    "percentile": percentiles,
    "distance_km": [
        np.percentile(distance_values, p)
        for p in percentiles
    ],
})

print("\n" + "=" * 70)
print("OVERALL CROSS-REGION DISTANCE DISTRIBUTION")
print("=" * 70)

print(
    overall_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 11. REGION-LEVEL DISTANCE SUMMARY
# ============================================================

region_summary = (
    results.groupby(
        ["epa_region", "region_name"]
    )
    .agg(
        physical_sites=(
            "site_num",
            "size"
        ),

        mean_distance_km=(
            "nearest_external_region_distance_km",
            "mean"
        ),

        median_distance_km=(
            "nearest_external_region_distance_km",
            "median"
        ),

        min_distance_km=(
            "nearest_external_region_distance_km",
            "min"
        ),

        max_distance_km=(
            "nearest_external_region_distance_km",
            "max"
        ),

        p90_distance_km=(
            "nearest_external_region_distance_km",
            lambda x: x.quantile(0.90)
        ),

        p95_distance_km=(
            "nearest_external_region_distance_km",
            lambda x: x.quantile(0.95)
        ),
    )
    .reset_index()
    .sort_values("epa_region")
)

print("\n" + "=" * 70)
print("REGION-LEVEL CROSS-REGION DISTANCES")
print("=" * 70)

print(
    region_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 12. DISTANCE THRESHOLD ANALYSIS
# ============================================================

threshold_rows = []

for region, group in results.groupby("epa_region"):

    distances = group[
        "nearest_external_region_distance_km"
    ]

    row = {
        "epa_region": int(region),
        "region_name": REGION_NAMES[int(region)],
        "physical_sites": len(group),
    }

    for threshold in DISTANCE_THRESHOLDS_KM:

        count = int(
            (distances <= threshold).sum()
        )

        row[f"within_{threshold}km_sites"] = count

        row[f"within_{threshold}km_pct"] = (
            count / len(group) * 100
        )

    threshold_rows.append(row)


threshold_summary = pd.DataFrame(
    threshold_rows
).sort_values("epa_region")

print("\n" + "=" * 70)
print("REGIONAL DISTANCE THRESHOLD ANALYSIS")
print("=" * 70)

print(
    threshold_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 13. GLOBAL DISTANCE THRESHOLD ANALYSIS
# ============================================================

global_threshold_rows = []

for threshold in DISTANCE_THRESHOLDS_KM:

    count = int(
        (distance_values <= threshold).sum()
    )

    global_threshold_rows.append({
        "threshold_km": threshold,
        "physical_sites_within_threshold": count,
        "total_physical_sites": len(results),
        "percentage": (
            count / len(results) * 100
        ),
    })

global_threshold_summary = pd.DataFrame(
    global_threshold_rows
)

print("\n" + "=" * 70)
print("OVERALL DISTANCE THRESHOLDS")
print("=" * 70)

print(
    global_threshold_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 14. SAVE CSV OUTPUTS
# ============================================================

results.to_csv(
    OUTPUT_DIR / "cross_region_site_distances.csv",
    index=False,
)

region_summary.to_csv(
    OUTPUT_DIR / "cross_region_region_summary.csv",
    index=False,
)

threshold_summary.to_csv(
    OUTPUT_DIR / "cross_region_distance_thresholds.csv",
    index=False,
)

global_threshold_summary.to_csv(
    OUTPUT_DIR / "cross_region_global_thresholds.csv",
    index=False,
)


# ============================================================
# 15. SAVE TEXT REPORT
# ============================================================

report_path = (
    OUTPUT_DIR / "cross_region_separation_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as report:

    report.write(
        "A12.10 - CROSS-REGION GEOGRAPHICAL SEPARATION AUDIT\n"
    )

    report.write("=" * 70 + "\n\n")

    report.write(
        f"Total source physical sites: {len(sites)}\n"
    )

    report.write(
        f"Mapped US physical sites: {len(mapped)}\n"
    )

    report.write(
        f"Unmapped physical sites: {len(unmapped)}\n\n"
    )

    report.write(
        "Overall distance distribution:\n"
    )

    report.write(
        overall_summary.to_string(index=False)
    )

    report.write("\n\nRegional distance summary:\n")

    report.write(
        region_summary.to_string(index=False)
    )

    report.write("\n\nRegional threshold summary:\n")

    report.write(
        threshold_summary.to_string(index=False)
    )

    report.write("\n\nGlobal threshold summary:\n")

    report.write(
        global_threshold_summary.to_string(index=False)
    )

    report.write(
        "\n\nDistance methodology: Haversine great-circle distance.\n"
    )

    report.write(
        f"Earth radius: {EARTH_RADIUS_KM} km.\n"
    )

    report.write(
        "Mexico is excluded from the ten-region distance analysis.\n"
    )

    report.write(
        "No model training or original dataset modification occurred.\n"
    )


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("A12.10 AUDIT COMPLETED")
print("=" * 70)

print("Source physical sites:", len(sites))
print("US regional physical sites:", len(mapped))
print("Unmapped physical sites:", len(unmapped))

print("Site-level results:")
print(
    OUTPUT_DIR / "cross_region_site_distances.csv"
)

print("Regional summary:")
print(
    OUTPUT_DIR / "cross_region_region_summary.csv"
)

print("Regional threshold results:")
print(
    OUTPUT_DIR / "cross_region_distance_thresholds.csv"
)

print("Global threshold results:")
print(
    OUTPUT_DIR / "cross_region_global_thresholds.csv"
)

print("Text report:", report_path)

print("\nNo original dataset was modified.")
print("No spatial split was modified.")
print("No model was trained.")
print("No predictions were generated.")
