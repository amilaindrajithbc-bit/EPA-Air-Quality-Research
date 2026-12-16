
from pathlib import Path
import math

import duckdb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


# ============================================================
# A12.5: SPATIAL GEOMETRY ASSESSMENT
# Read-only analysis of existing EPA Parquet datasets.
# Does not modify datasets, splits, or model results.
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILES = {
    2024: PROJECT_ROOT / "data" / "processed" / "method_filtered"
          / "pm25_2024_method_filtered.parquet",
    2025: PROJECT_ROOT / "data" / "processed" / "method_filtered"
          / "pm25_2025_method_filtered.parquet",
}

OUTPUT_DIR = PROJECT_ROOT / "reports" / "spatial_modeling"

EARTH_RADIUS_KM = 6371.0088


def quote_path(path):
    return "'" + str(path).replace("\\", "/").replace("'", "''") + "'"


def load_site_coordinates(con, year):
    path = INPUT_FILES[year]

    if not path.exists():
        raise FileNotFoundError(path)

    sql = f"""
        SELECT
            TRY_CAST(TRIM("State Code") AS INTEGER) AS state_code,
            TRY_CAST(TRIM("County Code") AS INTEGER) AS county_code,
            TRY_CAST(TRIM("Site Num") AS INTEGER) AS site_num,
            MIN(TRY_CAST(TRIM("Latitude") AS DOUBLE)) AS latitude,
            MIN(TRY_CAST(TRIM("Longitude") AS DOUBLE)) AS longitude,
            COUNT(DISTINCT (
                TRY_CAST(TRIM("Latitude") AS DOUBLE),
                TRY_CAST(TRIM("Longitude") AS DOUBLE)
            )) AS coordinate_pair_count
        FROM read_parquet({quote_path(path)})
        GROUP BY 1, 2, 3
        ORDER BY 1, 2, 3
    """

    df = con.execute(sql).df()

    if df[["state_code", "county_code", "site_num"]].isna().any().any():
        raise ValueError(f"{year}: missing physical-site identifiers")

    if df[["latitude", "longitude"]].isna().any().any():
        raise ValueError(f"{year}: missing coordinates")

    if not df["latitude"].between(-90, 90).all():
        raise ValueError(f"{year}: invalid latitude")

    if not df["longitude"].between(-180, 180).all():
        raise ValueError(f"{year}: invalid longitude")

    if (df["coordinate_pair_count"] != 1).any():
        raise ValueError(f"{year}: inconsistent site coordinates")

    return df


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometres."""
    lat1, lon1, lat2, lon2 = map(
        np.radians, [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )

    a = np.clip(a, 0.0, 1.0)

    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def calculate_nearest_neighbours(sites):
    # Convert latitude/longitude to radians.
    coordinates = np.radians(
        sites[["latitude", "longitude"]].to_numpy()
    )

    # Unit-sphere Cartesian coordinates.
    lat = coordinates[:, 0]
    lon = coordinates[:, 1]

    xyz = np.column_stack((
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat),
    ))

    # The nearest other site is the second result:
    # the first result is the site itself.
    tree = cKDTree(xyz)
    chord_distances, indices = tree.query(xyz, k=2)

    # Convert unit-sphere chord distance to arc distance.
    chord = np.clip(chord_distances[:, 1], 0.0, 2.0)
    arc_radians = 2 * np.arcsin(chord / 2)
    nearest_km = arc_radians * EARTH_RADIUS_KM

    result = sites.copy()
    result["nearest_site_index"] = indices[:, 1]
    result["nearest_neighbour_km"] = nearest_km

    result["nearest_state_code"] = (
        sites.iloc[indices[:, 1]]["state_code"].to_numpy()
    )
    result["nearest_county_code"] = (
        sites.iloc[indices[:, 1]]["county_code"].to_numpy()
    )
    result["nearest_site_num"] = (
        sites.iloc[indices[:, 1]]["site_num"].to_numpy()
    )

    return result


def distance_summary(values):
    percentiles = [0, 5, 10, 25, 50, 75, 90, 95, 99, 100]

    return {
        f"p{p}": float(np.percentile(values, p))
        for p in percentiles
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = OUTPUT_DIR / "spatial_geometry_assessment_2024.txt"
    csv_path = OUTPUT_DIR / "spatial_nearest_neighbour_2024.csv"

    con = duckdb.connect(database=":memory:")

    try:
        print("=" * 72)
        print("A12.5 SPATIAL GEOMETRY ASSESSMENT")
        print("=" * 72)

        sites_2024 = load_site_coordinates(con, 2024)
        sites_2025 = load_site_coordinates(con, 2025)

        print(f"\n2024 physical sites: {len(sites_2024):,}")
        print(f"2025 physical sites: {len(sites_2025):,}")

        # ----------------------------------------------------
        # 1. Geographic extent
        # ----------------------------------------------------

        print("\n2024 GEOGRAPHIC EXTENT")
        extent = {
            "minimum_latitude": sites_2024["latitude"].min(),
            "maximum_latitude": sites_2024["latitude"].max(),
            "minimum_longitude": sites_2024["longitude"].min(),
            "maximum_longitude": sites_2024["longitude"].max(),
        }

        for key, value in extent.items():
            print(f"{key}: {value:.6f}")

        # ----------------------------------------------------
        # 2. Site counts by state
        # ----------------------------------------------------

        state_counts = (
            sites_2024.groupby("state_code")
            .size()
            .sort_values(ascending=False)
        )

        print("\n2024 PHYSICAL SITES BY STATE")
        print(state_counts.to_string())

        # ----------------------------------------------------
        # 3. Nearest-neighbour distances
        # ----------------------------------------------------

        nearest = calculate_nearest_neighbours(sites_2024)
        distances = nearest["nearest_neighbour_km"].to_numpy()

        summary = distance_summary(distances)

        print("\n2024 NEAREST-NEIGHBOUR DISTANCE (KM)")
        for key, value in summary.items():
            print(f"{key}: {value:.6f}")

        print("\nCLOSEST SITE PAIRS")
        closest = nearest.nsmallest(15, "nearest_neighbour_km")

        print(closest[[
            "state_code",
            "county_code",
            "site_num",
            "nearest_state_code",
            "nearest_county_code",
            "nearest_site_num",
            "nearest_neighbour_km",
        ]].to_string(index=False))

        # ----------------------------------------------------
        # 4. Cross-year coordinate consistency
        # ----------------------------------------------------

        keys = ["state_code", "county_code", "site_num"]

        merged = sites_2024.merge(
            sites_2025,
            on=keys,
            how="inner",
            suffixes=("_2024", "_2025"),
            validate="one_to_one",
        )

        coordinate_differences = haversine_km(
            merged["latitude_2024"].to_numpy(),
            merged["longitude_2024"].to_numpy(),
            merged["latitude_2025"].to_numpy(),
            merged["longitude_2025"].to_numpy(),
        )

        print("\nCROSS-YEAR COORDINATE COMPARISON")
        print(f"Shared physical sites: {len(merged):,}")
        print(
            "Sites with coordinate difference > 0.001 km: "
            f"{np.sum(coordinate_differences > 0.001):,}"
        )
        print(
            "Maximum coordinate difference (km): "
            f"{coordinate_differences.max():.9f}"
        )
        print(
            "Median coordinate difference (km): "
            f"{np.median(coordinate_differences):.9f}"
        )

        # ----------------------------------------------------
        # 5. Save diagnostic outputs
        # ----------------------------------------------------

        nearest.to_csv(csv_path, index=False)

        report_lines = [
            "A12.5 SPATIAL GEOMETRY ASSESSMENT",
            "=" * 60,
            "",
            f"2024 physical sites: {len(sites_2024)}",
            f"2025 physical sites: {len(sites_2025)}",
            "",
            "2024 GEOGRAPHIC EXTENT",
        ]

        report_lines.extend(
            f"{key}: {value:.9f}" for key, value in extent.items()
        )

        report_lines.extend([
            "",
            "2024 PHYSICAL SITES BY STATE",
            state_counts.to_string(),
            "",
            "2024 NEAREST-NEIGHBOUR DISTANCE (KM)",
        ])

        report_lines.extend(
            f"{key}: {value:.9f}" for key, value in summary.items()
        )

        report_lines.extend([
            "",
            "CROSS-YEAR COORDINATE COMPARISON",
            f"Shared physical sites: {len(merged)}",
            (
                "Sites with coordinate difference > 0.001 km: "
                f"{np.sum(coordinate_differences > 0.001)}"
            ),
            (
                "Maximum coordinate difference (km): "
                f"{coordinate_differences.max():.9f}"
            ),
            (
                "Median coordinate difference (km): "
                f"{np.median(coordinate_differences):.9f}"
            ),
            "",
            "Distance method: spherical great-circle (Haversine)",
            f"Earth radius: {EARTH_RADIUS_KM} km",
            "Nearest-neighbour calculation: 3D unit-sphere KD-tree",
            "",
            "This is a diagnostic only. No model or split was modified.",
        ])

        report_path.write_text(
            "\n".join(report_lines),
            encoding="utf-8",
        )

        print("\nOUTPUT FILES")
        print(report_path)
        print(csv_path)

        print("\nA12.5 DIAGNOSTIC COMPLETE")

    finally:
        con.close()


if __name__ == "__main__":
    main()
